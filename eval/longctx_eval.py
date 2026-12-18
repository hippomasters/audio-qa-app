"""Long context (whole transcript in the prompt) vs retrieval (top-k chunks) with qwen3.5:9b in Ollama.

Phases:
  vram     VRAM and timing at num_ctx 8K / 16K / 32K (model loaded, then a prompt that fills about 85 % of the context)
  answers  answer a subset of own questions twice: LC (full ASR transcript) and RAG (top-5 chunks of the chosen config)
  judge    qwen3.5:9b compares each answer with the gold answer (self-judge: not independent)

Needs `ollama serve` running and the GPU free (one model on the GPU at a time).
Run: env -u PYTHONPATH .venv/bin/python -I eval/longctx_eval.py <phase> (GPU phases under omen-fanmax).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import retrieval_eval as RE  # noqa: E402
from audioqa.retrieval import Store, search_global  # noqa: E402

OUT = RE.OUT
MODEL = "qwen3.5:9b"
HOST = "http://127.0.0.1:11434"
REFUSAL = "NOT IN RECORDING"
# Measured on 15 Dec 2026 with this model and this transcript format (ES2004a ASR text with [mm:ss] SPEAKER_nn labels):
# 500 words -> 1,157 tokens, 1,000 -> 2,430, 2,000 -> 4,676. Ollama cuts a prompt longer than num_ctx to about half of num_ctx.
TOKENS_PER_WORD = 2.4
SYSTEM = ("You answer questions about a meeting recording. Use only the transcript below. "
          "Give a short answer and name the speaker and the time (mm:ss) that support it. "
          f"If the transcript does not contain the answer, reply exactly: {REFUSAL}")


def fmt_time(t: float) -> str:
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def transcript_text(rec: str) -> str:
    return "\n".join(f"[{fmt_time(s['start'])}] {s['speaker']}: {s['text']}" for s in RE.load_segments(rec))


def chunk_text(hit) -> str:
    return "\n".join(f"[{fmt_time(t['start'])}] {t['speaker']}: {t['text']}" for t in hit.turns)


def cpu_package_c() -> float:
    import re
    import subprocess
    out = subprocess.run(["sensors"], capture_output=True, text=True).stdout
    m = re.search(r"Package id 0:\s+\+?([\d.]+)", out)
    return float(m.group(1)) if m else 0.0


def wait_cool(limit: float = 90.0, max_wait_s: int = 1800) -> None:
    """Thermal rule: no heavy call while the CPU package is above `limit` degrees C."""
    t = time.time()
    while cpu_package_c() > limit and time.time() - t < max_wait_s:
        time.sleep(15)


def chat(messages, num_ctx: int, num_predict: int = 200, think: bool = False, keep_alive: str = "5m", fmt=None) -> dict:
    wait_cool()
    body = {"model": MODEL, "messages": messages, "stream": False, "think": think, "keep_alive": keep_alive,
            "options": {"num_ctx": num_ctx, "temperature": 0, "num_predict": num_predict, "num_thread": 8}}
    if fmt:
        body["format"] = fmt
    req = urllib.request.Request(f"{HOST}/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.loads(r.read())
    d["wall_s"] = time.perf_counter() - t
    try:
        with urllib.request.urlopen(f"{HOST}/api/ps", timeout=10) as r:
            m = json.loads(r.read())["models"][0]
        d["gpu_share"] = round(m["size_vram"] / m["size"], 3)
    except Exception:
        d["gpu_share"] = None
    return d


def unload() -> None:
    body = {"model": MODEL, "keep_alive": 0}
    urllib.request.urlopen(urllib.request.Request(f"{HOST}/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=120).read()
    time.sleep(3)


def timing(d: dict) -> dict:
    ns = lambda k: round(d.get(k, 0) / 1e9, 3)  # noqa: E731
    return {"load_s": ns("load_duration"), "prompt_eval_s": ns("prompt_eval_duration"), "eval_s": ns("eval_duration"),
            "total_s": ns("total_duration"), "wall_s": round(d["wall_s"], 3), "gpu_share": d.get("gpu_share"), "prompt_tokens": d.get("prompt_eval_count"),
            "output_tokens": d.get("eval_count")}


# ---------------------------------------------------------------- vram
def phase_vram(args) -> None:
    if RE.VramSampler.read() > 600:
        sys.exit("GPU is in use. Wait for the other job.")
    long_text = "\n\n".join(transcript_text(m) for m in RE.MEETINGS)  # about 31K tokens
    rows = []
    for ctx in (8192, 16384, 32768):
        unload()
        base = RE.VramSampler.read()
        with RE.VramSampler() as vs:
            d = chat([{"role": "user", "content": "Say OK."}], ctx, 5)
            loaded = RE.VramSampler.read()
            short = timing(d)
            # prompt that fills about 85 % of the context: take words until the token count is close
            target = int(ctx * 0.85)
            words = long_text.split()
            n = min(len(words), int(target / TOKENS_PER_WORD))
            d2 = chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": " ".join(words[:n]) + "\n\nQuestion: What was said first?"}], ctx, 20)
            full = timing(d2)
            if full["prompt_tokens"] and abs(full["prompt_tokens"] - target) > 0.15 * ctx:
                full["warning"] = f"prompt tokens {full['prompt_tokens']} differ from target {target}"
        rows.append({"num_ctx": ctx, "gpu_base_mib": base, "gpu_after_load_mib": loaded, "peak_mib_during_runs": vs.peak,
                     "short_prompt": short, "filled_prompt": full})
        print(rows[-1], flush=True)
    unload()
    (OUT / "longctx_vram.json").write_text(json.dumps({"model": MODEL, "rows": rows}, indent=1))


# ---------------------------------------------------------------- answers
def pick_rag_config() -> dict:
    """Best MRR among non-reranked configs with at most 1300 words in the top 5 (data-driven, see RETRIEVAL.md)."""
    res = json.loads((OUT / "eval_results.json").read_text())
    cands = [c for c in res["configs"] if c["all"]["words@5"] <= 1300 and c["method"] != "bm25"]
    return max(cands, key=lambda c: (c["all"]["MRR"], c["all"]["R@5"]))


def subset(qs: list[dict], per_meeting_answerable: int = 4, per_meeting_unanswerable: int = 2) -> list[dict]:
    out = []
    for m in RE.MEETINGS:
        own = [q for q in qs if q["source"] == "own" and not q["cross"] and q["meetings"] == [m]]
        out += [q for q in own if q["answerable"]][:per_meeting_answerable]
        out += [q for q in own if not q["answerable"]][:per_meeting_unanswerable]
    return out


def ctx_for(tokens_est: int) -> int:
    for c in (8192, 16384, 32768):
        if tokens_est < c * 0.9:
            return c
    return 32768


def phase_answers(args) -> None:
    if RE.VramSampler.read() > 600:
        sys.exit("GPU is in use. Wait for the other job.")
    qs_all = RE.load_questions()
    qidx = {q["id"]: i for i, q in enumerate(qs_all)}
    cfg = pick_rag_config()
    ek, ck, method = cfg["embedder"], cfg["chunker"], cfg["method"]
    qv = np.load(OUT / f"queries_{ek}.npy")
    stores = {m: Store(str(RE.db_path(ek, ck, m)), 1024) for m in RE.MEETINGS}
    sub = subset(qs_all)
    results = []
    for q in sub:
        m = q["meetings"][0]
        # ---- long context
        lc_text = transcript_text(m)
        ctx = ctx_for(int(len(lc_text.split()) * TOKENS_PER_WORD) + 300)
        unload()  # cold start: no cached prompt prefix, so the prefill time is real
        d = chat([{"role": "system", "content": SYSTEM + "\n\nTRANSCRIPT:\n" + lc_text}, {"role": "user", "content": q["question"]}], ctx)
        lc = {"num_ctx": ctx, "answer": d["message"]["content"].strip(), **timing(d)}
        if lc["prompt_tokens"] and (lc["prompt_tokens"] >= ctx - 210 or abs(lc["prompt_tokens"] - (ctx // 2 + 2)) <= 2):
            lc["warning"] = "prompt may be truncated by Ollama"
        # ---- retrieval
        hits = search_global(stores[m], method, q["question"], qv[qidx[q["id"]]], k=5)
        ctx_text = "\n\n".join(f"(passage {i + 1})\n{chunk_text(h)}" for i, h in enumerate(hits))
        unload()
        d = chat([{"role": "system", "content": SYSTEM + "\n\nTRANSCRIPT PASSAGES:\n" + ctx_text}, {"role": "user", "content": q["question"]}], 8192)
        rag = {"num_ctx": 8192, "answer": d["message"]["content"].strip(), "context_words": len(ctx_text.split()),
               "relevant_in_top5": any(RE.is_relevant(h, q["gold"]) for h in hits) if q["answerable"] else None, **timing(d)}
        results.append({"id": q["id"], "meeting": m, "question": q["question"], "answerable": q["answerable"], "gold_answer": q["answer"],
                        "lc": lc, "rag": rag})
        print(q["id"], "LC", lc["answer"][:70].replace("\n", " "), "| RAG", rag["answer"][:70].replace("\n", " "), flush=True)
    unload()
    (OUT / "longctx_answers.json").write_text(json.dumps({"model": MODEL, "rag_config": {"embedder": ek, "chunker": ck, "method": method, "k": 5},
                                                          "results": results}, indent=1))


# ---------------------------------------------------------------- judge
def phase_judge(args) -> None:
    data = json.loads((OUT / "longctx_answers.json").read_text())
    for r in data["results"]:
        for mode in ("lc", "rag"):
            ans = r[mode]["answer"]
            refused = REFUSAL.lower() in ans.lower()
            r[mode]["refused"] = refused
            if r["answerable"]:
                prompt = (f"Question: {r['question']}\nGold answer: {r['gold_answer']}\nModel answer: {ans}\n\n"
                          "Does the model answer give the same facts as the gold answer? Ignore extra detail and citation style. "
                          "Reply with one word: yes or no.")
                d = chat([{"role": "user", "content": prompt}], 4096, 5)
                r[mode]["judge"] = d["message"]["content"].strip().lower().startswith("yes")
                r[mode]["correct"] = bool(r[mode]["judge"]) and not refused
            else:
                r[mode]["correct"] = refused
    unload()
    for mode in ("lc", "rag"):
        ans = [r for r in data["results"] if r["answerable"]]
        una = [r for r in data["results"] if not r["answerable"]]
        data[f"summary_{mode}"] = {
            "answerable_n": len(ans), "answerable_correct": sum(r[mode]["correct"] for r in ans),
            "answerable_wrongly_refused": sum(r[mode]["refused"] for r in ans),
            "unanswerable_n": len(una), "unanswerable_refused": sum(r[mode]["correct"] for r in una),
            "prompt_tokens_median": statistics.median(r[mode]["prompt_tokens"] for r in data["results"]),
            "prompt_eval_s_median": round(statistics.median(r[mode]["prompt_eval_s"] for r in data["results"]), 2),
            "total_s_median": round(statistics.median(r[mode]["prompt_eval_s"] + r[mode]["eval_s"] for r in data["results"]), 2),
            "total_s_p95": round(float(np.percentile([r[mode]["prompt_eval_s"] + r[mode]["eval_s"] for r in data["results"]], 95)), 2),
            "truncation_warnings": sum(1 for r in data["results"] if "warning" in r[mode]),
        }
    data["judge"] = f"{MODEL} (self-judge, thinking off)"
    (OUT / "longctx_answers.json").write_text(json.dumps(data, indent=1))
    print(json.dumps({k: v for k, v in data.items() if k.startswith("summary")}, indent=1))


# ---------------------------------------------------------------- prepare / summarize / latency
def phase_prepare(args) -> None:
    """CPU only. Build every prompt (LC and RAG) for the subset. The prompts go to Kaggle (`eval/kaggle_longctx/run.py`)."""
    qs_all = RE.load_questions()
    qidx = {q["id"]: i for i, q in enumerate(qs_all)}
    cfg = pick_rag_config()
    ek, ck, method = cfg["embedder"], cfg["chunker"], cfg["method"]
    qv = np.load(OUT / f"queries_{ek}.npy")
    stores = {m: Store(str(RE.db_path(ek, ck, m)), 1024) for m in RE.MEETINGS}
    items = []
    for q in subset(qs_all):
        m = q["meetings"][0]
        lc_text = transcript_text(m)
        ctx = ctx_for(int(len(lc_text.split()) * TOKENS_PER_WORD) + 300)
        hits = search_global(stores[m], method, q["question"], qv[qidx[q["id"]]], k=5)
        ctx_text = "\n\n".join(f"(passage {i + 1})\n{chunk_text(h)}" for i, h in enumerate(hits))
        items.append({"id": q["id"], "meeting": m, "question": q["question"], "answerable": q["answerable"], "gold_answer": q["answer"],
                      "lc": {"num_ctx": ctx, "system": SYSTEM + "\n\nTRANSCRIPT:\n" + lc_text},
                      "rag": {"num_ctx": 8192, "system": SYSTEM + "\n\nTRANSCRIPT PASSAGES:\n" + ctx_text, "context_words": len(ctx_text.split()),
                              "relevant_in_top5": any(RE.is_relevant(h, q["gold"]) for h in hits) if q["answerable"] else None}})
    out = {"model": MODEL, "refusal": REFUSAL, "rag_config": {"embedder": ek, "chunker": ck, "method": method, "k": 5}, "items": items}
    (OUT / "longctx_prompts.json").write_text(json.dumps(out))
    kd = ROOT / "eval" / "kaggle_longctx"
    kd.mkdir(exist_ok=True)
    (kd / "longctx_prompts.json").write_text(json.dumps(out))
    print(len(items), "items; rag config", out["rag_config"])


def phase_summarize(args) -> None:
    """Read the Kaggle answers (`longctx_answers_kaggle.json`), compute refusal and correctness, write `longctx_answers.json`."""
    data = json.loads((OUT / "longctx_answers_kaggle.json").read_text())
    for r in data["results"]:
        for mode in ("lc", "rag"):
            refused = REFUSAL.lower() in r[mode]["answer"].lower()
            r[mode]["refused"] = refused
            r[mode]["correct"] = (bool(r[mode]["judge"]) and not refused) if r["answerable"] else refused
    for mode in ("lc", "rag"):
        ans = [r for r in data["results"] if r["answerable"]]
        una = [r for r in data["results"] if not r["answerable"]]
        data[f"summary_{mode}"] = {
            "answerable_n": len(ans), "answerable_correct": sum(r[mode]["correct"] for r in ans),
            "answerable_wrongly_refused": sum(r[mode]["refused"] for r in ans),
            "unanswerable_n": len(una), "unanswerable_refused": sum(r[mode]["correct"] for r in una),
            "prompt_tokens_median": statistics.median(r[mode]["prompt_tokens"] for r in data["results"]),
            "truncation_warnings": sum(1 for r in data["results"] if "warning" in r[mode]),
        }
    (OUT / "longctx_answers.json").write_text(json.dumps(data, indent=1))
    print(json.dumps({k: v for k, v in data.items() if k.startswith("summary")}, indent=1))


def phase_latency(args) -> None:
    """Laptop: time the same LC and RAG prompts (cold start each) for one answerable question per meeting. No judge."""
    if RE.VramSampler.read() > 600:
        sys.exit("GPU is in use. Wait for the other job.")
    P = json.loads((OUT / "longctx_prompts.json").read_text())
    seen, rows = set(), []
    for it in P["items"]:
        if not it["answerable"] or it["meeting"] in seen:
            continue
        seen.add(it["meeting"])
        row = {"id": it["id"], "meeting": it["meeting"]}
        for mode in ("lc", "rag"):
            unload()
            with RE.VramSampler() as vs:
                d = chat([{"role": "system", "content": it[mode]["system"]}, {"role": "user", "content": it["question"]}], it[mode]["num_ctx"])
            row[mode] = {"num_ctx": it[mode]["num_ctx"], **timing(d), "peak_gpu_mib": vs.peak}
        rows.append(row)
        print(row, flush=True)
    unload()
    (OUT / "longctx_latency_laptop.json").write_text(json.dumps({"model": MODEL, "rows": rows}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["vram", "answers", "judge", "prepare", "summarize", "latency"])
    args = ap.parse_args()
    {"vram": phase_vram, "answers": phase_answers, "judge": phase_judge, "prepare": phase_prepare,
     "summarize": phase_summarize, "latency": phase_latency}[args.phase](args)


if __name__ == "__main__":
    main()
