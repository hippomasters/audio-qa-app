"""Stage 4: answer-generation measurements on a fixed dev subset of test_v1.jsonl.

Phases (one model on the GPU at a time):
  subset                         build eval/results/answer/subset.json (fixed seed, two halves A/B)
  retrieve                       GPU reranker: scoped hybrid + Qwen3-Reranker top 20 for each subset question
  generate --model M --k 5       Ollama: answer each question from the top-k chunks (resumable)
  score                          non-LLM metrics + refusal rules -> results/answer/scores.json
  judge-pack / judge-run         LLM judge packets and runs (hermes chat, Codex subscription)
Run (repo root, host venv):  bench/run-env.sh .venv/bin/python -I eval/answer_eval.py <phase> ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

LIB = ROOT / "eval" / "results" / "library"
# Stage 5 (AQA_STAGE=final): held-out part of test_v3.jsonl (Stage-4 subset ids removed), output in results/final,
# question vectors made on the CPU in the retrieve phase (the stored vectors belong to test_v1 wording).
FINAL = os.environ.get("AQA_STAGE") == "final"
OUT = ROOT / "eval" / "results" / ("final" if FINAL else "answer")
if FINAL and os.environ.get("AQA_SUB"):  # e.g. kaggle (quality runs) or calib (GPT on the 100 calibration answers)
    OUT = OUT / os.environ["AQA_SUB"]
QFILE = ROOT / "eval" / "questions" / ("test_v3.jsonl" if FINAL else "test_v1.jsonl")
AUDIT = ROOT / "eval" / "questions" / "audit" / "reviewer_gpt.jsonl"
CHUNKER, EMB = "turn500_o2+hdr", "harrier-0.6b"
POOL = 20

# (source, type, answerable) -> count. 120 answerable + 30 unanswerable.
PLAN = {
    ("qmsum", "specific", True): 20, ("misd", "specific", True): 23, ("misd", "general", True): 10, ("misd", "yes_no", True): 12,
    ("own", "multi_turn", True): 15, ("own", "decision_reason", True): 5, ("own", "disagreement", True): 5, ("own", "change_of_opinion", True): 5,
    ("own", "multi_place", True): 13, ("own", "cross", True): 12,
    ("misd", "specific", False): 8, ("misd", "yes_no", False): 7, ("own", "unanswerable", False): 10, ("own", "cross_unanswerable", False): 5,
}


def load_q() -> list[dict]:
    return [json.loads(l) for l in QFILE.read_text().splitlines()]


def phase_subset(a) -> None:
    qs = load_q()
    aud = {}
    for l in AUDIT.read_text().splitlines():
        r = json.loads(l)
        aud[r["id"]] = (r.get("parsed") or {}).get("overall")
    rng = random.Random(20261216)
    chosen = []
    for (src, typ, ans), n in PLAN.items():
        pool = [q for q in qs if q["source"] == src and q["type"] == typ and q["answerable"] == ans and q.get("aligned", True)]
        if src == "own":  # audit: drop the questions the independent reviewer marked "fixable"; keep accepted and not yet audited
            pool = [q for q in pool if aud.get(q["id"]) != "fixable"]
        rng.shuffle(pool)
        chosen += pool[:n]
        if len(pool) < n:
            print("short", src, typ, ans, len(pool), "<", n)
    # halves: alternate inside each stratum
    by: dict = {}
    for q in chosen:
        by.setdefault((q["source"], q["type"], q["answerable"]), []).append(q["id"])
    half = {}
    for ids in by.values():
        for i, qid in enumerate(ids):
            half[qid] = "AB"[i % 2]
    sub = [{"id": q["id"], "half": half[q["id"]], "audit": aud.get(q["id"], "unaudited" if q["source"] == "own" else "n/a")} for q in chosen]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "subset.json").write_text(json.dumps(sub, indent=1))
    print(len(sub), "questions; answerable", sum(1 for q in chosen if q["answerable"]))


def final_questions() -> list[dict]:
    used = {s["id"] for s in json.loads((ROOT / "eval" / "results" / "answer" / "subset.json").read_text())}
    import hashlib  # fixed A/B halves (only used by the optional floor analysis in answer_score.py)
    return [{**q, "half": "AB"[int(hashlib.md5(q["id"].encode()).hexdigest(), 16) % 2]} for q in load_q() if q["id"] not in used]


LAT_N = int(os.environ.get("AQA_LATENCY_N", "0"))  # Stage 5 laptop latency re-run on a fixed random subset


def subset_questions() -> list[dict]:
    if FINAL and LAT_N:
        qs = final_questions()
        random.Random(20261217).shuffle(qs)
        return qs[:LAT_N]
    if FINAL:
        return final_questions()
    qd = {q["id"]: q for q in load_q()}
    # Audited set (after the question audit): public items, plus own items the audit kept unchanged.
    # Own items that are fixed, removed or disputed are left out. Set AQA_ALL=1 for the full 147.
    dec_p = ROOT / "eval" / "questions" / "audit" / "decisions.json"
    dec = json.loads(dec_p.read_text()) if dec_p.exists() and not os.environ.get("AQA_ALL") else None
    return [{**qd[s["id"]], "half": s["half"]} for s in json.loads((OUT / "subset.json").read_text())
            if dec is None or s["id"] not in dec or dec[s["id"]]["decision"] == "kept"]


# ---------------------------------------------------------------- retrieve
def phase_retrieve(a) -> None:
    import thermal
    from audioqa.retrieval import Store, rrf
    from audioqa.retrieval.embed import SPECS
    from audioqa.retrieval.rerank import QwenReranker
    from library_retrieval import POOL as HPOOL, scope_of, db_path
    from retrieval_eval import VramSampler

    st = Store(str(db_path(CHUNKER, EMB)), SPECS[EMB].dim)
    sub = subset_questions()
    if FINAL:  # embed the (possibly re-worded) questions on the CPU, one at a time, as in the app
        import torch
        from audioqa.retrieval.embed import HFEmbedder
        torch.set_num_threads(12)
        emb = HFEmbedder(SPECS[EMB], "cpu", 512)
        emb.encode_queries(["warm up"] * 2, 1)
        vecs, qlat = [], []
        for n, q in enumerate(sub):
            if n % 50 == 0:
                thermal.guard()
            v, s_ = emb.time_queries([q["question"]])
            vecs.append(v[0])
            qlat.append(s_[0])
        qv = np.stack(vecs)
        qidx = {q["id"]: i for i, q in enumerate(sub)}
        del emb
    else:
        allq = load_q()
        qidx = {q["id"]: i for i, q in enumerate(allq)}
        qv = np.load(LIB / f"queries_{EMB}.npy")
        qlat = json.loads((LIB / f"query_latency_{EMB}.json").read_text())["seconds"]
    if VramSampler.read() > 600:
        sys.exit("GPU is in use")
    rows = {}
    OUT.mkdir(parents=True, exist_ok=True)
    with VramSampler() as vs:
        t0 = time.perf_counter()
        rr = QwenReranker(device="cuda", max_length=1536)
        load_s = time.perf_counter() - t0
        rr.score("warm up", ["warm up document"] * 4)
        for n, q in enumerate(sub):
            if n % 20 == 0:
                thermal.guard()
            i = qidx[q["id"]]
            scope = scope_of(q)
            t = time.perf_counter()
            d = st.dense_search(qv[i], HPOOL, scope)
            b = st.bm25_search(q["question"], HPOOL, scope)
            hits = rrf([d, b], POOL, names=["dense", "bm25"])
            t_search = time.perf_counter() - t
            t = time.perf_counter()
            sc = rr.score(q["question"], [h.text for h in hits]) if hits else []
            t_rr = time.perf_counter() - t
            order = sorted(range(len(hits)), key=lambda j: -sc[j])
            rows[q["id"]] = {"embed_s": qlat[i], "search_s": t_search, "rerank_s": t_rr, "scope": scope,
                             "hits": [{"chunk_id": hits[j].chunk_id, "recording_id": hits[j].recording_id, "start": hits[j].start,
                                       "end": hits[j].end, "text": hits[j].text, "score": sc[j], "turns": hits[j].turns} for j in order]}
    (OUT / "retrieval.json").write_text(json.dumps({"reranker_load_s": load_s, "vram_peak_mib": vs.peak, "vram_base_mib": vs.base,
                                                    "chunker": CHUNKER, "embedder": EMB, "pool": POOL, "rows": rows}))
    print("done", len(rows), "peak MiB", vs.peak)


# ---------------------------------------------------------------- generate
class Hit:  # light object with the fields answer.py and verify.py read
    def __init__(self, d):
        self.chunk_id, self.recording_id, self.start, self.end = d["chunk_id"], d["recording_id"], d["start"], d["end"]
        self.text, self.score, self.turns = d["text"], d["score"], d["turns"]


def phase_generate(a) -> None:
    from audioqa.answer import OllamaLLM, generate_answer
    from retrieval_eval import VramSampler
    import thermal

    ret = json.loads((OUT / "retrieval.json").read_text())["rows"]
    sub = subset_questions()
    tag = a.model.replace(":", "_").replace("/", "_")
    gdir = OUT / "latency" if LAT_N else OUT
    gdir.mkdir(parents=True, exist_ok=True)
    path = gdir / f"gen_{tag}_k{a.k}.jsonl"
    done = {json.loads(l)["id"] for l in path.read_text().splitlines()} if path.exists() else set()
    llm = OllamaLLM(model=a.model, num_ctx=a.num_ctx, max_tokens=a.max_tokens)
    if VramSampler.read() > 600:
        sys.exit("GPU is in use (unload other models first)")
    with VramSampler() as vs, path.open("a") as f:
        for n, q in enumerate(sub):
            if q["id"] in done:
                continue
            if n % 20 == 0:
                thermal.guard()
            hits = [Hit(h) for h in ret[q["id"]]["hits"][: a.k]]
            vs.peak = max(vs.peak, 0)
            err = None
            try:
                raw, res = generate_answer(llm, q["question"], hits)
            except Exception as e:  # noqa: BLE001
                raw, res, err = None, None, repr(e)
            rec = {"id": q["id"], "model": a.model, "k": a.k, "num_ctx": a.num_ctx, "raw": raw, "text": res.text if res else None,
                   "ttft_s": res.ttft_s if res else None, "gen_s": res.total_s if res else None,
                   "prompt_tokens": res.prompt_tokens if res else None, "output_tokens": res.output_tokens if res else None, "error": err,
                   "vram_now_mib": VramSampler.read(), "t": time.time()}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if n % 10 == 0:
                print(n, q["id"], rec["gen_s"], rec["ttft_s"], rec["prompt_tokens"], flush=True)
    meta = {"model": a.model, "k": a.k, "vram_peak_mib": vs.peak, "vram_base_mib": vs.base, "num_ctx": a.num_ctx}
    (gdir / f"meta_{tag}_k{a.k}.json").write_text(json.dumps(meta))
    print("done", meta)
    llm.unload()


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="phase", required=True)
    sub.add_parser("subset")
    sub.add_parser("retrieve")
    p = sub.add_parser("generate")
    p.add_argument("--model", required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--max-tokens", type=int, default=512)
    a = ap.parse_args()
    {"subset": phase_subset, "retrieve": phase_retrieve, "generate": phase_generate}[a.phase](a)


if __name__ == "__main__":
    main()