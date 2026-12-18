"""Retrieval experiments: chunker x method x embedder on the 4 AMI meetings (ASR transcripts).

Phases (run in this order; one model on the GPU at a time):
  index  --embedder K   GPU: chunk, embed, write one SQLite file per recording and one for all recordings. Times + VRAM.
  query  --embedder K   CPU: embed every question, one at a time (latency).
  eval                   CPU, no model: all searches, metrics, latency, refusal facts, cross-recording merge.
  rerank --embedder K    reranker on the hybrid top-N (GPU for quality, CPU latency sample).

Results go to eval/results/retrieval/*.json. eval/results/RETRIEVAL.md is made by eval/retrieval_report.py.
Run as: env -u PYTHONPATH .venv/bin/python -I eval/retrieval_eval.py <phase> ...  (GPU phases under omen-fanmax).
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audioqa.retrieval import CHUNKERS, Store, search_global, search_per_recording, with_header  # noqa: E402
from audioqa.retrieval.chunking import HEADER_VARIANTS  # noqa: E402
from audioqa.retrieval.search import METHODS as METHODS_FN  # noqa: E402
from audioqa.retrieval.embed import SPECS, HFEmbedder  # noqa: E402

ALL_CHUNKERS = list(CHUNKERS) + [c + "+hdr" for c in HEADER_VARIANTS]
MAX_LENGTH = 1024
BUDGETS = (300, 600, 1200)  # words of retrieved text: recall at equal prompt size


def make_chunks(ck: str, rec: str):
    """Chunks of recording `rec` and the texts to embed/index (header variant: text with a context header)."""
    base = ck.removesuffix("+hdr")
    chunks = CHUNKERS[base](load_segments(rec), rec)
    texts = [with_header(c, f"{rec}.wav") for c in chunks] if ck.endswith("+hdr") else [c.text for c in chunks]
    return chunks, texts

TRANSCRIPTS = ROOT / "eval/results/transcripts"
QUESTIONS = ROOT / "eval/questions/retrieval_dev.jsonl"
OUT = ROOT / "eval/results/retrieval"
MEETINGS = ["EN2002a", "ES2004a", "IS1009a", "TS3003a"]
METHODS = ["bm25", "dense", "hybrid"]
K = 10
MIN_OVERLAP_S = 0.3
NARROW_S = 60.0


# ---------------------------------------------------------------- data
def load_segments(m: str) -> list[dict]:
    return json.loads((TRANSCRIPTS / f"{m}.json").read_text())["segments"]


def load_questions() -> list[dict]:
    return [json.loads(l) for l in QUESTIONS.read_text().splitlines()]


def db_path(emb: str, chunker: str, rec: str) -> Path:
    return OUT / "db" / emb / chunker / f"{rec}.sqlite"


def emb_path(emb: str, chunker: str, rec: str) -> Path:
    return OUT / "emb" / emb / chunker / f"{rec}.npy"


# ---------------------------------------------------------------- GPU memory sampling
class VramSampler:
    """Polls nvidia-smi for the used GPU memory (MiB). Peak = max over samples."""

    def __init__(self, interval: float = 0.1):
        self.interval, self.peak, self._stop = interval, 0, threading.Event()
        self.base = self.read()

    @staticmethod
    def read() -> int:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
            return int(out)
        except Exception:
            return -1

    def __enter__(self):
        def run():
            while not self._stop.is_set():
                self.peak = max(self.peak, self.read())
                time.sleep(self.interval)
        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, self.read())


# ---------------------------------------------------------------- phase: index
def phase_index(args) -> None:
    import torch

    if VramSampler.read() > 600:
        sys.exit(f"GPU is in use ({VramSampler.read()} MiB). Wait for the other job.")
    spec = SPECS[args.embedder]
    stats: dict = {"embedder": spec.key, "hf_id": spec.hf_id, "device": torch.cuda.get_device_name(0), "dtype": "float16",
                   "max_length": MAX_LENGTH, "batch_size": args.batch_size, "gpu_base_mib": VramSampler.read(), "chunkers": {}}
    torch.cuda.reset_peak_memory_stats()
    with VramSampler() as vs:
        t0 = time.perf_counter()
        emb = HFEmbedder(spec, "cuda", MAX_LENGTH)
        stats["model_load_s"] = round(time.perf_counter() - t0, 2)
        stats["gpu_after_load_mib"] = VramSampler.read()
        emb.encode_documents(["warm up the cuda kernels " * 20] * 4, 4)  # warm-up, not timed
        for ck in ALL_CHUNKERS:
            cs = stats["chunkers"][ck] = {"recordings": {}}
            for rec in MEETINGS:
                t = time.perf_counter()
                chunks, texts = make_chunks(ck, rec)
                t_chunk = time.perf_counter() - t
                torch.cuda.synchronize()
                t = time.perf_counter()
                vecs = emb.encode_documents(texts, args.batch_size)
                torch.cuda.synchronize()
                t_emb = time.perf_counter() - t
                p = db_path(spec.key, ck, rec)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.unlink(missing_ok=True)
                t = time.perf_counter()
                st = Store(str(p), spec.dim)
                st.add_recording(rec, rec, 0.0)
                st.add_chunks(chunks, vecs, texts if ck.endswith("+hdr") else None)
                t_ins = time.perf_counter() - t
                size = st.disk_bytes()
                st.close()
                ep = emb_path(spec.key, ck, rec)
                ep.parent.mkdir(parents=True, exist_ok=True)
                np.save(ep, vecs)
                cs["recordings"][rec] = {
                    "chunks": len(chunks), "mean_words": round(statistics.mean(c.n_words for c in chunks), 1),
                    "max_words": max(c.n_words for c in chunks), "chunk_s": round(t_chunk, 4), "embed_s": round(t_emb, 3),
                    "insert_s": round(t_ins, 3), "index_total_s": round(t_chunk + t_emb + t_ins, 3), "db_bytes": size,
                }
                print(f"{ck} {rec}: {len(chunks)} chunks embed {t_emb:.1f}s", flush=True)
            # combined store for the cross-recording test, built from the cached vectors
            p = db_path(spec.key, ck, "ALL")
            p.unlink(missing_ok=True)
            t = time.perf_counter()
            st = Store(str(p), spec.dim)
            for rec in MEETINGS:
                chunks, texts = make_chunks(ck, rec)
                st.add_recording(rec, rec, 0.0)
                st.add_chunks(chunks, np.load(emb_path(spec.key, ck, rec)), texts if ck.endswith("+hdr") else None)
            cs["all_insert_s"] = round(time.perf_counter() - t, 3)
            cs["all_db_bytes"] = st.disk_bytes()
            st.close()
        stats["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        stats["torch_peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    stats["nvidia_smi_peak_mib"] = vs.peak
    stats["nvidia_smi_base_mib"] = vs.base
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"index_{spec.key}.json").write_text(json.dumps(stats, indent=1))
    emb.unload()
    print("peak VRAM (nvidia-smi):", vs.peak, "MiB; torch allocated", stats["torch_peak_allocated_mib"])


# ---------------------------------------------------------------- phase: query (CPU)
def phase_query(args) -> None:
    import torch

    spec = SPECS[args.embedder]
    qs = load_questions()
    emb = HFEmbedder(spec, "cpu", MAX_LENGTH)
    emb.encode_queries(["warm up"], 1)
    vecs, secs = emb.time_queries([q["question"] for q in qs])
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"queries_{spec.key}.npy", vecs)
    (OUT / f"query_latency_{spec.key}.json").write_text(json.dumps({
        "embedder": spec.key, "device": "cpu", "torch_threads": torch.get_num_threads(), "dtype": "float32", "n": len(secs),
        "p50_ms": round(1000 * float(np.percentile(secs, 50)), 1), "p95_ms": round(1000 * float(np.percentile(secs, 95)), 1),
        "mean_ms": round(1000 * float(np.mean(secs)), 1), "ids": [q["id"] for q in qs], "seconds": secs}, indent=1))
    print(spec.key, "CPU query embed p50/p95 ms:", np.percentile(secs, 50) * 1000, np.percentile(secs, 95) * 1000)


# ---------------------------------------------------------------- metrics
def overlap(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def is_relevant(hit, gold: dict) -> bool:
    return any(overlap(hit.start, hit.end, s, e) >= MIN_OVERLAP_S for s, e in gold.get(hit.recording_id, []))


def gold_coverage(hits, gold: dict) -> float:
    """Share of gold seconds that lie inside the union of the hit intervals."""
    tot = cov = 0.0
    for rec, ivs in gold.items():
        spans = sorted((h.start, h.end) for h in hits if h.recording_id == rec)
        merged: list[list[float]] = []
        for s, e in spans:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        for gs, ge in ivs:
            tot += ge - gs
            cov += sum(overlap(gs, ge, s, e) for s, e in merged)
    return cov / tot if tot else 0.0


def budget_recall(hits, gold: dict, budget_words: int) -> int:
    """1 when a relevant chunk lies in the shortest ranked prefix that holds at least `budget_words` words."""
    words = 0
    for h in hits:
        if is_relevant(h, gold):
            return 1
        words += len(h.text.split())
        if words >= budget_words:
            break
    return 0


def question_metrics(hits, q) -> dict:
    rel = [is_relevant(h, q["gold"]) for h in hits]
    first = next((i + 1 for i, r in enumerate(rel) if r), None)
    return {"r1": int(any(rel[:1])), "r5": int(any(rel[:5])), "r10": int(any(rel[:10])), "rr": (1.0 / first) if first else 0.0,
            "cov5": gold_coverage(hits[:5], q["gold"]), "words5": sum(len(h.text.split()) for h in hits[:5]),
            "first_rank": first}


def aggregate(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    f = lambda k: round(float(np.mean([r[k] for r in rows])), 4)  # noqa: E731
    out = {"n": len(rows), "R@1": f("r1"), "R@5": f("r5"), "R@10": f("r10"), "MRR": f("rr"), "cov@5": f("cov5"), "words@5": round(float(np.mean([r["words5"] for r in rows])), 1)}
    for b in BUDGETS:
        if all(f"rb{b}" in r for r in rows):
            out[f"R@{b}w"] = f(f"rb{b}")
    return out


def auroc(pos: list[float], neg: list[float]) -> float | None:
    """P(score of a random answerable question > score of a random unanswerable one); ties count 0.5."""
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return round(wins / (len(pos) * len(neg)), 4)


def pct(xs, p):
    return round(float(np.percentile(xs, p)), 6) if xs else None


# ---------------------------------------------------------------- phase: eval
def open_stores(emb: str, ck: str, dim: int = 1024):
    return {rec: Store(str(db_path(emb, ck, rec)), dim) for rec in MEETINGS}, Store(str(db_path(emb, ck, "ALL")), dim)


def run_method(st, method, q, qvec, k=K):
    t = time.perf_counter()
    hits = search_global(st, method, q["question"], qvec, k=k)
    return hits, time.perf_counter() - t


def phase_eval(args) -> None:
    qs = load_questions()
    single = [q for q in qs if not q["cross"]]
    cross = [q for q in qs if q["cross"]]
    emb_keys = [k for k in SPECS if (OUT / f"queries_{k}.npy").exists() and (OUT / f"index_{k}.json").exists()]
    res: dict = {"k": K, "min_overlap_s": MIN_OVERLAP_S, "narrow_gold_s": NARROW_S, "n_questions": len(qs),
                 "n_single": len(single), "n_cross": len(cross), "configs": [], "cross": []}
    for ek in emb_keys:
        qv = np.load(OUT / f"queries_{ek}.npy")
        qlat = json.loads((OUT / f"query_latency_{ek}.json").read_text())["seconds"]
        qidx = {q["id"]: i for i, q in enumerate(qs)}
        for ck in ALL_CHUNKERS:
            stores, allst = open_stores(ek, ck)
            for method in METHODS:
                if method == "bm25" and ek != emb_keys[0]:
                    continue  # BM25 does not use the embedder: one run is enough
                per_q, search_s, total_s, top1 = [], [], [], {"answerable": [], "unanswerable": []}
                top1_parts = {"answerable": {"dense": [], "bm25": []}, "unanswerable": {"dense": [], "bm25": []}}
                for q in single:
                    rec = q["meetings"][0]
                    i = qidx[q["id"]]
                    hits, dt = run_method(stores[rec], method, q, qv[i])
                    search_s.append(dt)
                    total_s.append(dt + (qlat[i] if method != "bm25" else 0.0))
                    key = "answerable" if q["answerable"] else "unanswerable"
                    if hits:
                        top1[key].append(hits[0].score)
                        if method == "hybrid":
                            for part in ("dense", "bm25"):
                                top1_parts[key][part].append((hits[0].scores or {}).get(part, 0.0))
                    else:
                        top1[key].append(0.0)
                    if q["answerable"]:
                        m = question_metrics(hits, q)
                        long_hits = METHODS_FN[method](stores[rec], q["question"], qv[i], k=100, recording_ids=None)  # not timed
                        for b in BUDGETS:
                            m[f"rb{b}"] = budget_recall(long_hits, q["gold"], b)
                        m.update(id=q["id"], source=q["source"], rec=rec, narrow=q["gold_total_s"] <= NARROW_S, qt=q.get("query_type"))
                        per_q.append(m)
                cfg = {"embedder": None if method == "bm25" else ek, "chunker": ck, "method": method,
                       "all": aggregate(per_q), "narrow": aggregate([m for m in per_q if m["narrow"]]),
                       "own": aggregate([m for m in per_q if m["source"] == "own"]),
                       "qmsum": aggregate([m for m in per_q if m["source"] == "qmsum"]),
                       "misd": aggregate([m for m in per_q if m["source"] == "misd"]),
                       "by_meeting": {r: aggregate([m for m in per_q if m["rec"] == r]) for r in MEETINGS},
                       "search_ms": {"p50": round(1000 * pct(search_s, 50), 3), "p95": round(1000 * pct(search_s, 95), 3)},
                       "total_ms": {"p50": round(1000 * pct(total_s, 50), 2), "p95": round(1000 * pct(total_s, 95), 2)},
                       "refusal": {"top1_answerable_mean": round(float(np.mean(top1["answerable"])), 4),
                                   "top1_unanswerable_mean": round(float(np.mean(top1["unanswerable"])), 4),
                                   "auroc_answerable_vs_unanswerable": auroc(top1["answerable"], top1["unanswerable"]),
                                   "n_answerable": len(top1["answerable"]), "n_unanswerable": len(top1["unanswerable"])},
                       "per_question": per_q}
                if method == "hybrid":
                    cfg["refusal"]["component_auroc"] = {p: auroc(top1_parts["answerable"][p], top1_parts["unanswerable"][p]) for p in ("dense", "bm25")}
                    cfg["refusal"]["component_unanswerable_mean"] = {p: round(float(np.mean(top1_parts["unanswerable"][p])), 4) for p in ("dense", "bm25")}
                res["configs"].append(cfg)
            # ---- cross-recording: A global top-k on one store, B per-recording top-k + merge
            for method in METHODS:
                if method == "bm25" and ek != emb_keys[0]:
                    continue
                for mode in ("A_global", "B_score", "B_rrf"):
                    rows = []
                    for q in cross:
                        if not q["answerable"]:
                            continue
                        i = qidx[q["id"]]
                        t = time.perf_counter()
                        if mode == "A_global":
                            hits = search_global(allst, method, q["question"], qv[i], k=K)
                        else:
                            hits = search_per_recording(stores, method, q["question"], qv[i], k=K, per_recording_k=K,
                                                        merge="score" if mode == "B_score" else "rrf")
                        dt = time.perf_counter() - t
                        m = question_metrics(hits, q)
                        # recording coverage: share of gold recordings that appear in the top 5
                        m["rec_cov5"] = len({h.recording_id for h in hits[:5]} & set(q["gold"])) / len(q["gold"])
                        m["search_ms"] = dt * 1000
                        m["id"] = q["id"]
                        rows.append(m)
                    agg = aggregate(rows)
                    agg["rec_cov@5"] = round(float(np.mean([r["rec_cov5"] for r in rows])), 4)
                    agg["search_ms_p50"] = pct([r["search_ms"] for r in rows], 50)
                    res["cross"].append({"embedder": None if method == "bm25" else ek, "chunker": ck, "method": method, "mode": mode, **agg})
            for s in stores.values():
                s.close()
            allst.close()
            print("done", ek, ck, flush=True)
    (OUT / "eval_results.json").write_text(json.dumps(res, indent=1))
    print("wrote", OUT / "eval_results.json", len(res["configs"]), "configs")


# ---------------------------------------------------------------- phase: rerank
def phase_rerank(args) -> None:
    from audioqa.retrieval.rerank import QwenReranker

    qs = [q for q in load_questions() if not q["cross"]]
    ek = args.embedder
    spec = SPECS[ek]
    qv = np.load(OUT / f"queries_{ek}.npy")
    allq = load_questions()
    qidx = {q["id"]: i for i, q in enumerate(allq)}
    device = args.device
    if device == "cuda" and VramSampler.read() > 600:
        sys.exit("GPU is in use. Wait for the other job.")
    chunkers = args.chunkers.split(",")
    out = {"embedder": ek, "device": device, "pool": args.pool, "configs": []}
    with VramSampler() as vs:
        t0 = time.perf_counter()
        rr = QwenReranker(device=device)
        out["load_s"] = round(time.perf_counter() - t0, 2)
        rr.score("warm up", ["warm up document"] * 2)
        for ck in chunkers:
            stores, _ = open_stores(ek, ck)
            base_rows, rr_rows, lat, top1 = [], [], [], {"answerable": [], "unanswerable": []}
            sel = qs[: args.limit] if args.limit else qs
            for q in sel:
                rec = q["meetings"][0]
                hits = search_global(stores[rec], "hybrid", q["question"], qv[qidx[q["id"]]], k=args.pool)
                t = time.perf_counter()
                new = rr.rerank(q["question"], hits, K)
                lat.append(time.perf_counter() - t)
                top1["answerable" if q["answerable"] else "unanswerable"].append(new[0].score if new else 0.0)
                if q["answerable"]:
                    base_rows.append(question_metrics(hits[:K], q))
                    rr_rows.append(question_metrics(new, q))
            out["configs"].append({"chunker": ck, "n_questions": len(sel), "hybrid_no_rerank": aggregate(base_rows), "hybrid_rerank": aggregate(rr_rows),
                                   "rerank_ms": {"p50": round(1000 * pct(lat, 50), 1), "p95": round(1000 * pct(lat, 95), 1)},
                                   "refusal": {"top1_answerable_mean": round(float(np.mean(top1["answerable"])), 4),
                                               "top1_unanswerable_mean": round(float(np.mean(top1["unanswerable"])), 4),
                                               "auroc": auroc(top1["answerable"], top1["unanswerable"])}})
            for s in stores.values():
                s.close()
            print(ck, out["configs"][-1]["hybrid_no_rerank"], out["configs"][-1]["hybrid_rerank"], flush=True)
    out["nvidia_smi_peak_mib"] = vs.peak
    out["nvidia_smi_base_mib"] = vs.base
    (OUT / f"rerank_{ek}_{device}.json").write_text(json.dumps(out, indent=1))


def phase_vram(args) -> None:
    """VRAM probe: model load, then batches of 512-token inputs. Isolates the embedder from the indexing run."""
    import torch

    if VramSampler.read() > 600:
        sys.exit("GPU is in use. Wait for the other job.")
    spec = SPECS[args.embedder]
    out = {"embedder": spec.key, "dtype": "float16", "rows": []}
    torch.cuda.reset_peak_memory_stats()
    base = VramSampler.read()
    emb = HFEmbedder(spec, "cuda", 512)
    out["gpu_base_mib"], out["gpu_after_load_mib"] = base, VramSampler.read()
    out["weights_mib"] = round(torch.cuda.memory_allocated() / 2**20, 1)
    text = " ".join(["meeting"] * 600)  # longer than 512 tokens: truncated to exactly 512
    for bs in (1, 8, 16, 32):
        torch.cuda.reset_peak_memory_stats()
        with VramSampler() as vs:
            emb.encode_documents([text] * bs, bs)
            torch.cuda.synchronize()
        out["rows"].append({"batch": bs, "tokens_per_text": 512, "torch_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                            "nvidia_smi_peak_mib": vs.peak})
        print(out["rows"][-1], flush=True)
    (OUT / f"vram_{spec.key}.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="phase", required=True)
    p = sub.add_parser("vram")
    p.add_argument("--embedder", choices=list(SPECS), required=True)
    for name in ("index", "query"):
        p = sub.add_parser(name)
        p.add_argument("--embedder", choices=list(SPECS), required=True)
        p.add_argument("--batch-size", type=int, default=16)
    sub.add_parser("eval")
    p = sub.add_parser("rerank")
    p.add_argument("--embedder", choices=list(SPECS), required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--chunkers", default=",".join(CHUNKERS))
    p.add_argument("--pool", type=int, default=20)
    p.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"index": phase_index, "query": phase_query, "eval": phase_eval, "rerank": phase_rerank, "vram": phase_vram}[args.phase](args)


if __name__ == "__main__":
    main()
