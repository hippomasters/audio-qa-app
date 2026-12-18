"""Retrieval re-test on the 60-meeting library: one SQLite store holds ALL recordings; every search runs over the whole library.

Phases (run in this order; one model on the GPU at a time):
  index   --embedder K     GPU: chunk all 60 transcripts, embed, write one SQLite file per chunker (all recordings in it). Times, VRAM.
  queries --embedder K     CPU: embed every question one at a time (latency).  <= 12 threads.
  eval                      CPU search + GPU reranker: all configs x methods x {unscoped, scoped}. Writes eval/results/library/eval_results.json.
  report                    eval/results/RETRIEVAL_LIBRARY.md from the JSON files.
Run (repo root, host venv; GPU phases under fan max):
  bench/run-env.sh .venv/bin/python -I eval/library_retrieval.py index --embedder harrier-0.6b
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import thermal  # noqa: E402
from audioqa.retrieval import CHUNKERS, Store, rrf, with_header  # noqa: E402
from audioqa.retrieval.embed import SPECS, HFEmbedder  # noqa: E402
from retrieval_eval import VramSampler  # noqa: E402

DATA = ROOT / "eval" / "data"
TRANSCRIPTS = ROOT / "eval" / "results" / "transcripts_library"
QUESTIONS = ROOT / "eval" / "questions" / "test_v1.jsonl"
OUT = ROOT / "eval" / "results" / "library"
MAX_LENGTH = 1024
MIN_OVERLAP_S = 0.3
K = 20            # ranked list kept per search (top 10 scored; 20 for the word-budget metrics and the reranker pool)
POOL = 50         # hybrid: pool of each list before RRF
RERANK_POOL = 20
BUDGETS = (600, 1200)
NARROW_S = 60.0
THREADS = 12

# key -> (embedder, chunker). "H_t250h" is the decided design (docs/DECISIONS_V2.md).
CONFIGS = {
    "H_t250h": ("harrier-0.6b", "turn250_o2+hdr"),
    "H_t250": ("harrier-0.6b", "turn250_o2"),
    "H_t500h": ("harrier-0.6b", "turn500_o2+hdr"),
    "Q_t250h": ("qwen3-emb-0.6b", "turn250_o2+hdr"),
}


def library_ids() -> list[str]:
    return [m["id"] for m in json.loads((DATA / "library.json").read_text())["meetings"]]


def load_segments(m: str) -> list[dict]:
    return json.loads((TRANSCRIPTS / f"{m}.json").read_text())["segments"]


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text().splitlines()]


def db_path(chunker: str, emb: str) -> Path:
    return OUT / "db" / emb / f"{chunker}.sqlite"


def make_chunks(ck: str, rec: str):
    base = ck.removesuffix("+hdr")
    chunks = CHUNKERS[base](load_segments(rec), rec)
    texts = [with_header(c, f"{rec}.wav") for c in chunks] if ck.endswith("+hdr") else [c.text for c in chunks]
    return chunks, texts


# ------------------------------------------------------------------ index
def phase_index(args) -> None:
    import torch

    if VramSampler.read() > 600:
        sys.exit(f"GPU is in use ({VramSampler.read()} MiB). Wait for the other job.")
    spec = SPECS[args.embedder]
    chunkers = sorted({ck for k, (e, ck) in CONFIGS.items() if e == spec.key})
    rec_ids = library_ids()
    stats: dict = {"embedder": spec.key, "device": torch.cuda.get_device_name(0), "dtype": "float16", "max_length": MAX_LENGTH,
                   "batch_size": args.batch_size, "gpu_base_mib": VramSampler.read(), "chunkers": {}}
    torch.cuda.reset_peak_memory_stats()
    with VramSampler() as vs:
        t0 = time.perf_counter()
        emb = HFEmbedder(spec, "cuda", MAX_LENGTH)
        stats["model_load_s"] = round(time.perf_counter() - t0, 2)
        emb.encode_documents(["warm up the cuda kernels " * 20] * 4, 4)
        for ck in chunkers:
            thermal.guard()
            all_chunks, all_texts, words = [], [], []
            t = time.perf_counter()
            per_rec = {}
            for rec in rec_ids:
                chunks, texts = make_chunks(ck, rec)
                per_rec[rec] = len(chunks)
                all_chunks += chunks
                all_texts += texts
            t_chunk = time.perf_counter() - t
            torch.cuda.synchronize()
            t = time.perf_counter()
            vecs = []
            for a in range(0, len(all_texts), 256):  # slices keep the thermal guard responsive
                thermal.guard()
                vecs.append(emb.encode_documents(all_texts[a : a + 256], args.batch_size))
            vecs = np.concatenate(vecs)
            torch.cuda.synchronize()
            t_emb = time.perf_counter() - t
            p = db_path(ck, spec.key)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.unlink(missing_ok=True)
            t = time.perf_counter()
            st = Store(str(p), spec.dim)
            by_rec: dict[str, list[int]] = {}
            for i, c in enumerate(all_chunks):
                by_rec.setdefault(c.recording_id, []).append(i)
            for rec in rec_ids:
                st.add_recording(rec, f"{rec}.wav", 0.0)
                idx = by_rec[rec]
                st.add_chunks([all_chunks[i] for i in idx], vecs[idx], [all_texts[i] for i in idx] if ck.endswith("+hdr") else None)
            t_ins = time.perf_counter() - t
            words = [c.n_words for c in all_chunks]
            stats["chunkers"][ck] = {
                "chunks": len(all_chunks), "mean_words": round(statistics.mean(words), 1), "median_words": statistics.median(words),
                "max_words": max(words), "total_words": sum(words), "chunk_s": round(t_chunk, 3), "embed_s": round(t_emb, 2),
                "insert_s": round(t_ins, 2), "index_total_s": round(t_chunk + t_emb + t_ins, 2), "db_bytes": st.disk_bytes(),
                "chunks_per_recording": per_rec,
            }
            st.close()
            print(f"{spec.key} {ck}: {len(all_chunks)} chunks, embed {t_emb:.1f}s, total {t_chunk + t_emb + t_ins:.1f}s", flush=True)
        stats["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    stats["nvidia_smi_peak_mib"] = vs.peak
    stats["nvidia_smi_base_mib"] = vs.base
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"index_{spec.key}.json").write_text(json.dumps(stats, indent=1))
    emb.unload()


# ------------------------------------------------------------------ queries (CPU)
def phase_queries(args) -> None:
    import torch

    torch.set_num_threads(THREADS)
    spec = SPECS[args.embedder]
    qs = load_questions()
    emb = HFEmbedder(spec, "cpu", MAX_LENGTH)
    emb.encode_queries(["warm up"] * 2, 1)
    vecs, secs = [], []
    for i, q in enumerate(qs):
        if i % 50 == 0:
            thermal.guard()
        v, s = emb.time_queries([q["question"]])
        vecs.append(v[0])
        secs.append(s[0])
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"queries_{spec.key}.npy", np.stack(vecs))
    (OUT / f"query_latency_{spec.key}.json").write_text(json.dumps({
        "embedder": spec.key, "device": "cpu", "torch_threads": torch.get_num_threads(), "dtype": "float32", "n": len(secs),
        "p50_ms": round(1000 * float(np.percentile(secs, 50)), 1), "p95_ms": round(1000 * float(np.percentile(secs, 95)), 1),
        "ids": [q["id"] for q in qs], "seconds": secs}, indent=1))
    print(spec.key, "CPU query embedding p50/p95 ms:", round(1000 * float(np.percentile(secs, 50)), 1), round(1000 * float(np.percentile(secs, 95)), 1))


# ------------------------------------------------------------------ metrics
def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def places_of(q: dict) -> list[tuple[str, float, float]]:
    """Gold places as (recording, start, end). Own questions: their places. Public: every gold interval is a place of its own,
    but the question counts as answered when ANY interval is hit (public spans are fragments of one topic)."""
    if q.get("places"):
        return [(p["meeting"], p["span"][0], p["span"][1]) for p in q["places"]]
    return [(m, s, e) for m, ivs in q["gold"].items() for s, e in ivs]


def required_places(q: dict) -> list[list[tuple[str, float, float]]]:
    """List of places; each place is a list of alternative intervals (any one hit covers the place)."""
    if q.get("places"):
        return [[(p["meeting"], p["span"][0], p["span"][1])] for p in q["places"]]
    return [[(m, s, e) for m, ivs in q["gold"].items() for s, e in ivs]]


def covers(h, iv: tuple[str, float, float]) -> bool:
    return h.recording_id == iv[0] and overlap(h.start, h.end, iv[1], iv[2]) >= MIN_OVERLAP_S


def gold_coverage(hits, q: dict) -> float:
    tot = cov = 0.0
    for m, ivs in q["gold"].items():
        spans = sorted((h.start, h.end) for h in hits if h.recording_id == m)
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


def question_metrics(hits, q: dict, n_rel_chunks: int) -> dict:
    allp = places_of(q)
    rel = [any(covers(h, iv) for iv in allp) for h in hits]
    first = next((i + 1 for i, r in enumerate(rel[:10]) if r), None)
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(rel[:10]) if r)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, max(n_rel_chunks, 1))))
    out = {"r1": int(any(rel[:1])), "r5": int(any(rel[:5])), "r10": int(any(rel[:10])), "rr": 1.0 / first if first else 0.0,
           "ndcg10": dcg / idcg, "cov5": gold_coverage(hits[:5], q), "words5": sum(len(h.text.split()) for h in hits[:5])}
    for b in BUDGETS:
        words, ok = 0, 0
        for h, r in zip(hits, rel):
            if r:
                ok = 1
                break
            words += len(h.text.split())
            if words >= b:
                break
        out[f"rb{b}"] = ok
    req = required_places(q)
    out["n_places"] = len(req)
    for tag, sel in (("5", hits[:5]), ("10", hits[:10])):
        got = [any(covers(h, iv) for h in sel for iv in place) for place in req]
        out[f"pr{tag}"] = sum(got) / len(req)
        out[f"all{tag}"] = int(all(got))
    words, got_b = 0, [False] * len(req)
    for h in hits:
        for pi, place in enumerate(req):
            if any(covers(h, iv) for iv in place):
                got_b[pi] = True
        words += len(h.text.split())
        if words >= 1200:
            break
    out["allb1200"] = int(all(got_b))
    gm = set(q["gold"])
    out["rec_top1"] = int(bool(hits) and hits[0].recording_id in gm)
    out["rec_top5"] = int(any(h.recording_id in gm for h in hits[:5]))
    out["rec_cov5"] = len({h.recording_id for h in hits[:5]} & gm) / len(gm) if gm else 0.0
    return out


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    pa, na = np.asarray(pos), np.asarray(neg)
    wins = (pa[:, None] > na[None, :]).sum() + 0.5 * (pa[:, None] == na[None, :]).sum()
    return round(float(wins) / (len(pa) * len(na)), 4)


def pct(xs, p):
    return float(np.percentile(xs, p)) if len(xs) else None


# ------------------------------------------------------------------ eval
def chunk_table(st: Store) -> dict[str, list[tuple[float, float]]]:
    tab: dict[str, list] = {}
    for rid, s, e in st.db.execute("SELECT recording_id,start,end FROM chunks"):
        tab.setdefault(rid, []).append((s, e))
    return tab


def n_relevant_chunks(tab, q: dict) -> int:
    n = 0
    for rec, s0, s1 in places_of(q):
        n += sum(1 for s, e in tab.get(rec, []) if overlap(s, e, s0, s1) >= MIN_OVERLAP_S)
    return n


def scope_of(q: dict) -> list[str] | None:
    if q["answerable"]:
        return sorted(q["gold"])
    return q["meetings"] or None  # own cross_unanswerable has no meeting: unscoped


def search(st: Store, method: str, q: dict, qvec, scope: list[str] | None):
    t = time.perf_counter()
    if method == "bm25":
        hits = st.bm25_search(q["question"], K, scope)
    elif method == "dense":
        hits = st.dense_search(qvec, K, scope)
    else:  # hybrid and hybrid_rerank: RRF of both lists; pool of RERANK_POOL for the reranker
        a = st.dense_search(qvec, POOL, scope)
        b = st.bm25_search(q["question"], POOL, scope)
        hits = rrf([a, b], K, names=["dense", "bm25"])
    return hits, time.perf_counter() - t


def phase_eval(args) -> None:
    from audioqa.retrieval.rerank import QwenReranker

    qs = load_questions()
    qidx = {q["id"]: i for i, q in enumerate(qs)}
    if args.limit:
        qs = qs[: args.limit]
    qv, qlat = {}, {}
    for ek in {e for e, _ in CONFIGS.values()}:
        qv[ek] = np.load(OUT / f"queries_{ek}.npy")
        qlat[ek] = json.loads((OUT / f"query_latency_{ek}.json").read_text())["seconds"]
    if VramSampler.read() > 600:
        sys.exit("GPU is in use. Wait for the other job.")
    res: dict = {"k": K, "pool_hybrid": POOL, "rerank_pool": RERANK_POOL, "min_overlap_s": MIN_OVERLAP_S, "n_questions": len(qs), "configs": []}
    with VramSampler() as vs:
        t0 = time.perf_counter()
        rr = QwenReranker(device="cuda", max_length=1536)
        res["reranker_load_s"] = round(time.perf_counter() - t0, 2)
        rr.score("warm up", ["warm up document"] * 4)
        for key, (ek, ck) in CONFIGS.items():
            st = Store(str(db_path(ck, ek)), SPECS[ek].dim)
            tab = chunk_table(st)
            rr_cache: dict[tuple[str, str], float] = {}
            nrel = {q["id"]: n_relevant_chunks(tab, q) if q["answerable"] else 0 for q in qs}
            for mode in ("unscoped", "scoped"):
                for method in ("bm25", "dense", "hybrid", "hybrid_rerank"):
                    if method == "bm25" and ek != "harrier-0.6b":
                        continue  # the keyword index does not depend on the embedder
                    rows, top1 = [], []
                    n_done = 0
                    for q in qs:
                        if n_done % 40 == 0:
                            thermal.guard()
                        n_done += 1
                        i = qidx[q["id"]]
                        scope = None if mode == "unscoped" else scope_of(q)
                        hits, t_search = search(st, method, q, qv[ek][i], scope)
                        t_rr = 0.0
                        comp = {}
                        if method == "hybrid_rerank":
                            pool = hits[:RERANK_POOL]
                            todo = [h for h in pool if (q["id"], h.chunk_id) not in rr_cache]
                            t = time.perf_counter()
                            if todo:
                                for h, s in zip(todo, rr.score(q["question"], [h.text for h in todo])):
                                    rr_cache[(q["id"], h.chunk_id)] = s
                            t_rr = time.perf_counter() - t
                            from audioqa.retrieval.store import Hit
                            hits = sorted((Hit(h.chunk_rowid, h.chunk_id, h.recording_id, h.start, h.end, h.text, rr_cache[(q["id"], h.chunk_id)],
                                               h.turns, {**(h.scores or {}), "rerank": rr_cache[(q["id"], h.chunk_id)]}) for h in pool),
                                          key=lambda h: -h.score)
                        if hits and method.startswith("hybrid"):
                            comp = {k: v for k, v in (hits[0].scores or {}).items()}
                        row = {"id": q["id"], "top1": hits[0].score if hits else 0.0, "comp": comp, "search_s": t_search, "rerank_s": t_rr,
                               "cached_rerank": method == "hybrid_rerank" and not todo}
                        if method == "hybrid_rerank" and not row["cached_rerank"]:
                            row["rerank_s_uncached"] = t_rr
                        row["embed_s"] = 0.0 if method == "bm25" else qlat[ek][i]
                        if q["answerable"]:
                            row.update(question_metrics(hits, q, nrel[q["id"]]))
                        rows.append(row)
                    res["configs"].append({"key": key, "embedder": ek, "chunker": ck, "mode": mode, "method": method, "rows": rows})
                    ok = [r for r in rows if "r1" in r]
                    print(key, mode, method, "n", len(ok), "R@1", round(float(np.mean([r["r1"] for r in ok])), 3),
                          "MRR", round(float(np.mean([r["rr"] for r in ok])), 3), flush=True)
            st.close()
            (OUT / "eval_results.json").write_text(json.dumps(res))  # partial results survive an interruption
    res["nvidia_smi_peak_mib"] = vs.peak
    res["nvidia_smi_base_mib"] = vs.base
    res["thermal_paused_s"] = thermal.paused_total()
    (OUT / "eval_results.json").write_text(json.dumps(res))
    print("wrote", OUT / "eval_results.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="phase", required=True)
    for name in ("index", "queries"):
        p = sub.add_parser(name)
        p.add_argument("--embedder", choices=list(SPECS), required=True)
        p.add_argument("--batch-size", type=int, default=16)
    p = sub.add_parser("eval")
    p.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"index": phase_index, "queries": phase_queries, "eval": phase_eval}[args.phase](args)


if __name__ == "__main__":
    main()
