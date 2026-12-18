"""Write eval/results/RETRIEVAL_LIBRARY.md from eval/results/library/*.json and eval/questions/test_v1.jsonl.

Run (CPU, repo root):  env -u PYTHONPATH .venv/bin/python -I eval/library_retrieval_report.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
OUT = ROOT / "eval" / "results" / "library"
QS = {json.loads(line)["id"]: json.loads(line) for line in (ROOT / "eval/questions/test_v1.jsonl").read_text().splitlines()}
NARROW_S = 60.0

LABELS = [  # (key, method, label)
    ("H_t250h", "bm25", "BM25 only"),
    ("H_t250h", "dense", "Dense only (harrier)"),
    ("H_t250h", "hybrid", "Hybrid, no reranker"),
    ("H_t250h", "hybrid_rerank", "**Decided**: hybrid + Qwen3-Reranker top 20"),
    ("Q_t250h", "dense", "Qwen3 embedder, dense"),
    ("Q_t250h", "hybrid", "Qwen3 embedder, hybrid"),
    ("Q_t250h", "hybrid_rerank", "Qwen3 embedder, hybrid + reranker"),
    ("H_t500h", "bm25", "Chunk 500, BM25"),
    ("H_t500h", "dense", "Chunk 500, dense"),
    ("H_t500h", "hybrid", "Chunk 500, hybrid"),
    ("H_t500h", "hybrid_rerank", "Chunk 500, hybrid + reranker"),
    ("H_t250", "bm25", "No header, BM25"),
    ("H_t250", "dense", "No header, dense"),
    ("H_t250", "hybrid", "No header, hybrid"),
    ("H_t250", "hybrid_rerank", "No header, hybrid + reranker"),
]
MAIN = [("H_t250h", "bm25"), ("H_t250h", "dense"), ("H_t250h", "hybrid"), ("H_t250h", "hybrid_rerank"),
        ("Q_t250h", "hybrid_rerank"), ("H_t500h", "hybrid_rerank"), ("H_t250", "hybrid_rerank")]


def f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def mean(rows, k):
    xs = [r[k] for r in rows if k in r]
    return float(np.mean(xs)) if xs else None


def auroc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    pa, na = np.asarray(pos), np.asarray(neg)
    return float(((pa[:, None] > na[None, :]).sum() + 0.5 * (pa[:, None] == na[None, :]).sum()) / (len(pa) * len(na)))


def pctl(xs, p):
    return float(np.percentile(xs, p)) if len(xs) else None


def load():
    res = json.loads((OUT / "eval_results.json").read_text())
    cfg = {(c["key"], c["mode"], c["method"]): c for c in res["configs"]}
    return res, cfg


_TXT = Counter(q["question"].strip().lower() for q in QS.values())


def sel(rows, pred):
    """Scored answerable questions: gold span known (12 public answerable questions could not be aligned to AMI time)."""
    return [r for r in rows if "r1" in r and QS[r["id"]]["gold"] and pred(QS[r["id"]])]


def unique_text(q):
    return _TXT[q["question"].strip().lower()] == 1


def is_pub(q):
    return q["source"] in ("qmsum", "misd")


def main() -> None:
    res, cfg = load()
    idx = {p.stem[6:]: json.loads(p.read_text()) for p in OUT.glob("index_*.json")}
    qlat = {p.stem[14:]: json.loads(p.read_text()) for p in OUT.glob("query_latency_*.json")}
    rr_rows = None
    ans = [q for q in QS.values() if q["answerable"]]
    L: list[str] = []
    L += ["# Retrieval re-test on the 60-meeting library", "",
          "Numbers come from runs on the laptop (RTX 4070 Laptop 8 GB, i7-13700HX, fans at max) in Dec 2026. M = measured. "
          "This file makes no choice: Aditya decides. Made by `eval/library_retrieval_report.py` from `eval/results/library/*.json` "
          "(run: `eval/library_retrieval.py` phases index, queries, eval).", ""]
    # ---------------------------------------------------------------- 0 set-up
    L += ["## 0. Set-up (what the numbers mean)", ""]
    lib = json.loads((ROOT / "eval/data/library.json").read_text())["meetings"]
    hours = sum(json.loads((ROOT / f"eval/data/{m['id']}/reference.json").read_text())["duration"] for m in lib) / 3600
    dec = idx.get("harrier-0.6b", {}).get("chunkers", {}).get("turn250_o2+hdr", {})
    L += [f"- Library: {len(lib)} AMI meetings, {hours:.2f} h (`eval/data/LIBRARY.md`). Transcripts = ASR + diarization output of the decided stack (`eval/results/transcripts_library/`), not the reference text. "
          f"One SQLite file per configuration holds ALL {len(lib)} recordings; every search runs over the whole file.",
          f"- Decided design (docs/DECISIONS_V2.md): speaker-turn chunks of about 250 words with 2-turn overlap and a header (recording, time, speakers); harrier-oss-v1-0.6b; "
          f"hybrid FTS5 BM25 + sqlite-vec dense, own RRF (k = 60, pool {res['pool_hybrid']}); Qwen3-Reranker-0.6B on the top {res['rerank_pool']}. Library index of the decided design: {dec.get('chunks', '?')} chunks.",
          "- Alternatives tested: BM25 only, dense only, hybrid without reranker, Qwen3-Embedding-0.6B instead of harrier, chunks of 500 words (`turn500_o2+hdr`), no header (`turn250_o2`). "
          "Whole-transcript mode does not apply at library scale (60 meetings, about 400 k words).",
          "- Relevant chunk = chunk of a gold recording whose time range overlaps a gold span by at least 0.3 s (gold times = AMI reference time). Each search returns a ranked list of 20 chunks; "
          "R@k, MRR (first relevant in the top 10; 0 if none) and nDCG@10 use binary relevance (the ideal list is limited by the number of relevant chunks in the index). "
          "`R@600w` / `R@1200w` = a relevant chunk lies in the shortest ranked prefix that holds at least that many words (equal prompt size for all chunkers). `cov@5` = share of gold seconds inside the top-5 chunks.",
          "- Several places: an own multi-place or cross-recording question lists 2-3 required evidence places; a place is covered when a retrieved chunk overlaps it. `all@10` = share of questions "
          "whose places are ALL covered by the top 10; `place@10` = mean share of places covered; `all@1200w` = all places covered inside the first 1,200 words. "
          "Public (QMSum, MISeD) gold spans are fragments of one topic: one place, covered by any hit.",
          "- `rec@1` = the top-1 chunk is in a gold recording (unscoped mode only: it shows whether the right recording is found among 60).",
          "- Modes: **unscoped** = search over all 60 recordings (as the task asks). **scoped** = the same search restricted to the gold recording(s) (the app lets the user pick recordings). "
          "Most questions do not name their meeting and the meetings are near duplicates (the same remote-control project), so an unscoped question can have a correct answer in several meetings; the unscoped numbers are then a lower bound. "
          "`self-contained` = the drafter set the flag for a distinctive detail in an own question (not verified).",
          "- Refusal facts: top-1 score of each question (BM25 value, cosine similarity, RRF score, or reranker yes-probability). AUROC = chance that an answerable question has a higher top-1 score than an unanswerable one (0.5 = no separation).",
          "- Latency = one question at a time: CPU question embedding (fp32, 12 torch threads) + search + reranker (GPU, fp16, 20 chunks, batch 4, max 1,536 tokens). Searches run in the warm process; the OS file cache is not cleared. Rerank time only counts chunks scored for the first time.",
          "- The reranker prompt is cut at 1,536 tokens (the earlier test used 768). With 768, a 500-word chunk would lose the end of the prompt.", ""]
    cnt = Counter((q["source"], q["type"], q["answerable"]) for q in QS.values())
    L += ["### Questions (`eval/questions/test_v1.jsonl`)", "", "| Source | Type | Answerable | Unanswerable |", "|---|---|---|---|"]
    for (s, t) in sorted({(s, t) for s, t, _ in cnt}):
        L.append(f"| {s} | {t} | {cnt[(s, t, True)]} | {cnt[(s, t, False)]} |")
    n_ans, n_un = sum(1 for q in QS.values() if q["answerable"]), sum(1 for q in QS.values() if not q["answerable"])
    stats = json.loads((ROOT / "eval/questions/test_v1_stats.json").read_text())
    L += [f"| **total** | | {n_ans} | {n_un} |", "",
          f"Public answerable questions aligned to AMI time: {stats['public_share_aligned']['aligned']} of {stats['public_share_aligned']['answerable']} "
          f"({100 * stats['public_share_aligned']['share']:.1f} %); only aligned ones are scored. Own questions: AI-drafted, needs spot-check; every quote and span was checked by script against the AMI reference. "
          f"Sample size: {n_ans} answerable questions, so one standard error of a share near 0.6 is about 0.016; subsets are smaller (see n columns).", ""]
    # ---------------------------------------------------------------- 1 main table
    def row_for(key, method, mode, pred=lambda q: True):
        c = cfg.get((key, mode, method))
        if not c:
            return None
        return sel(c["rows"], pred)

    def metric_cells(rs, with_rec=False, all_places=False):
        cells = [str(len(rs)), f(mean(rs, "r1")), f(mean(rs, "r5")), f(mean(rs, "r10")), f(mean(rs, "rr")), f(mean(rs, "ndcg10")), f(mean(rs, "rb600")), f(mean(rs, "rb1200")), f(mean(rs, "cov5"))]
        if with_rec:
            cells.append(f(mean(rs, "rec_top1")))
        return cells

    def table(mode, pred, title, note="", with_rec=False, order=None):
        t = [f"### {title}", ""]
        if note:
            t += [note, ""]
        hdr = "| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 |" + (" rec@1 |" if with_rec else "")
        t += [hdr, "|---|" + "---|" * (hdr.count("|") - 2)]
        for key, method, label in order or LABELS:
            rs = row_for(key, method, mode, pred)
            if rs is None:
                continue
            t.append(f"| {label} | " + " | ".join(metric_cells(rs, with_rec)) + " |")
        t.append("")
        return t

    L += ["## 1. Main table: decided design vs alternatives", ""]
    main_order = [x for x in LABELS if (x[0], x[1]) in MAIN]
    L += table("unscoped", lambda q: True, "1.1 Whole library (unscoped), all answerable questions", with_rec=True, order=main_order)
    L += table("scoped", lambda q: True, "1.2 Scoped to the gold recording(s), all answerable questions", order=main_order)
    L += table("unscoped", lambda q: q["self_contained"] and q["source"] == "own", "1.3 Whole library, own questions marked self-contained", with_rec=True, order=main_order)
    L += table("unscoped", lambda q: q["source"] == "own", "1.4 Whole library, own questions (all)", with_rec=True, order=main_order)
    L += table("unscoped", lambda q: q["source"] == "qmsum", "1.5 Whole library, QMSum questions", with_rec=True, order=main_order)
    L += table("unscoped", lambda q: q["source"] == "misd", "1.6 Whole library, MISeD questions", with_rec=True, order=main_order)
    L += table("unscoped", lambda q: q["gold_total_s"] <= NARROW_S, "1.7 Whole library, narrow gold (at most 60 s in total)", with_rec=True, order=main_order)
    L += table("unscoped", unique_text, "1.8 Whole library, questions whose text occurs once in the set",
               "Generic public questions (for example, a question about the main goal of the meeting) occur in many meetings; no search can know which meeting is meant. This table drops them.",
               with_rec=True, order=main_order)

    # ---------------------------------------------------------------- 2 multi place
    L += ["## 2. Questions that need several evidence places", ""]
    for mode, pred, title in (("unscoped", lambda q: q.get("n_places") and q["n_places"] >= 2, "2.1 Own questions with 2-3 places (multi-place, decision + reason, change of opinion, disagreement, cross), whole library"),
                              ("scoped", lambda q: q.get("n_places") and q["n_places"] >= 2, "2.2 Same questions, scoped to the gold recordings")):
        L += [f"### {title}", "", "| Configuration | n | place@5 | place@10 | all@5 | all@10 | all@1200w | R@1 (any place) | MRR | cov@5 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for key, method, label in main_order:
            rs = row_for(key, method, mode, pred)
            if rs is None:
                continue
            L.append(f"| {label} | {len(rs)} | {f(mean(rs, 'pr5'))} | {f(mean(rs, 'pr10'))} | {f(mean(rs, 'all5'))} | {f(mean(rs, 'all10'))} | {f(mean(rs, 'allb1200'))} | {f(mean(rs, 'r1'))} | {f(mean(rs, 'rr'))} | {f(mean(rs, 'cov5'))} |")
        L.append("")
    L += ["### 2.3 Decided design by question type (whole library | scoped)", "",
          "| Type | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | all@10 | cov@5 | rec@1 | scoped R@1 | scoped MRR | scoped all@10 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    types = sorted({(q["source"], q["type"]) for q in ans})
    for s, t in types:
        pred = lambda q, s=s, t=t: q["source"] == s and q["type"] == t  # noqa: E731
        a, b = row_for("H_t250h", "hybrid_rerank", "unscoped", pred), row_for("H_t250h", "hybrid_rerank", "scoped", pred)
        if not a:
            continue
        L.append(f"| {s}/{t} | {len(a)} | {f(mean(a, 'r1'))} | {f(mean(a, 'r5'))} | {f(mean(a, 'r10'))} | {f(mean(a, 'rr'))} | {f(mean(a, 'ndcg10'))} | {f(mean(a, 'all10'))} | {f(mean(a, 'cov5'))} | {f(mean(a, 'rec_top1'))} | {f(mean(b, 'r1'))} | {f(mean(b, 'rr'))} | {f(mean(b, 'all10'))} |")
    L.append("")

    # ---------------------------------------------------------------- 3 all configs
    L += ["## 3. All configurations (whole library, all answerable questions)", ""]
    L += table("unscoped", lambda q: True, "3.1 Unscoped", with_rec=True)
    L += table("scoped", lambda q: True, "3.2 Scoped")

    # ---------------------------------------------------------------- 4 paired differences
    L += ["## 4. Paired differences: decided design minus alternative (bootstrap, 2,000 resamples of questions, 95 % interval)", "",
          "A difference counts as reliable when the interval does not contain 0. Positive = the decided design is better.", "",
          "| Alternative | Mode | Metric | Decided | Alternative | Difference | 95 % interval | Reading |", "|---|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    flags: list[str] = []
    dec_label = "Decided"
    for key, method, label in LABELS:
        if (key, method) == ("H_t250h", "hybrid_rerank") or (method == "bm25" and key != "H_t250h") or (key, method) not in MAIN:
            continue
        for mode in ("unscoped", "scoped"):
            a, b = cfg.get(("H_t250h", mode, "hybrid_rerank")), cfg.get((key, mode, method))
            if not a or not b:
                continue
            ra = {r["id"]: r for r in sel(a["rows"], lambda q: True)}
            rb = {r["id"]: r for r in sel(b["rows"], lambda q: True)}
            ids = sorted(set(ra) & set(rb))
            for met, nm in (("r1", "R@1"), ("rr", "MRR"), ("ndcg10", "nDCG@10"), ("r10", "R@10")):
                x = np.array([ra[i][met] for i in ids])
                y = np.array([rb[i][met] for i in ids])
                d = x - y
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                reading = "decided better" if lo > 0 else ("ALTERNATIVE better" if hi < 0 else "no reliable difference")
                L.append(f"| {label} | {mode} | {nm} | {x.mean():.3f} | {y.mean():.3f} | {d.mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {reading} |")
                if reading == "ALTERNATIVE better":
                    flags.append(f"{label} ({mode}): {nm} {y.mean():.3f} vs decided {x.mean():.3f}, difference {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    L.append("")
    L += ["### Flags: alternatives that are reliably better than the decided design on a metric above", ""]
    L += [f"- {x}" for x in flags] if flags else ["- None: no alternative has an interval fully above the decided design on R@1, MRR, nDCG@10 or R@10."]
    L.append("")

    # ---------------------------------------------------------------- 5 refusal
    L += ["## 5. Refusal: can the top-1 score separate answerable from unanswerable questions? (AUROC)", "",
          "Unanswerable questions: own (checked absent from all 60 transcripts by script) and MISeD (annotator-marked unanswerable for their own meeting; in the unscoped mode a similar meeting may answer them, so unscoped public AUROC is a lower bound). "
          "Own cross-recording unanswerable questions are searched unscoped in both modes.", "",
          "| Configuration | Mode | Score | AUROC all | AUROC own only | AUROC public only | mean top-1 answerable | mean top-1 unanswerable |", "|---|---|---|---|---|---|---|---|"]
    for key, method, label in LABELS:
        if (key, method) not in MAIN:
            continue
        for mode in ("unscoped", "scoped"):
            c = cfg.get((key, mode, method))
            if not c:
                continue
            rows = c["rows"]

            def au(score_fn, pred_a, pred_u):
                pos = [score_fn(r) for r in rows if QS[r["id"]]["answerable"] and pred_a(QS[r["id"]])]
                neg = [score_fn(r) for r in rows if not QS[r["id"]]["answerable"] and pred_u(QS[r["id"]])]
                return auroc(pos, neg), (float(np.mean(pos)) if pos else None), (float(np.mean(neg)) if neg else None)

            scores = [("top-1 " + {"bm25": "BM25", "dense": "cosine", "hybrid": "RRF", "hybrid_rerank": "reranker"}[method], lambda r: r["top1"])]
            if method == "hybrid":
                scores += [("dense component", lambda r: r["comp"].get("dense", 0.0)), ("BM25 component", lambda r: r["comp"].get("bm25", 0.0))]
            for nm, fn in scores:
                a_all, ma, mu = au(fn, lambda q: True, lambda q: True)
                a_own, _, _ = au(fn, lambda q: q["source"] == "own", lambda q: q["source"] == "own")
                a_pub, _, _ = au(fn, is_pub, is_pub)
                L.append(f"| {label} | {mode} | {nm} | {f(a_all)} | {f(a_own)} | {f(a_pub)} | {f(ma, 4)} | {f(mu, 4)} |")
    L.append("")

    # ---------------------------------------------------------------- 6 latency
    L += ["## 6. Latency per question (whole library, one question at a time)", "",
          "| Configuration | Question embedding p50 / p95 ms (CPU) | Search p50 / p95 ms | Rerank p50 / p95 ms (20 chunks, GPU) | Total p50 / p95 ms |", "|---|---|---|---|---|"]
    for key, method, label in LABELS:
        if (key, method) not in MAIN:
            continue
        c = cfg.get((key, "unscoped", method))
        if not c:
            continue
        rows = c["rows"]
        emb = [r["embed_s"] * 1000 for r in rows]
        sea = [r["search_s"] * 1000 for r in rows]
        rer = [r["rerank_s"] * 1000 for r in rows] if method == "hybrid_rerank" else []
        tot = [(r["embed_s"] + r["search_s"] + r["rerank_s"]) * 1000 for r in rows]
        L.append(f"| {label} | " + (f"{pctl(emb, 50):.0f} / {pctl(emb, 95):.0f}" if method != "bm25" else "-") + f" | {pctl(sea, 50):.1f} / {pctl(sea, 95):.1f} | "
                 + (f"{pctl(rer, 50):.0f} / {pctl(rer, 95):.0f}" if rer else "-") + f" | {pctl(tot, 50):.0f} / {pctl(tot, 95):.0f} |")
    L += ["", "Total = embedding + search + rerank, per question (n = " + str(len(next(iter(cfg.values()))["rows"])) + " questions). Question embedding times come from `query_latency_<embedder>.json` (own CPU run, 1 question at a time).", ""]
    if "H_t250h" in cfg and False:
        pass
    # ---------------------------------------------------------------- 7 index
    L += ["## 7. Index time and size (library, all 60 recordings, GPU embedding)", "",
          "| Embedder | Chunker | Chunks | Mean words | Embed s | Index total s | SQLite MB |", "|---|---|---|---|---|---|---|"]
    for ek, d in idx.items():
        for ck, c in d["chunkers"].items():
            L.append(f"| {ek} | {ck} | {c['chunks']} | {c['mean_words']} | {c['embed_s']} | {c['index_total_s']} | {c['db_bytes'] / 1e6:.1f} |")
    for ek, d in idx.items():
        L.append(f"\n{ek}: model load {d['model_load_s']} s, peak GPU memory {d['nvidia_smi_peak_mib']} MiB (nvidia-smi, whole GPU; base {d['nvidia_smi_base_mib']}), torch peak allocated {d['torch_peak_allocated_mib']} MiB.")
    L.append(f"\nReranker: load {res.get('reranker_load_s')} s; peak GPU memory in the eval job {res.get('nvidia_smi_peak_mib')} MiB (base {res.get('nvidia_smi_base_mib')}). The eval job paused {res.get('thermal_paused_s', 0):.0f} s for the CPU temperature rule.")
    for ek, d in qlat.items():
        L.append(f"\nQuestion embedding on CPU, {ek}: p50 {d['p50_ms']} ms, p95 {d['p95_ms']} ms (n = {d['n']}, {d['torch_threads']} threads, fp32).")
    L.append("")
    (ROOT / "eval/results/RETRIEVAL_LIBRARY.md").write_text("\n".join(L) + "\n")
    print("wrote RETRIEVAL_LIBRARY.md,", len(L), "lines;", len(flags), "flags")


if __name__ == "__main__":
    main()
