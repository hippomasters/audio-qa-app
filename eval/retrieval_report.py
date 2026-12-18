"""Make eval/results/RETRIEVAL.md from the JSON files in eval/results/retrieval/. Numbers only: no choice is made here."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "eval/results/retrieval"
QDIR = ROOT / "eval/questions"
OUTMD = ROOT / "eval/results/RETRIEVAL.md"
MEETINGS = ["EN2002a", "ES2004a", "IS1009a", "TS3003a"]
EMBS = {"qwen3-emb-0.6b": "Qwen3-Embedding-0.6B", "harrier-0.6b": "harrier-oss-v1-0.6b"}


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def f2(x):
    return "-" if x is None else f"{x:.2f}"


def main() -> None:
    ev = load("eval_results.json")
    qs = [json.loads(l) for l in (QDIR / "retrieval_dev.jsonl").read_text().splitlines()]
    pub = json.loads((QDIR / "public_alignment.json").read_text())
    idx = {k: load(f"index_{k}.json") for k in EMBS}
    qlat = {k: load(f"query_latency_{k}.json") for k in EMBS}
    vram = {k: load(f"vram_{k}.json") for k in EMBS}
    L = []
    A = L.append
    A("# Retrieval tests: results\n")
    A("All numbers come from runs on the laptop (RTX 4070 Laptop 8 GB, i7-13700HX) on 15 Dec 2026. Label M = measured. This file makes no choice: Aditya decides.\n"
      "Made by `eval/retrieval_report.py` from `eval/results/retrieval/*.json`. Re-run: `eval/retrieval_eval.py` (phases index, query, eval, rerank, vram), `eval/longctx_eval.py`.\n")

    # ------------------------------------------------------------ 0 setup
    A("## 0. Set-up (what the numbers mean)\n")
    A("- Transcripts: the ASR + diarization output of the decided stack (`eval/results/transcripts/<meeting>.json`), not the reference text.\n"
      "- Gold: each question has gold time spans (seconds, AMI reference time). A retrieved chunk is **relevant** when its time range overlaps a gold span by at least 0.3 s.\n"
      "- Per-recording tests: each question is searched only in the index of its own recording (one SQLite file per recording and chunker).\n"
      "- Metrics: R@k = share of answerable questions with a relevant chunk in the top k. MRR = mean of 1/rank of the first relevant chunk (0 if none in the top 10). "
      "`R@600w` = share with a relevant chunk inside the shortest ranked prefix of at least 600 words (equal prompt size for all chunkers). "
      "`words@5` = mean words in the top 5. `cov@5` = share of gold seconds inside the top-5 chunks.\n"
      "- Larger chunks make R@k easier (a long chunk overlaps more gold). Use `R@600w` and `words@5` to compare chunkers at equal prompt size.\n"
      "- Refusal facts: top-1 score of each question (dense: cosine similarity; BM25: FTS5 bm25 value; hybrid: RRF score). AUROC = chance that an answerable question has a higher top-1 score than an unanswerable one (0.5 = no separation, 1.0 = full).\n"
      "- Sample size: answerable single-recording questions n = 81, so one standard error of a share near 0.9 is about 0.03 and near 0.6 about 0.05. Differences smaller than that are not reliable.\n"
      "- Embedders run fp16 on the GPU at indexing and fp32 on the CPU for questions (the decided design). Chunks are cut at 1,024 tokens. Query instruction: \"Given a question about a meeting recording, retrieve the transcript passages that answer the question\" (both models use an instruction on the query side only).\n"
      "- Search: SQLite FTS5 (porter stemmer, stop words removed, OR query) and sqlite-vec (cosine), own RRF (k = 60, pool 50, equal weights). BM25 uses FTS5 `bm25()`.\n")

    # ------------------------------------------------------------ 1 questions
    A("## 1. Question set (`eval/questions/retrieval_dev.jsonl`)\n")
    rows = []
    for src in ("qmsum", "misd", "own"):
        s = [q for q in qs if q["source"] == src]
        rows.append([src, len(s), sum(q["answerable"] for q in s), sum(not q["answerable"] for q in s),
                     sum(q["answerable"] and q["aligned"] for q in s) if src != "own" else "n/a (verified)", sum(q["cross"] for q in s)])
    A(table(["Source", "Questions", "Answerable", "Unanswerable", "Answerable with gold span aligned to AMI time", "Cross-recording"], rows) + "\n")
    A(f"Public alignment share (M, `eval/build_public_questions.py`): {pub['answerable_aligned']}/{pub['answerable_questions']} answerable public questions aligned "
      f"(QMSum {pub['qmsum_aligned']}/{pub['qmsum_answerable']}, MISeD {pub['misd_aligned']}/{pub['misd_answerable']}). "
      "A question counts as aligned when at least 50 % of the tokens in its gold span matched AMI reference words of the same speaker role. "
      "Per-meeting token share aligned: " + ", ".join(f"{m} QMSum {v['qmsum_token_share_aligned']:.2f}" for m, v in pub["meetings"].items()) + ". "
      "Non-aligned segments are segments without words (for example only `{vocalsound}`). Checked by hand on 3 questions; the script has no independent check of the times.\n")
    rows = []
    for m in MEETINGS:
        row = [m]
        for src in ("qmsum", "misd", "own"):
            s = [q for q in qs if q["source"] == src and q["meetings"] == [m] and not q["cross"]]
            row.append(f"{sum(q['answerable'] for q in s)} / {sum(not q['answerable'] for q in s)}" if s else "-")
        rows.append(row)
    rows.append(["cross-recording (all 4)", "-", "-", f"{sum(q['answerable'] for q in qs if q['cross'])} / {sum(not q['answerable'] for q in qs if q['cross'])}"])
    A(table(["Meeting", "QMSum answerable / unanswerable", "MISeD answerable / unanswerable", "Own answerable / unanswerable"], rows) + "\n")
    narrow = [q for q in qs if q["answerable"] and not q["cross"] and q["gold_total_s"] <= ev["narrow_gold_s"]]
    A(f"Gold span size: {len(narrow)} of {ev['n_single'] - sum(not q['answerable'] for q in qs if not q['cross'])} answerable questions have gold of at most {int(ev['narrow_gold_s'])} s in total (\"narrow\"). QMSum has spans up to 400 s. "
      "Own questions: AI-drafted, needs Aditya spot-check. Each own question has an evidence quote and a time span that `eval/build_own_questions.py` checked against the reference (found in a reference segment; unanswerable: none of the listed terms occurs in the reference). "
      "The script cannot see a second place in the same meeting that also answers a question (for example the same number said twice): such a question can have an incomplete gold set, so recall may read too low.\n")
    A("Licences: QMSum MIT (file in the repository, M). MISeD: no licence file in the repository (HTTP 404 for `LICENSE`, GitHub API reports no licence) on 15 Dec 2026: status not found. The set is used here only for local tests; no MISeD text is copied into a new file except the question and the answer text in `retrieval_dev.jsonl`. MeetingQA is not used.\n")

    # ------------------------------------------------------------ 2 main tables
    def cfg_rows(cfgs):
        rows = []
        for c in cfgs:
            a, n = c["all"], c["narrow"]
            r = c["refusal"]
            rows.append([c["chunker"], c["method"], f2(a["R@1"]), f2(a["R@5"]), f2(a["R@10"]), f2(a["MRR"]), f2(a.get("R@600w")), f"{a['words@5']:.0f}", f2(a["cov@5"]),
                         f2(n["R@5"]), f2(n["MRR"]), f2(c["own"]["R@5"]), f2(c["qmsum"]["R@5"]), f2(c["misd"]["R@5"]),
                         f"{r['top1_answerable_mean']:.3f} / {r['top1_unanswerable_mean']:.3f}", f2(r["auroc_answerable_vs_unanswerable"])])
        return rows

    H = ["Chunker", "Method", "R@1", "R@5", "R@10", "MRR", "R@600w", "words@5", "cov@5", "narrow R@5", "narrow MRR", "own R@5", "QMSum R@5", "MISeD R@5",
         "top-1 score ans / unans", "AUROC"]
    A("## 2. Chunker × method × embedder (per recording, n = 81 answerable questions; 30 unanswerable for the refusal columns)\n")
    A("Chunker names: `segment` = one diarization segment; `turnN_oM` = consecutive speaker turns up to N words, M turns overlap; `fixedN_oM` = N words, M words overlap; `+hdr` = recording name, time range and speakers added to the embedded and indexed text. "
      "Own, QMSum and MISeD columns are subsets of the same 81 questions (own 28, QMSum 19, MISeD 34).\n")
    cols = [("BM25", None, "bm25"), ("Qwen3 dense", "qwen3-emb-0.6b", "dense"), ("Qwen3 hybrid", "qwen3-emb-0.6b", "hybrid"),
            ("harrier dense", "harrier-0.6b", "dense"), ("harrier hybrid", "harrier-0.6b", "hybrid")]
    A("### 2.0 Overview: R@5 / MRR / R@600w per chunker and method (all 81 answerable questions)\n")
    rows = []
    for ck in dict.fromkeys(c["chunker"] for c in ev["configs"]):
        row = [ck, next(f"{c['all']['words@5']:.0f}" for c in ev["configs"] if c["chunker"] == ck and c["method"] == "bm25")]
        for _, e, m in cols:
            c = next(c for c in ev["configs"] if c["chunker"] == ck and c["method"] == m and c["embedder"] == e)
            row.append(f"{f2(c['all']['R@5'])} / {f2(c['all']['MRR'])} / {f2(c['all'].get('R@600w'))}")
        rows.append(row)
    A(table(["Chunker", "words@5 (BM25)"] + [c[0] for c in cols], rows) + "\n")
    bm = [c for c in ev["configs"] if c["method"] == "bm25"]
    A("### 2.1 BM25 (no embedder)\n")
    A(table(H, cfg_rows(bm)) + "\n")
    for k, name in EMBS.items():
        A(f"### 2.{2 if k == 'qwen3-emb-0.6b' else 3} {name}: dense and hybrid (RRF)\n")
        A(table(H, cfg_rows([c for c in ev["configs"] if c["embedder"] == k])) + "\n")

    # ------------------------------------------------------------ 3 index
    A("## 3. Index time, chunk counts, size, VRAM\n")
    rows = []
    for ck in idx[next(iter(EMBS))]["chunkers"]:
        row = [ck]
        i0 = idx["qwen3-emb-0.6b"]["chunkers"][ck]["recordings"]
        row.append(sum(v["chunks"] for v in i0.values()))
        row.append(f"{sum(v['mean_words'] * v['chunks'] for v in i0.values()) / sum(v['chunks'] for v in i0.values()):.0f}")
        for k in EMBS:
            rr = idx[k]["chunkers"][ck]["recordings"]
            row.append(f"{sum(v['embed_s'] for v in rr.values()):.2f}")
            row.append(f"{sum(v['index_total_s'] for v in rr.values()):.2f}")
        row.append(f"{sum(v['db_bytes'] for v in i0.values()) / 1e6:.1f}")
        rows.append(row)
    A("Time and chunk counts are summed over the 4 meetings (EN2002a 2,142 s, ES2004a 1,049 s, IS1009a 806 s, TS3003a 1,476 s of audio; 5,473 s in total). "
      "`embed` = GPU embedding time. `index total` = chunking + embedding + SQLite insert (FTS5 + vectors), measured per recording.\n")
    A(table(["Chunker", "Chunks (4 meetings)", "Mean words/chunk", "Qwen3 embed s", "Qwen3 index total s", "harrier embed s", "harrier index total s", "DB size MB (4 files)"], rows) + "\n")
    rows = []
    for k, name in EMBS.items():
        i = idx[k]
        v = vram[k]
        rows.append([name, i["model_load_s"], i["gpu_after_load_mib"], i["nvidia_smi_peak_mib"], i["torch_peak_allocated_mib"], f"{i['batch_size']} x up to {i['max_length']} tokens"]
                    + ([v["weights_mib"]] if v else ["-"]))
    A("### Peak VRAM while indexing (M)\n")
    A(table(["Embedder", "Model load s", "GPU used after load MiB (whole GPU)", "Peak GPU used MiB (nvidia-smi, whole GPU)", "Peak torch allocated MiB", "Batch", "Weights MiB (probe)"], rows) + "\n")
    if all(vram.values()):
        rows = []
        for k, name in EMBS.items():
            for r in vram[k]["rows"]:
                rows.append([name, r["batch"], r["tokens_per_text"], r["torch_peak_allocated_mib"], r["nvidia_smi_peak_mib"]])
        A("VRAM probe: batches of 512-token inputs (M, `eval/retrieval_eval.py vram`). The desktop uses about 35 MiB before a run.\n")
        A(table(["Embedder", "Batch", "Tokens per text", "Peak torch allocated MiB", "Peak GPU used MiB (nvidia-smi)"], rows) + "\n")

    # ------------------------------------------------------------ 4 latency
    A("## 4. Query latency (CPU question embedding + search)\n")
    rows = []
    for k, name in EMBS.items():
        q = qlat[k]
        rows.append([name, q["n"], q["torch_threads"], q["p50_ms"], q["p95_ms"], q["mean_ms"]])
    A("Question embedding on the CPU, one question at a time (M, fp32, 16 torch threads, i7-13700HX), 118 questions.\n")
    A(table(["Embedder", "Questions", "Torch threads", "p50 ms", "p95 ms", "mean ms"], rows) + "\n")
    rows = []
    for ck in ["segment", "turn100_o1", "turn250_o2", "fixed100_o25", "fixed250_o50", "turn500_o2", "fixed500_o100"]:
        for m in ("bm25", "dense", "hybrid"):
            cs = [c for c in ev["configs"] if c["chunker"] == ck and c["method"] == m]
            if not cs:
                continue
            c = cs[0]
            rows.append([ck, m, c["search_ms"]["p50"], c["search_ms"]["p95"]])
    A("Search only (SQLite on the laptop SSD, one recording, top 10, query vector given), per question (M). Totals add the embedding row above for dense and hybrid.\n")
    A(table(["Chunker", "Method", "search p50 ms", "search p95 ms"], rows) + "\n")
    A("Total per question (embedding + search) for the first 5 chunkers is the embedding p50/p95 plus the search value: dense and hybrid about equal the embedding row; BM25 equals the search row.\n")

    # ------------------------------------------------------------ 5 reranker
    A("## 5. Optional reranker (Qwen3-Reranker-0.6B on the top 20 of the hybrid search)\n")
    rr_files = [(k, d) for k in EMBS for d in ("cuda", "cpu") if (R / f"rerank_{k}_{d}.json").exists()]
    if not rr_files:
        A("Not run.\n")
    for k, d in rr_files:
        data = load(f"rerank_{k}_{d}.json")
        rows = []
        for c in data["configs"]:
            b, r = c["hybrid_no_rerank"], c["hybrid_rerank"]
            rows.append([c["chunker"], c["n_questions"], f"{b['R@1']} → {r['R@1']}", f"{b['R@5']} → {r['R@5']}", f"{b['R@10']} → {r['R@10']}", f"{b['MRR']} → {r['MRR']}",
                         f"{b['words@5']:.0f} → {r['words@5']:.0f}", c["rerank_ms"]["p50"], c["rerank_ms"]["p95"],
                         f"{c['refusal']['top1_answerable_mean']:.3f} / {c['refusal']['top1_unanswerable_mean']:.3f}", f2(c["refusal"]["auroc"])])
        A(f"### {EMBS[k]}, reranker on {d.upper()} (pool {data['pool']}; reranker load {data['load_s']} s; peak GPU used {data.get('nvidia_smi_peak_mib', '-')} MiB incl. desktop {data.get('nvidia_smi_base_mib', '-')})\n")
        A("Cells show hybrid without → with reranker. Last columns: reranker yes-probability of the top-1 chunk (answerable / unanswerable) and AUROC of that score.\n")
        A(table(["Chunker", "Questions", "R@1", "R@5", "R@10", "MRR", "words@5", "rerank p50 ms (20 chunks)", "rerank p95 ms", "top-1 reranker score ans / unans", "AUROC"], rows) + "\n")

    # ------------------------------------------------------------ 6 cross
    A("## 6. Questions over more than one recording (cross-recording; 6 answerable questions, so numbers are rough)\n")
    A("A = one store with all 4 recordings and one global top-k (one FTS5 index: word statistics shared). B_score = one store per recording, top 10 of each, merged by score. "
      "B_rrf = one store per recording, merged by rank (ties by score). `rec cov@5` = share of the gold recordings that appear in the top 5.\n")
    rows = []
    for c in ev["cross"]:
        if c["chunker"] in ("segment", "turn100_o1", "turn250_o2", "fixed100_o25", "fixed250_o50"):
            rows.append([c["embedder"] or "-", c["chunker"], c["method"], c["mode"], c["n"], c["R@1"], c["R@5"], c["R@10"], c["MRR"], c["rec_cov@5"], c["cov@5"]])
    A(table(["Embedder", "Chunker", "Method", "Mode", "n", "R@1", "R@5", "R@10", "MRR", "rec cov@5", "gold-time cov@5"], rows) + "\n")
    cu = [q for q in qs if q["cross"] and not q["answerable"]]
    A(f"Unanswerable cross-recording questions: {len(cu)} (top-1 scores are in `eval/results/retrieval/eval_results.json`: not scored here because n = 1).\n")

    # ------------------------------------------------------------ 7 long context
    A("## 7. Whole transcript (long context) vs retrieval, qwen3.5:9b in Ollama\n")
    lv = load("longctx_vram.json")
    la = load("longctx_answers.json")
    if lv:
        rows = []
        for r in lv["rows"]:
            rows.append([r["num_ctx"], r["gpu_base_mib"], r["gpu_after_load_mib"], r["peak_mib_during_runs"], r["short_prompt"]["load_s"], r["filled_prompt"]["prompt_tokens"],
                         r["filled_prompt"]["prompt_eval_s"], r["filled_prompt"]["total_s"]])
        A("VRAM and speed at `num_ctx` 8K / 16K / 32K (M, `eval/longctx_eval.py vram`). The filled prompt is about 85 % of the context. GPU values are for the whole GPU (desktop about 35 MiB).\n")
        A(table(["num_ctx", "GPU used before MiB", "GPU used after load MiB", "Peak GPU used MiB", "Load s", "Filled prompt tokens", "Prompt eval s (time to first token)", "Total s (20 output tokens)"], rows) + "\n")
    else:
        A("VRAM test not run.\n")
    if la:
        rc = la["rag_config"]
        A(f"Answer test: {len(la['results'])} own questions (per meeting 4 answerable + 2 unanswerable; EN2002a, ES2004a, IS1009a, TS3003a). LC = full ASR transcript with speaker and time in the prompt. "
          f"RAG = top {rc['k']} chunks of `{rc['chunker']}` / {rc['method']} / {EMBS.get(rc['embedder'], rc['embedder'])} (the best-MRR configuration with at most 1,300 words in the top 5 from section 2; chosen by script, not by Aditya). "
          f"Judge for answerable questions: {la.get('judge', '')}: it is the same model, so it is not independent. Raw answers are in `longctx_answers.json` for a manual check. Thinking off, temperature 0.\n")
        rows = []
        for mode, label in (("lc", "Long context"), ("rag", "Retrieval top 5")):
            s = la[f"summary_{mode}"]
            rows.append([label, f"{s['answerable_correct']}/{s['answerable_n']}", s["answerable_wrongly_refused"], f"{s['unanswerable_refused']}/{s['unanswerable_n']}", s["prompt_tokens_median"],
                         s["prompt_eval_s_median"], s["total_s_median"], s["total_s_p95"]])
        A(table(["Mode", "Answerable judged correct", "Answerable wrongly refused", "Unanswerable correctly refused", "Median prompt tokens", "Median prompt eval s", "Median total s", "p95 total s"], rows) + "\n")
        rows = []
        for m in MEETINGS:
            for mode in ("lc", "rag"):
                rs = [r for r in la["results"] if r["meeting"] == m]
                ans = [r for r in rs if r["answerable"]]
                una = [r for r in rs if not r["answerable"]]
                rows.append([m, mode, f"{sum(r[mode]['correct'] for r in ans)}/{len(ans)}", f"{sum(r[mode]['correct'] for r in una)}/{len(una)}",
                             rs[0][mode]["num_ctx"], int(sum(r[mode]["prompt_tokens"] for r in rs) / len(rs)), round(sum(r[mode]["total_s"] for r in rs) / len(rs), 2)])
        A(table(["Meeting", "Mode", "Answerable correct", "Unanswerable refused", "num_ctx", "Mean prompt tokens", "Mean total s"], rows) + "\n")
        rel = [r["rag"]["relevant_in_top5"] for r in la["results"] if r["answerable"]]
        A(f"In the RAG runs the top 5 held a relevant chunk for {sum(rel)} of {len(rel)} answerable questions.\n")
    else:
        A("Answer test not run.\n")
    ll = load("longctx_latency_laptop.json")
    if ll:
        rows = []
        for r in ll["rows"]:
            for mode, label in (("lc", "Long context"), ("rag", "Retrieval top 5")):
                x = r[mode]
                rows.append([r["meeting"], label, x["num_ctx"], x["prompt_tokens"], x["load_s"], x["prompt_eval_s"], x["eval_s"], x["total_s"],
                             x["gpu_share"], x["peak_gpu_mib"]])
        A("Cold-start answer latency on the laptop (RTX 4070, one answerable question per meeting, the same prompts as the answer test; `eval/longctx_eval.py latency`). "
          "`GPU share` = part of the model held in VRAM (Ollama `/api/ps`); a value below 1 means part of the model or cache ran on CPU.\n")
        A(table(["Meeting", "Mode", "num_ctx", "Prompt tokens", "Load s", "Prompt eval s", "Generation s", "Total s", "GPU share", "Peak GPU used MiB"], rows) + "\n")

    A("## 8. Files\n")
    A("`eval/questions/retrieval_dev.jsonl` (all questions), `public_questions.jsonl`, `own_questions.jsonl`, `public_alignment.json`; `eval/results/retrieval/` (all JSON, per-question results in `eval_results.json`); `audioqa/retrieval/` (code); `tests/test_retrieval*.py` (CPU tests).\n")
    OUTMD.write_text("\n".join(L))
    print("wrote", OUTMD, len("\n".join(L)), "chars")


if __name__ == "__main__":
    main()
