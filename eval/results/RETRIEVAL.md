# Retrieval tests: results

All numbers come from runs on the laptop (RTX 4070 Laptop 8 GB, i7-13700HX) on 15 Dec 2026. Label M = measured. This file makes no choice: Aditya decides.
Made by `eval/retrieval_report.py` from `eval/results/retrieval/*.json`. Re-run: `eval/retrieval_eval.py` (phases index, query, eval, rerank, vram), `eval/longctx_eval.py`.

## 0. Set-up (what the numbers mean)

- Transcripts: the ASR + diarization output of the decided stack (`eval/results/transcripts/<meeting>.json`), not the reference text.
- Gold: each question has gold time spans (seconds, AMI reference time). A retrieved chunk is **relevant** when its time range overlaps a gold span by at least 0.3 s.
- Per-recording tests: each question is searched only in the index of its own recording (one SQLite file per recording and chunker).
- Metrics: R@k = share of answerable questions with a relevant chunk in the top k. MRR = mean of 1/rank of the first relevant chunk (0 if none in the top 10). `R@600w` = share with a relevant chunk inside the shortest ranked prefix of at least 600 words (equal prompt size for all chunkers). `words@5` = mean words in the top 5. `cov@5` = share of gold seconds inside the top-5 chunks.
- Larger chunks make R@k easier (a long chunk overlaps more gold). Use `R@600w` and `words@5` to compare chunkers at equal prompt size.
- Refusal facts: top-1 score of each question (dense: cosine similarity; BM25: FTS5 bm25 value; hybrid: RRF score). AUROC = chance that an answerable question has a higher top-1 score than an unanswerable one (0.5 = no separation, 1.0 = full).
- Sample size: answerable single-recording questions n = 81, so one standard error of a share near 0.9 is about 0.03 and near 0.6 about 0.05. Differences smaller than that are not reliable.
- Embedders run fp16 on the GPU at indexing and fp32 on the CPU for questions (the decided design). Chunks are cut at 1,024 tokens. Query instruction: "Given a question about a meeting recording, retrieve the transcript passages that answer the question" (both models use an instruction on the query side only).
- Search: SQLite FTS5 (porter stemmer, stop words removed, OR query) and sqlite-vec (cosine), own RRF (k = 60, pool 50, equal weights). BM25 uses FTS5 `bm25()`.

## 1. Question set (`eval/questions/retrieval_dev.jsonl`)

| Source | Questions | Answerable | Unanswerable | Answerable with gold span aligned to AMI time | Cross-recording |
|---|---|---|---|---|---|
| qmsum | 19 | 19 | 0 | 19 | 0 |
| misd | 52 | 34 | 18 | 34 | 0 |
| own | 47 | 34 | 13 | n/a (verified) | 7 |

Public alignment share (M, `eval/build_public_questions.py`): 53/53 answerable public questions aligned (QMSum 19/19, MISeD 34/34). A question counts as aligned when at least 50 % of the tokens in its gold span matched AMI reference words of the same speaker role. Per-meeting token share aligned: ES2004a QMSum 1.00, IS1009a QMSum 1.00, TS3003a QMSum 1.00. Non-aligned segments are segments without words (for example only `{vocalsound}`). Checked by hand on 3 questions; the script has no independent check of the times.

| Meeting | QMSum answerable / unanswerable | MISeD answerable / unanswerable | Own answerable / unanswerable |
|---|---|---|---|
| EN2002a | - | - | 7 / 3 |
| ES2004a | 6 / 0 | 11 / 6 | 7 / 3 |
| IS1009a | 7 / 0 | 10 / 8 | 7 / 3 |
| TS3003a | 6 / 0 | 13 / 4 | 7 / 3 |
| cross-recording (all 4) | - | - | 6 / 1 |

Gold span size: 48 of 81 answerable questions have gold of at most 60 s in total ("narrow"). QMSum has spans up to 400 s. Own questions: AI-drafted, needs Aditya spot-check. Each own question has an evidence quote and a time span that `eval/build_own_questions.py` checked against the reference (found in a reference segment; unanswerable: none of the listed terms occurs in the reference). The script cannot see a second place in the same meeting that also answers a question (for example the same number said twice): such a question can have an incomplete gold set, so recall may read too low.

Licences: QMSum MIT (file in the repository, M). MISeD: no licence file in the repository (HTTP 404 for `LICENSE`, GitHub API reports no licence) on 15 Dec 2026: status not found. The set is used here only for local tests; no MISeD text is copied into a new file except the question and the answer text in `retrieval_dev.jsonl`. MeetingQA is not used.

## 2. Chunker × method × embedder (per recording, n = 81 answerable questions; 30 unanswerable for the refusal columns)

Chunker names: `segment` = one diarization segment; `turnN_oM` = consecutive speaker turns up to N words, M turns overlap; `fixedN_oM` = N words, M words overlap; `+hdr` = recording name, time range and speakers added to the embedded and indexed text. Own, QMSum and MISeD columns are subsets of the same 81 questions (own 28, QMSum 19, MISeD 34).

### 2.0 Overview: R@5 / MRR / R@600w per chunker and method (all 81 answerable questions)

| Chunker | words@5 (BM25) | BM25 | Qwen3 dense | Qwen3 hybrid | harrier dense | harrier hybrid |
|---|---|---|---|---|---|---|
| segment | 56 | 0.64 / 0.44 / 0.91 | 0.73 / 0.53 / 0.99 | 0.69 / 0.48 / 0.99 | 0.73 / 0.51 / 0.96 | 0.69 / 0.50 / 0.95 |
| turn50_o1 | 370 | 0.81 / 0.62 / 0.93 | 0.78 / 0.59 / 0.88 | 0.84 / 0.59 / 0.89 | 0.84 / 0.65 / 0.90 | 0.81 / 0.64 / 0.91 |
| turn100_o1 | 604 | 0.86 / 0.65 / 0.88 | 0.85 / 0.66 / 0.85 | 0.90 / 0.68 / 0.89 | 0.88 / 0.66 / 0.85 | 0.89 / 0.70 / 0.88 |
| turn250_o2 | 1168 | 0.99 / 0.74 / 0.88 | 0.96 / 0.74 / 0.85 | 0.99 / 0.76 / 0.91 | 0.98 / 0.72 / 0.85 | 0.99 / 0.75 / 0.90 |
| turn500_o2 | 1964 | 0.99 / 0.81 / 0.85 | 1.00 / 0.76 / 0.85 | 0.99 / 0.78 / 0.86 | 1.00 / 0.78 / 0.88 | 0.99 / 0.82 / 0.90 |
| fixed50_o10 | 247 | 0.80 / 0.64 / 0.94 | 0.78 / 0.62 / 0.90 | 0.83 / 0.63 / 0.93 | 0.77 / 0.63 / 0.94 | 0.81 / 0.63 / 0.95 |
| fixed100_o25 | 492 | 0.90 / 0.68 / 0.91 | 0.90 / 0.71 / 0.95 | 0.90 / 0.72 / 0.93 | 0.86 / 0.70 / 0.90 | 0.90 / 0.72 / 0.94 |
| fixed250_o50 | 1189 | 0.95 / 0.75 / 0.88 | 0.99 / 0.79 / 0.96 | 0.98 / 0.76 / 0.90 | 0.98 / 0.75 / 0.91 | 0.98 / 0.74 / 0.90 |
| fixed500_o100 | 2184 | 0.98 / 0.83 / 0.88 | 1.00 / 0.80 / 0.94 | 0.99 / 0.82 / 0.91 | 1.00 / 0.83 / 0.94 | 0.99 / 0.84 / 0.95 |
| turn100_o1+hdr | 616 | 0.86 / 0.65 / 0.86 | 0.88 / 0.69 / 0.86 | 0.89 / 0.67 / 0.89 | 0.86 / 0.67 / 0.88 | 0.89 / 0.67 / 0.88 |
| turn250_o2+hdr | 1174 | 0.99 / 0.74 / 0.89 | 0.98 / 0.76 / 0.86 | 0.99 / 0.75 / 0.91 | 0.96 / 0.76 / 0.89 | 0.99 / 0.78 / 0.94 |
| fixed100_o25+hdr | 492 | 0.91 / 0.69 / 0.91 | 0.89 / 0.71 / 0.91 | 0.91 / 0.71 / 0.95 | 0.94 / 0.70 / 0.95 | 0.93 / 0.74 / 0.95 |

### 2.1 BM25 (no embedder)

| Chunker | Method | R@1 | R@5 | R@10 | MRR | R@600w | words@5 | cov@5 | narrow R@5 | narrow MRR | own R@5 | QMSum R@5 | MISeD R@5 | top-1 score ans / unans | AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| segment | bm25 | 0.28 | 0.64 | 0.85 | 0.44 | 0.91 | 56 | 0.15 | 0.56 | 0.43 | 0.50 | 0.79 | 0.68 | 7.947 / 7.388 | 0.53 |
| turn50_o1 | bm25 | 0.46 | 0.81 | 0.91 | 0.62 | 0.93 | 370 | 0.54 | 0.77 | 0.58 | 0.86 | 0.84 | 0.76 | 7.164 / 5.813 | 0.67 |
| turn100_o1 | bm25 | 0.48 | 0.86 | 0.96 | 0.65 | 0.88 | 604 | 0.69 | 0.83 | 0.60 | 0.89 | 0.84 | 0.85 | 6.077 / 4.499 | 0.70 |
| turn250_o2 | bm25 | 0.58 | 0.99 | 0.99 | 0.74 | 0.88 | 1168 | 0.87 | 0.98 | 0.68 | 0.96 | 1.00 | 1.00 | 4.370 / 2.673 | 0.72 |
| turn500_o2 | bm25 | 0.69 | 0.99 | 0.99 | 0.81 | 0.85 | 1964 | 0.98 | 0.98 | 0.74 | 0.96 | 1.00 | 1.00 | 1.891 / 1.094 | 0.68 |
| fixed50_o10 | bm25 | 0.52 | 0.80 | 0.88 | 0.64 | 0.94 | 247 | 0.47 | 0.75 | 0.63 | 0.82 | 0.84 | 0.76 | 7.103 / 5.572 | 0.66 |
| fixed100_o25 | bm25 | 0.53 | 0.90 | 0.99 | 0.68 | 0.91 | 492 | 0.70 | 0.90 | 0.66 | 0.93 | 0.89 | 0.88 | 5.914 / 4.002 | 0.72 |
| fixed250_o50 | bm25 | 0.62 | 0.95 | 0.99 | 0.75 | 0.88 | 1189 | 0.86 | 0.94 | 0.69 | 0.93 | 0.95 | 0.97 | 3.342 / 2.274 | 0.66 |
| fixed500_o100 | bm25 | 0.72 | 0.98 | 0.99 | 0.83 | 0.88 | 2184 | 0.97 | 0.96 | 0.75 | 0.93 | 1.00 | 1.00 | 1.924 / 1.208 | 0.67 |
| turn100_o1+hdr | bm25 | 0.48 | 0.86 | 0.96 | 0.65 | 0.86 | 616 | 0.70 | 0.83 | 0.61 | 0.89 | 0.84 | 0.85 | 6.079 / 4.528 | 0.70 |
| turn250_o2+hdr | bm25 | 0.58 | 0.99 | 0.99 | 0.74 | 0.89 | 1174 | 0.87 | 0.98 | 0.68 | 0.96 | 1.00 | 1.00 | 4.372 / 2.694 | 0.72 |
| fixed100_o25+hdr | bm25 | 0.54 | 0.91 | 0.98 | 0.69 | 0.91 | 492 | 0.71 | 0.90 | 0.67 | 0.93 | 0.89 | 0.91 | 5.864 / 4.000 | 0.72 |

### 2.2 Qwen3-Embedding-0.6B: dense and hybrid (RRF)

| Chunker | Method | R@1 | R@5 | R@10 | MRR | R@600w | words@5 | cov@5 | narrow R@5 | narrow MRR | own R@5 | QMSum R@5 | MISeD R@5 | top-1 score ans / unans | AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| segment | dense | 0.40 | 0.73 | 0.85 | 0.53 | 0.99 | 83 | 0.19 | 0.62 | 0.47 | 0.68 | 0.84 | 0.71 | 0.599 / 0.556 | 0.62 |
| segment | hybrid | 0.31 | 0.69 | 0.86 | 0.48 | 0.99 | 68 | 0.17 | 0.62 | 0.45 | 0.64 | 0.79 | 0.68 | 0.032 / 0.032 | 0.60 |
| turn50_o1 | dense | 0.43 | 0.78 | 0.88 | 0.59 | 0.88 | 414 | 0.52 | 0.67 | 0.53 | 0.71 | 0.89 | 0.76 | 0.594 / 0.551 | 0.64 |
| turn50_o1 | hybrid | 0.43 | 0.84 | 0.91 | 0.59 | 0.89 | 400 | 0.54 | 0.75 | 0.52 | 0.79 | 1.00 | 0.79 | 0.032 / 0.032 | 0.55 |
| turn100_o1 | dense | 0.52 | 0.85 | 0.96 | 0.66 | 0.85 | 613 | 0.70 | 0.77 | 0.56 | 0.75 | 0.95 | 0.88 | 0.581 / 0.532 | 0.67 |
| turn100_o1 | hybrid | 0.53 | 0.90 | 0.95 | 0.68 | 0.89 | 616 | 0.74 | 0.83 | 0.61 | 0.86 | 1.00 | 0.88 | 0.033 / 0.032 | 0.60 |
| turn250_o2 | dense | 0.60 | 0.96 | 0.99 | 0.74 | 0.85 | 1108 | 0.86 | 0.94 | 0.69 | 0.96 | 1.00 | 0.94 | 0.560 / 0.506 | 0.69 |
| turn250_o2 | hybrid | 0.60 | 0.99 | 0.99 | 0.76 | 0.91 | 1159 | 0.88 | 0.98 | 0.71 | 0.96 | 1.00 | 1.00 | 0.033 / 0.032 | 0.60 |
| turn500_o2 | dense | 0.57 | 1.00 | 1.00 | 0.76 | 0.85 | 2197 | 1.00 | 1.00 | 0.70 | 1.00 | 1.00 | 1.00 | 0.543 / 0.493 | 0.66 |
| turn500_o2 | hybrid | 0.62 | 0.99 | 0.99 | 0.78 | 0.86 | 2194 | 0.99 | 0.98 | 0.73 | 0.96 | 1.00 | 1.00 | 0.033 / 0.033 | 0.61 |
| fixed50_o10 | dense | 0.48 | 0.78 | 0.90 | 0.62 | 0.90 | 248 | 0.44 | 0.71 | 0.57 | 0.71 | 0.84 | 0.79 | 0.593 / 0.552 | 0.61 |
| fixed50_o10 | hybrid | 0.48 | 0.83 | 0.91 | 0.63 | 0.93 | 249 | 0.48 | 0.75 | 0.61 | 0.79 | 0.95 | 0.79 | 0.032 / 0.032 | 0.55 |
| fixed100_o25 | dense | 0.57 | 0.90 | 0.99 | 0.71 | 0.95 | 497 | 0.66 | 0.88 | 0.66 | 0.86 | 0.95 | 0.91 | 0.588 / 0.531 | 0.70 |
| fixed100_o25 | hybrid | 0.58 | 0.90 | 0.98 | 0.72 | 0.93 | 498 | 0.69 | 0.88 | 0.68 | 0.89 | 0.95 | 0.88 | 0.032 / 0.032 | 0.59 |
| fixed250_o50 | dense | 0.64 | 0.99 | 1.00 | 0.79 | 0.96 | 1189 | 0.88 | 0.98 | 0.75 | 1.00 | 1.00 | 0.97 | 0.572 / 0.516 | 0.69 |
| fixed250_o50 | hybrid | 0.60 | 0.98 | 0.99 | 0.76 | 0.90 | 1198 | 0.88 | 0.96 | 0.74 | 0.96 | 1.00 | 0.97 | 0.033 / 0.032 | 0.65 |
| fixed500_o100 | dense | 0.63 | 1.00 | 1.00 | 0.80 | 0.94 | 2297 | 1.00 | 1.00 | 0.74 | 1.00 | 1.00 | 1.00 | 0.554 / 0.507 | 0.65 |
| fixed500_o100 | hybrid | 0.69 | 0.99 | 0.99 | 0.82 | 0.91 | 2301 | 0.99 | 0.98 | 0.76 | 0.96 | 1.00 | 1.00 | 0.033 / 0.033 | 0.59 |
| turn100_o1+hdr | dense | 0.57 | 0.88 | 0.95 | 0.69 | 0.86 | 620 | 0.70 | 0.79 | 0.56 | 0.79 | 1.00 | 0.88 | 0.585 / 0.541 | 0.64 |
| turn100_o1+hdr | hybrid | 0.52 | 0.89 | 0.98 | 0.67 | 0.89 | 626 | 0.74 | 0.83 | 0.59 | 0.86 | 0.95 | 0.88 | 0.033 / 0.032 | 0.55 |
| turn250_o2+hdr | dense | 0.62 | 0.98 | 0.99 | 0.76 | 0.86 | 1136 | 0.86 | 0.96 | 0.71 | 0.96 | 1.00 | 0.97 | 0.569 / 0.519 | 0.68 |
| turn250_o2+hdr | hybrid | 0.58 | 0.99 | 0.99 | 0.75 | 0.91 | 1166 | 0.88 | 0.98 | 0.70 | 0.96 | 1.00 | 1.00 | 0.033 / 0.032 | 0.59 |
| fixed100_o25+hdr | dense | 0.59 | 0.89 | 0.96 | 0.71 | 0.91 | 498 | 0.65 | 0.88 | 0.65 | 0.86 | 0.95 | 0.88 | 0.598 / 0.544 | 0.68 |
| fixed100_o25+hdr | hybrid | 0.56 | 0.91 | 0.98 | 0.71 | 0.95 | 498 | 0.69 | 0.90 | 0.68 | 0.93 | 0.95 | 0.88 | 0.032 / 0.032 | 0.57 |

### 2.3 harrier-oss-v1-0.6b: dense and hybrid (RRF)

| Chunker | Method | R@1 | R@5 | R@10 | MRR | R@600w | words@5 | cov@5 | narrow R@5 | narrow MRR | own R@5 | QMSum R@5 | MISeD R@5 | top-1 score ans / unans | AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| segment | dense | 0.37 | 0.73 | 0.81 | 0.51 | 0.96 | 105 | 0.21 | 0.62 | 0.41 | 0.64 | 0.89 | 0.71 | 0.616 / 0.587 | 0.66 |
| segment | hybrid | 0.35 | 0.69 | 0.86 | 0.50 | 0.95 | 83 | 0.19 | 0.65 | 0.48 | 0.64 | 0.84 | 0.65 | 0.032 / 0.032 | 0.61 |
| turn50_o1 | dense | 0.52 | 0.84 | 0.93 | 0.65 | 0.90 | 503 | 0.55 | 0.75 | 0.58 | 0.75 | 1.00 | 0.82 | 0.645 / 0.608 | 0.72 |
| turn50_o1 | hybrid | 0.51 | 0.81 | 0.94 | 0.64 | 0.91 | 432 | 0.55 | 0.75 | 0.58 | 0.79 | 0.89 | 0.79 | 0.032 / 0.032 | 0.60 |
| turn100_o1 | dense | 0.52 | 0.88 | 0.96 | 0.66 | 0.85 | 634 | 0.71 | 0.79 | 0.59 | 0.79 | 1.00 | 0.88 | 0.650 / 0.612 | 0.71 |
| turn100_o1 | hybrid | 0.57 | 0.89 | 0.96 | 0.70 | 0.88 | 634 | 0.73 | 0.81 | 0.64 | 0.82 | 1.00 | 0.88 | 0.032 / 0.032 | 0.53 |
| turn250_o2 | dense | 0.56 | 0.98 | 1.00 | 0.72 | 0.85 | 1176 | 0.89 | 0.96 | 0.67 | 1.00 | 1.00 | 0.94 | 0.647 / 0.611 | 0.71 |
| turn250_o2 | hybrid | 0.60 | 0.99 | 0.99 | 0.75 | 0.90 | 1179 | 0.89 | 0.98 | 0.71 | 0.96 | 1.00 | 1.00 | 0.033 / 0.032 | 0.62 |
| turn500_o2 | dense | 0.62 | 1.00 | 1.00 | 0.78 | 0.88 | 2201 | 1.00 | 1.00 | 0.72 | 1.00 | 1.00 | 1.00 | 0.640 / 0.604 | 0.69 |
| turn500_o2 | hybrid | 0.69 | 0.99 | 0.99 | 0.82 | 0.90 | 2201 | 0.99 | 0.98 | 0.78 | 0.96 | 1.00 | 1.00 | 0.033 / 0.033 | 0.56 |
| fixed50_o10 | dense | 0.51 | 0.77 | 0.91 | 0.63 | 0.94 | 250 | 0.42 | 0.67 | 0.57 | 0.71 | 0.84 | 0.76 | 0.645 / 0.607 | 0.73 |
| fixed50_o10 | hybrid | 0.51 | 0.81 | 0.91 | 0.63 | 0.95 | 250 | 0.48 | 0.73 | 0.56 | 0.79 | 0.89 | 0.79 | 0.032 / 0.032 | 0.51 |
| fixed100_o25 | dense | 0.57 | 0.86 | 0.98 | 0.70 | 0.90 | 496 | 0.65 | 0.83 | 0.65 | 0.82 | 0.95 | 0.85 | 0.650 / 0.608 | 0.75 |
| fixed100_o25 | hybrid | 0.59 | 0.90 | 0.96 | 0.72 | 0.94 | 497 | 0.71 | 0.88 | 0.68 | 0.93 | 0.89 | 0.88 | 0.033 / 0.032 | 0.65 |
| fixed250_o50 | dense | 0.59 | 0.98 | 1.00 | 0.75 | 0.91 | 1206 | 0.88 | 0.96 | 0.73 | 0.96 | 1.00 | 0.97 | 0.650 / 0.609 | 0.75 |
| fixed250_o50 | hybrid | 0.57 | 0.98 | 0.99 | 0.74 | 0.90 | 1202 | 0.88 | 0.96 | 0.74 | 0.96 | 1.00 | 0.97 | 0.033 / 0.032 | 0.62 |
| fixed500_o100 | dense | 0.69 | 1.00 | 1.00 | 0.83 | 0.94 | 2284 | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | 0.643 / 0.600 | 0.73 |
| fixed500_o100 | hybrid | 0.70 | 0.99 | 0.99 | 0.84 | 0.95 | 2294 | 0.99 | 0.98 | 0.79 | 0.96 | 1.00 | 1.00 | 0.033 / 0.033 | 0.62 |
| turn100_o1+hdr | dense | 0.52 | 0.86 | 0.98 | 0.67 | 0.88 | 608 | 0.69 | 0.79 | 0.60 | 0.79 | 1.00 | 0.85 | 0.653 / 0.616 | 0.71 |
| turn100_o1+hdr | hybrid | 0.53 | 0.89 | 0.96 | 0.67 | 0.88 | 627 | 0.73 | 0.83 | 0.61 | 0.86 | 0.95 | 0.88 | 0.033 / 0.032 | 0.57 |
| turn250_o2+hdr | dense | 0.63 | 0.96 | 1.00 | 0.76 | 0.89 | 1116 | 0.87 | 0.94 | 0.73 | 0.96 | 1.00 | 0.94 | 0.641 / 0.606 | 0.70 |
| turn250_o2+hdr | hybrid | 0.63 | 0.99 | 0.99 | 0.78 | 0.94 | 1171 | 0.89 | 0.98 | 0.74 | 0.96 | 1.00 | 1.00 | 0.033 / 0.032 | 0.60 |
| fixed100_o25+hdr | dense | 0.56 | 0.94 | 0.98 | 0.70 | 0.95 | 495 | 0.69 | 0.94 | 0.66 | 1.00 | 0.95 | 0.88 | 0.661 / 0.620 | 0.74 |
| fixed100_o25+hdr | hybrid | 0.62 | 0.93 | 0.98 | 0.74 | 0.95 | 496 | 0.73 | 0.92 | 0.70 | 0.96 | 0.89 | 0.91 | 0.033 / 0.032 | 0.58 |

## 3. Index time, chunk counts, size, VRAM

Time and chunk counts are summed over the 4 meetings (EN2002a 2,142 s, ES2004a 1,049 s, IS1009a 806 s, TS3003a 1,476 s of audio; 5,473 s in total). `embed` = GPU embedding time. `index total` = chunking + embedding + SQLite insert (FTS5 + vectors), measured per recording.

| Chunker | Chunks (4 meetings) | Mean words/chunk | Qwen3 embed s | Qwen3 index total s | harrier embed s | harrier index total s | DB size MB (4 files) |
|---|---|---|---|---|---|---|---|
| segment | 1826 | 7 | 2.22 | 2.44 | 2.03 | 6.61 | 17.7 |
| turn50_o1 | 329 | 43 | 2.06 | 2.18 | 2.02 | 2.53 | 17.6 |
| turn100_o1 | 153 | 89 | 1.86 | 1.98 | 1.81 | 2.28 | 17.6 |
| turn250_o2 | 68 | 198 | 1.68 | 3.12 | 1.64 | 2.09 | 17.5 |
| turn500_o2 | 27 | 470 | 1.17 | 1.55 | 1.15 | 5.58 | 17.5 |
| fixed50_o10 | 311 | 50 | 1.11 | 1.24 | 1.09 | 4.17 | 17.8 |
| fixed100_o25 | 166 | 99 | 1.24 | 1.36 | 1.21 | 4.42 | 17.8 |
| fixed250_o50 | 63 | 244 | 1.34 | 1.46 | 1.29 | 4.42 | 17.6 |
| fixed500_o100 | 32 | 475 | 1.45 | 1.57 | 1.41 | 4.89 | 17.6 |
| turn100_o1+hdr | 153 | 89 | 2.30 | 3.20 | 2.22 | 2.33 | 17.6 |
| turn250_o2+hdr | 68 | 198 | 1.91 | 2.52 | 1.86 | 1.98 | 17.5 |
| fixed100_o25+hdr | 166 | 99 | 1.72 | 2.36 | 1.67 | 1.79 | 17.8 |

### Peak VRAM while indexing (M)

| Embedder | Model load s | GPU used after load MiB (whole GPU) | Peak GPU used MiB (nvidia-smi, whole GPU) | Peak torch allocated MiB | Batch | Weights MiB (probe) |
|---|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | 2.42 | 1326 | 3606 | 2553.4 | 16 x up to 1024 tokens | 1136.4 |
| harrier-oss-v1-0.6b | 2.27 | 1326 | 2016 | 1423.8 | 16 x up to 1024 tokens | 1136.9 |

VRAM probe: batches of 512-token inputs (M, `eval/retrieval_eval.py vram`). The desktop uses about 35 MiB before a run.

| Embedder | Batch | Tokens per text | Peak torch allocated MiB | Peak GPU used MiB (nvidia-smi) |
|---|---|---|---|---|
| Qwen3-Embedding-0.6B | 1 | 512 | 1211.8 | 1444 |
| Qwen3-Embedding-0.6B | 8 | 512 | 1688.7 | 2012 |
| Qwen3-Embedding-0.6B | 16 | 512 | 2240.7 | 2684 |
| Qwen3-Embedding-0.6B | 32 | 512 | 3344.9 | 4124 |
| harrier-oss-v1-0.6b | 1 | 512 | 1156.3 | 1390 |
| harrier-oss-v1-0.6b | 8 | 512 | 1241.7 | 1514 |
| harrier-oss-v1-0.6b | 16 | 512 | 1346.3 | 1738 |
| harrier-oss-v1-0.6b | 32 | 512 | 1555.4 | 2186 |

## 4. Query latency (CPU question embedding + search)

Question embedding on the CPU, one question at a time (M, fp32, 16 torch threads, i7-13700HX), 118 questions.

| Embedder | Questions | Torch threads | p50 ms | p95 ms | mean ms |
|---|---|---|---|---|---|
| Qwen3-Embedding-0.6B | 118 | 16 | 123.5 | 143.2 | 124.7 |
| harrier-oss-v1-0.6b | 118 | 16 | 101.5 | 114.2 | 103.7 |

Search only (SQLite on the laptop SSD, one recording, top 10, query vector given), per question (M). Totals add the embedding row above for dense and hybrid.

| Chunker | Method | search p50 ms | search p95 ms |
|---|---|---|---|
| segment | bm25 | 0.181 | 0.249 |
| segment | dense | 0.61 | 0.999 |
| segment | hybrid | 1.159 | 1.645 |
| turn100_o1 | bm25 | 0.154 | 0.188 |
| turn100_o1 | dense | 0.478 | 0.711 |
| turn100_o1 | hybrid | 0.906 | 1.569 |
| turn250_o2 | bm25 | 0.173 | 0.265 |
| turn250_o2 | dense | 0.503 | 0.78 |
| turn250_o2 | hybrid | 0.77 | 1.582 |
| fixed100_o25 | bm25 | 0.181 | 0.226 |
| fixed100_o25 | dense | 0.494 | 0.734 |
| fixed100_o25 | hybrid | 1.12 | 1.81 |
| fixed250_o50 | bm25 | 0.24 | 0.316 |
| fixed250_o50 | dense | 0.558 | 0.827 |
| fixed250_o50 | hybrid | 0.909 | 1.909 |
| turn500_o2 | bm25 | 0.166 | 0.423 |
| turn500_o2 | dense | 0.499 | 0.861 |
| turn500_o2 | hybrid | 0.694 | 1.469 |
| fixed500_o100 | bm25 | 0.237 | 0.519 |
| fixed500_o100 | dense | 0.544 | 0.873 |
| fixed500_o100 | hybrid | 0.826 | 1.925 |

Total per question (embedding + search) for the first 5 chunkers is the embedding p50/p95 plus the search value: dense and hybrid about equal the embedding row; BM25 equals the search row.

## 5. Optional reranker (Qwen3-Reranker-0.6B on the top 20 of the hybrid search)

### Qwen3-Embedding-0.6B, reranker on CUDA (pool 20; reranker load 3.18 s; peak GPU used 7502 MiB incl. desktop 35)

Cells show hybrid without → with reranker. Last columns: reranker yes-probability of the top-1 chunk (answerable / unanswerable) and AUROC of that score.

| Chunker | Questions | R@1 | R@5 | R@10 | MRR | words@5 | rerank p50 ms (20 chunks) | rerank p95 ms | top-1 reranker score ans / unans | AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| segment | 111 | 0.3086 → 0.5309 | 0.6914 → 0.8272 | 0.8642 → 0.9012 | 0.4795 → 0.6588 | 68 → 94 | 157.8 | 172.3 | 0.781 / 0.531 | 0.69 |
| turn100_o1 | 111 | 0.5309 → 0.6667 | 0.9012 → 0.8765 | 0.9506 → 0.9753 | 0.675 → 0.7694 | 616 → 583 | 340.9 | 526.0 | 0.826 / 0.493 | 0.75 |
| turn250_o2 | 111 | 0.6049 → 0.7531 | 0.9877 → 0.9506 | 0.9877 → 0.9877 | 0.7642 → 0.8404 | 1159 → 1093 | 359.2 | 535.4 | 0.806 / 0.477 | 0.74 |
| fixed100_o25 | 111 | 0.5802 → 0.7037 | 0.9012 → 0.963 | 0.9753 → 0.9877 | 0.7155 → 0.8144 | 498 → 498 | 286.4 | 298.5 | 0.846 / 0.505 | 0.73 |
| fixed250_o50 | 111 | 0.6049 → 0.7654 | 0.9753 → 0.9877 | 0.9877 → 1.0 | 0.7648 → 0.8603 | 1198 → 1211 | 332.5 | 546.5 | 0.821 / 0.472 | 0.77 |

### harrier-oss-v1-0.6b, reranker on CUDA (pool 20; reranker load 2.72 s; peak GPU used 7152 MiB incl. desktop 35)

Cells show hybrid without → with reranker. Last columns: reranker yes-probability of the top-1 chunk (answerable / unanswerable) and AUROC of that score.

| Chunker | Questions | R@1 | R@5 | R@10 | MRR | words@5 | rerank p50 ms (20 chunks) | rerank p95 ms | top-1 reranker score ans / unans | AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| segment | 111 | 0.3457 → 0.5185 | 0.6914 → 0.8519 | 0.8642 → 0.8889 | 0.5019 → 0.654 | 83 → 97 | 160.9 | 168.9 | 0.766 / 0.531 | 0.68 |
| turn100_o1 | 111 | 0.5679 → 0.6667 | 0.8889 → 0.8765 | 0.963 → 0.9753 | 0.6968 → 0.7692 | 634 → 584 | 337.7 | 523.7 | 0.826 / 0.493 | 0.75 |
| turn250_o2 | 111 | 0.6049 → 0.7531 | 0.9877 → 0.963 | 0.9877 → 1.0 | 0.7514 → 0.8465 | 1179 → 1093 | 353.5 | 531.0 | 0.807 / 0.477 | 0.74 |
| fixed100_o25 | 111 | 0.5926 → 0.7037 | 0.9012 → 0.963 | 0.963 → 0.9877 | 0.7171 → 0.8136 | 497 → 498 | 285.5 | 298.0 | 0.846 / 0.505 | 0.73 |
| fixed250_o50 | 111 | 0.5679 → 0.7654 | 0.9753 → 0.9877 | 0.9877 → 1.0 | 0.7428 → 0.8603 | 1202 → 1211 | 331.0 | 548.8 | 0.821 / 0.472 | 0.77 |

### harrier-oss-v1-0.6b, reranker on CPU (pool 20; reranker load 2.5 s; peak GPU used 35 MiB incl. desktop 35)

Cells show hybrid without → with reranker. Last columns: reranker yes-probability of the top-1 chunk (answerable / unanswerable) and AUROC of that score.

| Chunker | Questions | R@1 | R@5 | R@10 | MRR | words@5 | rerank p50 ms (20 chunks) | rerank p95 ms | top-1 reranker score ans / unans | AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| fixed100_o25 | 20 | 0.6875 → 0.75 | 0.9375 → 0.9375 | 1.0 → 1.0 | 0.7954 → 0.8371 | 500 → 500 | 13721.5 | 14891.2 | 0.872 / 0.577 | 0.66 |
| turn250_o2 | 20 | 0.6875 → 0.75 | 1.0 → 0.875 | 1.0 → 1.0 | 0.8229 → 0.8304 | 1161 → 1130 | 15723.3 | 18460.0 | 0.882 / 0.499 | 0.69 |

## 6. Questions over more than one recording (cross-recording; 6 answerable questions, so numbers are rough)

A = one store with all 4 recordings and one global top-k (one FTS5 index: word statistics shared). B_score = one store per recording, top 10 of each, merged by score. B_rrf = one store per recording, merged by rank (ties by score). `rec cov@5` = share of the gold recordings that appear in the top 5.

| Embedder | Chunker | Method | Mode | n | R@1 | R@5 | R@10 | MRR | rec cov@5 | gold-time cov@5 |
|---|---|---|---|---|---|---|---|---|---|---|
| - | segment | bm25 | A_global | 6 | 0.5 | 1.0 | 1.0 | 0.75 | 0.9444 | 0.515 |
| - | segment | bm25 | B_score | 6 | 0.5 | 1.0 | 1.0 | 0.7222 | 0.9444 | 0.5641 |
| - | segment | bm25 | B_rrf | 6 | 0.5 | 0.8333 | 1.0 | 0.5958 | 1.0 | 0.3879 |
| qwen3-emb-0.6b | segment | dense | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5775 |
| qwen3-emb-0.6b | segment | dense | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5775 |
| qwen3-emb-0.6b | segment | dense | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5407 |
| qwen3-emb-0.6b | segment | hybrid | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.515 |
| qwen3-emb-0.6b | segment | hybrid | B_score | 6 | 0.6667 | 1.0 | 1.0 | 0.8333 | 1.0 | 0.5489 |
| qwen3-emb-0.6b | segment | hybrid | B_rrf | 6 | 0.6667 | 1.0 | 1.0 | 0.7833 | 1.0 | 0.5489 |
| - | turn100_o1 | bm25 | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9444 | 0.9364 |
| - | turn100_o1 | bm25 | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9444 | 0.9483 |
| - | turn100_o1 | bm25 | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9483 |
| qwen3-emb-0.6b | turn100_o1 | dense | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9365 |
| qwen3-emb-0.6b | turn100_o1 | dense | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9365 |
| qwen3-emb-0.6b | turn100_o1 | dense | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9364 |
| qwen3-emb-0.6b | turn100_o1 | hybrid | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9444 | 0.9365 |
| qwen3-emb-0.6b | turn100_o1 | hybrid | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| qwen3-emb-0.6b | turn100_o1 | hybrid | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| - | turn250_o2 | bm25 | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9444 | 0.9365 |
| - | turn250_o2 | bm25 | B_score | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 0.9444 | 0.9247 |
| - | turn250_o2 | bm25 | B_rrf | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 1.0 | 0.9483 |
| qwen3-emb-0.6b | turn250_o2 | dense | A_global | 6 | 0.6667 | 1.0 | 1.0 | 0.8333 | 0.9444 | 0.9208 |
| qwen3-emb-0.6b | turn250_o2 | dense | B_score | 6 | 0.6667 | 1.0 | 1.0 | 0.8333 | 0.9444 | 0.9208 |
| qwen3-emb-0.6b | turn250_o2 | dense | B_rrf | 6 | 0.6667 | 1.0 | 1.0 | 0.7833 | 1.0 | 0.9208 |
| qwen3-emb-0.6b | turn250_o2 | hybrid | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9444 | 0.9365 |
| qwen3-emb-0.6b | turn250_o2 | hybrid | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| qwen3-emb-0.6b | turn250_o2 | hybrid | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8716 |
| - | fixed100_o25 | bm25 | A_global | 6 | 0.8333 | 1.0 | 1.0 | 0.8889 | 0.9444 | 0.943 |
| - | fixed100_o25 | bm25 | B_score | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 0.9444 | 0.901 |
| - | fixed100_o25 | bm25 | B_rrf | 6 | 0.8333 | 1.0 | 1.0 | 0.875 | 1.0 | 0.8426 |
| qwen3-emb-0.6b | fixed100_o25 | dense | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8333 | 0.884 |
| qwen3-emb-0.6b | fixed100_o25 | dense | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8333 | 0.884 |
| qwen3-emb-0.6b | fixed100_o25 | dense | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8948 |
| qwen3-emb-0.6b | fixed100_o25 | hybrid | A_global | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 0.8889 | 0.9128 |
| qwen3-emb-0.6b | fixed100_o25 | hybrid | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8795 |
| qwen3-emb-0.6b | fixed100_o25 | hybrid | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8144 |
| - | fixed250_o50 | bm25 | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8706 |
| - | fixed250_o50 | bm25 | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9444 | 0.956 |
| - | fixed250_o50 | bm25 | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9797 |
| qwen3-emb-0.6b | fixed250_o50 | dense | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9444 | 0.9312 |
| qwen3-emb-0.6b | fixed250_o50 | dense | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9444 | 0.9312 |
| qwen3-emb-0.6b | fixed250_o50 | dense | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9711 |
| qwen3-emb-0.6b | fixed250_o50 | hybrid | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9444 | 0.9318 |
| qwen3-emb-0.6b | fixed250_o50 | hybrid | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9844 |
| qwen3-emb-0.6b | fixed250_o50 | hybrid | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9844 |
| harrier-0.6b | segment | dense | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.6148 |
| harrier-0.6b | segment | dense | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.6148 |
| harrier-0.6b | segment | dense | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.6096 |
| harrier-0.6b | segment | hybrid | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5715 |
| harrier-0.6b | segment | hybrid | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5715 |
| harrier-0.6b | segment | hybrid | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.5715 |
| harrier-0.6b | turn100_o1 | dense | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| harrier-0.6b | turn100_o1 | dense | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| harrier-0.6b | turn100_o1 | dense | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| harrier-0.6b | turn100_o1 | hybrid | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.9444 | 0.9365 |
| harrier-0.6b | turn100_o1 | hybrid | B_score | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 1.0 | 1.0 |
| harrier-0.6b | turn100_o1 | hybrid | B_rrf | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 1.0 | 1.0 |
| harrier-0.6b | turn250_o2 | dense | A_global | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 1.0 | 0.9774 |
| harrier-0.6b | turn250_o2 | dense | B_score | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 1.0 | 0.9774 |
| harrier-0.6b | turn250_o2 | dense | B_rrf | 6 | 0.8333 | 1.0 | 1.0 | 0.8667 | 1.0 | 0.9774 |
| harrier-0.6b | turn250_o2 | hybrid | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| harrier-0.6b | turn250_o2 | hybrid | B_score | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 1.0 | 1.0 |
| harrier-0.6b | turn250_o2 | hybrid | B_rrf | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 1.0 | 1.0 |
| harrier-0.6b | fixed100_o25 | dense | A_global | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8889 | 0.8573 |
| harrier-0.6b | fixed100_o25 | dense | B_score | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8889 | 0.8573 |
| harrier-0.6b | fixed100_o25 | dense | B_rrf | 6 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 0.8586 |
| harrier-0.6b | fixed100_o25 | hybrid | A_global | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 0.9444 | 0.9763 |
| harrier-0.6b | fixed100_o25 | hybrid | B_score | 6 | 0.6667 | 1.0 | 1.0 | 0.8056 | 1.0 | 0.9164 |
| harrier-0.6b | fixed100_o25 | hybrid | B_rrf | 6 | 0.6667 | 1.0 | 1.0 | 0.8056 | 1.0 | 0.8253 |
| harrier-0.6b | fixed250_o50 | dense | A_global | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 0.9444 | 0.9359 |
| harrier-0.6b | fixed250_o50 | dense | B_score | 6 | 0.8333 | 1.0 | 1.0 | 0.9167 | 0.9444 | 0.9359 |
| harrier-0.6b | fixed250_o50 | dense | B_rrf | 6 | 0.8333 | 1.0 | 1.0 | 0.8667 | 1.0 | 0.8711 |
| harrier-0.6b | fixed250_o50 | hybrid | A_global | 6 | 0.6667 | 1.0 | 1.0 | 0.8333 | 0.9444 | 0.9365 |
| harrier-0.6b | fixed250_o50 | hybrid | B_score | 6 | 0.6667 | 1.0 | 1.0 | 0.8333 | 1.0 | 1.0 |
| harrier-0.6b | fixed250_o50 | hybrid | B_rrf | 6 | 0.6667 | 1.0 | 1.0 | 0.7833 | 1.0 | 0.8522 |

Unanswerable cross-recording questions: 1 (top-1 scores are in `eval/results/retrieval/eval_results.json`: not scored here because n = 1).

## 7. Whole transcript (long context) vs retrieval, qwen3.5:9b in Ollama

VRAM and speed at `num_ctx` 8K / 16K / 32K (M, `eval/longctx_eval.py vram`). The filled prompt is about 85 % of the context. GPU values are for the whole GPU (desktop about 35 MiB).

| num_ctx | GPU used before MiB | GPU used after load MiB | Peak GPU used MiB | Load s | Filled prompt tokens | Prompt eval s (time to first token) | Total s (20 output tokens) |
|---|---|---|---|---|---|---|---|
| 8192 | 35 | 6558 | 6566 | 1.904 | 7457 | 2.985 | 3.514 |
| 16384 | 35 | 6822 | 6830 | 1.906 | 14945 | 6.264 | 6.828 |
| 32768 | 35 | 6940 | 6950 | 2.632 | 29538 | 15.425 | 16.201 |

Answer test: 24 own questions (per meeting 4 answerable + 2 unanswerable; EN2002a, ES2004a, IS1009a, TS3003a). LC = full ASR transcript with speaker and time in the prompt. RAG = top 5 chunks of `fixed250_o50` / dense / Qwen3-Embedding-0.6B (the best-MRR configuration with at most 1,300 words in the top 5 from section 2; chosen by script, not by Aditya). Judge for answerable questions: qwen3.5:9b (self-judge, thinking off): it is the same model, so it is not independent. Raw answers are in `longctx_answers.json` for a manual check. Thinking off, temperature 0.

| Mode | Answerable judged correct | Answerable wrongly refused | Unanswerable correctly refused | Median prompt tokens | Median prompt eval s | Median total s | p95 total s |
|---|---|---|---|---|---|---|---|
| Long context | 12/16 | 1 | 8/8 | 7023.5 | 2.85 | 3.75 | 14.33 |
| Retrieval top 5 | 11/16 | 2 | 8/8 | 3984.0 | 1.62 | 2.39 | 3.78 |

| Meeting | Mode | Answerable correct | Unanswerable refused | num_ctx | Mean prompt tokens | Mean total s |
|---|---|---|---|---|---|---|
| EN2002a | lc | 3/4 | 2/2 | 32768 | 22126 | 16.76 |
| EN2002a | rag | 3/4 | 2/2 | 8192 | 4575 | 4.86 |
| ES2004a | lc | 3/4 | 2/2 | 8192 | 6999 | 5.65 |
| ES2004a | rag | 2/4 | 2/2 | 8192 | 3417 | 4.08 |
| IS1009a | lc | 3/4 | 2/2 | 8192 | 6020 | 5.23 |
| IS1009a | rag | 3/4 | 2/2 | 8192 | 4076 | 4.52 |
| TS3003a | lc | 3/4 | 2/2 | 8192 | 7046 | 5.73 |
| TS3003a | rag | 3/4 | 2/2 | 8192 | 3735 | 4.4 |

In the RAG runs the top 5 held a relevant chunk for 16 of 16 answerable questions.

Cold-start answer latency on the laptop (RTX 4070, one answerable question per meeting, the same prompts as the answer test; `eval/longctx_eval.py latency`). `GPU share` = part of the model held in VRAM (Ollama `/api/ps`); a value below 1 means part of the model or cache ran on CPU.

| Meeting | Mode | num_ctx | Prompt tokens | Load s | Prompt eval s | Generation s | Total s | GPU share | Peak GPU used MiB |
|---|---|---|---|---|---|---|---|---|---|
| EN2002a | Long context | 32768 | 22131 | 20.054 | 11.084 | 2.761 | 33.963 | 0.847 | 6950 |
| EN2002a | Retrieval top 5 | 8192 | 4280 | 9.915 | 1.73 | 2.187 | 13.846 | 1.0 | 6564 |
| ES2004a | Long context | 8192 | 7000 | 2.436 | 2.822 | 0.805 | 6.084 | 1.0 | 6564 |
| ES2004a | Retrieval top 5 | 8192 | 3316 | 2.425 | 1.352 | 0.897 | 4.687 | 1.0 | 6564 |
| IS1009a | Long context | 8192 | 6019 | 23.565 | 2.467 | 1.132 | 27.192 | 1.0 | 6566 |
| IS1009a | Retrieval top 5 | 8192 | 4147 | 32.29 | 1.708 | 1.09 | 35.108 | 1.0 | 6566 |
| TS3003a | Long context | 8192 | 7045 | 8.209 | 2.888 | 1.898 | 13.022 | 1.0 | 6566 |
| TS3003a | Retrieval top 5 | 8192 | 3540 | 2.409 | 1.441 | 0.98 | 4.843 | 1.0 | 6564 |

## 8. Files

`eval/questions/retrieval_dev.jsonl` (all questions), `public_questions.jsonl`, `own_questions.jsonl`, `public_alignment.json`; `eval/results/retrieval/` (all JSON, per-question results in `eval_results.json`); `audioqa/retrieval/` (code); `tests/test_retrieval*.py` (CPU tests).
