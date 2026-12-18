# Retrieval re-test on the 60-meeting library

Numbers come from runs on the laptop (RTX 4070 Laptop 8 GB, i7-13700HX, fans at max) in Dec 2026. M = measured. This file makes no choice: Aditya decides. Made by `eval/library_retrieval_report.py` from `eval/results/library/*.json` (run: `eval/library_retrieval.py` phases index, queries, eval).

## 0. Set-up (what the numbers mean)

- Library: 60 AMI meetings, 34.55 h (`eval/data/LIBRARY.md`). Transcripts = ASR + diarization output of the decided stack (`eval/results/transcripts_library/`), not the reference text. One SQLite file per configuration holds ALL 60 recordings; every search runs over the whole file.
- Decided design (docs/DECISIONS_V2.md): speaker-turn chunks of about 250 words with 2-turn overlap and a header (recording, time, speakers); harrier-oss-v1-0.6b; hybrid FTS5 BM25 + sqlite-vec dense, own RRF (k = 60, pool 50); Qwen3-Reranker-0.6B on the top 20. Library index of the decided design: 1678 chunks.
- Alternatives tested: BM25 only, dense only, hybrid without reranker, Qwen3-Embedding-0.6B instead of harrier, chunks of 500 words (`turn500_o2+hdr`), no header (`turn250_o2`). Whole-transcript mode does not apply at library scale (60 meetings, about 400 k words).
- Relevant chunk = chunk of a gold recording whose time range overlaps a gold span by at least 0.3 s (gold times = AMI reference time). Each search returns a ranked list of 20 chunks; R@k, MRR (first relevant in the top 10; 0 if none) and nDCG@10 use binary relevance (the ideal list is limited by the number of relevant chunks in the index). `R@600w` / `R@1200w` = a relevant chunk lies in the shortest ranked prefix that holds at least that many words (equal prompt size for all chunkers). `cov@5` = share of gold seconds inside the top-5 chunks.
- Several places: an own multi-place or cross-recording question lists 2-3 required evidence places; a place is covered when a retrieved chunk overlaps it. `all@10` = share of questions whose places are ALL covered by the top 10; `place@10` = mean share of places covered; `all@1200w` = all places covered inside the first 1,200 words. Public (QMSum, MISeD) gold spans are fragments of one topic: one place, covered by any hit.
- `rec@1` = the top-1 chunk is in a gold recording (unscoped mode only: it shows whether the right recording is found among 60).
- Modes: **unscoped** = search over all 60 recordings (as the task asks). **scoped** = the same search restricted to the gold recording(s) (the app lets the user pick recordings). Most questions do not name their meeting and the meetings are near duplicates (the same remote-control project), so an unscoped question can have a correct answer in several meetings; the unscoped numbers are then a lower bound. `self-contained` = the drafter set the flag for a distinctive detail in an own question (not verified).
- Refusal facts: top-1 score of each question (BM25 value, cosine similarity, RRF score, or reranker yes-probability). AUROC = chance that an answerable question has a higher top-1 score than an unanswerable one (0.5 = no separation).
- Latency = one question at a time: CPU question embedding (fp32, 12 torch threads) + search + reranker (GPU, fp16, 20 chunks, batch 4, max 1,536 tokens). Searches run in the warm process; the OS file cache is not cleared. Rerank time only counts chunks scored for the first time.
- The reranker prompt is cut at 1,536 tokens (the earlier test used 768). With 768, a 500-word chunk would lose the end of the prompt.

### Questions (`eval/questions/test_v1.jsonl`)

| Source | Type | Answerable | Unanswerable |
|---|---|---|---|
| misd | general | 166 | 9 |
| misd | specific | 274 | 106 |
| misd | yes_no | 88 | 76 |
| own | change_of_opinion | 20 | 0 |
| own | cross | 30 | 0 |
| own | cross_unanswerable | 0 | 10 |
| own | decision_reason | 20 | 0 |
| own | disagreement | 20 | 0 |
| own | multi_place | 30 | 0 |
| own | multi_turn | 40 | 0 |
| own | unanswerable | 0 | 40 |
| qmsum | specific | 288 | 0 |
| **total** | | 976 | 241 |

Public answerable questions aligned to AMI time: 804 of 816 (98.5 %); only aligned ones are scored. Own questions: AI-drafted, needs spot-check; every quote and span was checked by script against the AMI reference. Sample size: 976 answerable questions, so one standard error of a share near 0.6 is about 0.016; subsets are smaller (see n columns).

## 1. Main table: decided design vs alternatives

### 1.1 Whole library (unscoped), all answerable questions

| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 | rec@1 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 964 | 0.138 | 0.299 | 0.366 | 0.204 | 0.144 | 0.242 | 0.297 | 0.177 | 0.186 |
| Dense only (harrier) | 964 | 0.134 | 0.274 | 0.355 | 0.195 | 0.129 | 0.231 | 0.293 | 0.157 | 0.192 |
| Hybrid, no reranker | 964 | 0.152 | 0.322 | 0.406 | 0.228 | 0.159 | 0.270 | 0.338 | 0.191 | 0.212 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 964 | 0.188 | 0.379 | 0.453 | 0.266 | 0.187 | 0.309 | 0.384 | 0.237 | 0.239 |
| Qwen3 embedder, hybrid + reranker | 964 | 0.191 | 0.377 | 0.449 | 0.267 | 0.186 | 0.305 | 0.382 | 0.236 | 0.238 |
| Chunk 500, hybrid + reranker | 964 | 0.217 | 0.400 | 0.475 | 0.293 | 0.220 | 0.291 | 0.340 | 0.292 | 0.266 |
| No header, hybrid + reranker | 964 | 0.187 | 0.372 | 0.445 | 0.264 | 0.184 | 0.308 | 0.377 | 0.233 | 0.241 |

### 1.2 Scoped to the gold recording(s), all answerable questions

| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 |
|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 964 | 0.523 | 0.862 | 0.952 | 0.663 | 0.541 | 0.768 | 0.881 | 0.592 |
| Dense only (harrier) | 964 | 0.476 | 0.827 | 0.946 | 0.626 | 0.528 | 0.752 | 0.879 | 0.571 |
| Hybrid, no reranker | 964 | 0.543 | 0.871 | 0.960 | 0.680 | 0.561 | 0.787 | 0.895 | 0.614 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 964 | 0.590 | 0.906 | 0.969 | 0.721 | 0.597 | 0.831 | 0.922 | 0.653 |
| Qwen3 embedder, hybrid + reranker | 964 | 0.592 | 0.908 | 0.967 | 0.723 | 0.597 | 0.832 | 0.922 | 0.653 |
| Chunk 500, hybrid + reranker | 964 | 0.645 | 0.951 | 0.995 | 0.779 | 0.668 | 0.826 | 0.910 | 0.819 |
| No header, hybrid + reranker | 964 | 0.592 | 0.908 | 0.970 | 0.723 | 0.599 | 0.829 | 0.923 | 0.655 |

### 1.3 Whole library, own questions marked self-contained

| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 | rec@1 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 81 | 0.383 | 0.667 | 0.765 | 0.508 | 0.370 | 0.630 | 0.667 | 0.383 | 0.469 |
| Dense only (harrier) | 81 | 0.346 | 0.568 | 0.728 | 0.460 | 0.335 | 0.543 | 0.605 | 0.334 | 0.395 |
| Hybrid, no reranker | 81 | 0.383 | 0.741 | 0.852 | 0.535 | 0.402 | 0.667 | 0.778 | 0.431 | 0.469 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 81 | 0.494 | 0.827 | 0.914 | 0.609 | 0.459 | 0.691 | 0.827 | 0.511 | 0.605 |
| Qwen3 embedder, hybrid + reranker | 81 | 0.519 | 0.815 | 0.901 | 0.629 | 0.468 | 0.704 | 0.802 | 0.519 | 0.630 |
| Chunk 500, hybrid + reranker | 81 | 0.519 | 0.815 | 0.864 | 0.643 | 0.514 | 0.691 | 0.728 | 0.611 | 0.580 |
| No header, hybrid + reranker | 81 | 0.494 | 0.802 | 0.901 | 0.610 | 0.462 | 0.691 | 0.815 | 0.507 | 0.605 |

### 1.4 Whole library, own questions (all)

| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 | rec@1 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 160 | 0.281 | 0.512 | 0.619 | 0.383 | 0.282 | 0.450 | 0.500 | 0.296 | 0.356 |
| Dense only (harrier) | 160 | 0.281 | 0.469 | 0.619 | 0.376 | 0.260 | 0.438 | 0.512 | 0.245 | 0.350 |
| Hybrid, no reranker | 160 | 0.287 | 0.581 | 0.681 | 0.414 | 0.305 | 0.506 | 0.613 | 0.320 | 0.356 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 160 | 0.412 | 0.713 | 0.775 | 0.522 | 0.384 | 0.600 | 0.719 | 0.434 | 0.487 |
| Qwen3 embedder, hybrid + reranker | 160 | 0.438 | 0.713 | 0.775 | 0.539 | 0.391 | 0.594 | 0.706 | 0.434 | 0.512 |
| Chunk 500, hybrid + reranker | 160 | 0.419 | 0.725 | 0.787 | 0.546 | 0.439 | 0.575 | 0.656 | 0.519 | 0.475 |
| No header, hybrid + reranker | 160 | 0.425 | 0.694 | 0.775 | 0.529 | 0.391 | 0.606 | 0.713 | 0.425 | 0.506 |

### 1.5 Whole library, QMSum questions

| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 | rec@1 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 286 | 0.136 | 0.297 | 0.371 | 0.198 | 0.123 | 0.227 | 0.301 | 0.157 | 0.189 |
| Dense only (harrier) | 286 | 0.084 | 0.227 | 0.301 | 0.148 | 0.094 | 0.199 | 0.245 | 0.140 | 0.154 |
| Hybrid, no reranker | 286 | 0.129 | 0.290 | 0.381 | 0.203 | 0.132 | 0.238 | 0.318 | 0.168 | 0.206 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 286 | 0.143 | 0.336 | 0.430 | 0.227 | 0.151 | 0.273 | 0.343 | 0.203 | 0.210 |
| Qwen3 embedder, hybrid + reranker | 286 | 0.143 | 0.339 | 0.441 | 0.229 | 0.150 | 0.266 | 0.350 | 0.197 | 0.203 |
| Chunk 500, hybrid + reranker | 286 | 0.175 | 0.378 | 0.469 | 0.259 | 0.184 | 0.241 | 0.311 | 0.273 | 0.238 |
| No header, hybrid + reranker | 286 | 0.140 | 0.332 | 0.423 | 0.225 | 0.144 | 0.276 | 0.339 | 0.194 | 0.213 |

### 1.6 Whole library, MISeD questions

| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 | rec@1 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 518 | 0.095 | 0.234 | 0.286 | 0.153 | 0.112 | 0.185 | 0.232 | 0.151 | 0.131 |
| Dense only (harrier) | 518 | 0.116 | 0.239 | 0.303 | 0.166 | 0.107 | 0.185 | 0.251 | 0.139 | 0.164 |
| Hybrid, no reranker | 518 | 0.124 | 0.259 | 0.334 | 0.184 | 0.129 | 0.214 | 0.264 | 0.165 | 0.170 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 518 | 0.143 | 0.299 | 0.367 | 0.208 | 0.146 | 0.239 | 0.303 | 0.196 | 0.178 |
| Qwen3 embedder, hybrid + reranker | 518 | 0.141 | 0.293 | 0.353 | 0.205 | 0.142 | 0.237 | 0.299 | 0.196 | 0.172 |
| Chunk 500, hybrid + reranker | 518 | 0.178 | 0.313 | 0.382 | 0.235 | 0.172 | 0.232 | 0.259 | 0.232 | 0.216 |
| No header, hybrid + reranker | 518 | 0.139 | 0.295 | 0.355 | 0.204 | 0.143 | 0.234 | 0.293 | 0.196 | 0.174 |

### 1.7 Whole library, narrow gold (at most 60 s in total)

| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 | rec@1 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 302 | 0.129 | 0.328 | 0.391 | 0.207 | 0.169 | 0.248 | 0.318 | 0.239 | 0.202 |
| Dense only (harrier) | 302 | 0.149 | 0.301 | 0.394 | 0.219 | 0.167 | 0.265 | 0.328 | 0.200 | 0.225 |
| Hybrid, no reranker | 302 | 0.162 | 0.371 | 0.460 | 0.255 | 0.204 | 0.325 | 0.394 | 0.255 | 0.248 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 302 | 0.235 | 0.450 | 0.530 | 0.323 | 0.259 | 0.374 | 0.464 | 0.340 | 0.305 |
| Qwen3 embedder, hybrid + reranker | 302 | 0.248 | 0.450 | 0.523 | 0.331 | 0.259 | 0.364 | 0.457 | 0.347 | 0.318 |
| Chunk 500, hybrid + reranker | 302 | 0.245 | 0.470 | 0.533 | 0.334 | 0.285 | 0.334 | 0.381 | 0.390 | 0.308 |
| No header, hybrid + reranker | 302 | 0.235 | 0.450 | 0.517 | 0.320 | 0.254 | 0.371 | 0.457 | 0.339 | 0.311 |

### 1.8 Whole library, questions whose text occurs once in the set

Generic public questions (for example, a question about the main goal of the meeting) occur in many meetings; no search can know which meeting is meant. This table drops them.

| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 | rec@1 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 939 | 0.142 | 0.307 | 0.372 | 0.209 | 0.147 | 0.248 | 0.305 | 0.182 | 0.191 |
| Dense only (harrier) | 939 | 0.135 | 0.276 | 0.359 | 0.197 | 0.131 | 0.234 | 0.296 | 0.159 | 0.194 |
| Hybrid, no reranker | 939 | 0.157 | 0.326 | 0.411 | 0.232 | 0.162 | 0.275 | 0.343 | 0.194 | 0.216 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 939 | 0.191 | 0.386 | 0.461 | 0.271 | 0.191 | 0.315 | 0.391 | 0.242 | 0.243 |
| Qwen3 embedder, hybrid + reranker | 939 | 0.194 | 0.383 | 0.457 | 0.272 | 0.189 | 0.311 | 0.389 | 0.240 | 0.242 |
| Chunk 500, hybrid + reranker | 939 | 0.219 | 0.407 | 0.480 | 0.297 | 0.224 | 0.295 | 0.345 | 0.297 | 0.269 |
| No header, hybrid + reranker | 939 | 0.190 | 0.378 | 0.452 | 0.268 | 0.188 | 0.314 | 0.382 | 0.237 | 0.245 |

## 2. Questions that need several evidence places

### 2.1 Own questions with 2-3 places (multi-place, decision + reason, change of opinion, disagreement, cross), whole library

| Configuration | n | place@5 | place@10 | all@5 | all@10 | all@1200w | R@1 (any place) | MRR | cov@5 |
|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 120 | 0.281 | 0.369 | 0.100 | 0.192 | 0.108 | 0.242 | 0.344 | 0.249 |
| Dense only (harrier) | 120 | 0.239 | 0.340 | 0.067 | 0.133 | 0.067 | 0.267 | 0.352 | 0.212 |
| Hybrid, no reranker | 120 | 0.320 | 0.399 | 0.117 | 0.192 | 0.125 | 0.242 | 0.370 | 0.280 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 120 | 0.431 | 0.497 | 0.175 | 0.242 | 0.192 | 0.375 | 0.498 | 0.416 |
| Qwen3 embedder, hybrid + reranker | 120 | 0.434 | 0.492 | 0.183 | 0.225 | 0.192 | 0.400 | 0.512 | 0.415 |
| Chunk 500, hybrid + reranker | 120 | 0.455 | 0.542 | 0.225 | 0.325 | 0.150 | 0.392 | 0.519 | 0.461 |
| No header, hybrid + reranker | 120 | 0.427 | 0.503 | 0.183 | 0.258 | 0.200 | 0.392 | 0.507 | 0.408 |

### 2.2 Same questions, scoped to the gold recordings

| Configuration | n | place@5 | place@10 | all@5 | all@10 | all@1200w | R@1 (any place) | MRR | cov@5 |
|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 120 | 0.733 | 0.884 | 0.500 | 0.750 | 0.483 | 0.625 | 0.764 | 0.680 |
| Dense only (harrier) | 120 | 0.700 | 0.863 | 0.458 | 0.708 | 0.492 | 0.583 | 0.718 | 0.641 |
| Hybrid, no reranker | 120 | 0.753 | 0.901 | 0.525 | 0.775 | 0.567 | 0.692 | 0.798 | 0.705 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 120 | 0.806 | 0.926 | 0.592 | 0.825 | 0.642 | 0.800 | 0.877 | 0.758 |
| Qwen3 embedder, hybrid + reranker | 120 | 0.815 | 0.935 | 0.608 | 0.842 | 0.658 | 0.800 | 0.877 | 0.763 |
| Chunk 500, hybrid + reranker | 120 | 0.881 | 0.967 | 0.717 | 0.925 | 0.475 | 0.792 | 0.883 | 0.886 |
| No header, hybrid + reranker | 120 | 0.806 | 0.922 | 0.592 | 0.817 | 0.642 | 0.800 | 0.877 | 0.758 |

### 2.3 Decided design by question type (whole library | scoped)

| Type | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | all@10 | cov@5 | rec@1 | scoped R@1 | scoped MRR | scoped all@10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| misd/general | 161 | 0.056 | 0.149 | 0.186 | 0.096 | 0.058 | 0.186 | 0.079 | 0.068 | 0.453 | 0.632 | 0.950 |
| misd/specific | 269 | 0.190 | 0.349 | 0.420 | 0.260 | 0.179 | 0.420 | 0.227 | 0.234 | 0.580 | 0.710 | 0.963 |
| misd/yes_no | 88 | 0.159 | 0.420 | 0.534 | 0.254 | 0.205 | 0.534 | 0.313 | 0.205 | 0.591 | 0.712 | 0.966 |
| own/change_of_opinion | 20 | 0.300 | 0.450 | 0.550 | 0.363 | 0.264 | 0.200 | 0.223 | 0.350 | 0.650 | 0.808 | 0.900 |
| own/cross | 30 | 0.367 | 0.767 | 0.767 | 0.484 | 0.326 | 0.200 | 0.368 | 0.500 | 0.800 | 0.876 | 0.733 |
| own/decision_reason | 20 | 0.450 | 0.800 | 0.800 | 0.589 | 0.403 | 0.300 | 0.477 | 0.450 | 0.900 | 0.910 | 0.750 |
| own/disagreement | 20 | 0.550 | 0.900 | 0.900 | 0.671 | 0.508 | 0.500 | 0.681 | 0.700 | 0.800 | 0.871 | 0.900 |
| own/multi_place | 30 | 0.267 | 0.633 | 0.800 | 0.426 | 0.314 | 0.100 | 0.377 | 0.333 | 0.833 | 0.907 | 0.867 |
| own/multi_turn | 40 | 0.525 | 0.725 | 0.800 | 0.594 | 0.470 | 0.800 | 0.487 | 0.575 | 0.800 | 0.870 | 1.000 |
| qmsum/specific | 286 | 0.143 | 0.336 | 0.430 | 0.227 | 0.151 | 0.430 | 0.203 | 0.210 | 0.559 | 0.699 | 0.972 |

## 3. All configurations (whole library, all answerable questions)

### 3.1 Unscoped

| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 | rec@1 |
|---|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 964 | 0.138 | 0.299 | 0.366 | 0.204 | 0.144 | 0.242 | 0.297 | 0.177 | 0.186 |
| Dense only (harrier) | 964 | 0.134 | 0.274 | 0.355 | 0.195 | 0.129 | 0.231 | 0.293 | 0.157 | 0.192 |
| Hybrid, no reranker | 964 | 0.152 | 0.322 | 0.406 | 0.228 | 0.159 | 0.270 | 0.338 | 0.191 | 0.212 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 964 | 0.188 | 0.379 | 0.453 | 0.266 | 0.187 | 0.309 | 0.384 | 0.237 | 0.239 |
| Qwen3 embedder, dense | 964 | 0.132 | 0.257 | 0.338 | 0.189 | 0.124 | 0.224 | 0.269 | 0.148 | 0.183 |
| Qwen3 embedder, hybrid | 964 | 0.147 | 0.327 | 0.398 | 0.220 | 0.154 | 0.247 | 0.337 | 0.197 | 0.207 |
| Qwen3 embedder, hybrid + reranker | 964 | 0.191 | 0.377 | 0.449 | 0.267 | 0.186 | 0.305 | 0.382 | 0.236 | 0.238 |
| Chunk 500, BM25 | 964 | 0.145 | 0.308 | 0.400 | 0.216 | 0.168 | 0.201 | 0.255 | 0.220 | 0.192 |
| Chunk 500, dense | 964 | 0.123 | 0.296 | 0.379 | 0.196 | 0.147 | 0.196 | 0.246 | 0.203 | 0.165 |
| Chunk 500, hybrid | 964 | 0.148 | 0.345 | 0.432 | 0.231 | 0.180 | 0.227 | 0.271 | 0.241 | 0.192 |
| Chunk 500, hybrid + reranker | 964 | 0.217 | 0.400 | 0.475 | 0.293 | 0.220 | 0.291 | 0.340 | 0.292 | 0.266 |
| No header, BM25 | 964 | 0.140 | 0.297 | 0.367 | 0.206 | 0.145 | 0.243 | 0.298 | 0.177 | 0.189 |
| No header, dense | 964 | 0.129 | 0.251 | 0.323 | 0.180 | 0.113 | 0.193 | 0.256 | 0.141 | 0.180 |
| No header, hybrid | 964 | 0.135 | 0.300 | 0.393 | 0.209 | 0.147 | 0.238 | 0.320 | 0.178 | 0.191 |
| No header, hybrid + reranker | 964 | 0.187 | 0.372 | 0.445 | 0.264 | 0.184 | 0.308 | 0.377 | 0.233 | 0.241 |

### 3.2 Scoped

| Configuration | n | R@1 | R@5 | R@10 | MRR | nDCG@10 | R@600w | R@1200w | cov@5 |
|---|---|---|---|---|---|---|---|---|---|
| BM25 only | 964 | 0.523 | 0.862 | 0.952 | 0.663 | 0.541 | 0.768 | 0.881 | 0.592 |
| Dense only (harrier) | 964 | 0.476 | 0.827 | 0.946 | 0.626 | 0.528 | 0.752 | 0.879 | 0.571 |
| Hybrid, no reranker | 964 | 0.543 | 0.871 | 0.960 | 0.680 | 0.561 | 0.787 | 0.895 | 0.614 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 964 | 0.590 | 0.906 | 0.969 | 0.721 | 0.597 | 0.831 | 0.922 | 0.653 |
| Qwen3 embedder, dense | 964 | 0.497 | 0.861 | 0.959 | 0.646 | 0.537 | 0.753 | 0.899 | 0.591 |
| Qwen3 embedder, hybrid | 964 | 0.531 | 0.877 | 0.964 | 0.676 | 0.562 | 0.789 | 0.897 | 0.616 |
| Qwen3 embedder, hybrid + reranker | 964 | 0.592 | 0.908 | 0.967 | 0.723 | 0.597 | 0.832 | 0.922 | 0.653 |
| Chunk 500, BM25 | 964 | 0.586 | 0.933 | 0.976 | 0.728 | 0.621 | 0.750 | 0.856 | 0.777 |
| Chunk 500, dense | 964 | 0.532 | 0.940 | 0.992 | 0.698 | 0.620 | 0.737 | 0.873 | 0.781 |
| Chunk 500, hybrid | 964 | 0.590 | 0.941 | 0.995 | 0.740 | 0.647 | 0.777 | 0.884 | 0.798 |
| Chunk 500, hybrid + reranker | 964 | 0.645 | 0.951 | 0.995 | 0.779 | 0.668 | 0.826 | 0.910 | 0.819 |
| No header, BM25 | 964 | 0.525 | 0.862 | 0.952 | 0.664 | 0.542 | 0.768 | 0.883 | 0.590 |
| No header, dense | 964 | 0.481 | 0.854 | 0.962 | 0.638 | 0.540 | 0.748 | 0.871 | 0.590 |
| No header, hybrid | 964 | 0.532 | 0.870 | 0.965 | 0.678 | 0.562 | 0.788 | 0.894 | 0.617 |
| No header, hybrid + reranker | 964 | 0.592 | 0.908 | 0.970 | 0.723 | 0.599 | 0.829 | 0.923 | 0.655 |

## 4. Paired differences: decided design minus alternative (bootstrap, 2,000 resamples of questions, 95 % interval)

A difference counts as reliable when the interval does not contain 0. Positive = the decided design is better.

| Alternative | Mode | Metric | Decided | Alternative | Difference | 95 % interval | Reading |
|---|---|---|---|---|---|---|---|
| BM25 only | unscoped | R@1 | 0.188 | 0.138 | +0.050 | [+0.025, +0.074] | decided better |
| BM25 only | unscoped | MRR | 0.266 | 0.204 | +0.062 | [+0.043, +0.081] | decided better |
| BM25 only | unscoped | nDCG@10 | 0.187 | 0.144 | +0.043 | [+0.032, +0.055] | decided better |
| BM25 only | unscoped | R@10 | 0.453 | 0.366 | +0.087 | [+0.063, +0.114] | decided better |
| BM25 only | scoped | R@1 | 0.590 | 0.523 | +0.067 | [+0.034, +0.100] | decided better |
| BM25 only | scoped | MRR | 0.721 | 0.663 | +0.058 | [+0.037, +0.080] | decided better |
| BM25 only | scoped | nDCG@10 | 0.597 | 0.541 | +0.057 | [+0.044, +0.069] | decided better |
| BM25 only | scoped | R@10 | 0.969 | 0.952 | +0.017 | [+0.003, +0.030] | decided better |
| Dense only (harrier) | unscoped | R@1 | 0.188 | 0.134 | +0.054 | [+0.028, +0.078] | decided better |
| Dense only (harrier) | unscoped | MRR | 0.266 | 0.195 | +0.071 | [+0.051, +0.091] | decided better |
| Dense only (harrier) | unscoped | nDCG@10 | 0.187 | 0.129 | +0.058 | [+0.047, +0.071] | decided better |
| Dense only (harrier) | unscoped | R@10 | 0.453 | 0.355 | +0.099 | [+0.075, +0.123] | decided better |
| Dense only (harrier) | scoped | R@1 | 0.590 | 0.476 | +0.114 | [+0.080, +0.148] | decided better |
| Dense only (harrier) | scoped | MRR | 0.721 | 0.626 | +0.096 | [+0.076, +0.117] | decided better |
| Dense only (harrier) | scoped | nDCG@10 | 0.597 | 0.528 | +0.070 | [+0.058, +0.081] | decided better |
| Dense only (harrier) | scoped | R@10 | 0.969 | 0.946 | +0.023 | [+0.009, +0.036] | decided better |
| Hybrid, no reranker | unscoped | R@1 | 0.188 | 0.152 | +0.035 | [+0.011, +0.059] | decided better |
| Hybrid, no reranker | unscoped | MRR | 0.266 | 0.228 | +0.038 | [+0.022, +0.056] | decided better |
| Hybrid, no reranker | unscoped | nDCG@10 | 0.187 | 0.159 | +0.028 | [+0.019, +0.038] | decided better |
| Hybrid, no reranker | unscoped | R@10 | 0.453 | 0.406 | +0.048 | [+0.029, +0.065] | decided better |
| Hybrid, no reranker | scoped | R@1 | 0.590 | 0.543 | +0.048 | [+0.019, +0.077] | decided better |
| Hybrid, no reranker | scoped | MRR | 0.721 | 0.680 | +0.041 | [+0.022, +0.061] | decided better |
| Hybrid, no reranker | scoped | nDCG@10 | 0.597 | 0.561 | +0.037 | [+0.026, +0.048] | decided better |
| Hybrid, no reranker | scoped | R@10 | 0.969 | 0.960 | +0.009 | [-0.001, +0.020] | no reliable difference |
| Qwen3 embedder, hybrid + reranker | unscoped | R@1 | 0.188 | 0.191 | -0.003 | [-0.010, +0.004] | no reliable difference |
| Qwen3 embedder, hybrid + reranker | unscoped | MRR | 0.266 | 0.267 | -0.001 | [-0.008, +0.005] | no reliable difference |
| Qwen3 embedder, hybrid + reranker | unscoped | nDCG@10 | 0.187 | 0.186 | +0.002 | [-0.003, +0.007] | no reliable difference |
| Qwen3 embedder, hybrid + reranker | unscoped | R@10 | 0.453 | 0.449 | +0.004 | [-0.010, +0.020] | no reliable difference |
| Qwen3 embedder, hybrid + reranker | scoped | R@1 | 0.590 | 0.592 | -0.002 | [-0.005, +0.000] | no reliable difference |
| Qwen3 embedder, hybrid + reranker | scoped | MRR | 0.721 | 0.723 | -0.001 | [-0.003, +0.000] | no reliable difference |
| Qwen3 embedder, hybrid + reranker | scoped | nDCG@10 | 0.597 | 0.597 | +0.000 | [-0.002, +0.002] | no reliable difference |
| Qwen3 embedder, hybrid + reranker | scoped | R@10 | 0.969 | 0.967 | +0.002 | [-0.001, +0.006] | no reliable difference |
| Chunk 500, hybrid + reranker | unscoped | R@1 | 0.188 | 0.217 | -0.029 | [-0.053, -0.005] | ALTERNATIVE better |
| Chunk 500, hybrid + reranker | unscoped | MRR | 0.266 | 0.293 | -0.028 | [-0.047, -0.008] | ALTERNATIVE better |
| Chunk 500, hybrid + reranker | unscoped | nDCG@10 | 0.187 | 0.220 | -0.033 | [-0.045, -0.021] | ALTERNATIVE better |
| Chunk 500, hybrid + reranker | unscoped | R@10 | 0.453 | 0.475 | -0.022 | [-0.047, +0.003] | no reliable difference |
| Chunk 500, hybrid + reranker | scoped | R@1 | 0.590 | 0.645 | -0.055 | [-0.083, -0.028] | ALTERNATIVE better |
| Chunk 500, hybrid + reranker | scoped | MRR | 0.721 | 0.779 | -0.057 | [-0.076, -0.038] | ALTERNATIVE better |
| Chunk 500, hybrid + reranker | scoped | nDCG@10 | 0.597 | 0.668 | -0.071 | [-0.084, -0.058] | ALTERNATIVE better |
| Chunk 500, hybrid + reranker | scoped | R@10 | 0.969 | 0.995 | -0.026 | [-0.037, -0.016] | ALTERNATIVE better |
| No header, hybrid + reranker | unscoped | R@1 | 0.188 | 0.187 | +0.001 | [-0.006, +0.008] | no reliable difference |
| No header, hybrid + reranker | unscoped | MRR | 0.266 | 0.264 | +0.002 | [-0.004, +0.008] | no reliable difference |
| No header, hybrid + reranker | unscoped | nDCG@10 | 0.187 | 0.184 | +0.003 | [-0.002, +0.007] | no reliable difference |
| No header, hybrid + reranker | unscoped | R@10 | 0.453 | 0.445 | +0.008 | [-0.004, +0.021] | no reliable difference |
| No header, hybrid + reranker | scoped | R@1 | 0.590 | 0.592 | -0.002 | [-0.005, +0.000] | no reliable difference |
| No header, hybrid + reranker | scoped | MRR | 0.721 | 0.723 | -0.001 | [-0.003, +0.000] | no reliable difference |
| No header, hybrid + reranker | scoped | nDCG@10 | 0.597 | 0.599 | -0.001 | [-0.003, +0.000] | no reliable difference |
| No header, hybrid + reranker | scoped | R@10 | 0.969 | 0.970 | -0.001 | [-0.003, +0.000] | no reliable difference |

### Flags: alternatives that are reliably better than the decided design on a metric above

- Chunk 500, hybrid + reranker (unscoped): R@1 0.217 vs decided 0.188, difference -0.029 [-0.053, -0.005]
- Chunk 500, hybrid + reranker (unscoped): MRR 0.293 vs decided 0.266, difference -0.028 [-0.047, -0.008]
- Chunk 500, hybrid + reranker (unscoped): nDCG@10 0.220 vs decided 0.187, difference -0.033 [-0.045, -0.021]
- Chunk 500, hybrid + reranker (scoped): R@1 0.645 vs decided 0.590, difference -0.055 [-0.083, -0.028]
- Chunk 500, hybrid + reranker (scoped): MRR 0.779 vs decided 0.721, difference -0.057 [-0.076, -0.038]
- Chunk 500, hybrid + reranker (scoped): nDCG@10 0.668 vs decided 0.597, difference -0.071 [-0.084, -0.058]
- Chunk 500, hybrid + reranker (scoped): R@10 0.995 vs decided 0.969, difference -0.026 [-0.037, -0.016]

## 5. Refusal: can the top-1 score separate answerable from unanswerable questions? (AUROC)

Unanswerable questions: own (checked absent from all 60 transcripts by script) and MISeD (annotator-marked unanswerable for their own meeting; in the unscoped mode a similar meeting may answer them, so unscoped public AUROC is a lower bound). Own cross-recording unanswerable questions are searched unscoped in both modes.

| Configuration | Mode | Score | AUROC all | AUROC own only | AUROC public only | mean top-1 answerable | mean top-1 unanswerable |
|---|---|---|---|---|---|---|---|
| BM25 only | unscoped | top-1 BM25 | 0.521 | 0.792 | 0.464 | 13.5727 | 12.8466 |
| BM25 only | scoped | top-1 BM25 | 0.558 | 0.767 | 0.517 | 9.9939 | 8.6480 |
| Dense only (harrier) | unscoped | top-1 cosine | 0.553 | 0.838 | 0.489 | 0.6817 | 0.6736 |
| Dense only (harrier) | scoped | top-1 cosine | 0.580 | 0.811 | 0.530 | 0.6442 | 0.6306 |
| Hybrid, no reranker | unscoped | top-1 RRF | 0.516 | 0.578 | 0.502 | 0.0311 | 0.0312 |
| Hybrid, no reranker | unscoped | dense component | 0.552 | 0.799 | 0.497 | 0.6646 | 0.6582 |
| Hybrid, no reranker | unscoped | BM25 component | 0.538 | 0.775 | 0.485 | 11.8948 | 11.0089 |
| Hybrid, no reranker | scoped | top-1 RRF | 0.516 | 0.532 | 0.513 | 0.0324 | 0.0323 |
| Hybrid, no reranker | scoped | dense component | 0.577 | 0.796 | 0.530 | 0.6357 | 0.6212 |
| Hybrid, no reranker | scoped | BM25 component | 0.544 | 0.761 | 0.502 | 9.1345 | 7.9765 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | unscoped | top-1 reranker | 0.598 | 0.847 | 0.536 | 0.9291 | 0.8508 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | scoped | top-1 reranker | 0.665 | 0.894 | 0.605 | 0.7811 | 0.5840 |
| Qwen3 embedder, hybrid + reranker | unscoped | top-1 reranker | 0.600 | 0.854 | 0.538 | 0.9293 | 0.8566 |
| Qwen3 embedder, hybrid + reranker | scoped | top-1 reranker | 0.665 | 0.895 | 0.606 | 0.7813 | 0.5840 |
| Chunk 500, hybrid + reranker | unscoped | top-1 reranker | 0.584 | 0.847 | 0.521 | 0.8976 | 0.8067 |
| Chunk 500, hybrid + reranker | scoped | top-1 reranker | 0.651 | 0.879 | 0.594 | 0.7429 | 0.5524 |
| No header, hybrid + reranker | unscoped | top-1 reranker | 0.597 | 0.846 | 0.536 | 0.9283 | 0.8521 |
| No header, hybrid + reranker | scoped | top-1 reranker | 0.665 | 0.895 | 0.606 | 0.7810 | 0.5835 |

## 6. Latency per question (whole library, one question at a time)

| Configuration | Question embedding p50 / p95 ms (CPU) | Search p50 / p95 ms | Rerank p50 / p95 ms (20 chunks, GPU) | Total p50 / p95 ms |
|---|---|---|---|---|
| BM25 only | - | 1.4 / 2.2 | - | 1 / 2 |
| Dense only (harrier) | 141 / 190 | 28.3 / 30.1 | - | 170 / 219 |
| Hybrid, no reranker | 141 / 190 | 31.7 / 33.2 | - | 173 / 223 |
| **Decided**: hybrid + Qwen3-Reranker top 20 | 141 / 190 | 33.1 / 34.9 | 599 / 1009 | 784 / 1185 |
| Qwen3 embedder, hybrid + reranker | 163 / 218 | 35.3 / 36.9 | 618 / 1059 | 827 / 1257 |
| Chunk 500, hybrid + reranker | 141 / 190 | 35.1 / 36.8 | 1116 / 1302 | 1296 / 1491 |
| No header, hybrid + reranker | 141 / 190 | 33.4 / 35.0 | 663 / 1123 | 844 / 1308 |

Total = embedding + search + rerank, per question (n = 1217 questions). Question embedding times come from `query_latency_<embedder>.json` (own CPU run, 1 question at a time).

## 7. Index time and size (library, all 60 recordings, GPU embedding)

| Embedder | Chunker | Chunks | Mean words | Embed s | Index total s | SQLite MB |
|---|---|---|---|---|---|---|
| harrier-0.6b | turn250_o2 | 1678 | 207.7 | 103.51 | 104.45 | 261.4 |
| harrier-0.6b | turn250_o2+hdr | 1678 | 207.7 | 44.67 | 45.92 | 261.5 |
| harrier-0.6b | turn500_o2+hdr | 748 | 437.7 | 41.88 | 43.45 | 260.3 |
| qwen3-emb-0.6b | turn250_o2+hdr | 1678 | 207.7 | 41.02 | 42.61 | 261.5 |

harrier-0.6b: model load 2.59 s, peak GPU memory 2142 MiB (nvidia-smi, whole GPU; base 35), torch peak allocated 1601.6 MiB.

qwen3-emb-0.6b: model load 5.02 s, peak GPU memory 4488 MiB (nvidia-smi, whole GPU; base 35), torch peak allocated 3361.1 MiB.

Reranker: load 2.64 s; peak GPU memory in the eval job 7836 MiB (base 35). The eval job paused 380 s for the CPU temperature rule.

Question embedding on CPU, harrier-0.6b: p50 141.2 ms, p95 189.9 ms (n = 1217, 12 threads, fp32).

Question embedding on CPU, qwen3-emb-0.6b: p50 163.0 ms, p95 217.8 ms (n = 1217, 12 threads, fp32).

