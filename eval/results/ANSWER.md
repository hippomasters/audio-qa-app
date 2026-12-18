# Stage 4: answer model, top-k and refusal rule (2026-12-16)

## Test set (read this first)
- Questions judged: the **audited dev set**, 119 of the 147 dev questions. It holds 80 public items (20 QMSum, 60 MISeD) and 39 own items that the audit **kept**. 91 questions have an answer and 28 have no answer.
- 28 own dev items were left out: 24 disputed, 3 fixed (the gold text changed after generation), 1 removed. Source: `eval/questions/audit/decisions.json`.
- Generation ran earlier on all 147 questions; only the 119 are scored.
- Pipeline: hybrid search (harrier-0.6b, turn500_o2+hdr chunks) then the Qwen3-Reranker, top 20 pool, then the answer model reads the top-k passages and returns JSON (answer, citations, answerable flag). One question at a time on the laptop RTX 4070 (Ollama), context 8,192.
- Judge: GPT-6.3 Astra (`openai-codex`, reasoning medium), 2 calls, 109 questions with at least one answer, 576 answers. Each call had every question once with its gold answer and shared passages once, and the answers of all 6 configurations side by side (codes A to F).

## Main table
### Quality
| Model | k | Correct (0-1) | Fully correct | Faithful | Cite prec. | Cite recall | Refusal prec. | Refusal recall | Valid JSON |
|---|---|---|---|---|---|---|---|---|---|
| gemma3_12b | 5 | 0.390 | 0.154 | 0.552 | 0.654 | 0.784 | 0.385 | 0.536 | 0.781 |
| llama3.1_8b | 5 | 0.451 | 0.121 | 0.615 | 0.733 | 0.758 | 1.000 | 0.464 | 1.000 |
| ministral-3_8b | 5 | 0.549 | 0.220 | 0.315 | 0.708 | 0.901 | 0.905 | 0.679 | 1.000 |
| qwen3.5_9b | 3 | 0.500 | 0.231 | 0.639 | 0.747 | 0.779 | 0.704 | 0.679 | 1.000 |
| qwen3.5_9b | 5 | 0.555 | 0.242 | 0.756 | 0.756 | 0.854 | 0.947 | 0.643 | 1.000 |
| qwen3.5_9b | 8 | 0.549 | 0.231 | 0.567 | 0.747 | 0.876 | 0.947 | 0.643 | 1.000 |

### Latency (seconds, one question at a time) and memory
| Model | k | Prompt tok. p50 | TTFT p50 | TTFT p95 | Generate p50 | Generate p95 | To first token p50 | Total p50 | Total p95 | Peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| gemma3_12b | 5 | 3429 | 4.322 | 8.577 | 10.952 | 44.356 | 5.114 | 11.692 | 45.298 | 6904 |
| llama3.1_8b | 5 | 3320 | 1.408 | 1.603 | 2.382 | 4.095 | 2.144 | 3.195 | 4.881 | 5754 |
| ministral-3_8b | 5 | 3343 | 1.672 | 1.867 | 4.592 | 10.931 | 2.385 | 5.287 | 11.351 | 6778 |
| qwen3.5_9b | 3 | 2149 | 1.005 | 1.183 | 2.821 | 5.506 | 1.743 | 3.518 | 6.242 | 6566 |
| qwen3.5_9b | 5 | 3363 | 1.524 | 1.795 | 3.410 | 5.983 | 2.257 | 4.169 | 6.753 | 6566 |
| qwen3.5_9b | 8 | 4907 | 2.192 | 2.557 | 4.221 | 6.888 | 2.978 | 4.939 | 7.739 | 6566 |

embed_s: p50 0.146  p95 0.200

search_s: p50 0.003  p95 0.008

rerank_s: p50 0.608  p95 1.080
reranker load s 5.090926887999558 peak MiB 7846

### Judge by question type (correct 0-1, flag-only)
| Model | k | change_of_opinion | cross | decision_reason | disagreement | general | multi_place | multi_turn | specific | yes_no |
|---|---|---|---|---|---|---|---|---|---|---|
| gemma3_12b | 5 | 0.167 | 0.833 | 0.500 | 0.000 | 0.350 | 0.583 | 0.375 | 0.326 | 0.500 |
| llama3.1_8b | 5 | 0.500 | 0.333 | 0.700 | 0.000 | 0.550 | 0.500 | 0.375 | 0.442 | 0.375 |
| ministral-3_8b | 5 | 0.500 | 0.667 | 0.700 | 0.000 | 0.600 | 0.583 | 0.500 | 0.523 | 0.583 |
| qwen3.5_9b | 3 | 0.333 | 0.667 | 0.600 | 0.500 | 0.550 | 0.750 | 0.500 | 0.453 | 0.458 |
| qwen3.5_9b | 5 | 0.500 | 0.667 | 0.600 | 0.500 | 0.650 | 0.667 | 0.500 | 0.523 | 0.542 |
| qwen3.5_9b | 8 | 0.500 | 0.667 | 0.500 | 0.500 | 0.750 | 0.583 | 0.500 | 0.512 | 0.542 |

### Refusal rule: flag only vs flag + floor (half B; floor chosen on half A)
| Model | k | Floor | Rule | Refusal prec. | Refusal recall | Wrong refusals (B) | Decision acc. (B) | Correct 0-1 (B) |
|---|---|---|---|---|---|---|---|---|
| gemma3_12b | 5 | - | flag | 0.412 | 0.538 | 10 | 0.709 | 0.405 |
| gemma3_12b | 5 | 0.00 | flag+floor | 0.412 | 0.538 | 10 | 0.709 | 0.405 |
| llama3.1_8b | 5 | - | flag | 1.000 | 0.385 | 0 | 0.855 | 0.476 |
| llama3.1_8b | 5 | 0.00 | flag+floor | 1.000 | 0.385 | 0 | 0.855 | 0.476 |
| ministral-3_8b | 5 | - | flag | 0.889 | 0.615 | 1 | 0.891 | 0.548 |
| ministral-3_8b | 5 | 0.00 | flag+floor | 0.889 | 0.615 | 1 | 0.891 | 0.548 |
| qwen3.5_9b | 3 | - | flag | 0.750 | 0.692 | 3 | 0.873 | 0.476 |
| qwen3.5_9b | 3 | 0.00 | flag+floor | 0.750 | 0.692 | 3 | 0.873 | 0.476 |
| qwen3.5_9b | 5 | - | flag | 1.000 | 0.692 | 0 | 0.927 | 0.512 |
| qwen3.5_9b | 5 | 0.00 | flag+floor | 1.000 | 0.692 | 0 | 0.927 | 0.512 |
| qwen3.5_9b | 8 | - | flag | 0.900 | 0.692 | 1 | 0.909 | 0.512 |
| qwen3.5_9b | 8 | 0.00 | flag+floor | 0.900 | 0.692 | 1 | 0.909 | 0.512 |

### Fixed floor sweep, qwen3.5:9b k=5, all 119 questions; AUROC of top-1 reranker score: 0.681
| Floor | Refusal prec. | Refusal recall | Wrong refusals | Decision acc. | Correct 0-1 |
|---|---|---|---|---|---|
| none (flag only) | 0.947 | 0.643 | 1 | 0.908 | 0.555 |
| 0.05 | 0.720 | 0.643 | 7 | 0.857 | 0.522 |
| 0.1 | 0.621 | 0.643 | 11 | 0.824 | 0.500 |
| 0.2 | 0.562 | 0.643 | 14 | 0.798 | 0.478 |
| 0.3 | 0.529 | 0.643 | 16 | 0.782 | 0.473 |
| 0.4 | 0.514 | 0.643 | 17 | 0.773 | 0.462 |
| 0.5 | 0.500 | 0.679 | 19 | 0.765 | 0.451 |
| 0.6 | 0.475 | 0.679 | 21 | 0.748 | 0.445 |
| 0.7 | 0.455 | 0.714 | 24 | 0.731 | 0.423 |

judge calls (ok): 2 approx input tokens 294137 approx output tokens 2673


Notes: "Correct (0-1)" is the mean judge score divided by 2 over all answerable questions; a refused answerable question counts 0. "Faithful" is the share of answered, judged answers whose claims are all in the cited passages. Citation precision and recall come from the script (time overlap with the gold evidence places), not from the judge. "Refusal" means that the system says "no answer"; positive class = refuses.

## Extra view: only the answers that the system gave, and the refusal decision
| Model | k | Correct given answered (0-1) | Correct or partly (share of answerable) | Refusal OK on unanswerable (judge) | Wrong refusals (of 91) | Answer/refuse decision accuracy |
|---|---|---|---|---|---|---|
| gemma3_12b | 5 | 0.530 | 0.626 | 0.607 | 24 | 0.689 |
| llama3.1_8b | 5 | 0.451 | 0.780 | 0.500 | 0 | 0.874 |
| ministral-3_8b | 5 | 0.562 | 0.879 | 0.714 | 2 | 0.908 |
| qwen3.5_9b | 3 | 0.548 | 0.769 | 0.750 | 8 | 0.857 |
| qwen3.5_9b | 5 | 0.561 | 0.868 | 0.714 | 1 | 0.908 |
| qwen3.5_9b | 8 | 0.556 | 0.868 | 0.679 | 1 | 0.908 |

## Paired differences (correctness 0-2 scale, qwen3.5:9b k=5 minus other, same questions both answered; mean and standard error)
| Other | n | Difference | SE |
|---|---|---|---|
| qwen3.5:9b k=3 | 83 | +0.036 | 0.044 |
| qwen3.5:9b k=8 | 89 | +0.011 | 0.041 |
| ministral-3:8b k=5 | 88 | 0.000 | 0.051 |
| llama3.1:8b k=5 | 90 | +0.211 | 0.075 |
| gemma3:12b k=5 | 66 | +0.076 | 0.082 |

## Recommendation (Aditya decides)
**Answer model qwen3.5:9b, top-k 5, refusal rule "flag only" (no reranker floor).**
Reasons:
1. Quality: its correctness (0.555) is the highest, but it is tied with qwen k=8 (0.549) and ministral-3:8b (0.549); the differences are below one standard error. It is clearly better than llama3.1:8b (+0.21, about 2.8 SE).
2. Faithfulness: 0.756, the best. Qwen k=8 gets 0.567 and ministral 0.315, so more passages or this other model produce more claims that the cited text does not hold.
3. Refusal: precision 0.947, 1 wrong refusal of 91 answerable questions, decision accuracy 0.908 (tied best with ministral and k=8).
4. Speed and memory: p50 total (embed + search + rerank + generate) 4.2 s, p95 6.8 s; time to first token p50 2.3 s; peak VRAM 6,566 MiB (fits the 8 GB GPU). k=3 saves about 0.65 s but loses 0.055 correctness and 0.12 faithfulness. gemma3:12b is slow (p95 45 s) and 22 % of its outputs are invalid JSON.
5. Floor: a reranker floor does not help. The floor chosen on half A is 0.0 for every configuration. A fixed floor of 0.05 or more raises wrong refusals (1 to 7 or more) and lowers decision accuracy and correctness (floor sweep above). The AUROC of the top-1 reranker score for "answerable" is only 0.68.

## Open choices for Aditya
- Model: qwen3.5:9b (best faithfulness, fastest of the strong group) or ministral-3:8b (same correctness, best citation recall 0.90, but low faithfulness 0.32 and longer answers, p95 11 s).
- Top-k: 5 (recommended) or 3 (faster, weaker) or 8 (more recall, lower faithfulness).
- Refusal: flag only (recommended) or add a stricter rule. Refusal recall is only 0.64 at best: the system still answers about 1 in 3 unanswerable questions.
- Whether to also judge the 101 disputed own items after you decide them.

## Limits
- Small sets: 91 answerable and 28 unanswerable questions. One extra or missing refusal moves refusal recall by 3.6 points. Differences below about 0.05 in correctness are noise.
- One judge (GPT-6.3 Astra). It is not checked against a human. It saw all six answers to a question together, which can bias scores. Faithfulness is judged only against the cited passages.
- One run per configuration; no repeats. Latency is for one question at a time on one laptop; the first-token time comes from the Ollama stream.
- 80 of 119 questions are QMSum and MISeD; their gold answers are not audited. The 39 own items are the ones both audit reviewers accepted (the audit itself had low agreement, kappa 0.15; see `eval/questions/AUDIT.md`), so this subset is the easier part of the own questions.
- The floor was chosen on half A and tested on half B (about 60 questions each).
- Not tested: other models, the Gemma 4 family, bigger context, and prompts other than the one in `audioqa/answer.py`.

## Cost
- GPT calls in this pass: 3 (1 for the audit of the last 26 questions, 2 for judging). Judge calls: about 294 k input tokens (estimate: characters / 4) and about 2.7 k output tokens. The audit batch call: about 128 k input tokens.
- Earlier unrun judge batches (one call per configuration, rate limited) are in `eval/results/answer/judge/old_unrun/`. They were replaced by `eval/answer_judge_dedup.py`, which sends shared text once.
- No paid service. No laptop GPU job in this pass (generation was done before).
