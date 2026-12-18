# Question audit: final report (2026-12-16)

**Status: complete.** `eval/questions/test_v2.jsonl` is built (1200 rows).

## Result
Two reviewers audited all 210 own questions. QMSum and MISeD items (1,007) are only flagged (`audit="public_not_audited"`). They are never edited.

| Decision | Items |
|---|---|
| Kept (both accept) | 74 |
| Fixed (both not accept; a fix passes the script check) | 18 |
| Removed | 17 |
| Disputed (one accepts, one does not) | 101 |
| Total own | 210 |

The 17 removed items are not in `test_v2.jsonl`. Disputed items stay in the file with `audit="disputed"`. The full list, with both reasons for each item, is in `eval/questions/audit/disputed.md`. Aditya decides these 101 items.

| Type | Kept | Fixed | Removed | Disputed | Total |
|---|---|---|---|---|---|
| change_of_opinion | 5 | 1 | 1 | 13 | 20 |
| cross | 3 | 4 | 5 | 18 | 30 |
| cross_unanswerable | 7 | 0 | 1 | 2 | 10 |
| decision_reason | 9 | 0 | 1 | 10 | 20 |
| disagreement | 3 | 0 | 2 | 15 | 20 |
| multi_place | 6 | 6 | 1 | 17 | 30 |
| multi_turn | 8 | 7 | 6 | 19 | 40 |
| unanswerable | 33 | 0 | 0 | 7 | 40 |

Raw verdict pairs (R1 / R2): accept-accept 74, fixable-accept 94, accept-fixable 6, accept-reject 1, fixable-fixable 29, fixable-reject 6. R1 accepted 81 items. R2 accepted 168 items. R2 is much more lenient than R1.
Fix rule: a fix is used only if the existing script `build_test_questions.check_item` accepts it. 29 items were fixable for both reviewers; 18 of them passed the check. The other 11 and the 6 fixable-reject items were removed.

## Agreement (Cohen's kappa, n = 210 items with both verdicts)
| Rubric item | n (both not "na") | Raw agreement | Kappa |
|---|---|---|---|
| a CLEAR_ANSWERABLE | 210 | 0.867 | 0.000 |
| b GOLD_SUPPORTED | 160 | 0.487 | 0.005 |
| c EVIDENCE_SPANS | 160 | 0.444 | 0.063 |
| d ROLES | 160 | 0.963 | 0.000 |
| e UNANSWERABLE_TRUE | 50 | 0.860 | -0.061 |
| f CROSS_COMPLETE | 40 | 0.525 | 0.100 |
| Overall, accept vs not accept | 210 | 0.519 | 0.154 |
| Overall, 3 classes | 210 | 0.490 | 0.135 |

Agreement is low (kappa 0.00 to 0.15 for all items except f at 0.10; none above 0.15). Items a and d have kappa 0 although raw agreement is high (0.87, 0.96): almost every verdict is "pass", so chance agreement is also high. Items b and c are the real disagreements: the reviewers often differ on whether the gold answer and the evidence places are right. GPT is stricter. Do not read the 74 "kept" items as proven correct; they are the items that both reviewers accepted.

## Reviewers and resources
| Item | Value |
|---|---|
| Reviewer 1 | `gpt-6.3-astra`, provider openai-codex, reasoning medium. Full transcripts in the prompt. |
| Reviewer 2 | `google/gemma-4-31B-it`, bitsandbytes NF4 double-quant, compute fp16, 2x Tesla T4, transformers 5.27.1, torch 2.11.0+cu130. |
| Reviewer 2 input | Compact map-reduce packets, **not** the whole transcript in one prompt. This is a weaker test than the spec. It is a main reason for the low agreement. |
| Gemma Kaggle kernels | `adityaeh/audioqa-audit-gemma-v2-s0` (105 items, 11,923 s) and `-s1` (105 items, 11,670 s). 0 failed. 1.23 M prompt tokens, 74 k new tokens. |
| Kaggle GPU time | v2 kernels: 23,593 s = 6.55 h wall time = 13.1 T4 hours. First run (OOM, 3 items parsed): 1,985 s = 0.55 h wall = 1.1 T4 hours. Total 7.1 h wall, 14.2 T4 hours. |
| GPT calls | `reviewer_gpt.jsonl` has 289 records. Earlier single-item calls (about 241 including retries), and in this pass one batched call (26 items, 8 transcripts, 509,626 characters, about 128 k to 170 k tokens, 176 s, all 26 parsed). 26 items have more than one parsed verdict from earlier retries; the last parsed verdict is used. The exact number of calls cannot be rebuilt from the file. |
| Paid services | None. Kaggle Model Proxy not used. |

## Limits
- Kappa is low; reviewer 2 saw compact packets. The decisions are only as good as the two reviewers.
- 101 of 210 items (48 %) are disputed. They are not decided.
- 94 of the disputes are "R1 fixable, R2 accept". R1 gave concrete fixes (for example an unsupported role label, or a missing evidence place). Read `disputed.md` before you trust these items.
- Fixed items: ids own-change_of_opinion-017, own-cross-011, own-cross-020, own-cross-023, own-cross-024, own-multi_place-006, own-multi_place-007, own-multi_place-016, own-multi_place-018, own-multi_place-020, own-multi_place-028, own-multi_turn-003, own-multi_turn-004, own-multi_turn-019, own-multi_turn-032, own-multi_turn-036, own-multi_turn-037, own-multi_turn-040.
- Removed items: ids own-change_of_opinion-016, own-cross-007, own-cross-009, own-cross-013, own-cross-016, own-cross-017, own-cross_unanswerable-001, own-decision_reason-012, own-disagreement-008, own-disagreement-013, own-multi_place-024, own-multi_turn-015, own-multi_turn-021, own-multi_turn-024, own-multi_turn-030, own-multi_turn-033, own-multi_turn-034.
