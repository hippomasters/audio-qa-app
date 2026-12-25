# Ideas of the outside package: results

Measured on 2026-12-25 without a model. Measures and limits: `PLAN.md`. Intervals: 95 %, bootstrap over meeting groups (fewer than 30 groups in every test).

| Idea | Test | Before -> after | Limit |
|---|---|---|---|
| `settle_overlaps` | 56 meetings, 18 groups, cpWER | 18.87 -> 17.77 % (-1.10 [-1.35, -0.90]), better 56, worse 0 | passed |
| | matched words with the right speaker (n=275,567) | 96.81 -> 98.06 % (+1.25 [+0.98, +1.59]) | passed |
| | 4 development meetings, cpWER | 24.60 -> 22.72 % (-1.88 [-2.86, -0.39]) | not used |
| Keyword query | 449 development questions, top 5, all recordings | 26.56 -> 26.56 % (the query changes for 2 of 575 questions, the top 5 for 1) | not passed |
| | made queries, 677 spoken numbers, asked with digits, top 5 | 62.5 -> 70.5 % (+8.0 [+4.5, +10.7]), better 89, worse 35 | not a limit |
| | the same, asked with words, top 5 | 66.0 -> 69.4 % (+3.4 [+0.4, +7.0]), better 47, worse 24 | not a limit |
| Name search, team named | 149 questions, 13 groups, same number of passages | 34.3 -> 58.4 % (+24.1 [+18.0, +29.6]), better 43, worse 2 | passed |
| | added passages from a right recording (n=281) | 42.3 %, limit 50 % | not passed |
| Name search, name in half of the meetings | same number of passages | 34.3 -> 42.3 % (+7.9 [+3.2, +12.4]); 13.2 % from a right recording | not a limit |
| Added citation | 472 stored answers | 1 gets a citation, and it is a wrong place; coverage 80.32 -> 80.32 % (n=412) | not passed |

## Notes

- `settle_overlaps`, not planned: the passages are cut in other places (780 -> 793). Keyword search on the new passages, 449 questions: selected recording top 5 +0.10 [-0.92, +1.08], top 20 -0.37 [-0.92, 0.00]; all recordings top 5 -0.60 [-1.58, +0.36], top 20 -1.13 [-2.08, -0.23] (better 3, worse 6). The full search needs new vectors and was not measured.
- `settle_overlaps` without `repair_sentences` after it is better still: cpWER -0.68 [-0.82, -0.55] more, better 54, worse 2 of 56 meetings. This was found on the test meetings, so it needs its own plan.
- Name search uses the hybrid order without the reranker. With the reranker, 113 questions with one place: top 5 35.4 %, with added passages between 54.9 and 70.8 %; 10 normal passages 44.2 %. A name that fits every recording adds nothing. The names came from the reference roles, so they have no errors of a user. The roles stand for names.
- Name search adds a median of 1,391 tokens (characters / 3.6).
- Added citation: when the only citation of an answer is hidden and a wrong one is given, the rule adds a citation in 232 of 243 answers, the hidden one in 224. The rule works, but the current pipeline almost never has this fault.
- Numbers of the package: "0.44 to 0.81" and "0.91" come out again with its script (n=16, n=22). "1,565 to 1,588 of 1,594 words" does not: its own script gives 94.65 -> 96.72 % of 11,356 words on the same 4 meetings.
- Questions that name a role, development set, meetings with roles: GPT correctness 41.0 (n=83) against 50.7 (n=143), difference -9.7 [-18.7, -0.9]; wrong refusals 12.7 % (n=150) against 6.2 % (n=291).
- The failure report of the package reads the final set. `cases_final` has 341 of the 462 confirmation questions, `read_cases` 25 and `suspicious_labels` 41. Do not tune on it.

## Stored results near the four model ideas (no decision here)

From `stored.py`, development questions, current pipeline -> variant. These are our earlier versions, not the package's own.

| Run | Overlap with the reference answer | Wrong refusals | Right refusals | GPT marks |
|---|---|---|---|---|
| Speaker labels (`roles5`, `k5_names`), n=232 + 68 | +0.2 [-1.3, +1.6] | 9.9 -> 8.2 % (-1.7 [-3.8, 0.0]) | 58.8 -> 52.9 % (-5.9 [-12.9, +1.3]) | none |
| Role names (`k5_roles`), n=232 + 68 | +1.8 [+0.2, +3.5] | 9.9 -> 4.7 % (-5.2 [-8.7, -1.7]) | 58.8 -> 52.9 % (-5.9 [-13.7, +1.6]) | none |
| Presence penalty 0 (`refusal`, `pp0`), n=452 + 123 | +1.8 [+0.8, +2.9] | 8.2 -> 4.9 % (-3.3 [-5.2, -1.6]) | 53.7 -> 50.4 % (-3.3 [-7.6, +0.9]) | none |
| Prompt for complete answers (`screen1`, `qwen_k5_v2`), n=232 + 68 | +6.5 [+4.1, +8.7] | +1.3 [-2.2, +5.1] | +1.5 [-8.8, +11.7] | correctness +4.3 [+0.7, +8.2]; full citation support 61.1 -> 35.9 % (-25.3 [-34.5, -16.4], n=198) |
