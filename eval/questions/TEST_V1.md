# Test question set v1 (`test_v1.jsonl`)

Made by `eval/build_test_questions.py build`. Counts and alignment share: `test_v1_stats.json`. Results: `eval/results/RETRIEVAL_LIBRARY.md`.

## Parts

| Source | What | Times |
|---|---|---|
| `qmsum` | Public QMSum questions on the library meetings (MIT licence). | Aligned to AMI reference time by `eval/build_public_questions.py` (same speaker role, monotone word match). A question counts as aligned when at least 50 % of the tokens of its gold span matched. Only aligned questions have a gold span. |
| `misd` | Public MISeD questions (licence not found: local test use only). Context-dependent turns are skipped. Answerable and unanswerable (annotator label). | Same alignment. |
| `own` | AI-drafted, needs spot-check. Types: `multi_turn` (one place, at least 3 turns, 40-300 s), `multi_place`, `decision_reason`, `change_of_opinion`, `disagreement` (2-3 places in one meeting, at least 60 s apart), `cross` (places in at least 2 meetings), `unanswerable`, `cross_unanswerable`. | Each quote is found by script in one AMI reference segment; the place span runs from the first to the last quote segment. |

No question has evidence in a dev meeting (ES2004a, IS1009a, TS3003a, EN2002a). The 4 dev meetings stay in the library as distractors.

## Checks that the script makes for own questions

- Every quote is a word-for-word substring of one reference segment, near the stated time, and unique there.
- The role of each quote equals the AMI role label of the speaker (scenario meetings). EN meetings have no role labels: no role is allowed.
- `roles_in_answer` lists only roles that a quote of the item supports.
- Shape rules per type (number of places, gap between places, span length).
- Unanswerable: none of the listed `absent` terms occurs in any of the 60 reference transcripts. This is a partial check: it cannot prove that a question has no answer in other words.
- Gendered pronouns in drafted text are replaced by "they" (AMI role labels give no gender): `answer_draft` and `question_draft` keep the original text when it was changed.

The script cannot check that an answer does not overstate its evidence. That is the spot-check task for the owner. The drafter notes for each item are in `note`.

## Row fields

`id`, `source`, `type` (own: draft type; public: query type), `meetings`, `cross`, `question`, `answerable`, `answer`, `gold` (`{meeting: [[start, end], ...]}` in AMI seconds), `gold_total_s`, `places` (own: list with `meeting`, `label`, `span`, `quotes` with `segment_id`, `speaker`, `role`, `start`, `end`, `reference_text`), `n_places`, `self_contained` (drafter flag, not verified), `roles_in_answer`, `aligned`, `status`.
