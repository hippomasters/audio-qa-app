# Ideas of the outside package: measures and limits

Written on 2026-12-25, before any result. The tests use the code of the package (branch `zip-ideas`) against `release-fixes`. No model runs.

## Common rules

- Questions: the 575 development questions of `eval/answer_v2`. The 462 confirmation questions are not read. The authors of the package chose their rules on 4 meetings and on the 119 Stage 4 questions; none of these questions is in the 575.
- Intervals: 95 %, paired, 4,000 bootstrap draws over meeting groups. A group is a series of meetings with the same people (ES2004a to d); questions over several recordings are one group. n < 30 is marked.
- "Right place": overlap of at least 0.3 s with a reference place (`library_retrieval.covers`). Coverage: share of the required places of a question that the passages cover.
- Decisions: PORT when the limit is passed. NO GAIN when the test of the package's own version does not pass and no model can change this result. OPEN, NEEDS MODEL RUN when the effect depends on a model.

## 1. settle_overlaps

- Before: `repair_sentences(assign_speakers)`. After: `repair_sentences(settle_overlaps(assign_speakers))`. Words and turns come from `transcripts_library`. Whisper normaliser, scored span and metrics of `speech_eval.score_one`.
- Test: the 56 meetings that are not development meetings. The 4 development meetings are reported apart.
- Main measures: pooled cpWER and pooled share of matched words with the right speaker.
- PORT when both intervals exclude zero in the good direction, and more meetings get better than worse on cpWER.
- Extra: 15 changed places, drawn with seed 115 from the test meetings, are read against the reference.

## 2. Keyword search

- Index: passages of the current code. Search over the selected recording and over all 60 recordings.
- Main measure: coverage in the top 5 of the keyword search over all 60 recordings, where a missed word costs most.
- PORT when its interval is above zero, no other measure (top 20, selected recording, full search) has an interval below zero, and the full search does not lose more questions than it gains.
- Full search: the saved question and passage vectors give the exact pool of 20. The saved reranker scores give the final top 5 for a selected recording when all passages of the pool have a score. Otherwise only the pool is reported.
- Reported for each part alone (numbers, contractions and apostrophes, accents): the number of questions that change. Not used for the decision.
- Extra test, not a real-question gain: each development question with a number from 10 to 99 is asked in the other spelling.

## 3. Search by the name of a speaker

- Questions: answerable development questions with aligned places that name a role. Names: the AMI role of the reference speaker with the longest overlap (`paired_dev.role_names`). All 60 meetings are searched.
- Main case, "person": the name is set in all meetings of the same people (up to 4 of 60), as when a user names the people of his team. Other cases as in the package: role in each meeting, name in half of the meetings, name only in the right meeting.
- Main measure: coverage of the 5 normal passages and the added ones, against the same number of normal passages. Against 5 passages the coverage can only rise, so that comparison decides nothing.
- Normal order: the exact hybrid pool without the reranker. With the reranker, the saved top-5 coverage gives a lower and an upper limit for questions with one place.
- PORT when the interval of the main measure in the main case is above zero, at least half of the added passages come from a right recording, and the longest prompt fits the limit of the app. The effect on answers needs a model, so a pass here is a pass for search only.
- Reported: extra tokens (tokenizer of the answer model if present, else characters / 3.6), wrong recordings, passages in which the person says less than 10 words.

## 4. Added citations

- Answers: arm `base` of the saved run `refusal` (current pipeline), all answered and answerable development questions with aligned places. Rule: `support.missing_support` on the five passages of the prompt.
- Main measure: share of the added passages that are a right place, minus the mean of this share for the passages of the same answer that the model did not cite. Passages are long, so a random one is often "right".
- PORT when that interval is above zero, coverage by the cited passages rises with an interval above zero, and citation precision does not fall by more than 3 points nor with an interval fully below zero.
- Reported: the same with a strict place (overlap of at least 10 s or half of the place), and the GPT marks of the answers that get a citation.

## 5. Second look, new prompt, labels, presence penalty 0

No decision here. Stored results are collected, and `eval/second_look_test.py` is the test for the laptop.

## Change on 2026-12-25, after the results of 1 and 2 and before the results of 3 and 4

- Result known at this time: the new keyword query changes 2 of 575 development questions, and no development question has a number from 10 to 99. The set can show harm, but it cannot show the use of the number and accent rules. The limit of idea 2 stays as it is and is not passed.
- Added known-item test, reported beside it: each spoken number from 10 to 99 in the reference words of the 60 meetings gives one query, the number and the 4 nearest content words of the same speaker (at most 6 words away). It is asked with digits and with words. The right place is the time of the number. The same for words with accents or an inner apostrophe (not a contraction or a possessive) in the speech model text. Search over all 60 recordings, top 5 and top 20.
- Reading: "works on its own case" when the top 5 interval is above zero. These are made queries and not questions of users, so this alone does not pass the limit for PORT. The owner decides.
- Not planned, seen in the result of 1: `repair_sentences` after `settle_overlaps` is worse than `settle_overlaps` alone. This is reported and not ported, because it is not an idea of the package and it needs its own plan.
