# Answer step v2: test plan

Written on 2026-12-22, before the first run. Later changes are added at the end with a date.

## Question

Can a better context, prompt or answer model beat the current answer step (Qwen 3.5 9B, top 5 passages of about 500 words)?

## Causes found in the saved runs

1. The passages have no speaker labels, but the prompt tells the model to name the speakers.
2. The most frequent score is "partly correct" (254 of 452 development questions). The prompt does not ask for a complete answer.
3. The model file sets a presence penalty of 1.5, which works against quoting a transcript.
4. 53 of 60 transcripts have fewer than 8,000 words. The model can read the full recording, and the search cannot lose evidence then.

## Data

- Development: 575 questions that earlier tests already used. The screen uses 300 of them (fixed hash order).
- Confirmation: the other 462 held-out questions. They are used one time, for one chosen configuration and a fresh baseline.

## Steps

1. Screen with free measures: valid JSON, refusals, content-word recall, output length. Stop broken arms here.
2. Judge the remaining arms with the judge of the published results (GPT-6.3 Astra). Same rubric. The judge sees the text that the model saw, with speaker labels.
3. Choose one configuration on the development questions.
4. Confirm it on the 462 questions.
5. Measure speed and memory on the laptop.

## Pass rule for the merge (confirmation set, paired with the baseline)

All of these must be true:

- Correctness is higher, and the 95 % interval of the difference is above zero.
- The share of answers with full citation support is not lower: the interval of the difference must not be fully below zero, and the point estimate must not be lower than -3 points.
- Correct refusals (system refusal, or an answer that clearly says that the recording does not contain it): same rule as citation support.
- Laptop: the answer model stays 100 % on the graphics card of 8 GB. The median time for an answer is not more than 1.5 s above the baseline.

If only a part passes, only that part can be merged, after its own confirmation.

## Changes

- 2026-12-22, before any result of run `screen1`: `turn_window_chunks` now cuts turns of more than 500 words. `screen1` was built before this change, so its passages are the old ones in 11 of the 60 meetings. The confirmation run must use the new passages for both arms. It must also compare search with embeddings and reranker for these meetings, because only keyword search was checked (`long_turns.py`).
