# Brief: draft own test questions (AI-drafted, needs spot-check)

Used to draft `own_drafts_v1/*.json`. A script (`eval/build_test_questions.py check`) verifies every quote, time and role against the AMI reference.

## Data

Reference transcripts (AMI manual annotation, times in seconds): `eval/data/<MEETING>/transcript.txt`.
One line per segment: `[start-end] <speaker letter>(<role>): text`.
Roles exist only in the scenario meetings (ES, IS, TS): PM = Project Manager, UI = User Interface designer, ME = Marketing Expert, ID = Industrial Designer. The EN meetings have no role labels (`A(None)`): give no `role`, leave `roles_in_answer` empty, name nobody.
Read the complete transcripts of your meetings in chunks. Do not guess content.

## Item format (JSON list)

```
{"type": "multi_turn" | "multi_place" | "decision_reason" | "change_of_opinion" | "disagreement"
         | "cross" | "unanswerable" | "cross_unanswerable",
 "meeting": "ES2007b",          # not for cross types
 "question": "...", "answer": "...",   # answer null for unanswerable types
 "self_contained": true|false,
 "places": [{"meeting": "ES2007b", "label": "short label",
             "quotes": [{"text": "exact words from ONE transcript line (>= 4 words)", "near": <line start time>, "role": "PM"}]}],
 "roles_in_answer": ["PM"],
 "absent": ["term", ...],        # unanswerable types
 "related_meeting": "ES2007b",   # unanswerable only
 "note": "one line for the spot-checker"}
```

## Shape rules (checked)

- multi_turn: ONE place, quotes from >= 3 different lines, lines spanning 40-300 s.
- multi_place, decision_reason, change_of_opinion, disagreement: 2-3 places in ONE meeting, >= 60 s apart, each <= 300 s. The question needs ALL places.
- cross: places in >= 2 different meetings. The question must not name meeting ids.
- unanswerable: plausible question that the recordings do not answer. `absent` = 2-4 distinctive terms that occur in NO library meeting (checked over all 60). Give `related_meeting`.
- cross_unanswerable: same, across several meetings.
- Never use evidence from ES2004a, IS1009a, TS3003a, EN2002a.

## Quality rules

- Large evidence: the answer needs several lines or places. Quote the lines that carry each needed fact.
- Answers must NOT overstate. A proposal is not a decision. One speaker's number is not a group decision. Say only what the quoted words support. 1-4 short sentences. No outside knowledge.
- Name speakers only by AMI role label (for example "the Industrial Designer"). Claim agreement or disagreement only when quoted words show it.
- Questions are natural user questions in ASD-STE100 English: short sentences, simple words, no idioms. No meeting ids, no times, no mention of "transcript lines".
- A user searches ALL 60 meetings, and many meetings are near-identical (remote control design). `self_contained = true` only if the question itself holds a distinctive detail (an unusual object, name, number or event) that identifies the content among the 60 meetings. Prefer such details where the meeting content offers them: aim for at least half of the answerable questions to be self-contained. Do not invent details.
- Quote text is copied exactly (case and punctuation are ignored, words are not; keep "uh", "um"). `near` = the line start time. If the check says "ambiguous", use a longer quote.
- Check with: `python3 eval/build_test_questions.py check eval/questions/own_drafts_v1/<file>.json` (from the repo root). Fix every ERROR.
- Edit no other repo file. Run no git.
