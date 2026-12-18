# Test library: 60 AMI meetings

Made by `eval/build_library.py` (select, prepare, doc). Audio: AMI Mix-Headset (CC BY 4.0), 16 kHz. Reference: AMI manual annotation v1.6.2 (CC BY 4.0). All counts come from the files in `eval/data/` and `eval/questions/test_v1.jsonl`.

## Selection rule

The rule has no hand picking. It is in the docstring of `eval/build_library.py` and in `eval/data/library.json` (with the reason for each meeting).

1. The 4 dev meetings stay in the library as distractors: ES2004a, IS1009a, TS3003a, EN2002a. Their questions are not in `test_v1.jsonl`; no question of the test set has evidence in a dev meeting. The other parts of the dev series (ES2004b-d, IS1009b-d, TS3003b-d, EN2002b-d) are test meetings: the decided retrieval design was tuned on questions of the dev meetings only.
2. Scenario meetings (ES, IS, TS: the remote-control design project, 4 meetings a-d per team). Only teams with all four parts in the AMI annotation, in QMSum and in MISeD can be chosen (complete series available: {'ES': 15, 'IS': 8, 'TS': 6}). The three dev series are in. More series are added in the order of the SHA-1 of `audioqa-library-v1:<series>` until ES 5, IS 4, TS 3 series are reached. Whole series (a-d) are kept so that questions across recordings of one team are possible.
3. Non-scenario meetings (EN, natural conversation, no role labels): QMSum and MISeD do not cover them, so they have own questions only. EN2001 (a, b, d, e), EN2002 (a-d), EN2003a, EN2004a, EN2005a, EN2006a.
4. Not chosen: IB, IN (other non-scenario sets), and the remaining ES/IS/TS series. Reason: 60 meetings were the target size. Nothing else was tested.

## Library size

- Meetings: 60 (48 scenario, 12 non-scenario).
- Audio: 34.55 h (124397 s, reference span first to last annotated word). Reference words: 336782.
- Chunks, turn250_o2, library index: 1678 (mean 207.7 words, max 862); index time 104.45 s with harrier-0.6b; SQLite file 261.4 MB.
- Chunks, turn250_o2+hdr, library index: 1678 (mean 207.7 words, max 862); index time 45.92 s with harrier-0.6b; SQLite file 261.5 MB.
- Chunks, turn500_o2+hdr, library index: 748 (mean 437.7 words, max 862); index time 43.45 s with harrier-0.6b; SQLite file 260.3 MB.
- Chunks, turn250_o2+hdr, library index: 1678 (mean 207.7 words, max 862); index time 42.61 s with qwen3-emb-0.6b; SQLite file 261.5 MB.

## Licences

- AMI audio and annotations: CC BY 4.0 (documented, `eval/data/raw/ami_manual/LICENCE.txt`).
- QMSum: MIT (documented, file in the repository).
- MISeD: no licence file in the repository and no licence reported by the GitHub API (not found, checked 15 Dec 2026). Used for local tests only; its question text is not redistributed outside `eval/questions/`.

## Meetings

Question counts count each question once under its first meeting, except the last column (cross-recording questions with evidence in this meeting). Own = AI-drafted, needs spot-check.

| Meeting | Type | Series | Dev | Audio min | Ref words | Speakers | QMSum q | MISeD q | Own q | Cross q | Reason |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ES2004a | scenario | ES2004 | yes | 17.5 | 2614 | 4 | 0 | 0 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| ES2004b | scenario | ES2004 |  | 39.0 | 6763 | 4 | 6 | 15 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| ES2004c | scenario | ES2004 |  | 38.9 | 6968 | 4 | 11 | 18 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| ES2004d | scenario | ES2004 |  | 37.0 | 6134 | 4 | 6 | 13 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| ES2007a | scenario | ES2007 |  | 20.1 | 2565 | 4 | 6 | 18 | 3 | 2 | hash rank 1 of 15 complete ES series |
| ES2007b | scenario | ES2007 |  | 28.0 | 4134 | 4 | 6 | 17 | 4 | 2 | hash rank 1 of 15 complete ES series |
| ES2007c | scenario | ES2007 |  | 39.6 | 6079 | 4 | 5 | 18 | 7 | 2 | hash rank 1 of 15 complete ES series |
| ES2007d | scenario | ES2007 |  | 20.8 | 3188 | 4 | 6 | 19 | 3 | 2 | hash rank 1 of 15 complete ES series |
| ES2012a | scenario | ES2012 |  | 18.4 | 2781 | 4 | 6 | 16 | 3 | 1 | hash rank 2 of 15 complete ES series |
| ES2012b | scenario | ES2012 |  | 37.1 | 5601 | 4 | 6 | 15 | 5 | 2 | hash rank 2 of 15 complete ES series |
| ES2012c | scenario | ES2012 |  | 36.7 | 6505 | 4 | 6 | 16 | 6 | 3 | hash rank 2 of 15 complete ES series |
| ES2012d | scenario | ES2012 |  | 15.8 | 2596 | 4 | 6 | 14 | 3 | 1 | hash rank 2 of 15 complete ES series |
| ES2003a | scenario | ES2003 |  | 18.8 | 2038 | 4 | 6 | 16 | 2 | 2 | hash rank 4 of 15 complete ES series |
| ES2003b | scenario | ES2003 |  | 35.0 | 5693 | 4 | 6 | 8 | 5 | 1 | hash rank 4 of 15 complete ES series |
| ES2003c | scenario | ES2003 |  | 37.5 | 5983 | 4 | 6 | 17 | 5 | 1 | hash rank 4 of 15 complete ES series |
| ES2003d | scenario | ES2003 |  | 39.1 | 6099 | 4 | 6 | 20 | 5 | 3 | hash rank 4 of 15 complete ES series |
| ES2010a | scenario | ES2010 |  | 10.7 | 1470 | 4 | 6 | 12 | 2 | 2 | hash rank 5 of 15 complete ES series |
| ES2010b | scenario | ES2010 |  | 29.2 | 4672 | 4 | 6 | 17 | 5 | 1 | hash rank 5 of 15 complete ES series |
| ES2010c | scenario | ES2010 |  | 30.5 | 5357 | 4 | 6 | 15 | 6 | 1 | hash rank 5 of 15 complete ES series |
| ES2010d | scenario | ES2010 |  | 16.2 | 2891 | 4 | 6 | 16 | 4 | 3 | hash rank 5 of 15 complete ES series |
| IS1009a | scenario | IS1009 | yes | 13.4 | 1986 | 4 | 0 | 0 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| IS1009b | scenario | IS1009 |  | 33.8 | 6091 | 4 | 8 | 18 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| IS1009c | scenario | IS1009 |  | 29.8 | 4461 | 4 | 9 | 18 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| IS1009d | scenario | IS1009 |  | 32.1 | 4712 | 4 | 13 | 14 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| IS1006a | scenario | IS1006 |  | 13.7 | 1865 | 4 | 6 | 18 | 2 | 1 | hash rank 1 of 8 complete IS series |
| IS1006b | scenario | IS1006 |  | 35.6 | 5231 | 4 | 9 | 19 | 5 | 2 | hash rank 1 of 8 complete IS series |
| IS1006c | scenario | IS1006 |  | 32.0 | 4670 | 4 | 9 | 18 | 5 | 3 | hash rank 1 of 8 complete IS series |
| IS1006d | scenario | IS1006 |  | 30.2 | 4799 | 4 | 8 | 16 | 5 | 3 | hash rank 1 of 8 complete IS series |
| IS1008a | scenario | IS1008 |  | 15.1 | 2504 | 4 | 6 | 19 | 3 | 0 | hash rank 2 of 8 complete IS series |
| IS1008b | scenario | IS1008 |  | 28.9 | 4314 | 4 | 6 | 11 | 4 | 2 | hash rank 2 of 8 complete IS series |
| IS1008c | scenario | IS1008 |  | 25.3 | 4048 | 4 | 6 | 12 | 5 | 3 | hash rank 2 of 8 complete IS series |
| IS1008d | scenario | IS1008 |  | 24.0 | 4123 | 4 | 6 | 16 | 5 | 2 | hash rank 2 of 8 complete IS series |
| IS1000a | scenario | IS1000 |  | 25.2 | 2893 | 4 | 6 | 15 | 2 | 1 | hash rank 3 of 8 complete IS series |
| IS1000b | scenario | IS1000 |  | 38.5 | 5778 | 4 | 6 | 16 | 5 | 2 | hash rank 3 of 8 complete IS series |
| IS1000c | scenario | IS1000 |  | 34.7 | 5500 | 4 | 6 | 14 | 5 | 2 | hash rank 3 of 8 complete IS series |
| IS1000d | scenario | IS1000 |  | 42.9 | 7250 | 4 | 4 | 19 | 5 | 2 | hash rank 3 of 8 complete IS series |
| TS3003a | scenario | TS3003 | yes | 24.6 | 2518 | 4 | 0 | 0 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| TS3003b | scenario | TS3003 |  | 35.8 | 4836 | 4 | 6 | 18 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| TS3003c | scenario | TS3003 |  | 38.0 | 4588 | 4 | 5 | 17 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| TS3003d | scenario | TS3003 |  | 43.2 | 5303 | 4 | 6 | 15 | 0 | 0 | dev series (part a is the dev meeting and a distractor; parts b-d are test meetings) |
| TS3009a | scenario | TS3009 |  | 25.0 | 4247 | 4 | 6 | 20 | 4 | 0 | hash rank 2 of 6 complete TS series |
| TS3009b | scenario | TS3009 |  | 40.8 | 7779 | 4 | 6 | 8 | 5 | 2 | hash rank 2 of 6 complete TS series |
| TS3009c | scenario | TS3009 |  | 41.0 | 7188 | 4 | 6 | 18 | 4 | 3 | hash rank 2 of 6 complete TS series |
| TS3009d | scenario | TS3009 |  | 34.2 | 6739 | 4 | 6 | 17 | 4 | 3 | hash rank 2 of 6 complete TS series |
| TS3010a | scenario | TS3010 |  | 15.8 | 1111 | 4 | 2 | 18 | 2 | 1 | hash rank 3 of 6 complete TS series |
| TS3010b | scenario | TS3010 |  | 32.6 | 3557 | 4 | 7 | 15 | 5 | 1 | hash rank 3 of 6 complete TS series |
| TS3010c | scenario | TS3010 |  | 34.2 | 3967 | 4 | 7 | 17 | 6 | 3 | hash rank 3 of 6 complete TS series |
| TS3010d | scenario | TS3010 |  | 29.6 | 2968 | 4 | 5 | 13 | 4 | 2 | hash rank 3 of 6 complete TS series |
| EN2001a | non-scenario | EN2001 |  | 85.5 | 16093 | 5 | 0 | 0 | 0 | 0 | non-scenario, no public question set; own questions only |
| EN2001b | non-scenario | EN2001 |  | 57.4 | 9940 | 4 | 0 | 0 | 4 | 2 | non-scenario, no public question set; own questions only |
| EN2001d | non-scenario | EN2001 |  | 56.1 | 10201 | 5 | 0 | 0 | 4 | 3 | non-scenario, no public question set; own questions only |
| EN2001e | non-scenario | EN2001 |  | 66.1 | 12778 | 5 | 0 | 0 | 0 | 0 | non-scenario, no public question set; own questions only |
| EN2002a | non-scenario | EN2002 | yes | 35.7 | 7516 | 4 | 0 | 0 | 0 | 0 | non-scenario, no public question set; own questions only |
| EN2002b | non-scenario | EN2002 |  | 29.8 | 6002 | 4 | 0 | 0 | 0 | 0 | non-scenario, no public question set; own questions only |
| EN2002c | non-scenario | EN2002 |  | 48.2 | 10595 | 3 | 0 | 0 | 0 | 0 | non-scenario, no public question set; own questions only |
| EN2002d | non-scenario | EN2002 |  | 36.8 | 7739 | 4 | 0 | 0 | 0 | 0 | non-scenario, no public question set; own questions only |
| EN2003a | non-scenario | EN2003 |  | 37.3 | 6342 | 3 | 0 | 0 | 4 | 1 | non-scenario, no public question set; own questions only |
| EN2004a | non-scenario | EN2004 |  | 57.4 | 9951 | 4 | 0 | 0 | 0 | 0 | non-scenario, no public question set; own questions only |
| EN2005a | non-scenario | EN2005 |  | 88.3 | 15419 | 4 | 0 | 0 | 0 | 0 | non-scenario, no public question set; own questions only |
| EN2006a | non-scenario | EN2006 |  | 58.7 | 9049 | 4 | 0 | 0 | 5 | 0 | non-scenario, no public question set; own questions only |
