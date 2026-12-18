# Speech pipeline results

All numbers come from runs on this laptop (`eval/results/runs/*.json`, `eval/results/speech_scores.json`).
GPU: NVIDIA GeForce RTX 4070 Laptop GPU, 620.85.02, 8188 MiB. Fans at max (`omen-fanmax`). Model revisions: `bench/environment.json`.

## Method

- Data: AMI test meetings IS1009a, ES2004a, TS3003a, EN2002a (mixed headset audio, 16 kHz). Reference: AMI manual words and segments (`eval/data/*/reference.*`).
- Scored span: from the first to the last reference speech time. Speech before the first reference time is not annotated in AMI and is not scored. WER also has a full-file column.
- WER: Whisper English normaliser on both texts (removes uh, um, hmm, mm; spells numbers and spelling the same way). Reference words are in time order. Pooled value = total errors / total reference words.
- cpWER: words of each speaker are joined in time order; reference and hypothesis speakers are paired one to one with the fewest errors.
- DER: pyannote.metrics, collar 0.25 s (total width, pyannote.metrics convention), overlapped speech scored, scored span as above. "turns" = raw output of the diarization model. "transcript" = speaker of each transcript word, same-speaker words closer than 0.3 s joined.
- Cold = first transcription after the process starts (the models are already loaded; the load time is listed apart). Warm = later transcription in the same process. The OS file cache is not cleared.
- Ingest time includes the FFmpeg decode of the file (decoded again in every run).
- VRAM = total memory in use on GPU 0 (NVML, 20 ms samples). It includes the CUDA context and the desktop. Idle value before any model is loaded is listed.

## Quality (pooled over the 4 meetings)

| Stack | WER % | sub / del / ins (words) | WER % full file | cpWER % | Speaker accuracy % | DER % turns | DER % transcript |
|---|---|---|---|---|---|---|---|
| Cohere + Nemotron | 20.2 | 535 / 2395 / 106 of 14993 | 20.5 | 25.6 | 93.3 | 28.5 | 37.6 |
| Whisper + pyannote | 27.1 | 842 / 2617 / 601 of 14993 | 27.4 | 36.8 | 88.6 | 15.8 | 35.3 |
| Cohere + pyannote | 20.2 | 535 / 2395 / 106 of 14993 | 20.5 | 29.2 | 90.5 | 15.8 | 38.6 |

Speaker accuracy = share of correctly recognised words (matched in the word alignment) that carry the right speaker (speakers paired as in cpWER).

DER parts (pooled, % of reference speech time):

| Stack | Output | DER | Missed | False alarm | Confusion |
|---|---|---|---|---|---|
| Cohere + Nemotron | turns | 28.5 | 26.5 | 0.5 | 1.5 |
| Cohere + Nemotron | turns, collar 0 | 29.9 | 27.2 | 1.1 | 1.7 |
| Cohere + Nemotron | turns, overlapped speech not scored | 24.3 | 22.9 | 0.5 | 0.9 |
| Cohere + Nemotron | transcript | 37.6 | 36.5 | 0.2 | 0.9 |
| Whisper + pyannote | turns | 15.8 | 10.2 | 2.0 | 3.6 |
| Whisper + pyannote | turns, collar 0 | 20.0 | 12.2 | 3.1 | 4.6 |
| Whisper + pyannote | turns, overlapped speech not scored | 9.5 | 4.9 | 2.7 | 2.0 |
| Whisper + pyannote | transcript | 35.3 | 27.7 | 5.2 | 2.3 |
| Cohere + pyannote | turns | 15.8 | 10.2 | 2.0 | 3.6 |
| Cohere + pyannote | turns, collar 0 | 20.0 | 12.2 | 3.1 | 4.6 |
| Cohere + pyannote | turns, overlapped speech not scored | 9.5 | 4.9 | 2.7 | 2.0 |
| Cohere + pyannote | transcript | 38.6 | 36.5 | 0.2 | 1.9 |

Reference words that the ASR did not match (deleted or replaced), pooled over the 4 meetings. Here each word is normalised alone, so the reference count differs a little from the WER count (the WER normalises the whole text).

| Stack | Reference words | Not matched | Not matched and overlapping another speaker | All reference words overlapping another speaker |
|---|---|---|---|---|
| Cohere + Nemotron | 15062 | 2937 | 2188 | 4909 |
| Whisper + pyannote | 15062 | 3492 | 2201 | 4909 |
| Cohere + pyannote | 15062 | 2937 | 2188 | 4909 |

Most frequent reference words not matched (per meeting, count):

- Cohere + Nemotron, IS1009a: yeah 36, i 14, yes 14, okay 12, it 10, is 8, so 7, or 7, a 7, that 6
- Cohere + Nemotron, ES2004a: yeah 35, okay 23, is 15, it 14, that 11, i 11, right 9, a 7, so 7, to 6
- Cohere + Nemotron, TS3003a: yeah 22, a 18, okay 15, is 10, it 9, you 8, 0 8, that 7, the 7, yep 6
- Cohere + Nemotron, EN2002a: yeah 282, it 66, i 61, is 56, you 48, 0 46, that 42, okay 42, the 40, not 31
- Whisper + pyannote, IS1009a: yeah 35, i 16, okay 14, it 14, a 10, yes 8, so 8, have 7, we 7, and 6
- Whisper + pyannote, ES2004a: yeah 39, okay 24, that 19, i 18, is 17, it 13, you 12, so 11, right 11, the 8
- Whisper + pyannote, TS3003a: yeah 20, it 18, a 17, okay 16, is 15, you 12, so 11, i 11, that 11, no 9
- Whisper + pyannote, EN2002a: yeah 275, i 82, the 76, it 67, you 57, is 53, that 45, 0 44, okay 43, not 35
- Cohere + pyannote, IS1009a: yeah 36, i 14, yes 14, okay 12, it 10, is 8, so 7, or 7, a 7, that 6
- Cohere + pyannote, ES2004a: yeah 35, okay 23, is 15, it 14, that 11, i 11, right 9, a 7, so 7, to 6
- Cohere + pyannote, TS3003a: yeah 22, a 18, okay 15, is 10, it 9, you 8, 0 8, that 7, the 7, yep 6
- Cohere + pyannote, EN2002a: yeah 282, it 66, i 61, is 56, you 48, 0 46, that 42, okay 42, the 40, not 31

## Quality per meeting

| Meeting | Stack | Audio s | WER % | cpWER % | DER % turns | DER % transcript | Speakers ref / turns / transcript |
|---|---|---|---|---|---|---|---|
| IS1009a | Cohere + Nemotron | 838.8 | 16.4 | 28.8 | 24.8 | 31.2 | 4 / 4 / 4 |
| IS1009a | Whisper + pyannote | 838.8 | 20.2 | 29.5 | 13.5 | 27.4 | 4 / 4 / 4 |
| IS1009a | Cohere + pyannote | 838.8 | 16.4 | 25.6 | 13.5 | 28.2 | 4 / 4 / 4 |
| ES2004a | Cohere + Nemotron | 1049.4 | 14.5 | 17.6 | 25.2 | 32.8 | 4 / 4 / 4 |
| ES2004a | Whisper + pyannote | 1049.4 | 24.6 | 32.1 | 14.4 | 33.7 | 4 / 5 / 5 |
| ES2004a | Cohere + pyannote | 1049.4 | 14.5 | 21.5 | 14.4 | 34.3 | 4 / 5 / 5 |
| TS3003a | Cohere + Nemotron | 1505.6 | 13.4 | 14.8 | 33.6 | 37.0 | 4 / 4 / 4 |
| TS3003a | Whisper + pyannote | 1505.6 | 24.9 | 28.5 | 14.0 | 31.3 | 4 / 4 / 4 |
| TS3003a | Cohere + pyannote | 1505.6 | 13.4 | 18.0 | 14.0 | 38.3 | 4 / 4 / 4 |
| EN2002a | Cohere + Nemotron | 2142.7 | 25.4 | 31.1 | 28.5 | 41.5 | 4 / 4 / 4 |
| EN2002a | Whisper + pyannote | 2142.7 | 30.3 | 42.9 | 17.8 | 39.9 | 4 / 4 / 4 |
| EN2002a | Cohere + pyannote | 2142.7 | 25.4 | 36.3 | 17.8 | 43.3 | 4 / 4 / 4 |

## Latency per stage

### Cohere + Nemotron

Model load (s): ASR 3.10, diarization 0.32. Idle GPU memory before load: 377 MiB. Peak GPU memory during load: 5168 MiB. ASR batch size: 8.

| File | Pass | Audio s | Ingest s | ASR s | Diarize s | Align s | Total s | RTF | Peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| IS1009a | cold | 838.8 | 0.13 | 5.52 | 1.17 | 0.003 | 6.84 | 0.0082 | 6080 |
| ES2004a | first (warm) | 1049.4 | 0.12 | 6.33 | 1.51 | 0.003 | 7.98 | 0.0076 | 6082 |
| TS3003a | first (warm) | 1505.6 | 0.17 | 8.48 | 2.41 | 0.003 | 11.07 | 0.0074 | 6082 |
| EN2002a | first (warm) | 2142.7 | 0.36 | 15.30 | 3.30 | 0.011 | 18.97 | 0.0089 | 6954 |
| Test | first (warm) | 759.2 | 0.55 | 5.28 | 1.11 | 0.003 | 6.97 | 0.0092 | 6954 |
| IS1009a | warm repeat | 838.8 | 0.11 | 5.81 | 1.16 | 0.003 | 7.09 | 0.0084 | 6954 |
| ES2004a | warm repeat | 1049.4 | 0.14 | 7.05 | 1.49 | 0.005 | 8.70 | 0.0083 | 6954 |
| TS3003a | warm repeat | 1505.6 | 0.26 | 8.87 | 2.14 | 0.005 | 11.29 | 0.0075 | 6954 |
| EN2002a | warm repeat | 2142.7 | 0.30 | 16.67 | 3.25 | 0.144 | 20.37 | 0.0095 | 6954 |
| Test | warm repeat | 759.2 | 0.59 | 5.55 | 1.07 | 0.003 | 7.23 | 0.0095 | 6954 |

### Whisper + pyannote

Model load (s): ASR 3.72, diarization 4.51. Idle GPU memory before load: 377 MiB. Peak GPU memory during load: 3538 MiB. (The batch setting does not apply to faster-whisper.)

| File | Pass | Audio s | Ingest s | ASR s | Diarize s | Align s | Total s | RTF | Peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| IS1009a | cold | 838.8 | 0.15 | 84.31 | 22.61 | 0.005 | 107.09 | 0.1277 | 5840 |
| ES2004a | first (warm) | 1049.4 | 0.12 | 129.87 | 28.35 | 0.009 | 158.37 | 0.1509 | 7696 |
| TS3003a | first (warm) | 1505.6 | 0.25 | 223.97 | 40.32 | 0.008 | 264.56 | 0.1757 | 7728 |
| EN2002a | first (warm) | 2142.7 | 0.24 | 200.02 | 57.31 | 0.017 | 257.60 | 0.1202 | 7568 |
| Test | first (warm) | 759.2 | 0.46 | 69.35 | 20.12 | 0.005 | 89.95 | 0.1185 | 7570 |
| IS1009a | warm repeat | 838.8 | 0.09 | 78.62 | 22.28 | 0.006 | 101.01 | 0.1204 | 7698 |

### Cohere + pyannote

Model load (s): ASR 4.58, diarization 1.35. Idle GPU memory before load: 365 MiB. Peak GPU memory during load: 4688 MiB. ASR batch size: 8.

| File | Pass | Audio s | Ingest s | ASR s | Diarize s | Align s | Total s | RTF | Peak VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| IS1009a | cold | 838.8 | 0.11 | 5.77 | 22.25 | 0.003 | 28.14 | 0.0336 | 6582 |
| ES2004a | first (warm) | 1049.4 | 0.28 | 6.41 | 27.73 | 0.003 | 34.44 | 0.0328 | 6582 |
| TS3003a | first (warm) | 1505.6 | 0.15 | 8.30 | 39.99 | 0.004 | 48.45 | 0.0322 | 6582 |
| EN2002a | first (warm) | 2142.7 | 0.36 | 16.28 | 57.76 | 0.180 | 74.59 | 0.0348 | 7454 |
| Test | first (warm) | 759.2 | 0.52 | 5.74 | 20.27 | 0.003 | 26.54 | 0.0350 | 7454 |
| IS1009a | warm repeat | 838.8 | 0.11 | 6.16 | 22.47 | 0.003 | 28.75 | 0.0343 | 7454 |
| ES2004a | warm repeat | 1049.4 | 0.13 | 7.17 | 28.16 | 0.004 | 35.48 | 0.0338 | 7454 |
| TS3003a | warm repeat | 1505.6 | 0.17 | 9.16 | 40.57 | 0.004 | 49.92 | 0.0332 | 7454 |
| EN2002a | warm repeat | 2142.7 | 0.22 | 17.24 | 58.44 | 0.012 | 75.93 | 0.0354 | 7586 |
| Test | warm repeat | 759.2 | 0.51 | 5.80 | 20.41 | 0.003 | 26.73 | 0.0352 | 7454 |

## ASR batch size (Cohere only, IS1009a, own process per row)

| Batch (35 s chunks) | Cold s | Warm s | Warm RTF | Peak VRAM MiB (warm) | Words |
|---|---|---|---|---|---|
| 1 | 15.68 | 15.27 | 0.0182 | 4820 | 1768 |
| 2 | 10.79 | 10.22 | 0.0122 | 4936 | 1771 |
| 4 | 7.53 | 7.47 | 0.0089 | 5164 | 1772 |
| 8 | 5.87 | 5.82 | 0.0069 | 5614 | 1772 |
| 12 | 6.10 | 5.26 | 0.0063 | 6048 | 1772 |
| 16 | 6.65 | 4.85 | 0.0058 | 6488 | 1772 |
| 24 | 4.85 | 4.64 | 0.0055 | 7376 | 1773 |

## Nemotron speaker threshold (decided ASR words, pooled over the 4 meetings)

The default is 0.5 (the model processor's own default; used in all other tables). Same ASR words, same model output, only the threshold changes.

| Threshold | DER % turns | Missed % | False alarm % | Confusion % | cpWER % | Speaker accuracy % |
|---|---|---|---|---|---|---|
| 0.5 | 28.5 | 26.5 | 0.5 | 1.5 | 25.6 | 93.3 |
| 0.4 | 27.7 | 25.2 | 0.9 | 1.6 | 25.9 | 93.0 |
| 0.3 | 26.9 | 23.8 | 1.3 | 1.7 | 26.4 | 92.5 |
| 0.2 | 26.3 | 22.3 | 2.1 | 1.9 | 27.3 | 91.8 |
| 0.1 | 26.1 | 20.2 | 4.0 | 1.9 | 28.2 | 90.7 |

## Notes

What the tables show (read the numbers in the tables above):

- The decided ASR (Cohere) has a lower WER and cpWER than the baseline ASR (Whisper). Most of the Cohere errors are deletions. The "not matched" table shows that most of the unmatched reference words overlap in time with another speaker. The most frequent unmatched word is "yeah" (a short answer while another person speaks). The model gives one text stream for the mixed audio; it does not write two people who speak at the same time.
- The decided diarization (Nemotron) has a lower speaker confusion than pyannote, but a higher missed-speech value, so its DER is higher. The missed speech is spread evenly over the recording (checked in 300 s bins for EN2002a and TS3003a). It is not a cut-off at the end of the file.
- The Nemotron threshold table shows that a lower threshold reduces the missed speech only a little, and it raises false alarm and cpWER. The default 0.5 is kept. A change of the threshold is a decision for the owner.
- "DER transcript" is higher than "DER turns" for both stacks. It counts a speaker only where the ASR wrote a word, so every deleted word is also missed speech there.
- The ASR batch size changes the output a little (the number of words changes by a few words between batch sizes in the batch table). Padding in a batch changes the numeric values of the model. Batch 8 is the default in `audioqa/config.py`.
- The baseline run reached the highest GPU memory value in the latency table. Both baseline models were loaded in one process. Cohere and Nemotron together use less.

Not measured here:

- Model load from a cold disk (the OS file cache was not cleared).
- Files longer than 36 minutes. The longest file is EN2002a.
- Other audio than AMI meetings and `Test.mp3`. `Test.mp3` has no reference, so it has latency and transcript only.
- Why pyannote has less missed speech. The AMI reference marks whole utterances including short pauses. This was not tested.

Failures during this task (exact errors):

1. `PermissionError: [Errno 13] Permission denied: '/home/Master/Documents/Hermes/audio-qa-app/eval/data/audio'` when `eval/prepare_audio.py` ran on the host. The sandbox had created `eval/` as root. Fixed with `chown -R 1000:1000`.
2. `ImportError: Importing the numpy C-extensions failed ... _multiarray_umath.cpython-314-x86_64-linux-gnu.so` when the project Python started with the host `PYTHONPATH`. Fixed by `env -u PYTHONPATH` (already in `bench/run-env.sh`).
3. A first test expectation was wrong: `test_cpwer_matches_speakers_by_best_assignment` expected 4 errors and the correct value is 8 (4 insertions and 4 deletions). The test was corrected, not the code.
4. Packages added to `.venv`: `pytest`, `rapidfuzz`, `pyarrow` (listed in `eval/requirements-eval.txt`).

<!-- library-speech:start -->

## Larger corpus: 60-meeting library (decided stack Cohere + Nemotron)

Same method as above (scored span from first to last reference word; WER normaliser; cpWER; DER collar 0.25 s; speaker accuracy). Data: `eval/results/transcripts_library/`, scores `eval/results/speech_scores_library.json`. The 4 dev meetings use the transcripts of the first run (same stack and settings). All values M (measured).

| Subset | Meetings | Audio h | WER % | sub / del / ins (words) | cpWER % | Speaker accuracy % | DER % turns | Missed % | DER % transcript |
|---|---|---|---|---|---|---|---|---|---|
| all | 60 | 35.18 | 16.5 | 11692 / 39557 / 4524 of 338197 | 19.7 | 96.0 | 23.3 | 22.7 | 30.3 |
| scenario | 48 | 24.05 | 16.3 | 7524 / 23759 / 3334 of 212963 | 19.3 | 96.2 | 23.7 | 23.0 | 30.0 |
| non-scenario | 12 | 11.13 | 16.9 | 4168 / 15798 / 1190 of 125234 | 20.3 | 95.6 | 22.6 | 22.0 | 30.8 |
| dev (4) | 4 | 1.54 | 20.2 | 535 / 2395 / 106 of 14993 | 25.6 | 93.3 | 28.5 | 26.5 | 37.6 |
| not dev | 56 | 33.64 | 16.3 | 11157 / 37162 / 4418 of 323204 | 19.4 | 96.1 | 23.1 | 22.5 | 30.0 |

Spread over the meetings (per-meeting values, not pooled):

| Value | min | p25 | median | p75 | max |
|---|---|---|---|---|---|
| WER % | 6.9 | 11.9 | 14.7 | 18.2 | 32.0 |
| cpWER % | 8.8 | 14.9 | 17.8 | 22.4 | 37.1 |
| Speaker accuracy % | 89.9 | 95.0 | 96.6 | 97.7 | 99.4 |

Speaker count: the diarizer found the reference number of speakers in 58 of 60 meetings.

Latency of the 56 meetings run in this job (the 4 dev meetings are not in it; model already loaded; fans at max): audio 33.64 h, wall time 16.4 min, pooled RTF 0.0081, per-meeting RTF p50 0.0080 / p95 0.0092, ASR 797 s, diarization 170 s. Load: ASR 8.2 s, diarization 0.4 s. Peak GPU memory 7098 MiB. The job paused 215 s in total for the CPU temperature rule (95 C pause, 90 C resume).

### Per meeting

| Meeting | Type | Audio s | Ref words | WER % | cpWER % | Speaker acc % | DER % turns | Speakers ref / turns / transcript |
|---|---|---|---|---|---|---|---|---|
| ES2004a | scenario | 1049 | 2676 | 14.5 | 17.6 | 96.1 | 25.2 | 4 / 4 / 4 |
| ES2004b | scenario | 2345 | 6819 | 13.1 | 16.0 | 96.8 | 19.9 | 4 / 5 / 5 |
| ES2004c | scenario | 2334 | 7127 | 13.3 | 15.8 | 96.7 | 18.6 | 4 / 4 / 4 |
| ES2004d | scenario | 2222 | 6294 | 17.9 | 21.8 | 95.0 | 20.0 | 4 / 4 / 4 |
| ES2007a | scenario | 1206 | 2674 | 17.1 | 20.0 | 96.8 | 28.0 | 4 / 4 / 4 |
| ES2007b | scenario | 1685 | 4221 | 16.9 | 18.8 | 97.3 | 26.2 | 4 / 4 / 4 |
| ES2007c | scenario | 2377 | 6323 | 14.6 | 17.1 | 97.0 | 23.9 | 4 / 4 / 4 |
| ES2007d | scenario | 1250 | 3379 | 16.5 | 20.3 | 95.5 | 29.2 | 4 / 4 / 4 |
| ES2012a | scenario | 1105 | 2731 | 11.1 | 12.7 | 98.8 | 28.0 | 4 / 4 / 4 |
| ES2012b | scenario | 2240 | 5439 | 14.3 | 16.4 | 97.8 | 25.0 | 4 / 4 / 4 |
| ES2012c | scenario | 2209 | 6362 | 17.0 | 20.6 | 95.6 | 23.0 | 4 / 4 / 4 |
| ES2012d | scenario | 950 | 2509 | 20.7 | 24.7 | 95.0 | 25.5 | 4 / 4 / 4 |
| ES2003a | scenario | 1140 | 2048 | 10.8 | 11.0 | 99.4 | 25.1 | 4 / 4 / 4 |
| ES2003b | scenario | 2110 | 5654 | 10.2 | 11.7 | 98.3 | 23.5 | 4 / 4 / 4 |
| ES2003c | scenario | 2257 | 6015 | 10.8 | 12.2 | 98.8 | 22.7 | 4 / 4 / 4 |
| ES2003d | scenario | 2351 | 6197 | 13.7 | 15.4 | 98.2 | 24.4 | 4 / 4 / 4 |
| ES2010a | scenario | 644 | 1550 | 11.9 | 14.1 | 97.7 | 27.7 | 4 / 4 / 4 |
| ES2010b | scenario | 1752 | 4834 | 12.4 | 15.5 | 96.6 | 21.0 | 4 / 4 / 4 |
| ES2010c | scenario | 1838 | 5521 | 11.9 | 14.9 | 96.6 | 18.9 | 4 / 4 / 4 |
| ES2010d | scenario | 969 | 3055 | 16.7 | 20.5 | 95.1 | 22.8 | 4 / 4 / 4 |
| IS1009a | scenario | 839 | 1951 | 16.4 | 28.8 | 89.9 | 24.8 | 4 / 4 / 4 |
| IS1009b | scenario | 2052 | 5980 | 12.6 | 16.4 | 95.4 | 12.7 | 4 / 4 / 4 |
| IS1009c | scenario | 1821 | 4240 | 10.3 | 12.3 | 98.0 | 13.5 | 4 / 4 / 4 |
| IS1009d | scenario | 1944 | 4548 | 11.5 | 15.3 | 95.7 | 16.9 | 4 / 4 / 4 |
| IS1006a | scenario | 851 | 1790 | 24.7 | 29.7 | 93.7 | 35.0 | 4 / 4 / 4 |
| IS1006b | scenario | 2160 | 5104 | 15.8 | 18.4 | 96.5 | 26.0 | 4 / 4 / 4 |
| IS1006c | scenario | 1950 | 4576 | 17.5 | 21.5 | 95.2 | 28.8 | 4 / 4 / 4 |
| IS1006d | scenario | 1839 | 4771 | 32.0 | 37.1 | 90.4 | 32.2 | 4 / 4 / 4 |
| IS1008a | scenario | 944 | 2421 | 6.9 | 8.8 | 98.3 | 14.2 | 4 / 4 / 4 |
| IS1008b | scenario | 1768 | 4239 | 9.6 | 10.7 | 98.8 | 13.9 | 4 / 4 / 4 |
| IS1008c | scenario | 1546 | 4032 | 11.8 | 13.8 | 97.8 | 17.8 | 4 / 4 / 4 |
| IS1008d | scenario | 1481 | 4155 | 14.4 | 18.4 | 95.4 | 15.7 | 4 / 4 / 4 |
| IS1000a | scenario | 1583 | 2724 | 21.0 | 22.4 | 97.1 | 29.5 | 4 / 4 / 4 |
| IS1000b | scenario | 2344 | 5477 | 15.7 | 19.2 | 96.0 | 23.3 | 4 / 4 / 4 |
| IS1000c | scenario | 2114 | 5283 | 15.4 | 18.1 | 96.5 | 21.1 | 4 / 4 / 4 |
| IS1000d | scenario | 2618 | 7106 | 22.9 | 27.6 | 94.1 | 22.9 | 4 / 4 / 4 |
| TS3003a | scenario | 1506 | 2520 | 13.4 | 14.8 | 98.1 | 33.6 | 4 / 4 / 4 |
| TS3003b | scenario | 2210 | 4664 | 11.8 | 12.9 | 98.4 | 24.3 | 4 / 4 / 4 |
| TS3003c | scenario | 2570 | 4303 | 11.4 | 12.7 | 98.2 | 28.5 | 4 / 4 / 4 |
| TS3003d | scenario | 2618 | 5193 | 18.2 | 20.8 | 96.2 | 30.0 | 4 / 4 / 4 |
| TS3009a | scenario | 1506 | 4094 | 31.3 | 35.9 | 92.9 | 28.7 | 4 / 4 / 4 |
| TS3009b | scenario | 2460 | 7562 | 24.3 | 29.4 | 92.5 | 21.6 | 4 / 4 / 4 |
| TS3009c | scenario | 2580 | 6957 | 23.9 | 28.9 | 92.8 | 26.0 | 4 / 4 / 4 |
| TS3009d | scenario | 2056 | 6692 | 26.6 | 32.2 | 91.9 | 24.0 | 4 / 4 / 4 |
| TS3010a | scenario | 1041 | 1073 | 14.2 | 15.0 | 98.6 | 38.2 | 4 / 4 / 4 |
| TS3010b | scenario | 2085 | 3398 | 11.2 | 11.6 | 99.2 | 27.4 | 4 / 4 / 4 |
| TS3010c | scenario | 2142 | 3845 | 16.2 | 18.0 | 97.5 | 28.0 | 4 / 4 / 4 |
| TS3010d | scenario | 1921 | 2837 | 18.0 | 19.5 | 97.7 | 32.2 | 4 / 4 / 4 |
| EN2001a | non-scenario | 5250 | 16651 | 13.2 | 15.1 | 97.5 | 17.7 | 5 / 5 / 5 |
| EN2001b | non-scenario | 3452 | 10073 | 12.3 | 14.5 | 97.4 | 17.1 | 4 / 4 / 4 |
| EN2001d | non-scenario | 3546 | 10482 | 14.7 | 16.4 | 97.7 | 19.8 | 5 / 5 / 5 |
| EN2001e | non-scenario | 4070 | 13202 | 13.9 | 16.4 | 96.9 | 20.7 | 5 / 5 / 5 |
| EN2002a | non-scenario | 2143 | 7846 | 25.4 | 31.1 | 91.4 | 28.5 | 4 / 4 / 4 |
| EN2002b | non-scenario | 1787 | 6243 | 26.0 | 30.1 | 93.2 | 29.0 | 4 / 4 / 4 |
| EN2002c | non-scenario | 2972 | 11042 | 20.8 | 25.0 | 94.2 | 28.3 | 3 / 4 / 4 |
| EN2002d | non-scenario | 2210 | 8082 | 25.6 | 30.0 | 93.0 | 32.3 | 4 / 4 / 4 |
| EN2003a | non-scenario | 2240 | 6461 | 11.2 | 15.5 | 96.0 | 21.3 | 3 / 3 / 3 |
| EN2004a | non-scenario | 3446 | 10231 | 18.4 | 22.6 | 94.6 | 24.1 | 4 / 4 / 4 |
| EN2005a | non-scenario | 5415 | 15364 | 10.9 | 13.9 | 96.7 | 20.1 | 4 / 4 / 4 |
| EN2006a | non-scenario | 3525 | 9557 | 21.7 | 27.4 | 92.7 | 22.6 | 4 / 4 / 4 |

<!-- library-speech:end -->
