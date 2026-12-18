# Audio Q&A — current state and redesign proposal (DRAFT for discussion)

Status: draft. Nothing here is approved. Decisions are in section 6.

## 1. What exists (read from the code, not from comments)

Two versions exist:

| | `main` (5667b52) | `feature/multi-file-support` (9aa7c22) |
|---|---|---|
| Interface | 4 CLI scripts, run in order | Streamlit web UI (`streamlit_app.py` + `engine.py`) |
| Input | one hard-coded `Test.mp3` | upload several audio/video files (mp3 wav m4a mp4 mov avi mkv), max 2 GB |
| Video | no | yes, ffmpeg-python extracts 16 kHz mono WAV |
| Diarization | pyannote 3.1 | pyannote 3.1 |
| ASR | whisper-base (HF), per diarization turn | whisper-base (HF), per pause-merged group |
| Chunks | ~500 words | ~250 words |
| Embeddings | all-MiniLM-L6-v2 | BAAI/bge-large-en-v1.5 (1.34 GB) |
| Store | Chroma `./chroma_db` | Chroma per session folder |
| Retrieval | top-2, distance > 5.0 → refuse (never triggers) | top-3, distance > 1 → refuse |
| LLM | Ollama llama3:8b (not installed) | Ollama llama3:8b (not installed) |
| Citations | model asked to cite | app appends speaker+file+time of every retrieved chunk |
| Sessions | none | new / load / rename / delete, chat history JSON, transcript viewer |

## 2. Baseline runs (real, 2026-12-09, RTX 4070 laptop)

### main, CLI, Test.mp3 (12.6 min, 2 speakers)
- Diarization OK: 2 speakers, 187 turns.
- Transcription OK: 240.6 s.
- Indexing OK: 17.4 s, only 5 chunks.
- Q&A with llama3:8b: crash, model not installed.
- Q&A with qwen3.5:9b (scratch swap): "What is stemming?" → "could not find an answer".
  Verified cause: the stemming passage is in chunk_3, ranked 3rd of 5; app sends only top-2.
- Off-topic question correctly refused, but printed a stray "Source 1, Source 2".

### feature/multi-file-support, engine run headless, Test.mp3 + jfk.flac
- Diarization model load 45 s; diarization 33 s; whisper load 29 s; transcription 23 s.
- Test.mp3 was transcribed as only **11 chunks**, each labelled with the speaker of its first turn.
- After jfk.flac, `final_transcript_hf.json` holds **only jfk.flac** (Test.mp3 transcript overwritten).
- Indexing did not finish: the 1.34 GB bge-large download stalled; run stopped by me after ~20 min.
- Q&A not reached.

## 3. Defects found (code + runs)

| # | Defect | Evidence | Effect |
|---|---|---|---|
| D1 | Too few, too large chunks; top-k too small | run: chunk_3 ranked 3rd, top-2 sent | correct answers refused |
| D2 | Refusal threshold is meaningless (5.0 / 1.0 on L2 distance of unnormalised scale) | run: distances 1.45–1.79 | no real "unanswerable" detection |
| D3 | Speaker of a merged group = speaker of first turn | engine.py `run_transcription` `group[0]['speaker']`; 11 groups for a 2-speaker talk | wrong speaker attribution and citations |
| D4 | Transcript file overwritten per file | run: only jfk.flac left | transcript viewer wrong for multi-file |
| D5 | Citations list every retrieved chunk, not what the answer used | engine.py `cited_sources` | citations not trustworthy |
| D6 | Upload filename and rename text used as paths | streamlit_app.py `os.path.join("sessions", new_name)` | path traversal (`../`) |
| D7 | Models reloaded for every question | engine.py `ask_question` | slow answers |
| D8 | Speaker labels are per file (`SPEAKER_00` in every file) | design | same label = different people across files |
| D9 | Transcript text goes straight into the prompt | engine.py prompt | prompt injection from audio |
| D10 | `engin.py` calls functions with the wrong signatures | engin.py | dead/broken file |
| D11 | 210-package freeze, CUDA-only torch | requirements.txt | hard to install, ~7.6 GB venv |
| D12 | Needs gated HF token + Ollama + ffmpeg + NVIDIA | design | hard for other people to install |

## 4. Feature list (to agree)

### Functional
- F1 Add audio or video files (drag-and-drop), one or many.
- F2 Speaker diarization; user can rename speakers ("SPEAKER_00" → "Aditya").
- F3 Transcript with timestamps and speakers; click a line to play audio from there.
- F4 Ask questions; answer with citations (speaker + time) that jump to the audio.
- F5 Say "not in the recording" when the answer is not there.
- F6 Library of past recordings/sessions; search across them.
- F7 Export transcript (TXT, SRT, JSON) and chat.
- F8 Optional: summary, action items, per-speaker summary.
- F9 Optional: language other than English.

### Non-functional
- N1 Runs fully offline after first model download; no data leaves the device.
- N2 Installs with one command or one installer on Linux, Windows, macOS.
- N3 Works on CPU-only machines (slower); uses NVIDIA/Apple GPU when present.
- N4 Fits 8 GB VRAM: one model on the GPU at a time.
- N5 Security: localhost only, safe file handling, size limits, no secrets in repo, LLM has no tools.
- N6 Measurable quality: stage-wise eval (WER, DER, Recall@k/MRR, faithfulness, citation accuracy, refusals, latency).
- N7 Thermal: heavy jobs show progress and can be cancelled.

## 5. Proposed architecture

```mermaid
flowchart LR
  A[Audio/video file] --> B[ffmpeg: 16 kHz mono WAV]
  B --> C[ASR: faster-whisper\nword timestamps]
  B --> D[Diarization\nspeaker turns]
  C --> E[Align words to speakers\nby time overlap]
  D --> E
  E --> F[Transcript segments\nspeaker, start, end, text]
  F --> G[Chunker: speaker-aware windows\n~120 words, overlap]
  G --> H[Index: dense embeddings + BM25]
  Q[Question] --> R[Hybrid retrieve top-k]
  H --> R
  R --> S[LLM via Ollama\nJSON answer + cited segment ids]
  S --> T[Verify citations exist in context\nelse refuse]
  T --> U[UI: answer + clickable citations]
```

Key changes vs. today:
- ASR on the whole file with word timestamps, then assign each word to a speaker (fixes D3, D8 per file).
- Small speaker-aware chunks + hybrid search + larger k (fixes D1).
- Refusal from the LLM's structured output plus a calibrated retrieval score (fixes D2, D5).
- Citations = segment ids the model returned and the app verified (fixes D5).
- Models loaded once per process, unloaded between heavy stages (fixes D7, N4).

## 6. Decisions needed

| # | Question | Options (recommended first) |
|---|---|---|
| Q1 | App form | (a) local web app in browser, Python package, one-line install; (b) desktop app (Tauri/Electron) wrapping it; (c) Docker image |
| Q2 | UI framework | DECIDED 2026-12-09: FastAPI + small web UI |
| Q3 | Diarization | (a) sherpa-onnx (ONNX, no HF token, CPU-friendly, all OSes); (b) pyannote community-1 (better, needs HF token + terms); (c) keep pyannote 3.1 |
| Q4 | ASR | (a) faster-whisper, size chosen by hardware (large-v3 / small / base); (b) keep HF whisper-base |
| Q5 | Vector store | (a) none: numpy + SQLite (one file per library, simplest); (b) keep Chroma; (c) LanceDB |
| Q6 | LLM | (a) qwen3.5:9b via Ollama, smaller default for CPU/low VRAM; (b) also allow OpenAI-compatible endpoint |
| Q7 | Scope of v1 | which of F1–F9 |
