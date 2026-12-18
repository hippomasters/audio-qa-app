# Audio Q&A — scope (fixed 2026-12-14)

Change this scope only when Aditya agrees.

## What the app does (in scope)

1. The user adds English audio or video files.
2. The app makes a transcript. Each line shows the speaker and the time.
3. The user can rename speakers.
4. The user asks questions about one or more recordings.
5. Each answer cites the speaker and the time. A click on a citation plays the audio from that time.
6. When the recording does not contain the answer, the app says so.
7. A progress bar shows each stage and the time that remains.
8. The user can export notes (Markdown or PDF), subtitles (SRT) and the transcript.
9. The user can search in the transcript.
10. The app suggests questions to start the chat.
11. All processing runs on the user's computer.

## How the user installs and starts the app

- One install command. It is the same on Windows, Mac and Linux.
- At first start, the app registers itself to start with the computer.
- A tray icon shows that the app runs.
- The web interface can be installed from the browser as an app.
- After installation, the user does not need a terminal.
- No separate app builds for each operating system.

## Speed

- A background service keeps the models in memory.
- The user can chat as soon as the transcript is ready.
- Each stage gets the lowest latency that is possible. We measure each stage.

## Models (decided)

- Speech to text: Cohere Transcribe 2.0 (Apache-2.0).
- Speaker detection: NVIDIA Nemotron-3-Diarization (OpenMDW-1.1).
- Baseline for comparison only: Whisper + pyannote.
- Answer model: runs locally.
- No fine-tuning in this project. We use the models as they are.

## Evaluation (in scope)

- Speech to text error (WER), speaker error (DER), retrieval, answer correctness,
  faithfulness, citation accuracy, correct refusals, latency of each stage.
- Judge models: Kaggle Model Proxy (free).
- The details (datasets, number of questions, calibration size) are decided
  at the evaluation stage, with Aditya.

## Out of scope

- Languages other than English (no Hindi).
- Live microphone recording and streaming.
- Summaries and action items.
- User accounts and cloud hosting.
- Separate desktop builds for each operating system.
- Linking the same speaker across different files.
- Understanding the video picture.
- Fine-tuning any model.

## Decided at later stages (not now)

- Retrieval design, embedding model, reranker, local answer model.
- Evaluation details.
