# Audio Q&A — Features document (DRAFT)

Status: draft for review. You decide each feature. I do not decide.
Writing style: ASD-STE100 (Simplified Technical English).

How to use this document:
- Each feature has an ID, a description, what the user does, what the app does, and acceptance criteria (how we test it).
- Each feature has a "Your decision" field. Write: **v1**, **later**, or **no**.
- "Now" tells you what the current app (branch `feature/multi-file-support`) does today. This is from the code and from the test runs on 2026-12-09.

---

## 1. Who uses the app

| User | Example task |
|---|---|
| Student | Record a lecture. Ask: "What did the teacher say about the exam?" |
| Office worker | Record a meeting. Ask: "Who agreed to send the report, and when?" |
| Podcast listener / researcher | Load a 2-hour interview. Find the part about one topic. |
| Journalist | Find the exact quote and the time it was said, to check it. |

Common needs of all users:
- The user does not know Python, terminals, tokens, or GPUs.
- The recording can be private. It must not leave the computer.
- The user must trust the answer. The user must be able to check it in the audio.

---

## 2. Functional features

### Group A — Get the recording in

#### F1. Add audio or video files
- **User does:** Drags one or more files into the app, or clicks "Add files".
- **App does:** Accepts audio (MP3, WAV, M4A, FLAC, OGG) and video (MP4, MOV, MKV, WEBM). Takes the audio track from video. Shows each file in a list with its status.
- **Now:** Partly. Upload works. FLAC and OGG are not accepted. No status per file.
- **Acceptance criteria:**
  1. Each listed format processes without error on a test file.
  2. A file that is not audio or video gives the message "This file has no audio that the app can read."
  3. The file name cannot change where the app writes files (no path traversal).
- **Your decision:** ____

#### F2. Record audio in the app
- **User does:** Clicks "Record", speaks, clicks "Stop".
- **App does:** Saves the recording and processes it like F1.
- **Now:** No.
- **Acceptance criteria:** A 1-minute recording from the default microphone processes and gives a transcript.
- **Your decision:** ____

#### F3. Show progress and let the user cancel
- **User does:** Watches progress. Can click "Cancel".
- **App does:** Shows the stage (preparing, finding speakers, transcribing, indexing), a percent value, and the time remaining (estimate). Cancel stops the work and frees the GPU.
- **Now:** Partly. Text status only. No percent, no cancel.
- **Acceptance criteria:**
  1. Progress changes at least every 5 seconds during long stages.
  2. Cancel stops all processing in less than 5 seconds.
- **Your decision:** ____

### Group B — Transcript and speakers

#### F4. Find the speakers
- **App does:** Marks who speaks when (Speaker 1, Speaker 2, ...). Each word gets the correct speaker.
- **Now:** Partly. The tool finds speakers, but the app gives a long block of speech to the first speaker only. On the test file, 11 blocks for a 12.6-minute talk between 2 people. Many speaker labels are wrong.
- **Acceptance criteria:** Diarization error rate (DER) is measured on a public test set and reported. Words are assigned to speakers by time, not by block.
- **Your decision:** ____

#### F5. Rename speakers
- **User does:** Changes "Speaker 1" to "Priya".
- **App does:** Uses the new name in the transcript, in answers, and in citations.
- **Now:** No.
- **Acceptance criteria:** After a rename, all views and new answers show the new name.
- **Your decision:** ____

#### F6. Show the transcript and play the audio
- **User does:** Reads the transcript. Clicks a line.
- **App does:** Shows speaker, time, and text for each line. Plays the audio from that time. Highlights the line that plays now.
- **Now:** Partly. The transcript shows as text. No audio player. With 2 or more files, the transcript shows only the last file (the app writes over the earlier files).
- **Acceptance criteria:**
  1. A click on a line starts the audio within 0.5 seconds of that line's start time.
  2. With 2 files, the transcripts of both files show.
- **Your decision:** ____

#### F7. Correct the transcript
- **User does:** Edits a wrong word.
- **App does:** Saves the change and updates the search index.
- **Now:** No.
- **Acceptance criteria:** After an edit, a question that needs the corrected word finds it.
- **Your decision:** ____

### Group C — Questions and answers

#### F8. Ask a question and get an answer with citations
- **User does:** Types a question.
- **App does:** Gives a short answer from the recording only. Each claim has a citation: speaker, file, and time (for example, "Priya, meeting.mp3, 12:31"). A click on a citation plays that part of the audio.
- **Now:** Partly. The app gives an answer, but it lists all the parts that it found, not the parts that the answer used. The speaker in the citation can be wrong (see F4).
- **Acceptance criteria:**
  1. Each citation points to a transcript part that contains the support for the claim.
  2. Citation accuracy (speaker + time) is measured and reported.
- **Your decision:** ____

#### F9. Say clearly when the answer is not in the recording
- **User does:** Asks something that the recording does not contain.
- **App does:** Says "The recording does not contain this information." It gives no citations. It does not guess.
- **Now:** No. In the test run, the app refused a question that the recording does answer ("What is stemming?"). The refusal threshold does not work.
- **Acceptance criteria:** On the test question set, the rates of correct answers and correct refusals are measured and reported.
- **Your decision:** ____

#### F10. Follow-up questions
- **User does:** Asks "And what did he say after that?"
- **App does:** Understands "he" and "that" from the earlier questions in the same chat.
- **Now:** No. Each question is separate.
- **Acceptance criteria:** A set of follow-up questions is tested and the result is reported.
- **Your decision:** ____

#### F11. Ask about one file, some files, or all files
- **User does:** Selects the files for the question.
- **App does:** Searches only the selected files.
- **Now:** No. The app searches all files in the session.
- **Acceptance criteria:** An answer never cites a file that the user did not select.
- **Your decision:** ____

### Group D — Library

#### F12. Library of recordings
- **User does:** Opens the app and sees all earlier recordings and chats.
- **App does:** Keeps recordings, transcripts, and chats. The user can rename and delete them.
- **Now:** Partly. Sessions exist (new, load, rename, delete). Rename has a security problem (path traversal).
- **Acceptance criteria:** Delete removes the audio, the transcript, the index, and the chat of that item.
- **Your decision:** ____

#### F13. Search across all recordings
- **User does:** Types words in a search box.
- **App does:** Shows the matching lines from all recordings, with speaker and time.
- **Now:** No.
- **Your decision:** ____

### Group E — Output

#### F14. Export
- **User does:** Clicks "Export".
- **App does:** Saves the transcript as TXT, SRT (subtitles), DOCX, or JSON. Saves the chat with citations as Markdown.
- **Now:** No.
- **Your decision:** ____ (and which formats: ____)

#### F15. Summary and action items
- **User does:** Clicks "Summarize".
- **App does:** Writes a short summary, the main decisions, and the action items (who does what). Each item has a citation.
- **Now:** No (an old script `summerize_audio.py` existed on `main`, without citations).
- **Your decision:** ____

### Group F — Languages

#### F16. Languages other than English
- **App does:** Transcribes and answers in the language of the recording (for example, Hindi).
- **Now:** No. The models are for English only (embedding model) or not set for other languages.
- **Your decision:** ____ (which languages: ____)

---

## 3. Non-functional requirements

The target values are proposals. You decide them.

| ID | Requirement | Proposed target | Now | Your decision |
|---|---|---|---|---|
| N1 | Privacy | No audio, transcript, or question leaves the computer. Telemetry is off. | Telemetry off (commit c606c61). Models download from the internet one time. | ____ |
| N2 | Easy install | A user with no technical skill installs and starts the app in less than 10 minutes, plus model download time. | Needs Python, terminal, HF token, Ollama, NVIDIA GPU. | ____ |
| N3 | Operating systems | Windows 10/11, macOS (Apple Silicon), Linux. | Linux only (tested). | ____ |
| N4 | Hardware | Works on CPU only (slow). Uses NVIDIA GPU or Apple GPU when present. Minimum 8 GB RAM. | NVIDIA only in practice; CUDA wheels in requirements. | ____ |
| N5 | Speed (GPU, RTX 4070) | 1 hour of audio is ready for questions in less than 10 minutes. An answer starts in less than 5 seconds. | 12.6 min audio: about 2 min (branch) to about 4.5 min (main). Answer time not measured yet. | ____ |
| N6 | Speed (CPU only) | 1 hour of audio is ready in less than 60 minutes. | Not measured. | ____ |
| N7 | GPU memory | Fits 8 GB VRAM. One large model on the GPU at a time. | Yes, but models reload for each question. | ____ |
| N8 | Quality is measured | Stage-wise evaluation: WER, DER, Recall@k and MRR, answer faithfulness, citation accuracy, refusal accuracy, latency. Results in `eval/`. | None. | ____ |
| N9 | Security | Listens on 127.0.0.1 only. Safe file names. Size limits. No secrets in the repo. The language model has no tools and cannot read files or run commands. Transcript text is marked as data in the prompt. | 127.0.0.1 and telemetry done. Rest open. | ____ |
| N10 | Reliability | A failure in one file does not stop the other files. Restart continues work that is not complete. | Partly. | ____ |
| N11 | Accessibility | Keyboard use for all actions. Readable contrast. | Not checked. | ____ |
| N12 | Licence | All models and libraries allow free use and sharing of the app. Licence list in `THIRD-PARTY.md`. | Not checked. | ____ |
| N13 | Updates | The app tells the user when a new version is available. | No. | ____ |

---

## 4. Decisions already made

| Date | Decision |
|---|---|
| 2026-12-09 | User interface: FastAPI and a small web page (citation click plays the audio). |
| 2026-12-09 | Evaluation judge model and evaluation dataset: decide later, at the evaluation stage. Dataset choice after a comparison of 3–4 datasets. |
| 2026-12-09 | No dependency on paid APIs. |
| 2026-12-09 | Language model for answers: qwen3.5:9b (replaces llama3:8b). |

Open technical decisions with comparison matrices: see `docs/DECISIONS.md`.
