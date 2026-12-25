# Audio Q&A

[![tests](https://github.com/hippomasters/audio-qa-app/actions/workflows/tests.yml/badge.svg)](https://github.com/hippomasters/audio-qa-app/actions/workflows/tests.yml)

Ask questions about a meeting recording. Each answer cites who said it and when. Everything runs locally on your own GPU.

**Answers can be wrong.** The app can also give an answer when the recording does not contain one. Check the quotes before you use an answer.

## How it works

<p align="center"><img src="docs/images/pipeline.svg" width="900" alt="Adding a recording decodes, transcribes, labels speakers and indexes passages. A question runs hybrid search, a reranker, a local answer model and a citation check, then answers with speaker and time."></p>

1. **Ingest:** decode audio or video to WAV.
2. **Transcribe and label speakers:** Cohere Transcribe 2.0 for speech, NVIDIA Nemotron-3-Diarization for speakers. Every word gets a speaker and a timestamp.
3. **Index:** speaker-turn passages go into one SQLite file with keyword search (FTS5) and vector search (sqlite-vec).
4. **Retrieve:** hybrid search fuses both rankings, then Qwen3-Reranker picks the best 5 passages.
5. **Answer:** a local model through Ollama, run as a LangChain chain with structured output, writes the answer with citations.
6. **Check:** each citation must match a retrieved passage, so every answer points to a real moment in the recording.

## What you can do with it

<p align="center"><img src="docs/images/app.png" width="900" alt="The application with a meeting: the people around a table on the left, and an answer in large type with the quotes that support it."></p>

- **Check every answer in seconds.** Words that people really said are marked. Click a phrase to hear it, or play all quotes behind the answer.
- **See who is in the room.** Each voice sits at the table. Listen to it, give it a name, or play only that person.
- **Keep what matters.** Select any spoken words to cut a clip, collect notes, and save them as Markdown or PDF. Export the transcript or subtitles.
- **Find any moment.** Search one recording or all of them, and see each time a word was said.
- **Correct mistakes.** Fix a misheard line, and later answers use the corrected words.

The meeting in the picture is ES2003d from the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (CC BY 4.0).

## Results

Speech scores on four AMI meetings; search on 60 AMI meetings and 1,037 held-out questions.

| | Result |
|---|---|
| Transcription word error rate | **20.2 %**, against 27.1 % for Whisper + pyannote |
| Words given the right speaker | **93.3 %**, against 88.6 % for Whisper + pyannote |
| Right passage found in the top 5 | **94.7 %** |
| Answers that are fully correct | **23.5 %** of 827 questions. With half credit for partly correct answers: **51.0 %** |
| Questions without an answer in the recording that the app answered | **106 of 210** (lower is better) |
| Time from new recording to first answer (RTX 4070 Laptop) | **26 s** median for 11–31 minute meetings |

An AI model (GPT-6.3 Astra) gave the scores for the answers. Full evaluation: [eval/results/FINAL.md](eval/results/FINAL.md).

## Install

You need Windows or Linux, an NVIDIA graphics card with 8 GB of memory, version 580 or newer of the NVIDIA driver, and 30 GB of free disk space. The installer checks this first. The application is tested on a computer with 16 GB of main memory. It uses about 4 GB of it, with the answer model. If the computer is not suitable, it installs nothing.

**Linux**

```bash
curl -LsSf https://github.com/hippomasters/audio-qa-app/releases/latest/download/install.sh | sh
```

**Windows** (PowerShell)

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://github.com/hippomasters/audio-qa-app/releases/latest/download/install.ps1 | iex"
```

The application opens in your browser and downloads its models one time (up to 15.5 GB). After that, open **Audio Q&A** from the applications menu. You do not need a terminal again.

- **Update:** run the same command again.
- **Remove:** run `audio-qa uninstall`. Add `--delete-library` to also delete your recordings.

Macs and AMD graphics cards are not supported yet.

## Develop

The parts of the application, the tests and the release steps are in [docs/APP.md](docs/APP.md).

<details>
<summary>Repository structure</summary>

| Path | Contents |
|---|---|
| `audioqa/` | Pipeline: ingest, speech, retrieval, answer, citation check |
| `audioqa/app/` | Application: server, model worker, storage, web page |
| `tests/` | Test suite, runs in CI |
| `eval/` | Evaluation scripts, question sets and results |
| `bench/` | Speech model benchmarks |
| `docs/` | Scope and design decisions |
| `legacy/v1/` | First prototype (Whisper, pyannote, ChromaDB) |

</details>

## Licence

The code has the [MIT licence](LICENSE). The models have their own licences: Cohere Transcribe 2.0, Qwen 3.5 9B, Qwen3-Reranker (Apache 2.0), Nemotron-3-Diarization (OpenMDW 1.1) and harrier-oss-v1 (MIT). The web page of the application contains other software and a font. Their licences are in `THIRD_PARTY_NOTICES.txt`, which is part of each release.
