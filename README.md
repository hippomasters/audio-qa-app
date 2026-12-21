# Audio Q&A

[![tests](https://github.com/hippomasters/audio-qa-app/actions/workflows/tests.yml/badge.svg)](https://github.com/hippomasters/audio-qa-app/actions/workflows/tests.yml)

Ask questions about a recording. Get an answer that cites the speaker and the time, or a plain "the recording does not say" when the answer is not there. All processing runs on your own computer.

**Status: working prototype, not a packaged app.** There is no user interface and no one-command installer yet. What exists is the processing pipeline, its tests and an evaluation harness. The app scope is in [docs/SCOPE.md](docs/SCOPE.md).

## How it works

<p align="center"><img src="docs/images/pipeline.svg" width="900" alt="Adding a recording decodes, transcribes, labels speakers and indexes passages. A question runs hybrid search, a reranker, a local answer model and a citation check, then answers with speaker and time or refuses."></p>

1. **Ingest:** decode audio or video to WAV (`audioqa/ingest.py`).
2. **Transcribe and label speakers:** Cohere Transcribe 2.0 and NVIDIA Nemotron-3-Diarization. Whisper + pyannote are kept only as a comparison baseline (`audioqa/transcriber.py`, `asr.py`, `diarize.py`).
3. **Index:** split the transcript into passages and store them for keyword and vector search (`audioqa/retrieval/`).
4. **Retrieve:** hybrid keyword and vector search (SQLite FTS5 + sqlite-vec), then a reranker, wrapped as a LangChain retriever. The top 5 passages go to the answer model (`audioqa/lc.py`, `audioqa/pipeline.py`).
5. **Answer:** a LangChain chain (prompt template, `ChatOllama`, structured output) runs a local model through Ollama and returns a JSON answer with citations (`audioqa/lc.py`).
6. **Check:** citations that do not match a retrieved passage are dropped. If none are left, the app refuses (`audioqa/verify.py`).

The LangChain parts replaced earlier hand-written code only after an A/B test showed identical answers and rankings at equal latency: [eval/langchain_ab/RESULTS.md](eval/langchain_ab/RESULTS.md).

Design choices and the reasons for them: [docs/DECISIONS_V2.md](docs/DECISIONS_V2.md).

## Measured results

Held-out test: 60 AMI meetings, 1,037 questions (827 answerable, 210 unanswerable), run on Kaggle T4 GPUs. Full tables, intervals and limits: [eval/results/FINAL.md](eval/results/FINAL.md).

| Measure | Result |
|---|---|
| Transcription word error rate (4 meetings) | 20.2%, down from 27.1% for Whisper + pyannote |
| Right passage in top 5 (reference recording chosen) | 94.7% |
| Answer correctness, Qwen 3.5 9B top 5 | 51.0% (48.5–53.4) |
| Unanswerable questions correctly refused | 49.5% (42.0–57.1) |
| Time from adding a recording to the first answer, laptop | 26.1 s median, 12 recordings of 11–31 min, RTX 4070 Laptop |

## Run the tests

Python 3.12 or newer.

```bash
python -m pytest -q tests
```

The last run gave 114 passed and 14 skipped.

## Run the pipeline

`audioqa.pipeline.Pipeline` takes an index store, an embedder, an answer model and an optional reranker, then answers with `ask(question, recording_ids)`. The scripts in `eval/` show how to build each part. Requirements for a full run:

- [Ollama](https://ollama.com) with the answer model (`ollama pull qwen3.5:9b`).
- A GPU with about 8 GB of memory.
- The speech and search models from Hugging Face. The names are in `audioqa/config.py`.

There is no tested dependency list for the new pipeline yet. `eval/requirements-eval.txt` covers only the evaluation scripts.

## Evaluation

Scripts, question sets and results are in `eval/`. Start with [docs/EVALUATION_STATUS.md](docs/EVALUATION_STATUS.md). Results by stage: [speech](eval/results/SPEECH.md), [retrieval](eval/results/RETRIEVAL.md), [60-meeting library](eval/results/RETRIEVAL_LIBRARY.md), [answers](eval/results/ANSWER.md).

## Repository structure

<details>
<summary>Folders</summary>

| Path | Contents |
|---|---|
| `audioqa/` | Pipeline code: ingest, speech, retrieval, answer, citation check |
| `tests/` | CPU test suite (fakes, no models). Runs in CI |
| `eval/` | Evaluation scripts, question sets and results |
| `bench/` | Speech model benchmarks and the locked environment |
| `docs/` | Scope, decisions and evaluation status. `docs/archive/` holds superseded plans |
| `legacy/v1/` | First prototype (Whisper, pyannote, ChromaDB) and its `requirements.txt`. Kept for reference |
| `drafts/` | Unreviewed earlier code. Not used by the pipeline |

</details>