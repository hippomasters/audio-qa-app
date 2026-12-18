# Audio Q&A

Ask questions about a recording. Get an answer that cites the speaker and the time, or a plain "the recording does not say" when the answer is not there. All processing runs on your own computer.

**Status: working prototype, not a packaged app.** There is no user interface and no one-command installer yet. What exists is the processing pipeline, its tests and an evaluation harness. The app scope is in [docs/SCOPE.md](docs/SCOPE.md).

## How it works

1. **Ingest:** decode audio or video to WAV (`audioqa/ingest.py`).
2. **Transcribe and label speakers:** Cohere Transcribe 2.0 and NVIDIA Nemotron-3-Diarization. Whisper + pyannote are kept only as a comparison baseline (`audioqa/transcriber.py`, `asr.py`, `diarize.py`).
3. **Index:** split the transcript into passages and store them for keyword and vector search (`audioqa/retrieval/`).
4. **Retrieve:** hybrid keyword and vector search, then a reranker. The top 5 passages go to the answer model (`audioqa/pipeline.py`).
5. **Answer:** a local model run through Ollama writes a JSON answer with citations (`audioqa/answer.py`).
6. **Check:** citations that do not match a retrieved passage are dropped. If none are left, the app refuses (`audioqa/verify.py`).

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

**Main limit:** the answer step is weak. About half of the answers are wrong or incomplete, and about half of the unanswerable questions still get an answer. The scores come from one AI judge (GPT-6.3 Astra), checked against 100 human labels. Agreement was moderate: kappa 0.52 for correctness. Search across the whole library, without choosing the recording, finds the right passage far less often (40.0% in the top 5).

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

## Older scripts

`create_timeline.py`, `transcribe_hf.py`, `index_transcript.py` and `ask_question.py` in the repo root are the first version (Whisper, pyannote, ChromaDB). They are kept for reference. `requirements.txt` belongs to that version.
