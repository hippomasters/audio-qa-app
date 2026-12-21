# Audio Q&A

[![tests](https://github.com/hippomasters/audio-qa-app/actions/workflows/tests.yml/badge.svg)](https://github.com/hippomasters/audio-qa-app/actions/workflows/tests.yml)

Ask questions about a meeting recording. Each answer cites who said it and when. If the recording does not contain the answer, the app says so instead of guessing. Everything runs locally on your own GPU.

## How it works

<p align="center"><img src="docs/images/pipeline.svg" width="900" alt="Adding a recording decodes, transcribes, labels speakers and indexes passages. A question runs hybrid search, a reranker, a local answer model and a citation check, then answers with speaker and time."></p>

1. **Ingest:** decode audio or video to WAV.
2. **Transcribe and label speakers:** Cohere Transcribe 2.0 for speech, NVIDIA Nemotron-3-Diarization for speakers. Every word gets a speaker and a timestamp.
3. **Index:** speaker-turn passages go into one SQLite file with keyword search (FTS5) and vector search (sqlite-vec).
4. **Retrieve:** hybrid search fuses both rankings, then Qwen3-Reranker picks the best 5 passages.
5. **Answer:** a local model through Ollama, run as a LangChain chain with structured output, writes the answer with citations.
6. **Check:** each citation must match a retrieved passage, so every answer points to a real moment in the recording.

## Results

Speech scores: four AMI meetings. Search and timing: 60 AMI meetings and 1,037 held-out questions.

| | Result |
|---|---|
| Transcription word error rate | **20.2 %**, against 27.1 % for Whisper + pyannote |
| Words given the right speaker | **93.3 %**, against 88.6 % for Whisper + pyannote |
| Right passage found in the top 5 | **94.7 %** |
| Time from new recording to first answer (RTX 4070 Laptop) | **26 s** median for 11–31 minute meetings |

Full evaluation: [eval/results/FINAL.md](eval/results/FINAL.md).

## Run it

Requirements: Python 3.12+, [Ollama](https://ollama.com) with `qwen3.5:9b`, and a GPU with 8 GB of memory. Model names are in `audioqa/config.py`.

```python
from audioqa.pipeline import Pipeline
# Build the store, embedder, reranker and answer model as in eval/, then:
answer = pipeline.ask("Who proposed the final design?", recording_ids=["IS1009a"])
```

Tests (CPU only, no models):

```bash
python -m pytest -q tests
```

<details>
<summary>Repository structure</summary>

| Path | Contents |
|---|---|
| `audioqa/` | Pipeline: ingest, speech, retrieval, answer, citation check |
| `tests/` | Test suite, runs in CI |
| `eval/` | Evaluation scripts, question sets and results |
| `bench/` | Speech model benchmarks |
| `docs/` | Scope and design decisions |
| `legacy/v1/` | First prototype (Whisper, pyannote, ChromaDB) |

</details>
