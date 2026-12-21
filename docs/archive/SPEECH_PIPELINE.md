# Speech pipeline

The `audioqa` package turns an audio or video file into a transcript.
Each word in the transcript has a speaker and a start and end time.
Measured results are in `eval/results/SPEECH.md`.

## Stages

| Stage | Module | What it does |
|---|---|---|
| Ingest | `ingest.py` | Checks the file. Decodes it with FFmpeg to 16 kHz mono. Names the recording by the hash of its content. |
| ASR | `asr.py` | Cohere Transcribe 2.0 makes words with times. |
| Diarization | `diarize.py` | Nemotron-3-Diarization finds who speaks and when. Turns can overlap. |
| Align | `align.py` | Gives each word the speaker that overlaps it most. Groups words into segments. |
| Transcript | `transcript.py` | Data model. Export to JSON, SRT and TXT. |

`baselines.py` has the comparison models (faster-whisper large-v3 and pyannote). Use them only for comparison.

## Use

```python
from audioqa import Transcriber

t = Transcriber()          # nothing is loaded yet
t.load()                   # load both models once; they stay on the GPU
tr = t.transcribe("meeting.mp4", progress=lambda stage, fraction: print(stage, fraction))
print(tr.timings)          # seconds per stage
open("meeting.srt", "w").write(tr.to_srt({"SPEAKER_00": "Aditya"}))
```

- `progress(stage, fraction)` gets the stages `ingest`, `asr`, `diarize` and `align`. `fraction` goes from 0.0 to 1.0.
- `tr.segments` is a list of segments. Each has `id`, `speaker`, `start`, `end`, `text` and `words`.
- A segment id is `<recording id>-<number>`. The same file with the same models gives the same ids.
- `Transcript.to_json()` and `Transcript.from_json()` save and load a transcript. The JSON also keeps the raw diarization turns.

## Rules in ingest

- The client file name is never used as a path. The stored file is `<hash>.wav` in the cache directory.
- The file type must be in the allowed list. Files over `AUDIOQA_MAX_UPLOAD_MB` (default 2048) are refused.
- Recordings over `AUDIOQA_MAX_DURATION_S` (default 4 hours) are refused. FFmpeg stops after the limit.

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `AUDIOQA_CACHE_DIR` | `~/.cache/audio-qa` | Where ingest keeps the decoded WAV files. |
| `AUDIOQA_ASR_BATCH` | 8 | Number of 35 s chunks that the ASR decodes at one time. A higher value is faster and uses more GPU memory. |
| `AUDIOQA_OFFLINE` | 1 | Load models from the local Hugging Face cache only. |
| `AUDIOQA_FFMPEG` | `ffmpeg` in PATH | Path of the FFmpeg program. |

## Run

On the laptop, run GPU jobs with `bench/run-env.sh`. It sets the fans to maximum and sets the offline environment.

```sh
bash bench/run-env.sh .venv/bin/python eval/speech_eval.py run --stack decided --repeat all
.venv/bin/python eval/speech_eval.py score
.venv/bin/python eval/speech_eval.py report
.venv/bin/python -m pytest tests          # CPU only, models are mocked
```

The first model use in Cohere and Nemotron needs `use_kernels=False` when the Hugging Face hub is offline (see `bench/FAILURES.md`).
