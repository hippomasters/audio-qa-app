# Speech latency benchmark

Run from the repo root:

```sh
bash bench/run-env.sh .venv/bin/python bench/speech_bench.py --model cohere --audio Test.mp3 --output bench/logs/full
```

`--model`: `cohere`, `nemotron`, `whisper`, or `pyannote`.
`--limit-seconds` is for smoke checks only. Full measurements do not use it.
The launcher sets max fans for the command, restores automatic fans at exit,
removes inherited `PYTHONPATH`, enables offline inference, disables pyannote
telemetry, and adds venv-local NVIDIA library paths. No OS configuration changed.

## Measurement boundaries

- Each model/audio pair runs in a separate Python process. Models run sequentially.
- Cold = first inference after loading the model in that process. Warm = second
  inference on the same full recording with that model retained. Warm load is 0.
- This is process-cold, not a reboot, a disk-cache flush, or a model download.
  The operating-system file cache and installed binary caches can be warm.
- Load time includes model-specific imports, processor creation, weight loading,
  and transfer to CUDA. It excludes shared NumPy/PyTorch imports and CUDA context
  initialization. CUDA is synchronized at the end of load and around inference.
- Processing includes feature extraction, inference, timestamp alignment / speaker
  segment extraction, and materializing the complete output. Audio decoding is
  done first with FFmpeg (16 kHz mono float32), outside the timer. JSON writes are
  outside the timer. The returned output is saved beside every measurement.
- RTF = processing seconds / decoded audio seconds. Lower is faster.
- Device VRAM is the total memory used on GPU 0, sampled via NVML every 20 ms
  during load and inference separately. It includes the CUDA context, caches,
  CTranslate2 allocations, and desktop usage; it is not an incremental model-only
  value. Sub-sample transient peaks can be missed. PyTorch allocated-memory peaks
  are also recorded in JSON but exclude CTranslate2 allocations. Warm inference
  retains the CUDA allocator cache. Model-load VRAM is blank for warm rows.
- One cold and one warm run per model/audio pair; no averaging or tuning sweep.
- CPU compute threads: PyTorch 4, CTranslate2 4, OMP 4. Seed: 0.

## Model settings

- Cohere Transcribe 2.0: Transformers, BF16, CUDA, greedy default generation,
  English, verbatim, batch size 1. Fixed non-overlapping 30 s input slices; native
  word alignment (`return_alignment_logits=True` and `align_word_timestamps`).
  Input slicing bounds memory on the 8 GiB GPU; it is not the processor's default
  whole-file/quiet-point batching. Offsets are saved in the output JSON.
- Nemotron-3-Diarization: Transformers, checkpoint-default FP32, CUDA,
  full-file input with checkpoint's internal chunking; checkpoint offline
  chunk length 340, right context 40, FIFO 40, update period 300.
- Both Transformers models use `use_kernels=False` for native PyTorch execution
  without fetching extra Hub kernels during offline inference. No torch.compile.
- faster-whisper large-v3: CTranslate2, FP16, CUDA, unbatched, beam size 5,
  English, word timestamps enabled, VAD disabled; full-file input.
- pyannote speaker-diarization-community-1: checkpoint defaults, CUDA; full-file
  waveform input. Regular diarization segments are saved; default TF32 behavior
  is unchanged. The pipeline also computes its normal exclusive output.

These settings are not claimed to be accuracy-matched or speed-optimized.
No ASR, diarization, or downstream answer accuracy is scored in this task.

## Inputs and reproducibility

- `Test.mp3`: original repo file.
- `bench/audio/IS1009a.wav`: full 838.8333125 s AMI Mix-Headset recording,
  moved out of the prior attempt's `.venv`. Verified sample-for-sample against
  raw `test-00000-of-00003.parquet`, row index 5. Its first and last reference
  speech times are 54.95 and 805.72 s. See `logs/ami-provenance.log`.
- `audioqa/` and `eval/` are not modified.
- Exact installed packages: `requirements.lock.txt`. Install with
  `uv pip install --python .venv/bin/python -r bench/requirements.lock.txt`.
- FFmpeg and NVIDIA driver are host dependencies, not Python lock entries.
  Versions, input checksums, and model revisions are in `environment.json`.
- Model prefetch: `fetch_models.py`; it reads the existing private token file only
  for pyannote downloads. The token is not used by offline measurement, printed,
  or stored here. `logs/prev_attempt/` preserves the previous attempt's files.
- Initial failures and subsequent verification are recorded in `FAILURES.md`.
