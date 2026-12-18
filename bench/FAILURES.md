# Failures seen and how each was resolved

1. Cohere and Nemotron, first smoke run (offline mode):
   `ValueError: Version 2 of 'kernels-community/activation' is not available in the local cache and Hugging Face Hub is in offline mode. Download the kernel while online first, or pass an explicit `revision=<commit>`.`
   Fix: `use_kernels=False` in `from_pretrained` (native PyTorch). Log: `logs/unverified_gpt_fallback_run/initial-smoke-cohere.log`.
2. faster-whisper, first smoke run:
   `RuntimeError: Library libcublas.so.12 is not found or cannot be loaded`
   Fix: install `nvidia-cublas-cu12` (and nvrtc cu12) in the venv; `run-env.sh` adds its path to `LD_LIBRARY_PATH`. Log: `logs/cublas12-install.log`.
3. Model download of `cohere-transcribe-2.0` needed several resume retries (network). Log: `logs/models.log`.

The earlier logs came from a worker run that used a disallowed fallback model. All numbers in `RESULTS.md` come from a fresh full re-run (`run_all.sh`, `logs/run_all.log`).
