#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
unset PYTHONPATH HF_TOKEN
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYANNOTE_METRICS_ENABLED=0 OMP_NUM_THREADS=4
export PATH="$HOME/.hermes/tools/ffmpeg-9.0.1-linux-x64/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
exec "$HOME/.local/bin/omen-fanmax" "$@"
