#!/usr/bin/env bash
# Stage 5 laptop latency: 150 fixed random held-out questions for each configuration, then time to first chat.
set -euo pipefail
cd "$(dirname "$0")/.."
export AQA_STAGE=final AQA_LATENCY_N=150
PY=".venv/bin/python -I"
bench/run-env.sh $PY eval/answer_eval.py generate --model qwen3.5:9b --k 5
bench/run-env.sh $PY eval/answer_eval.py generate --model qwen3.5:9b --k 8
bench/run-env.sh $PY eval/answer_eval.py generate --model ministral-3:8b --k 5
bench/run-env.sh $PY eval/ttfc_eval.py
echo STAGE5_LAPTOP_DONE
