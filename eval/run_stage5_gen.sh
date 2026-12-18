#!/usr/bin/env bash
# Stage 5: retrieval + generation for the held-out final set (one GPU job at a time, fans at max via run-env.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
export AQA_STAGE=final
PY=".venv/bin/python -I"
mkdir -p eval/results/final
[ -f eval/results/final/retrieval.json ] || bench/run-env.sh $PY eval/answer_eval.py retrieve
bench/run-env.sh $PY eval/answer_eval.py generate --model qwen3.5:9b --k 5
bench/run-env.sh $PY eval/answer_eval.py generate --model qwen3.5:9b --k 8
bench/run-env.sh $PY eval/answer_eval.py generate --model ministral-3:8b --k 5
echo STAGE5_GEN_DONE
