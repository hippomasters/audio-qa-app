#!/usr/bin/env bash
# Stage 5 judging with GPT-6.3 Astra (few large calls; stops on usage limit, exit 2).
set -uo pipefail
cd "$(dirname "$0")/.."
export AQA_STAGE=final
PY="env -u PYTHONPATH .venv/bin/python -I"
for sub in kaggle calib; do
  AQA_SUB=$sub $PY eval/answer_judge_dedup.py run; rc=$?
  echo "JUDGE_$sub rc=$rc"
  [ $rc -eq 0 ] || { echo STAGE5_JUDGE_STOPPED; exit $rc; }
done
echo STAGE5_JUDGE_DONE
