#!/usr/bin/env bash
# Runs every model on every audio file; one process per (model, audio). Run via: bash bench/run-env.sh bash bench/run_all.sh
cd "$(dirname "$0")/.."
status=0
mkdir -p bench/logs/full
for model in cohere nemotron pyannote whisper; do
 for audio in Test.mp3 bench/audio/IS1009a.wav; do
  stem=$(basename "$audio"); log="bench/logs/full-$model-$stem.log"
  .venv/bin/python -u bench/speech_bench.py --model "$model" --audio "$audio" --output bench/logs/full > "$log" 2>&1
  rc=$?; echo EXIT=$rc >> "$log"; [ "$rc" = 0 ] || status=1
 done
done
echo EXIT=$status
exit $status
