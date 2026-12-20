#!/usr/bin/env bash
# Wait until the laptop is on AC and the battery is at 80 % or more, then run the LangChain A/B laptop parts:
# generation latency (60 questions) and the retrieval test (119 questions), then score them.
# A run stops at once if the AC adapter is unplugged.
W="$HOME/Documents/Hermes/audio-qa-langchain"
MAIN="$HOME/Documents/Hermes/audio-qa-app"
PY="$HOME/.cache/audioqa-lc-venv/bin/python"
L="$W/eval/langchain_ab/laptop"
ac() { cat /sys/class/power_supply/ACAD/online; }
cap() { cat /sys/class/power_supply/BAT*/capacity | head -1; }
unload() { curl -s localhost:11434/api/generate -d '{"model":"qwen3.5:9b","keep_alive":0}' >/dev/null; }

run() {
  "$@" &
  local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if [ "$(ac)" != 1 ] && sleep 10 && [ "$(ac)" != 1 ]; then
      echo "$(date -Is) AC adapter unplugged: stopping"
      pkill -TERM -P "$pid"; kill "$pid"; sleep 5; unload
      echo STOPPED_AC_LOST; exit 2
    fi
    sleep 20
  done
  wait "$pid"
}

echo "$(date -Is) waiting for AC and battery >= 80 % (now AC=$(ac), $(cap) %)"
until [ "$(ac)" = 1 ] && [ "$(cap)" -ge 80 ]; do sleep 60; done
echo "$(date -Is) start: AC=$(ac), battery $(cap) %, profile $(cat /sys/firmware/acpi/platform_profile 2>/dev/null)"
if [ "$SKIP_GEN" != 1 ]; then
[ -d "$L/gen" ] && mv "$L/gen" "$L/gen_battery_partial_$(date +%s)"
if pgrep -f 'ollama runner' >/dev/null && [ -n "$(ollama ps | tail -n +2)" ]; then echo "a model is loaded by another job: not starting"; exit 1; fi
run bash "$MAIN/bench/run-env.sh" "$PY" -W ignore "$W/eval/langchain_ab/gen/run.py" \
    --local-data "$MAIN/eval/evidence_pilot/cloud_data" --out "$L/gen" > "$L/gen.log" 2>&1 || { echo GEN_FAILED; exit 1; }
grep -q AB_COMPLETE "$L/gen.log" || { echo GEN_INCOMPLETE; exit 1; }
fi
unload; sleep 5
run bash "$MAIN/bench/run-env.sh" "$PY" -W ignore "$W/eval/langchain_ab/search_ab.py" > "$L/search.log" 2>&1 || { echo SEARCH_FAILED; exit 1; }
grep -q SEARCH_AB_COMPLETE "$L/search.log" || { echo SEARCH_INCOMPLETE; exit 1; }
(cd "$W" && env -u PYTHONPATH HF_HUB_OFFLINE=1 "$PY" -W ignore eval/langchain_ab/score.py > "$L/score.log" 2>&1) || { echo SCORE_FAILED; exit 1; }
hermes send -t telegram "Audio Q&A LangChain A/B: the laptop runs are finished and scored. Results: $W/eval/langchain_ab/RESULTS.json" >/dev/null 2>&1
echo "$(date -Is) ALL_DONE"
