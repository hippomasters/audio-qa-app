set -u
for n in $(seq 1 180); do
 grep -q '^EXIT=' bench/logs/full.log && break
 sleep 5
done
if ! grep -q '^EXIT=' bench/logs/full.log; then echo 'prior batch did not exit'; exit 9; fi
bash bench/run-env.sh .venv/bin/python -u bench/speech_bench.py --model whisper --audio Test.mp3 --limit-seconds 10 --output bench/logs/smoke > bench/logs/smoke-whisper-fixed.log 2>&1
rc=$?; echo EXIT=$rc >> bench/logs/smoke-whisper-fixed.log
if [ "$rc" != 0 ]; then exit "$rc"; fi
bash bench/run-env.sh bash -c ' status=0
 for audio in Test.mp3 bench/audio/IS1009a.wav; do
 stem=$(basename "$audio"); log="bench/logs/full-whisper-$stem.log"
 .venv/bin/python -u bench/speech_bench.py --model whisper --audio "$audio" --output bench/logs/full > "$log" 2>&1
 rc=$?; echo EXIT=$rc >> "$log"; [ "$rc" = 0 ] || status=1
 done
 exit $status'
exit $?
