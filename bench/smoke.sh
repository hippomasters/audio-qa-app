set +e
for model in cohere nemotron whisper pyannote; do
 .venv/bin/python -u bench/speech_bench.py --model "$model" --audio Test.mp3 --limit-seconds 10 --output bench/logs/smoke > "bench/logs/smoke-$model.log" 2>&1
 echo EXIT=$? >> "bench/logs/smoke-$model.log"
done
