#!/usr/bin/env bash
# Kaggle allows 2 batch GPU sessions at a time. Push each kernel dir as soon as a slot is free.
cd "$(dirname "$0")"
K="$HOME/.local/bin/kaggle"
for k in "$@"; do
  while true; do
    out=$("$K" kernels push -p "$k" 2>&1)
    echo "$(date -Is) $k: $out"
    echo "$out" | grep -q "successfully pushed" && break
    sleep 120
  done
done
echo PUSH_ALL_DONE
