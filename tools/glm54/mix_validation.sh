#!/usr/bin/env bash
set -euo pipefail
d=mix7/eval
exec 9>"$d/lock"
flock -n 9
until grep -q '^dev ready' "$d/dev.log"; do
  kill -0 "$1" || exit 1
  sleep 5
done
for arm in bf16 v2 original; do
  if ! grep -qs "^complete $arm" "$d/$arm.log"; then
    date -u
    python -u mix7/mix_forward.py "$arm" > "$d/$arm.log" 2>&1
  fi
done
date -u
python -u mix7/mix_score.py hold > "$d/hold-score.log" 2>&1
echo finished
