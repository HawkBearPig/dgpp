#!/usr/bin/env bash
set -eu
d=mix7/eval
python -u mix7/mix_smoke.py >"$d/smoke.log" 2>&1
until grep -q '^dev ready' "$d/dev.log"; do
  kill -0 "$1" || exit 1
  sleep 5
done
python -u mix7/mix_score.py dev >"$d/dev-score.log" 2>&1
