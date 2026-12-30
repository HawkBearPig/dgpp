#!/bin/bash
# Run independent cache and expert studies in a fresh scratch directory.
set -eu
export CUDA_CACHE_MAXSIZE=4294967296
python -u compare.py >cache.log 2>&1 &
cache_pid=$!
python -u capture.py >capture.log 2>&1 &
capture_pid=$!
wait_for_result() {
  until test -s "$1"; do
    if ! kill -0 "$capture_pid" 2>/dev/null; then
      test -s "$1" || { tail -20 capture.log; exit 1; }
    fi
    sleep 10
  done
}
for pair in 3:3 26:54 53:81 77:105; do
  layer=${pair%:*}
  step=${pair#*:}
  wait_for_result sensitivity/step$step.st
  count=16
  if [[ $layer == 77 ]]; then
    wait_for_result sensitivity/final.st
    count=256
  fi
  python -u pilot.py "$layer" --experts "$count" >pilot$layer.log 2>&1
done
wait "$capture_pid"
wait "$cache_pid"
