#!/usr/bin/env bash
# Run from the GLM model directory on the pod after starting reference and project.
set -euo pipefail
export PYTHONPATH=mix7:.:exllamav3 CUDA_CACHE_MAXSIZE=4294967296
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True EXL3_QT_OPTIMIZED=1
exec 9>mix7/build.lock
flock -n 9
sha=$(sha256sum mix7/cal.pt | cut -d' ' -f1)
wait_for_stage() {
  local marker=$1 pid=$2
  until [[ -f $marker ]]; do
    if ! kill -0 "$pid" 2>/dev/null || [[ $(ps -p "$pid" -o stat=) == Z* ]]; then
      echo "Stopped because stage failed to produce $marker" >&2
      exit 1
    fi
    sleep 10
  done
  [[ $(cat "$marker") == "$sha" ]]
}
wait_for_stage mix7/project.complete "$1"
echo "Running expert pilot $(date -u)"
python -u mix7/mix_pack.py pilot >mix7/pilot.log 2>&1
echo "Pilot passed, waiting for reference $(date -u)"
wait_for_stage "mix7/reference-$sha/complete" "$2"
echo "Full fit starting $(date -u)"
python -u mix7/mix_pack.py fit >mix7/build.log 2>&1
echo "Full fit complete $(date -u)"
