#!/bin/bash
# The Ergo real-checkpoint TP gate (docs/ergo_plan.md): ergo_forward_check
# on the first WORLD nodes of the cluster config over the fabric bus, one
# rank per node, the same token ids on every rank. Every rank's per-layer
# state digests must agree bitwise.
#   fabric_ergo_forward.sh [--config CLUSTER.json] [--head-wrap "CMD"] OUT_DIR WORLD IDS_FILE [extra args...]
# IDS_FILE holds the comma-separated token ids and is staged to every rank.
# --head-wrap runs rank 0 under CMD (a profiler: "nsys profile -t cuda
# --cuda-graph-trace=node -o OUT/r0 --force-overwrite true").
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
. "$ROOT/scripts/cluster_env.sh" || exit 1
CONFIG=$(dgpp_config) || exit 1
if [[ "${1:-}" == "--config" ]]; then CONFIG="$2"; shift 2; fi
HEAD_WRAP=""
if [[ "${1:-}" == "--head-wrap" ]]; then HEAD_WRAP="$2"; shift 2; fi
case "$CONFIG" in /*) ;; *) CONFIG="$ROOT/$CONFIG" ;; esac
export DGPP_CLUSTER_CONFIG="$CONFIG"
USER_=$(dgpp_ssh_user) || exit 1
STAGE="$DGPP_STAGE_DIR"
OUT=${1:?OUT_DIR}; WORLD=${2:?WORLD}; IDS=${3:?IDS_FILE}; shift 3
NODE_LIST=$(dgpp_nodes --world "$WORLD") || exit 1
read -r -a NODES <<< "$NODE_LIST"
case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT" ;; esac
mkdir -p "$OUT"
BIN="${DGPP_BUILD_DIR:-$ROOT/build-ci}/ergo_forward_check"
MODEL=$(dgpp_model)
PORT=$DGPP_FABRIC_PORT
HEAD=${NODES[0]}
pids=()
for ((r=0; r<WORLD; r++)); do
  ip=${NODES[$r]}
  if [[ $r -eq 0 ]]; then
    # shellcheck disable=SC2086
    ( dgpp_run_rank 0 $HEAD_WRAP "$BIN" --model "$MODEL" --ids-file "$IDS" --world "$WORLD" --rank 0 --port "$PORT" "$@" > "$OUT/w${WORLD}_r0.log" 2>&1 ) &
    pids+=($!)
  else
    ssh -o BatchMode=yes "$USER_@$ip" "mkdir -p $STAGE" >/dev/null 2>&1
    RANK_ENV=$(dgpp_rank_prefix "$r") || exit 1
    scp -q "$BIN" "$USER_@$ip:$STAGE/ergo_forward_check"
    scp -q "$IDS" "$USER_@$ip:$STAGE/ergo_forward_check.ids"
    ( ssh -o BatchMode=yes "$USER_@$ip" "$RANK_ENV $STAGE/ergo_forward_check --model $MODEL --ids-file $STAGE/ergo_forward_check.ids --world $WORLD --rank $r --peer $HEAD --port $PORT $*" > "$OUT/w${WORLD}_r$r.log" 2>&1 ) &
    pids+=($!)
  fi
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "world $WORLD: exit $rc"
for ((r=0; r<WORLD; r++)); do
  echo "== rank $r"
  grep -h 'final hidden\|argmax ids\|^boot\|decode\|tokens:\|forward of\|live$\|^prefill\|graph batch\|fold bench\|ERROR\|ergo_forward_check:' "$OUT/w${WORLD}_r$r.log" | sed 's/^[0-9-]* [0-9:.]* //' | cut -c1-240
done
# A forward's report: the cross-rank digests must agree, and the merged
# argmax is the per-position best over the ranks' vocabulary slices.
if grep -q 'argmax ids' "$OUT/w${WORLD}_r0.log"; then
  python3 "$ROOT/scripts/forward_check_report.py" "$OUT" "$WORLD" || rc=1
fi
exit $rc
