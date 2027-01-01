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
mkdir -p "$OUT" || exit 1
BIN="${DGPP_BUILD_DIR:-$ROOT/build-ci}/ergo_forward_check"
MODEL=$(dgpp_model) || exit 1
PORT=$DGPP_FABRIC_PORT
HEAD=${NODES[0]}
# Use the site's swap-limited scope for a sweep, as in serving. A
# per-run stage keeps a separate tuning build out of another check's path.
scope=()
tuning=0
for arg in "$@"; do
  case "$arg" in
    --verify-replay|--tune-prefetch|--tune-exl3-slots|--tune-exl3-groups|--tune-decode)
      if (( tuning )); then echo "choose one tuning sweep" >&2; exit 2; fi
      tuning=1
      mode=${arg#--tune-}
      ;;
  esac
done
staged=()
cleanup_tuning_peers() {
  local target
  for target in "${staged[@]}"; do
    ssh -o BatchMode=yes "$target" "rm -f $STAGE/ergo_forward_check $STAGE/ergo_forward_check.ids && rmdir $STAGE" ||
      echo "WARN: could not remove tuning files at $target:$STAGE" >&2
  done
}
if (( tuning )); then
  STAGE="$STAGE/ergo-tune-$$"
  trap cleanup_tuning_peers EXIT
  if [[ "${DGPP_NO_SWAP:-0}" == 1 ]]; then
    scope=(systemd-run --user --scope --quiet --property=MemorySwapMax=0 --)
  fi
  git -C "$ROOT" rev-parse HEAD > "$OUT/source.txt" || exit 1
  sha256sum "$BIN" > "$OUT/binary.sha256" || exit 1
  sha256sum "$IDS" > "$OUT/prompt.sha256" || exit 1
  printf '%q ' "$MODEL" "$@" > "$OUT/options.txt"
fi
# Stage every peer before starting rank zero. A failed copy must not
# leave other ranks waiting for the fabric rendezvous.
prefix=()
for ((r=1; r<WORLD; r++)); do
  target="$USER_@${NODES[$r]}"
  prefix[$r]=$(dgpp_rank_prefix "$r") || exit 1
  if (( tuning )); then
    ssh -o BatchMode=yes "$target" "mkdir -p $DGPP_STAGE_DIR && mkdir -m 700 $STAGE" || exit 1
    staged+=("$target")
  else
    ssh -o BatchMode=yes "$target" "mkdir -p $STAGE" || exit 1
  fi
  scp -q "$BIN" "$target:$STAGE/ergo_forward_check" || exit 1
  scp -q "$IDS" "$target:$STAGE/ergo_forward_check.ids" || exit 1
done
# Counter snapshots bracket the entire sweep, outside all measured work.
# They provide context only. No flag timing or NIC counter enters the score.
before_ok=0
if (( tuning )); then
  if bash "$ROOT/scripts/roce_counters.sh" snapshot --world "$WORLD" > "$OUT/roce-before.txt"; then before_ok=1; fi
fi
remote_args=
if (( $# )); then printf -v remote_args ' %q' "$@"; fi
pids=()
for ((r=0; r<WORLD; r++)); do
  ip=${NODES[$r]}
  if [[ $r -eq 0 ]]; then
    # shellcheck disable=SC2086
    ( dgpp_run_rank 0 "${scope[@]}" $HEAD_WRAP "$BIN" --model "$MODEL" --ids-file "$IDS" --world "$WORLD" --rank 0 --port "$PORT" "$@" > "$OUT/w${WORLD}_r0.log" 2>&1 ) &
    pids+=($!)
  else
    ( ssh -o BatchMode=yes "$USER_@$ip" "${prefix[$r]} ${scope[*]} $STAGE/ergo_forward_check --model $MODEL --ids-file $STAGE/ergo_forward_check.ids --world $WORLD --rank $r --peer $HEAD --port $PORT$remote_args" > "$OUT/w${WORLD}_r$r.log" 2>&1 ) &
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
# A sweep is complete only when every rank reports the same ordered work.
if (( tuning && rc == 0 )); then
  if bash "$ROOT/scripts/roce_counters.sh" snapshot --world "$WORLD" > "$OUT/roce-after.txt" &&
      (( before_ok )) && [[ -s "$OUT/roce-before.txt" && -s "$OUT/roce-after.txt" ]]; then
    python3 "$ROOT/scripts/roce_report.py" "$OUT/roce-before.txt" "$OUT/roce-after.txt" > "$OUT/roce-delta.txt" ||
      echo "WARN: could not compare RoCE counters" >&2
  else
    echo "WARN: incomplete RoCE snapshots, counter deltas unavailable" >&2
  fi
  if [[ "$mode" == --verify-replay ]]; then
    python3 "$ROOT/scripts/forward_check_report.py" "$OUT" "$WORLD" --replay "$@" || rc=1
  else
    python3 "$ROOT/scripts/spark_tune.py" "$OUT" --world "$WORLD" --mode "$mode" --json-out "$OUT/$mode.json" || rc=1
  fi
fi
# A forward's report: the cross-rank digests must agree, and the merged
# argmax is the per-position best over the ranks' vocabulary slices.
if grep -q 'argmax ids' "$OUT/w${WORLD}_r0.log"; then
  python3 "$ROOT/scripts/forward_check_report.py" "$OUT" "$WORLD" || rc=1
fi
exit $rc
