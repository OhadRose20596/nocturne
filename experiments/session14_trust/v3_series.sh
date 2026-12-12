#!/usr/bin/env bash
# Session 14 part 2, V3: the TP ladder. Per rung: the floor of its links, a cache fill, three runs with the recorder, one without, the floor again.
# Usage: bash experiments/session14_trust/v3_series.sh [rungs, default "3 5 6 1 0"]   (from the repository root; a run that has a record is skipped)
set -u
export PATH="/opt/homebrew/bin:$PATH"
PY="$HOME/dev/nocturne-torch/bin/python"
T=experiments/session14_trust
W=experiments/session11_measure/workload_w1.json
REF=experiments/session11_measure/runs/S1_off_r1
LIMIT=2700
run() {
  id="$1"; shift
  if [ -f "$T/runs/$id/record.json" ]; then echo "== $id exists, skipped"; return 0; fi
  echo "== $id $(date +%H:%M:%S)"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --session-dir "$T" --run-id "$id" "$@" > "$T/runs_$id.out" 2>&1 &
  OP=$!; n=0
  while kill -0 "$OP" 2>/dev/null; do
    sleep 10; n=$((n + 10))
    if [ "$n" -ge "$LIMIT" ]; then echo "   over $LIMIT s: ending the operator"; kill -TERM "$OP"; sleep 60; kill -9 "$OP" 2>/dev/null; break; fi
  done
  wait "$OP"; echo "   exit $? after about $n s"
  mkdir -p "$T/runs/$id" && mv "$T/runs_$id.out" "$T/runs/$id/operator.out"
}
floor() {
  .venv/bin/python "$T/arpair.py" "$1" "$2" "$T/v3/floor_${1}_${2}_$3.json" 2>&1 | grep -E "our transport, this|no result|did not" | cut -c1-110 | sed "s/^/   floor $1 $2 $3: /"
}
rung() {
  name="$1"; pl="$2"; net="$3"; shift 3
  for p in "$@"; do floor ${p%-*} ${p#*-} "${name}_before"; done
  [ "$net" = wifi ] && run "PRE_${name}" --placement "$pl" --timeline --link-probe --warmup 1 --subset 2 --tokens 8 --long 1 --fixed 32 --network "$net" --ship-weights
  for r in 1 2 3; do
    run "V3_${name}_tl_r$r" --placement "$pl" --workload "$W" --warmup 1 --link-probe --network "$net" --reference "$REF" --timeline
  done
  run "V3_${name}_off_r1" --placement "$pl" --workload "$W" --warmup 1 --link-probe --network "$net" --reference "$REF"
  for p in "$@"; do floor ${p%-*} ${p#*-} "${name}_after"; done
}
mkdir -p "$T/v3"
for g in ${1:-3 5 6 1 0}; do
  case "$g" in
    3) rung r3_tp2_m5_air_21_7 "$T/placements/V3_r3_tp2_m5_air.yaml" wifi m5-air ;;
    5) rung r5_tp2_m5_gtx "$T/placements/V3_r5_tp2_m5_gtx.yaml" wifi m5-gtx ;;
    6) rung r6_tp3 experiments/session11_measure/placements/T3_7b_bf16_tp3.yaml wifi m5-air m5-gtx air-gtx ;;
    1) rung r1_tp2_m5_loop "$T/placements/B4_7b_tp2.yaml" loopback ;;
    0) rung r0_single_m5 "$T/placements/B4_7b_single.yaml" loopback ;;
  esac
done
echo "== series done $(date +%H:%M:%S)"
