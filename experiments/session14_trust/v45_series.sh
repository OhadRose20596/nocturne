#!/usr/bin/env bash
# Session 14 part 2, V4 and V5: the hybrid with the TP group on the best link at K 1 and 2, then the planner's pipeline at K 1 to 6.
# Usage: bash experiments/session14_trust/v45_series.sh [v4|v5|all]   (from the repository root; a run that has a record is skipped)
set -u
export PATH="/opt/homebrew/bin:$PATH"
PY="$HOME/dev/nocturne-torch/bin/python"
T=experiments/session14_trust
W=experiments/session11_measure/workload_w1.json
REF=experiments/session11_measure/runs/S1_off_r1
run() {
  id="$1"; shift
  if [ -f "$T/runs/$id/record.json" ]; then echo "== $id exists, skipped"; return 0; fi
  t0=$(date +%s); echo "== $id $(date +%H:%M:%S)"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --session-dir "$T" --run-id "$id" --timeline --link-probe --warmup 1 --network wifi "$@" > "$T/runs_$id.out" 2>&1 &
  OP=$!
  while kill -0 "$OP" 2>/dev/null; do
    sleep 5
    if [ $(( $(date +%s) - t0 )) -ge 2700 ]; then echo "   over 2700 s: ending the operator"; kill -TERM "$OP"; sleep 60; kill -9 "$OP" 2>/dev/null; break; fi
  done
  wait "$OP"; echo "   exit $? after $(( $(date +%s) - t0 )) s: $(grep -o '[0-9]* tokens in [0-9.]* s' "$T/runs_$id.out" | tail -1)"
  mkdir -p "$T/runs/$id" && mv "$T/runs_$id.out" "$T/runs/$id/operator.out"
}
floor() {
  .venv/bin/python "$T/arpair.py" "$1" "$2" "$T/v3/floor_${1}_${2}_$3.json" 2>&1 | grep -E "our transport, this|no result|did not" | cut -c1-110 | sed "s/^/   floor $1 $2 $3: /"
}
H="$T/placements/V4_hybrid_m5_tp_air_gtx.yaml"
P="$T/placements/V5_pp3_choice.yaml"
case "${1:-all}" in v4|all)
  floor air gtx v4_before; floor m5 air v4_before; floor m5 gtx v4_before
  run PRE_v4_hybrid --placement "$H" --subset 2 --tokens 8 --long 1 --fixed 32 --no-ship-weights
  for r in 1 2 3; do run "V4_hybrid_k1_r$r" --placement "$H" --workload "$W" --reference "$REF" --slots 1; done
  for r in 1 2 3; do run "V4_hybrid_k2_r$r" --placement "$H" --workload "$W" --reference "$REF" --slots 2; done
  floor air gtx v4_after ;;
esac
case "${1:-all}" in v5|all)
  for r in 1 2; do
    for k in 1 2 3 4 5 6; do run "V5_k${k}_r$r" --placement "$P" --workload "$W" --reference "$REF" --slots "$k"; done
  done
  run V5_k3_r3 --placement "$P" --workload "$W" --reference "$REF" --slots 3
  floor m5 air v5_after; floor m5 gtx v5_after; floor air gtx v5_after ;;
esac
echo "== v45 series done $(date +%H:%M:%S)"
