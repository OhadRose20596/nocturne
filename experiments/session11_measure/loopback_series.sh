#!/usr/bin/env bash
# Session 11 part 1, verify step 3 and 4: every new flag on and off on the M5 loopback (1.5B Q8_0), then three repeats with all flags.
# Usage: [PRE=LF] bash experiments/session11_measure/loopback_series.sh pp3|tp3   (from the repository root; run ids start with PRE)
set -u
P="$1"
PRE="${PRE:-LF}"
PY="$HOME/dev/nocturne-torch/bin/python"
S=experiments/session11_measure
PL=experiments/session10_cuda_pair/placements/S10_q8_15b_$P.yaml
W=$S/workload_w1.json
SMALL="--subset 4 --tokens 16 --long 1 --fixed 32"
run() {
  id="$1"; shift
  if [ -f "$S/runs/$id/record.json" ]; then echo "== $id exists, skipped"; return 0; fi
  echo "== $id: $*"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --placement "$PL" --session-dir "$S" --run-id "$id" "$@" > "$S/runs_$id.out" 2>&1
  echo "   exit $? $(grep -c 'tokens$' "$S/runs_$id.out") prompts"
  mkdir -p "$S/runs/$id" && mv "$S/runs_$id.out" "$S/runs/$id/operator.out"
}
[ -f "$S/runs/${PRE}_${P}_base/record.json" ] || run "${PRE}_${P}_base" --subset 8 --tokens 32 --long 3 --fixed 96
run "${PRE}_${P}_s_base" $SMALL
run "${PRE}_${P}_s_tl" $SMALL --timeline --reference "${PRE}_${P}_s_base"
run "${PRE}_${P}_s_probe" $SMALL --link-probe --reference "${PRE}_${P}_s_base"
run "${PRE}_${P}_s_warm" $SMALL --warmup 2 --reference "${PRE}_${P}_s_base"
run "${PRE}_${P}_s_net" $SMALL --network loopback --reference "${PRE}_${P}_s_base"
run "${PRE}_${P}_s_cold" $SMALL --timeline --cold-cache --reference "${PRE}_${P}_s_base"
run "${PRE}_${P}_s_tl2" $SMALL --timeline --reference "${PRE}_${P}_s_base"
run "${PRE}_${P}_wl" --workload "$W" --reference "${PRE}_${P}_base"
for r in 1 2 3; do
  run "${PRE}_${P}_all_r$r" --timeline --link-probe --warmup 1 --workload "$W" --network loopback --ship-weights --reference "${PRE}_${P}_base"
done
pgrep -fl "torch_tp" || echo "no engine process left"
