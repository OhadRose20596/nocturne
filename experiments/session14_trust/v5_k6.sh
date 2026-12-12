#!/usr/bin/env bash
# Session 14 part 2, V5 at K 6: two runs of the chosen pipeline with the budget of gtx at 6.6 GB (PREDICTIONS.md, the K 6 note).
# Usage: bash experiments/session14_trust/v5_k6.sh   (from the repository root)
set -u
export PATH="/opt/homebrew/bin:$PATH"
PY="$HOME/dev/nocturne-torch/bin/python"
T=experiments/session14_trust
for r in 1 2; do
  id="V5_k6_b66_r$r"; echo "== $id $(date +%H:%M:%S)"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --session-dir "$T" --run-id "$id" --timeline --link-probe --warmup 1 --network wifi --placement "$T/placements/V5_pp3_choice_gtx66.yaml" --workload experiments/session11_measure/workload_w1.json --reference experiments/session11_measure/runs/S1_off_r1 --slots 6 > "$T/runs_$id.out" 2>&1
  echo "   exit $?: $(grep -o '[0-9]* tokens in [0-9.]* s' "$T/runs_$id.out" | tail -1)"
  mkdir -p "$T/runs/$id" && mv "$T/runs_$id.out" "$T/runs/$id/operator.out"
done
echo "== k6 done $(date +%H:%M:%S)"
