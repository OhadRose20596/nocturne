#!/usr/bin/env bash
# Session 13 part 2, Q5 residency: 1.5B Q4_K_M, 4 layers on the Surface with chunked and with dense weights, three repeats each, short workload.
# Usage: bash experiments/session13_igpu_cpu/p2_qr.sh   (from the repository root)
set -u
S=experiments/session13_igpu_cpu; PL=$S/placements; PY="$HOME/dev/nocturne-torch/bin/python"
export WORKLOAD=experiments/session12_planner/workload_cal.json PATH="/opt/homebrew/bin:$PATH"
if [ ! -f "$S/runs/QR15_ref_r1/record.json" ]; then
  echo "== QR15_ref_r1 ($(date +%H:%M:%S))"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --placement $PL/QR15_q4_m5_single.yaml --session-dir "$S" --run-id QR15_ref_r1 \
    --timeline --warmup 1 --workload "$WORKLOAD" --network loopback --ship-weights --stall-timeout 900 < /dev/null > "$S/runs_QR15_ref_r1.out" 2>&1
  echo "   exit $?"; mkdir -p "$S/runs/QR15_ref_r1" && mv "$S/runs_QR15_ref_r1.out" "$S/runs/QR15_ref_r1/operator.out"
fi
for R in 1 2 3; do
  for M in dense chunked; do
    bash $S/p2_run_one.sh "QR15_${M}_r$R" $PL/QR15_q4_${M}.yaml wifi --stall-timeout 1200 --reference $S/runs/QR15_ref_r1 < /dev/null || echo "   FAILED QR15_${M}_r$R"
  done
done
echo "QR done ($(date +%H:%M:%S))"
