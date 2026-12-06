#!/usr/bin/env bash
# Session 13 part 2: the work that needs no Surface, run while the Surface is off the network: three rounds of the configs without it, the TP control, the residency reference, the 32B profiles.
# Usage: nohup bash experiments/session13_igpu_cpu/p2_nosurface.sh > experiments/session13_igpu_cpu/phase_b/nosurface.log 2>&1 &   (from the repository root)
set -u
S=experiments/session13_igpu_cpu; PL=$S/placements; PY="$HOME/dev/nocturne-torch/bin/python"; B=$S/phase_b
export PATH="/opt/homebrew/bin:$PATH"
say() { echo "[night $(date +%H:%M:%S)] $*"; }
for R in 1 2 3; do bash $S/p2_round.sh $R $B/ids_nosurface.txt; done
say "rounds of the configs without the Surface done"
WORKLOAD=experiments/session12_planner/workload_cal.json bash $S/p2_run_one.sh D6_tp_m5_air_r1 $PL/D6_tp_m5_air_15b.yaml wifi --stall-timeout 900 \
  --reference experiments/session11_measure/runs/A5_p3_15b_wifi_r1 < /dev/null || echo "   FAILED D6_tp_m5_air_r1"
say "D6 control done"
echo "== QR15_ref_r1 ($(date +%H:%M:%S))"
"$PY" -m nocturne.engines.torch_tp.hybrid_run --placement $PL/QR15_q4_m5_single.yaml --session-dir "$S" --run-id QR15_ref_r1 \
  --timeline --warmup 1 --workload experiments/session12_planner/workload_cal.json --network loopback --ship-weights --stall-timeout 900 < /dev/null > "$S/runs_QR15_ref_r1.out" 2>&1
echo "   exit $?"; mkdir -p "$S/runs/QR15_ref_r1" && mv "$S/runs_QR15_ref_r1.out" "$S/runs/QR15_ref_r1/operator.out"
say "residency reference done"
"$PY" $S/p2_profile.py --hosts m5,air,gtx --model qwen2.5-32b-q4km --repeats 3 --out $S/phase_a
say "32B profiles of m5, air, gtx done"
say "all done without the Surface"
