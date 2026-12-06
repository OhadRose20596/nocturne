#!/usr/bin/env bash
# Session 13 part 2, D6 (diagnostic): 1.5B bf16 as one TP group of the M5 (mps) and the Surface (cpu), and the control on the M5 and the Air; short workload, one run each.
# Usage: bash experiments/session13_igpu_cpu/p2_d6.sh   (from the repository root)
set -u
S=experiments/session13_igpu_cpu; PL=$S/placements
export WORKLOAD=experiments/session12_planner/workload_cal.json
REF=experiments/session11_measure/runs/A5_p3_15b_wifi_r1
bash $S/p2_run_one.sh D6_tp_m5_air_r1 $PL/D6_tp_m5_air_15b.yaml wifi --stall-timeout 900 --reference $REF < /dev/null || echo "   FAILED D6_tp_m5_air_r1"
bash $S/p2_run_one.sh D6_tp_m5_surface_r1 $PL/D6_tp_m5_surface_15b.yaml wifi --stall-timeout 1200 --reference $REF < /dev/null || echo "   FAILED D6_tp_m5_surface_r1"
echo "D6 done ($(date +%H:%M:%S))"
