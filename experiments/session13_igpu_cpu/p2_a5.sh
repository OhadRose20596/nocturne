#!/usr/bin/env bash
# Session 13 part 2, A5: calibration runs for the Surface (the M5, a few layers on the Surface, the M5 again; options off, short workload); stops at the first failed check.
# Usage: bash experiments/session13_igpu_cpu/p2_a5.sh   (from the repository root)
set -u
S=experiments/session13_igpu_cpu; PL=$S/placements
export WORKLOAD=experiments/session12_planner/workload_cal.json
R15=experiments/session11_measure/runs/A5_p3_15b_wifi_r1; R7=experiments/session11_measure/runs/S1_off_r1
one() { bash $S/p2_run_one.sh "$@" < /dev/null || { echo "A5 stopped at $1 ($(date +%H:%M:%S))"; exit 1; }; }
one CAL15_s2 $PL/CAL15_s2.yaml wifi --reference $R15
one CAL15_s8 $PL/CAL15_s8.yaml wifi --reference $R15
one CAL7_s1 $PL/CAL7_s1.yaml wifi --reference $R7
one CAL7_s3 $PL/CAL7_s3.yaml wifi --reference $R7
echo "A5 done ($(date +%H:%M:%S))"
pgrep -f "nocturne.engines.torch_tp" > /dev/null && echo "an engine process is left on the M5" || echo "no engine process left on the M5"
