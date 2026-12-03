#!/usr/bin/env bash
# Session 12 part 2, A5: the calibration runs (options off, timeline on, short workload); stops at the first run that fails its check.
# Usage: bash experiments/session12_planner/phase_a5.sh   (from the repository root)
set -u
S=experiments/session12_planner; PL=experiments/session11_measure/placements; REF=experiments/session11_measure/runs/S1_off_r1
export WORKLOAD=$S/workload_cal.json
one() { bash $S/run_one.sh "$@" --reference $REF || { echo "A5 stopped at $1 ($(date +%H:%M:%S))"; exit 1; }; }
one CAL_p3_off $PL/P3_7b_bf16_pp3.yaml wifi
one CAL_p6_off $PL/P6_7b_bf16_pp6_interleaved.yaml wifi
one CAL_h2_off $PL/H2_7b_bf16_hybrid.yaml wifi
one CAL_t3_off $PL/T3_7b_bf16_tp3.yaml wifi
one CAL_t3_s2 $PL/T3_7b_bf16_tp3.yaml wifi --slots 2
one CAL_t3_pair $PL/T3_7b_bf16_tp3.yaml wifi --slots 2 --tp-interleave 2
echo "A5 done ($(date +%H:%M:%S))"
pgrep -fl "torch_tp" || echo "no engine process left on the M5"
