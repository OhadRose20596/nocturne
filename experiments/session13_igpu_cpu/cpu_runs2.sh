#!/usr/bin/env bash
# Session 13, verify steps 3 and 4, second pass: the runs of cpu_runs.sh that did not run (a session 6 reference that never completed; the measured RAM budget with apps open).
# Usage: bash experiments/session13_igpu_cpu/cpu_runs2.sh   (from the repository root). The budget flags are stated per run and recorded in its args
S=experiments/session13_igpu_cpu
P=$S/placements
R6=experiments/session6_hybrid/placements
R05="R0_qwen2.5-0.5b-bf16_cpu_r1 R0_qwen2.5-0.5b-bf16_mps_r2"
R15="R0_qwen2.5-1.5b-bf16_cpu_r1 R0_qwen2.5-1.5b-bf16_mps_r1"
WIDE="--ram-fraction 1.0 --os-reserve-gib 0.5"
bash $S/run_ref.sh C05_cpu_bf16_r2 $R6/R0_0.5b_cpu.yaml --reference $R05
bash $S/run_ref.sh C05_cpu_fp32_r2 $P/C05_cpu_fp32.yaml --reference $R05
bash $S/run_ref.sh PP15_cpu_mps_bf16_r2 $P/PP15_cpu_mps_bf16.yaml $WIDE --reference $R15
bash $S/run_ref.sh PP15_mps_cpu_fp32_r2 $P/PP15_mps_cpu_fp32.yaml $WIDE --reference $R15 $S/runs/PP15_mps_cpu_bf16_r1
bash $S/run_ref.sh PP15_cpu_mps_fp32_r2 $P/PP15_cpu_mps_fp32.yaml $WIDE --reference $R15 $S/runs/PP15_cpu_mps_bf16_r2
bash $S/run_ref.sh C15_cpu_fp32_r2 $P/C15_cpu_fp32.yaml $WIDE --reference $R15
