#!/usr/bin/env bash
# Session 13, verify steps 3 and 4: cpu ranks on the M5 (one rank on 0.5B and 1.5B, a quantized file in both residency modes, a pipeline of mps and cpu).
# Usage: bash experiments/session13_igpu_cpu/cpu_runs.sh [extra hybrid_run flags for every run]   (from the repository root)
S=experiments/session13_igpu_cpu
P=$S/placements
R6=experiments/session6_hybrid/placements
R05="R0_qwen2.5-0.5b-bf16_cpu_r1 R0_qwen2.5-0.5b-bf16_mps_r1"
R15="R0_qwen2.5-1.5b-bf16_cpu_r1 R0_qwen2.5-1.5b-bf16_mps_r1"
bash $S/run_ref.sh C05_cpu_bf16_r1 $R6/R0_0.5b_cpu.yaml --reference $R05 "$@"
bash $S/run_ref.sh C05_cpu_fp32_r1 $P/C05_cpu_fp32.yaml --reference $R05 "$@"
bash $S/run_ref.sh C15_cpu_bf16_r1 $R6/R0_1.5b_cpu.yaml --reference $R15 "$@"
bash $S/run_ref.sh C15_cpu_fp32_r1 $P/C15_cpu_fp32.yaml --reference $R15 "$@"
bash $S/run_ref.sh G15_q8_mps_r1 $P/G15_q8_mps.yaml --reference "$@"
bash $S/run_ref.sh G15_q8_cpu_chunked_r1 $P/G15_q8_cpu.yaml --reference $S/runs/G15_q8_mps_r1 "$@"
bash $S/run_ref.sh G15_q8_cpu_dense_r1 $P/G15_q8_cpu.yaml --resident dense --reference $S/runs/G15_q8_cpu_chunked_r1 $S/runs/G15_q8_mps_r1 "$@"
for v in mps_cpu_bf16 mps_cpu_fp32 cpu_mps_bf16 cpu_mps_fp32; do
  bash $S/run_ref.sh PP15_${v}_r1 $P/PP15_$v.yaml --reference $R15 "$@"
done
