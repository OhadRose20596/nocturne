#!/usr/bin/env bash
# Session 13, the final engine (after the review fixes): the recorded mps run and the cpu checks once more, the same tokens.
# Usage: bash experiments/session13_igpu_cpu/cpu_runs4.sh   (from the repository root)
S=experiments/session13_igpu_cpu
P=$S/placements
R6=experiments/session6_hybrid/placements
WIDE="--ram-fraction 1.0 --os-reserve-gib 0.5"
bash $S/run_one.sh B_hybrid_final_r1 experiments/session10_cuda_pair/placements/S10_q8_15b_hybrid.yaml --reference $S/runs/B_hybrid_before_r1
bash $S/run_ref.sh C05_cpu_bf16_r4 $R6/R0_0.5b_cpu.yaml --reference R0_qwen2.5-0.5b-bf16_cpu_r1
bash $S/run_ref.sh C05_cpu_fp32_r3 $P/C05_cpu_fp32.yaml --reference R0_qwen2.5-0.5b-bf16_cpu_r1 R0_qwen2.5-0.5b-bf16_mps_r2 $S/runs/C05_cpu_fp32_r2
bash $S/run_ref.sh C15_cpu_bf16_r3 $R6/R0_1.5b_cpu.yaml --reference R0_qwen2.5-1.5b-bf16_cpu_r1
bash $S/run_ref.sh G15_q8_cpu_dense_r3 $P/G15_q8_cpu.yaml --resident dense --reference $S/runs/G15_q8_cpu_dense_r2 $S/runs/G15_q8_cpu_chunked_r1
bash $S/run_ref.sh PP15_mps_cpu_bf16_r2 $P/PP15_mps_cpu_bf16.yaml $WIDE --reference $S/runs/PP15_mps_cpu_bf16_r1
bash $S/run_ref.sh PP15_cpu_mps_fp32_r3 $P/PP15_cpu_mps_fp32.yaml $WIDE --reference $S/runs/PP15_cpu_mps_fp32_r2
