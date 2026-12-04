#!/usr/bin/env bash
# Session 13, verify step 3, third pass: after the memory change of a cpu rank (own copy of safetensors weights, the GGUF reader in the host sum), the same tokens.
# Usage: bash experiments/session13_igpu_cpu/cpu_runs3.sh   (from the repository root)
S=experiments/session13_igpu_cpu
P=$S/placements
R6=experiments/session6_hybrid/placements
bash $S/run_ref.sh C15_cpu_bf16_r2 $R6/R0_1.5b_cpu.yaml --reference R0_qwen2.5-1.5b-bf16_cpu_r1 $S/runs/C15_cpu_bf16_r1
bash $S/run_ref.sh C05_cpu_bf16_r3 $R6/R0_0.5b_cpu.yaml --reference R0_qwen2.5-0.5b-bf16_cpu_r1 $S/runs/C05_cpu_bf16_r2
bash $S/run_ref.sh G15_q8_cpu_dense_r2 $P/G15_q8_cpu.yaml --resident dense --reference $S/runs/G15_q8_cpu_dense_r1 $S/runs/G15_q8_cpu_chunked_r1
bash $S/run_ref.sh PP15_cpu_mps_bf16_r3 $P/PP15_cpu_mps_bf16.yaml --ram-fraction 1.0 --os-reserve-gib 0.5 --reference $S/runs/PP15_cpu_mps_bf16_r2
