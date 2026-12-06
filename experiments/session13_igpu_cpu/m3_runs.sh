#!/usr/bin/env bash
# Session 13, M3: the Surface alone (coordinator and one cpu rank on it, the M5 is only the operator): 0.5B bf16 three times, then 1.5B Q4_K_M chunked once.
# Usage: bash experiments/session13_igpu_cpu/m3_runs.sh   (from the repository root)
S=experiments/session13_igpu_cpu
for r in 1 2 3; do
  bash $S/run_ref.sh S05_surface_cpu_bf16_r$r $S/placements/S05_surface_cpu.yaml --reference R0_qwen2.5-0.5b-bf16_cpu_r1
done
bash $S/run_ref.sh S15_q4_surface_cpu_chunked_r1 $S/placements/S15_q4_surface_cpu.yaml --subset 2 --tokens 16 --long 0 --stall-timeout 900
