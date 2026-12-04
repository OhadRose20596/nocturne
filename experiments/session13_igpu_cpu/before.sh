#!/usr/bin/env bash
# Session 13, verify step 1: two recorded runs of the hybrid loopback placement on the M5 (MPS) with the engine as it was before the session.
# Usage: bash experiments/session13_igpu_cpu/before.sh   (from the repository root)
S=experiments/session13_igpu_cpu
PL=experiments/session10_cuda_pair/placements/S10_q8_15b_hybrid.yaml
bash $S/run_one.sh B_hybrid_before_r1 $PL
bash $S/run_one.sh B_hybrid_before_r2 $PL --reference $S/runs/B_hybrid_before_r1
