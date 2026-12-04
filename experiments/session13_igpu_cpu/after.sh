#!/usr/bin/env bash
# Session 13, verify step 1: the two runs of before.sh again, with the engine of this session, against the first "before" run (every token).
# Usage: bash experiments/session13_igpu_cpu/after.sh   (from the repository root)
S=experiments/session13_igpu_cpu
PL=experiments/session10_cuda_pair/placements/S10_q8_15b_hybrid.yaml
bash $S/run_one.sh B_hybrid_after_r1 $PL --reference $S/runs/B_hybrid_before_r1
bash $S/run_one.sh B_hybrid_after_r2 $PL --reference $S/runs/B_hybrid_before_r1
