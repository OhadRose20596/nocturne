#!/usr/bin/env bash
# Session 13 part 2, D4: the planner's choice of D1 with a cold slice cache on the Surface, three times (the 7B cache folder there is removed before each run).
# Usage: bash experiments/session13_igpu_cpu/p2_d4.sh   (from the repository root; the warm repeats are the runs D1_c_k1_r1..3)
set -u
S=experiments/session13_igpu_cpu
REF="$S/runs/S1_p2_r1 experiments/session11_measure/runs/S1_off_r1"
SHA=76301e0fad993f518d9c76ab5592ebe22c163cb59069f53e011b9d3696858936
for R in 1 2 3; do
  if [ -f "$S/runs/D4_cold_r$R/record.json" ]; then echo "== D4_cold_r$R exists, skipped"; continue; fi
  ssh -o BatchMode=yes -o ConnectTimeout=10 surface "rm -rf ~/.nocturne/cache/$SHA; ls ~/.nocturne/cache 2>/dev/null | wc -l" < /dev/null
  bash $S/p2_run_one.sh "D4_cold_r$R" $S/phase_b/placements/D1_c_k1.yaml wifi --stall-timeout 900 --reference $REF < /dev/null || echo "   FAILED D4_cold_r$R"
done
echo "D4 done ($(date +%H:%M:%S))"
