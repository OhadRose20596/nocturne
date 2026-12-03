#!/usr/bin/env bash
# Session 12 part 2, phase B, before round 1: one short run per config so every rank has its slices cached (not result rows).
# Usage: bash experiments/session12_planner/phase_b_fill.sh   (from the repository root; runs go to fill/runs/FILL_<config>)
set -u
S=experiments/session12_planner; PY="$HOME/dev/nocturne-torch/bin/python"
export PATH="/opt/homebrew/bin:$PATH"
"$PY" -c "import json; [print(c['id'], c['placement'], c['k']) for c in json.load(open('$S/phase_b/configs.json')) if c['case'] != 'C4']" | while read -r ID PL K; do
  if [ -f "$S/fill/runs/FILL_$ID/record.json" ]; then echo "== FILL_$ID exists, skipped"; continue; fi
  echo "== FILL_$ID ($(date +%H:%M:%S))"
  mkdir -p $S/fill
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --placement "$PL" --session-dir "$S/fill" --run-id "FILL_$ID" --link-probe --warmup 1 \
    --subset 2 --tokens 8 --long 1 --fixed 32 --slots "$K" --network wifi --ship-weights < /dev/null > "$S/fill/FILL_$ID.out" 2>&1
  echo "   exit $? $(grep -c 'tokens$' "$S/fill/FILL_$ID.out") prompts, shipped: $(grep -o 'shipped [^,]*' "$S/fill/FILL_$ID.out" | tail -1) ($(date +%H:%M:%S))"
done
echo "fill done ($(date +%H:%M:%S))"
