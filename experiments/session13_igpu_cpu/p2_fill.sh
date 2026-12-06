#!/usr/bin/env bash
# Session 13 part 2, phase B, before round 1: one short run per config so every rank has its slices cached (not result rows).
# Usage: bash experiments/session13_igpu_cpu/p2_fill.sh <file with one config id per line>   (from the repository root; runs go to fill/runs/FILL_<config>)
set -u
LIST="$1"; S=experiments/session13_igpu_cpu; PY="$HOME/dev/nocturne-torch/bin/python"
export PATH="/opt/homebrew/bin:$PATH"
mkdir -p $S/fill
"$PY" -c "
import json
want = [x.strip() for x in open('$LIST') if x.strip()]
cs = {c['id']: c for c in json.load(open('$S/phase_b/configs.json'))}
[print(i, cs[i]['placement'], cs[i]['k']) for i in want]" > $S/phase_b/.fill_list || exit 1
while read -r ID PL K <&3; do
  if [ -f "$S/fill/runs/FILL_$ID/record.json" ]; then echo "== FILL_$ID exists, skipped"; continue; fi
  echo "== FILL_$ID ($(date +%H:%M:%S))"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --placement "$PL" --session-dir "$S/fill" --run-id "FILL_$ID" --link-probe --warmup 1 \
    --subset 2 --tokens 8 --long 1 --fixed 32 --slots "$K" --network wifi --ship-weights --stall-timeout 900 < /dev/null > "$S/fill/FILL_$ID.out" 2>&1
  echo "   exit $? $(grep -c 'tokens$' "$S/fill/FILL_$ID.out") prompts, shipped: $(grep -o 'shipped [^,]*' "$S/fill/FILL_$ID.out" | tail -1) ($(date +%H:%M:%S))"
done 3< $S/phase_b/.fill_list
echo "fill done ($(date +%H:%M:%S))"
