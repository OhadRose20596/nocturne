#!/usr/bin/env bash
# Session 13 part 2, D3: the Surface as requester and coordinator. Copies the 7B folder to the Surface (the coordinator ships from its own disk), one fill run, three runs.
# Usage: bash experiments/session13_igpu_cpu/p2_d3.sh   (from the repository root)
set -u
S=experiments/session13_igpu_cpu; PY="$HOME/dev/nocturne-torch/bin/python"
REF="$S/runs/S1_p2_r1 experiments/session11_measure/runs/S1_off_r1"
export PATH="/opt/homebrew/bin:$PATH"
echo "copy of the model to the Surface starts ($(date +%H:%M:%S))"
ssh -o BatchMode=yes surface 'mkdir -p ~/models/hf/Qwen2.5-7B-Instruct' < /dev/null
rsync -a --partial "$HOME/models/hf/Qwen2.5-7B-Instruct/" surface:models/hf/Qwen2.5-7B-Instruct/ < /dev/null || { echo "the copy failed"; exit 1; }
echo "copy done ($(date +%H:%M:%S)): $(ssh -o BatchMode=yes surface 'du -sh ~/models/hf/Qwen2.5-7B-Instruct | cut -f1' < /dev/null)"
mkdir -p $S/fill
if [ ! -f "$S/fill/runs/FILL_D3_c_k1/record.json" ]; then
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --placement $S/phase_b/placements/D3_c_k1.yaml --session-dir "$S/fill" --run-id FILL_D3_c_k1 --link-probe --warmup 1 \
    --subset 2 --tokens 8 --long 1 --fixed 32 --network wifi --ship-weights --stall-timeout 900 < /dev/null > "$S/fill/FILL_D3_c_k1.out" 2>&1
  echo "fill exit $? $(grep -c 'tokens$' "$S/fill/FILL_D3_c_k1.out") prompts ($(date +%H:%M:%S))"
fi
for R in 1 2 3; do
  bash $S/p2_run_one.sh "D3_c_k1_r$R" $S/phase_b/placements/D3_c_k1.yaml wifi --stall-timeout 900 --reference $REF < /dev/null || echo "   FAILED D3_c_k1_r$R"
done
echo "D3 done ($(date +%H:%M:%S))"
