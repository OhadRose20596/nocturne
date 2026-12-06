#!/usr/bin/env bash
# Session 13 part 2, A3: three compute profiles of the four hosts for the 7B bf16 shape, then for the 32B Q4_K_M shape.
# Usage: bash experiments/session13_igpu_cpu/p2_a3.sh   (from the repository root)
set -u
S=experiments/session13_igpu_cpu; PY="$HOME/dev/nocturne-torch/bin/python"
export PATH="/opt/homebrew/bin:$PATH"
"$PY" $S/p2_profile.py --hosts m5,air,gtx,surface --model qwen2.5-7b-bf16 --repeats 3 --out $S/phase_a --modes "surface=bfloat16:chunked,float32:chunked"
"$PY" $S/p2_profile.py --hosts m5,air,gtx,surface --model qwen2.5-32b-q4km --repeats 3 --out $S/phase_a --modes "surface=bfloat16:chunked,bfloat16:dense"
echo "A3 compute profiles done ($(date +%H:%M:%S))"
