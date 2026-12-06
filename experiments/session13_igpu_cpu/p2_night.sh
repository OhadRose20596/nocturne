#!/usr/bin/env bash
# Session 13 part 2: the unattended series after the cache fill: rounds 1 to 3, D4, D3, the residency pair, D6, then the 32B profiles. Each step logs to phase_b/night.log.
# Usage: nohup bash experiments/session13_igpu_cpu/p2_night.sh &   (from the repository root; waits for "fill done" in phase_b/fill.log first)
set -u
S=experiments/session13_igpu_cpu; PY="$HOME/dev/nocturne-torch/bin/python"; B=$S/phase_b
export PATH="/opt/homebrew/bin:$PATH"
say() { echo "[night $(date +%H:%M:%S)] $*"; }
until grep -q "fill done" $B/fill.log; do sleep 10; done
say "fill done: $(grep -c 'exit 0' $B/fill.log) of $(grep -c '^== FILL' $B/fill.log) fill runs ended with exit 0"
bash $S/p2_round.sh 1 $B/ids_all.txt
"$PY" - <<'PYEOF'
import json
S = "experiments/session13_igpu_cpu"
ids = [x.strip() for x in open(f"{S}/phase_b/ids_all.txt") if x.strip()]
sweep = [i for i in ids if i.startswith("D2_s")]
rate = {}
for i in sweep:
    try:
        r = json.load(open(f"{S}/runs/{i}_r1/record.json"))
        rate[i] = r["throughput"]["tokens_per_s"] if r.get("outcome") == "completed" else -1.0
    except Exception:
        rate[i] = -1.0
drop = min(sweep, key=lambda i: rate[i])
open(f"{S}/phase_b/ids_r23.txt", "w").write("\n".join(i for i in ids if i != drop) + "\n")
print("sweep after round 1:", {i: round(v, 2) for i, v in rate.items()}, "; left out of rounds 2 and 3:", drop)
PYEOF
bash $S/p2_round.sh 2 $B/ids_r23.txt
bash $S/p2_round.sh 3 $B/ids_r23.txt
say "rounds done"
bash $S/p2_d4.sh
say "D4 done"
bash $S/p2_d3.sh
say "D3 done"
bash $S/p2_qr.sh
say "residency pair done"
bash $S/p2_d6.sh
say "D6 done"
"$PY" $S/p2_profile.py --hosts surface --model qwen2.5-32b-q4km --repeats 1 --out $S/phase_a/surface32 --modes "surface=bfloat16:dense" > $S/phase_a/surface32.log 2>&1 &
"$PY" $S/p2_profile.py --hosts m5,air,gtx --model qwen2.5-32b-q4km --repeats 3 --out $S/phase_a
say "32B profiles of m5, air, gtx done; the Surface profile may still run"
wait
say "all done"
