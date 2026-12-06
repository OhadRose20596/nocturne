#!/usr/bin/env bash
# Session 13 part 2: the runs with the Surface after it came back: the rest of round 1, rounds 2 and 3 with an anchor run of D2_s0_k1 in each, D4, D3, the residency pair, the TP pair.
# Usage: nohup bash experiments/session13_igpu_cpu/p2_resume.sh > experiments/session13_igpu_cpu/phase_b/night.log 2>&1 &   (from the repository root)
set -u
S=experiments/session13_igpu_cpu; PY="$HOME/dev/nocturne-torch/bin/python"; B=$S/phase_b; PL=$S/placements
REF="$S/runs/S1_p2_r1 experiments/session11_measure/runs/S1_off_r1"
export PATH="/opt/homebrew/bin:$PATH"
say() { echo "[night $(date +%H:%M:%S)] $*"; }
anchor() { bash $S/p2_run_one.sh "D2_s0_k1_a$1" $B/placements/D2_s0_k1.yaml wifi --stall-timeout 900 --reference $REF < /dev/null || echo "   FAILED D2_s0_k1_a$1"; }
printf 'D1_n3_k1\nD1_c_k3\nD2_four_k3\nD2_s1_k1\nQ5_f32_k1\nD2_s2_k1\nD2_s3_k1\n' > $B/ids_r1_rest.txt
bash $S/p2_round.sh 1 $B/ids_r1_rest.txt; anchor 1
"$PY" - <<'PYEOF'
import json
S = "experiments/session13_igpu_cpu"
ids = ["D1_c_k1", "D1_n1_k1"] + [x.strip() for x in open(f"{S}/phase_b/ids_r1_rest.txt") if x.strip()]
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
bash $S/p2_round.sh 2 $B/ids_r23.txt; anchor 2
bash $S/p2_round.sh 3 $B/ids_r23.txt; anchor 3
say "rounds done"
bash $S/p2_d4.sh
say "D4 done"
bash $S/p2_d3.sh
say "D3 done"
bash $S/p2_qr.sh
say "residency pair done"
WORKLOAD=experiments/session12_planner/workload_cal.json bash $S/p2_run_one.sh D6_tp_m5_surface_r1 $PL/D6_tp_m5_surface_15b.yaml wifi --stall-timeout 1200 \
  --reference experiments/session11_measure/runs/A5_p3_15b_wifi_r1 < /dev/null || echo "   FAILED D6_tp_m5_surface_r1"
say "D6 done"
say "all done"
