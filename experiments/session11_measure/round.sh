#!/usr/bin/env bash
# Session 11 part 2, phase B: one round, every config once, stops at the first run that fails its check (02_EXPERIMENTS.md section 4).
# Usage: bash experiments/session11_measure/round.sh <round 1|2|3> [first config to run]   (from the repository root; round 1 writes h2best.flags, the best option set of P3)
set -u
R="$1"; FROM="${2:-}"
S=experiments/session11_measure; PL=$S/placements; RUNS=$S/runs
PY="$HOME/dev/nocturne-torch/bin/python"
mkdir -p $S/clocks
{
  echo "round $R, $(date '+%Y-%m-%d %H:%M:%S'), default route: $(route -n get default | awk '/interface/{print $2}')"
  NOCTURNE_PYTHON="$PY" bash scripts/17_timesync.sh 2>&1 | tail -1
  ssh -o BatchMode=yes -o ConnectTimeout=10 ohadrosentswaig@192.168.1.219 'cd ~/Library/Mobile\ Documents/com~apple~CloudDocs/Documents/*/*/nocturne && NOCTURNE_PYTHON=$HOME/dev/nocturne-torch/bin/python bash scripts/17_timesync.sh 2>&1 | tail -1'
  ssh -o BatchMode=yes -o ConnectTimeout=10 gtx 'cd ~/dev/nocturne && NOCTURNE_PYTHON=$HOME/dev/nocturne-torch/bin/python bash scripts/17_timesync.sh 2>&1 | tail -1'
} >> $S/clocks/rounds.txt 2>&1
tail -4 $S/clocks/rounds.txt
case "$(route -n get default | awk '/interface/{print $2}')" in utun*|ppp*|ipsec*) echo "the default route is a VPN interface; stopped"; exit 1 ;; esac
SKIP=0; [ -n "$FROM" ] && SKIP=1
one() {
  id="$1_r$R"; pl="$2"; net="$3"; shift 3
  if [ "$SKIP" = 1 ]; then if [ "$id" = "${FROM}_r$R" ]; then SKIP=0; else return 0; fi; fi
  bash $S/run_one.sh "$id" "$pl" "$net" "$@"
  "$PY" $S/check_run.py "$RUNS/$id" || { echo "round $R stopped at $id ($(date +%H:%M:%S))"; exit 1; }
}
REF=$RUNS/S1_off_r1
if [ "$R" = 1 ]; then one S1_off $PL/S1_7b_bf16_single.yaml none; else one S1_off $PL/S1_7b_bf16_single.yaml none --reference $REF; fi
E=$PL/A5_p3_15b_bf16_wifi.yaml; EREF=$RUNS/A5_p3_15b_wifi_r1
one E1_cold $E wifi --cold-cache --reference $EREF
one E1_warm $E wifi --reference $EREF
for p in P3:$PL/P3_7b_bf16_pp3.yaml P6:$PL/P6_7b_bf16_pp6_interleaved.yaml; do
  n="${p%%:*}"; f="${p#*:}"
  if [ "$R" = 1 ]; then one ${n}_off $f wifi --reference $REF; else one ${n}_off $f wifi --reference $REF $RUNS/${n}_off_r1; fi
  one ${n}_s2 $f wifi --slots 2 --reference $REF $RUNS/${n}_off_r1
  one ${n}_s3 $f wifi --slots 3 --reference $REF $RUNS/${n}_off_r1
  one ${n}_all $f wifi --slots 3 --prefill-chunk 16 --async-send --reference $REF $RUNS/${n}_off_r1
done
T=$PL/T3_7b_bf16_tp3.yaml
if [ "$R" = 1 ]; then one T3_off $T wifi --reference $REF; else one T3_off $T wifi --reference $REF $RUNS/T3_off_r1; fi
one T3_pair $T wifi --slots 2 --tp-interleave 2 --reference $REF $RUNS/T3_off_r1
one T3_pair_async $T wifi --slots 2 --tp-interleave 2 --async-send --reference $REF $RUNS/T3_off_r1
H=$PL/H2_7b_bf16_hybrid.yaml
if [ ! -f $S/h2best.flags ]; then
  "$PY" - "$RUNS" > $S/h2best.flags <<'PYEOF'
import json, sys
flags = {"P3_off": "", "P3_s2": "--slots 2", "P3_s3": "--slots 3", "P3_all": "--slots 3 --prefill-chunk 16 --async-send"}
tps = {k: json.load(open(f"{sys.argv[1]}/{k}_r1/record.json"))["throughput"]["tokens_per_s"] for k in flags}
print(flags[max(tps, key=tps.get)])
PYEOF
fi
H2BEST="$(cat $S/h2best.flags)"
echo "H2_best options: '$H2BEST'"
if [ "$R" = 1 ]; then one H2_off $H wifi --reference $REF; else one H2_off $H wifi --reference $REF $RUNS/H2_off_r1; fi
one H2_best $H wifi $H2BEST --reference $REF $RUNS/H2_off_r1
echo "round $R done ($(date +%H:%M:%S))"
pgrep -fl "torch_tp" || echo "no engine process left on the M5"
