#!/usr/bin/env bash
# Session 13 part 2, phase B: one round, the listed configs of phase_b/configs.json once each; a failed check is logged and the round goes on.
# Usage: bash experiments/session13_igpu_cpu/p2_round.sh <round 1|2|3> <file with one config id per line>   (from the repository root)
set -u
R="$1"; LIST="$2"; S=experiments/session13_igpu_cpu; PY="$HOME/dev/nocturne-torch/bin/python"
REF="$S/runs/S1_p2_r1 experiments/session11_measure/runs/S1_off_r1"
export PATH="/opt/homebrew/bin:$PATH"
mkdir -p $S/clocks
{
  echo "round $R, $(date '+%Y-%m-%d %H:%M:%S'), default route: $(route -n get default | awk '/interface/{print $2}')"
  NOCTURNE_PYTHON="$PY" bash scripts/17_timesync.sh 2>&1 | tail -1
  ssh -o BatchMode=yes -o ConnectTimeout=10 ohadrosentswaig@192.168.1.219 'cd ~/Library/Mobile\ Documents/com~apple~CloudDocs/Documents/*/*/nocturne && NOCTURNE_PYTHON=$HOME/dev/nocturne-torch/bin/python bash scripts/17_timesync.sh 2>&1 | tail -1' < /dev/null
  for h in gtx surface; do ssh -o BatchMode=yes -o ConnectTimeout=10 $h 'cd ~/dev/nocturne && NOCTURNE_PYTHON=$HOME/dev/nocturne-torch/bin/python bash scripts/17_timesync.sh 2>&1 | tail -1' < /dev/null; done
} >> $S/clocks/rounds_part2.txt 2>&1
"$PY" -c "
import json, sys
want = [x.strip() for x in open('$LIST') if x.strip()]
cs = {c['id']: c for c in json.load(open('$S/phase_b/configs.json'))}
[print(i, cs[i]['placement'], cs[i]['k']) for i in want]" > $S/phase_b/.round_list || exit 1
FAILED=0
while read -r ID PL K <&3; do
  if [ "$K" = 1 ]; then bash $S/p2_run_one.sh "${ID}_r$R" "$PL" wifi --stall-timeout 900 --reference $REF < /dev/null
  else bash $S/p2_run_one.sh "${ID}_r$R" "$PL" wifi --stall-timeout 900 --slots "$K" --reference $REF < /dev/null; fi
  if [ $? -ne 0 ]; then echo "   FAILED ${ID}_r$R ($(date +%H:%M:%S))"; FAILED=$((FAILED + 1)); fi
done 3< $S/phase_b/.round_list
echo "round $R done, $FAILED failed ($(date +%H:%M:%S))"
pgrep -f "nocturne.engines.torch_tp" > /dev/null && echo "an engine process is left on the M5" || echo "no engine process left on the M5"
