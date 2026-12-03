#!/usr/bin/env bash
# Session 12 part 2, phase B: one round, every config of phase_b/configs.json once (C4 excluded); stops at the first run that fails its check.
# Usage: bash experiments/session12_planner/phase_b_round.sh <round 1|2|3>   (from the repository root)
set -u
R="$1"; S=experiments/session12_planner; PY="$HOME/dev/nocturne-torch/bin/python"; REF=experiments/session11_measure/runs/S1_off_r1
export PATH="/opt/homebrew/bin:$PATH"
{
  echo "round $R, $(date '+%Y-%m-%d %H:%M:%S'), default route: $(route -n get default | awk '/interface/{print $2}')"
  NOCTURNE_PYTHON="$PY" bash scripts/17_timesync.sh 2>&1 | tail -1
  ssh -o BatchMode=yes -o ConnectTimeout=10 ohadrosentswaig@192.168.1.219 'cd ~/Library/Mobile\ Documents/com~apple~CloudDocs/Documents/*/*/nocturne && NOCTURNE_PYTHON=$HOME/dev/nocturne-torch/bin/python bash scripts/17_timesync.sh 2>&1 | tail -1' < /dev/null
  ssh -o BatchMode=yes -o ConnectTimeout=10 gtx 'cd ~/dev/nocturne && NOCTURNE_PYTHON=$HOME/dev/nocturne-torch/bin/python bash scripts/17_timesync.sh 2>&1 | tail -1' < /dev/null
} >> $S/clocks/rounds.txt 2>&1
"$PY" -c "import json; [print(c['id'], c['placement'], c['k']) for c in json.load(open('$S/phase_b/configs.json')) if c['case'] != 'C4']" > $S/phase_b/.round_list
while read -r ID PL K <&3; do
  if [ "$K" = 1 ]; then bash $S/run_one.sh "${ID}_r$R" "$PL" wifi --reference $REF < /dev/null
  else bash $S/run_one.sh "${ID}_r$R" "$PL" wifi --slots "$K" --reference $REF < /dev/null; fi
  if [ $? -ne 0 ]; then echo "round $R stopped at ${ID}_r$R ($(date +%H:%M:%S))"; exit 1; fi
done 3< $S/phase_b/.round_list
echo "round $R done ($(date +%H:%M:%S))"
pgrep -fl "torch_tp" || echo "no engine process left on the M5"
