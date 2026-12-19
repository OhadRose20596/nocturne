#!/usr/bin/env bash
# Part 6, S3 between the homes: runs of the M5 (operator, at Ohad's home) with agent hosts through the tracker, paths lan and relay only (no router is asked). Security deferred by ADR-009.
# Usage: bash experiments/session14_trust/tp_close/s3_net_series.sh PLACEMENT RUN_ID_PREFIX "RUN NUMBERS" [extra hybrid_run arguments]   (TRACKER_LAN is read from ~/.nocturne/away.env)
set -u
cd "$HOME/nocturne_repo" || exit 1
PY="$HOME/dev/nocturne-torch/bin/python"
T=experiments/session14_trust
TRACKER=$(grep '^TRACKER_LAN=' "$HOME/.nocturne/away.env" | head -1 | cut -d= -f2 | tr -d '"')
[ -n "$TRACKER" ] || { echo "no TRACKER_LAN in ~/.nocturne/away.env"; exit 1; }
PL=$1; PREFIX=$2; RUNS=$3; shift 3
for r in $RUNS; do
  id="${PREFIX}_r$r"
  if [ -f "$T/runs/$id/record.json" ]; then echo "== $id exists, skipped"; continue; fi
  echo "== $id start $(date +%H:%M:%S) $(pmset -g batt | head -1)"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --session-dir "$T" --peers "$HOME/.nocturne/peers_home_net.yaml" --tracker "$TRACKER" --paths lan,relay \
    --placement "$T/placements/$PL" --run-id "$id" --workload experiments/session11_measure/workload_w1.json --warmup 1 --link-probe --network wifi --timeline --host-probe "$@" > "$T/runs_$id.out" 2>&1
  echo "   exit $? end $(date +%H:%M:%S)"
  mkdir -p "$T/runs/$id" && mv "$T/runs_$id.out" "$T/runs/$id/operator.out"
  grep -v progress "$T/runs/$id/operator.out" | tail -4 | cut -c1-200 | sed -E 's/([0-9]{1,3}\.){3}[0-9]{1,3}/ADDR/g'
done
