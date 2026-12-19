#!/usr/bin/env bash
# Part 6, S3: runs of the M5 and lior on Lior's LAN (operator on the M5, lior over ssh, no tracker). Ports are bound to the LAN addresses: security deferred by ADR-009.
# Usage: bash experiments/session14_trust/tp_close/s3_series.sh PLACEMENT RUN_ID_PREFIX "RUN NUMBERS" [extra hybrid_run arguments]   (NOCTURNE_SSH_DIR: a folder whose ssh comes first)
set -u
cd "$HOME/nocturne_repo" || exit 1
[ -n "${NOCTURNE_SSH_DIR:-}" ] && export PATH="$NOCTURNE_SSH_DIR:$PATH"
PY="$HOME/dev/nocturne-torch/bin/python"
T=experiments/session14_trust
PL=$1; PREFIX=$2; RUNS=$3; shift 3
for r in $RUNS; do
  id="${PREFIX}_r$r"
  if [ -f "$T/runs/$id/record.json" ]; then echo "== $id exists, skipped"; continue; fi
  echo "== $id start $(date +%H:%M:%S) $(pmset -g batt | head -1)"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --session-dir "$T" --peers "$HOME/.nocturne/peers_tpclose.yaml" --placement "$T/placements/$PL" --run-id "$id" \
    --workload experiments/session11_measure/workload_w1.json --warmup 1 --link-probe --network wifi --timeline --host-probe "$@" > "$T/runs_$id.out" 2>&1
  echo "   exit $? end $(date +%H:%M:%S)"
  mkdir -p "$T/runs/$id" && mv "$T/runs_$id.out" "$T/runs/$id/operator.out"
  tail -4 "$T/runs/$id/operator.out" | cut -c1-200
done
