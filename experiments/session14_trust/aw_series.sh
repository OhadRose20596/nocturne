#!/usr/bin/env bash
# Part 5 (away run): one step of section C from the requester's home; addresses come from ~/.nocturne/away.env and are masked in the output.
# Usage: bash experiments/session14_trust/aw_series.sh PLACEMENT RUN_ID_PREFIX RUNS [extra hybrid_run arguments]
set -u
cd "$HOME/nocturne_repo" || exit 1
. "$HOME/.nocturne/away.env"
PLACEMENT=$1; PREFIX=$2; RUNS=$3; shift 3
PY="$HOME/dev/nocturne-torch/bin/python"
r=1
while [ "$r" -le "$RUNS" ]; do
  echo "=== ${PREFIX}_r$r start $(date +%H:%M:%S)"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --session-dir experiments/session14_trust \
    --peers "$HOME/.nocturne/peers_away.yaml" --tracker "$TRACKER" \
    --workload experiments/session11_measure/workload_w1.json --warmup 1 --link-probe --timeline --network internet \
    --placement "experiments/session14_trust/placements/$PLACEMENT" --run-id "${PREFIX}_r$r" "$@" 2>&1 \
    | sed -E "s/${HOME_PUBLIC_IP//./\\.}/HOME_PUBLIC_IP/g"
  echo "=== ${PREFIX}_r$r exit ${PIPESTATUS[0]} end $(date +%H:%M:%S)"
  r=$((r + 1))
done
