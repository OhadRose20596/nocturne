#!/usr/bin/env bash
# Session 11 part 2, X32: one run of the 32B Q4_K_M placement with the short workload, on the home Wi-Fi.
# Usage: bash experiments/session11_measure/x32.sh RUN_ID [more hybrid_run options]   (from the repository root)
set -u
S=experiments/session11_measure
PY="$HOME/dev/nocturne-torch/bin/python"
ID="$1"; shift
export PATH="/opt/homebrew/bin:$PATH"
if [ -f "$S/runs/$ID/record.json" ]; then echo "$ID: record exists, skipped"; exit 0; fi
"$PY" -m nocturne.engines.torch_tp.hybrid_run --placement "$S/placements/X32_pp3_q4km_32b.yaml" --session-dir "$S" --run-id "$ID" \
  --timeline --link-probe --warmup 1 --workload "$S/workload_x32.json" --network wifi --ship-weights "$@" > "$S/runs_$ID.out" 2>&1
rc=$?
if [ -d "$S/runs/$ID" ]; then mv "$S/runs_$ID.out" "$S/runs/$ID/operator.out"; fi
echo "$ID: exit $rc"
exit $rc
