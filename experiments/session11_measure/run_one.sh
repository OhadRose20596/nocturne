#!/usr/bin/env bash
# Session 11 part 2: one recorded run of a placement with the fixed flag set of 02_EXPERIMENTS.md section 4; skips a run id that has a record.
# Usage: bash experiments/session11_measure/run_one.sh <run_id> <placement.yaml> <network label> [more hybrid_run flags]   (from the repository root)
set -u
ID="$1"; PL="$2"; NET="$3"; shift 3
PY="$HOME/dev/nocturne-torch/bin/python"
S=experiments/session11_measure
export PATH="/opt/homebrew/bin:$PATH"
if [ -f "$S/runs/$ID/record.json" ]; then echo "== $ID exists, skipped"; exit 0; fi
echo "== $ID: $PL $NET $* ($(date +%H:%M:%S))"
"$PY" -m nocturne.engines.torch_tp.hybrid_run --placement "$PL" --session-dir "$S" --run-id "$ID" \
  --timeline --link-probe --warmup 1 --workload "$S/workload_w1.json" --network "$NET" --ship-weights "$@" > "$S/runs_$ID.out" 2>&1
RC=$?
mkdir -p "$S/runs/$ID" && mv "$S/runs_$ID.out" "$S/runs/$ID/operator.out"
echo "   exit $RC $(grep -c 'tokens$' "$S/runs/$ID/operator.out") prompts ($(date +%H:%M:%S))"
exit $RC
