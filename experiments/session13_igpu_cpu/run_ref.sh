#!/usr/bin/env bash
# Session 13: one recorded run with the default prompt set of the R0 references (8 eval prompts of 32 tokens, one long prompt of 256); skips a run id that has a record.
# Usage: bash experiments/session13_igpu_cpu/run_ref.sh <run_id> <placement.yaml> [more hybrid_run flags]   (from the repository root)
set -u
ID="$1"; PL="$2"; shift 2
PY="$HOME/dev/nocturne-torch/bin/python"
S=experiments/session13_igpu_cpu
export PATH="/opt/homebrew/bin:$PATH"
if [ -f "$S/runs/$ID/record.json" ]; then echo "== $ID exists, skipped"; exit 0; fi
echo "== $ID: $PL $* ($(date +%H:%M:%S))"
"$PY" -m nocturne.engines.torch_tp.hybrid_run --placement "$PL" --session-dir "$S" --run-id "$ID" \
  --timeline --network loopback --ship-weights "$@" > "$S/runs_$ID.out" 2>&1
RC=$?
mkdir -p "$S/runs/$ID" && mv "$S/runs_$ID.out" "$S/runs/$ID/operator.out"
echo "   exit $RC $(grep -c 'tokens$' "$S/runs/$ID/operator.out") prompts ($(date +%H:%M:%S))"
grep -E "shared RAM budget|one product|NOT VALID|rejected|outcome" "$S/runs/$ID/operator.out" | sed 's/^/   /'
exit 0
