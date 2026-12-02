#!/usr/bin/env bash
# Session 11 part 2: fill the slice caches for one placement with a short run (not a result row); ends a run that hangs after shipping (VERIFY_part2.md, idle link).
# Usage: bash experiments/session11_measure/preship.sh <run_id> <placement.yaml> [more hybrid_run flags]   (from the repository root)
set -u
ID="$1"; PL="$2"; shift 2
PY="$HOME/dev/nocturne-torch/bin/python"
S=experiments/session11_measure
export PATH="/opt/homebrew/bin:$PATH"
OUT="$S/runs_$ID.out"
"$PY" -m nocturne.engines.torch_tp.hybrid_run --placement "$PL" --session-dir "$S" --run-id "$ID" \
  --timeline --link-probe --warmup 1 --subset 2 --tokens 8 --long 1 --fixed 32 --network wifi --ship-weights "$@" > "$OUT" 2>&1 &
OP=$!
READY=0
while kill -0 "$OP" 2>/dev/null; do
  sleep 5
  if grep -q "ranks ready" "$OUT" 2>/dev/null; then
    READY=$((READY + 5))
    if [ "$READY" -ge 120 ] && ! grep -q "^\[hybrid\] done" "$OUT"; then
      echo "== $ID: no request finished 120 s after the ranks were ready; ending the coordinator ($(date +%H:%M:%S))"
      pkill -TERM -f "torch_tp.coordinate --job .*runs/$ID/" ; READY=-100000
    fi
  fi
done
wait "$OP"; RC=$?
mkdir -p "$S/runs/$ID" && mv "$OUT" "$S/runs/$ID/operator.out"
echo "== $ID exit $RC ($(date +%H:%M:%S)): $(grep -E 'received in|ranks ready|outcome|criterion' "$S/runs/$ID/operator.out" "$S/runs/$ID"/rank_*.log 2>/dev/null | cut -c1-220 | tr '\n' ';')"
