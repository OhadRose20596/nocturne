#!/usr/bin/env bash
# Session 14 part 1, B4: the cost of the recorder on the M5 loopback. Per model: one rank, TP 2 and PP 2, three runs without --timeline and three with it, the standard workload.
# Usage: bash experiments/session14_trust/b4_series.sh [15b|7b]   (from the repository root; a run that has a record is skipped)
set -u
export PATH="/opt/homebrew/bin:$PATH"
PY="$HOME/dev/nocturne-torch/bin/python"
T=experiments/session14_trust
W=experiments/session11_measure/workload_w1.json
run() {
  id="$1"; shift
  if [ -f "$T/runs/$id/record.json" ]; then echo "== $id exists, skipped"; return 0; fi
  echo "== $id $(date +%H:%M:%S) swap: $(sysctl -n vm.swapusage)"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --session-dir "$T" --run-id "$id" --workload "$W" --warmup 1 "$@" > "$T/runs_$id.out" 2>&1
  echo "   exit $?"
  mkdir -p "$T/runs/$id" && mv "$T/runs_$id.out" "$T/runs/$id/operator.out"
}
for m in ${1:-15b 7b}; do
  for r in 1 2 3; do
    for p in single tp2 pp2; do
      run "B4_${m}_${p}_off_r$r" --placement "$T/placements/B4_${m}_${p}.yaml"
      run "B4_${m}_${p}_tl_r$r" --placement "$T/placements/B4_${m}_${p}.yaml" --timeline
    done
  done
done
pkill -f "caffeinate -dimsu"
pgrep -fl "torch_tp" || echo "no engine process left"
