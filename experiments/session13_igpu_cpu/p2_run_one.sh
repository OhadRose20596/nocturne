#!/usr/bin/env bash
# Session 13 part 2: one recorded run with the fixed flag set of session 12 part 2; skips a run id that has a record. WORKLOAD picks the workload file.
# Usage: [WORKLOAD=file] bash experiments/session13_igpu_cpu/p2_run_one.sh <run_id> <placement.yaml> <network label> [more hybrid_run flags]   (from the repository root)
set -u
ID="$1"; PL="$2"; NET="$3"; shift 3
PY="$HOME/dev/nocturne-torch/bin/python"
S=experiments/session13_igpu_cpu
W="${WORKLOAD:-experiments/session11_measure/workload_w1.json}"
export PATH="/opt/homebrew/bin:$PATH"
if [ -f "$S/runs/$ID/record.json" ]; then echo "== $ID exists, skipped"; exit 0; fi
case "$(route -n get default | awk '/interface/{print $2}')" in utun*|ppp*|ipsec*) echo "the default route is a VPN interface; stopped"; exit 1 ;; esac
if grep -q surface "$PL" && ! nc -z -G 5 192.168.1.147 2222 > /dev/null 2>&1; then echo "== $ID: the Surface does not answer on ssh; not started"; exit 1; fi
echo "== $ID: $PL $NET $* ($(date +%H:%M:%S))"
"$PY" -m nocturne.engines.torch_tp.hybrid_run --placement "$PL" --session-dir "$S" --run-id "$ID" \
  --timeline --link-probe --warmup 1 --workload "$W" --network "$NET" --ship-weights "$@" > "$S/runs_$ID.out" 2>&1
RC=$?
mkdir -p "$S/runs/$ID" && mv "$S/runs_$ID.out" "$S/runs/$ID/operator.out"
echo "   exit $RC $(grep -c 'tokens$' "$S/runs/$ID/operator.out") prompts ($(date +%H:%M:%S))"
"$PY" experiments/session11_measure/check_run.py "$S/runs/$ID" || exit 1
exit $RC
