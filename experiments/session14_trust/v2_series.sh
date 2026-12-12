#!/usr/bin/env bash
# Session 14 part 2, V2: the planner from the registry against --fresh (three plans each), then one --auto run of each with the time from the request to the ranks being ready.
# Usage: bash experiments/session14_trust/v2_series.sh [plans|plans2|runs|runs2|all]   (from the repository root; a plan or a run that exists is skipped)
set -u
export PATH="/opt/homebrew/bin:$PATH"
PY="$HOME/dev/nocturne-torch/bin/python"
T=experiments/session14_trust
W=experiments/session11_measure/workload_w1.json
REF=experiments/session11_measure/runs/S1_off_r1
COMMON="--auto --hosts m5,air,gtx --model qwen2.5-7b-bf16 --k 3 --budget m5=7,gtx=6.5,air=6 --workload $W"
mkdir -p "$T/v2"
plan() {
  name="$1"; shift
  if [ -f "$T/v2/$name.wall" ]; then echo "== plan $name exists, skipped"; return 0; fi
  t0=$(date +%s)
  "$PY" -m nocturne.engines.torch_tp plan $COMMON --out "$T/v2/$name" "$@" > "$T/v2/$name.out" 2>&1
  rc=$?; t1=$(date +%s); echo "$((t1 - t0))" > "$T/v2/$name.wall"
  echo "== plan $name: exit $rc, $((t1 - t0)) s ($(date +%H:%M:%S)): $(grep -m1 '^Choice' "$T/v2/$name/plan_table.md" 2>/dev/null | cut -c1-200)"
}
run() {
  id="$1"; shift
  if [ -f "$T/runs/$id/record.json" ]; then echo "== $id exists, skipped"; return 0; fi
  t0=$(date +%s); echo "== $id $(date +%H:%M:%S)"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run $COMMON --session-dir "$T" --run-id "$id" --timeline --link-probe --warmup 1 --network wifi --reference "$REF" "$@" > "$T/runs_$id.out" 2>&1 &
  OP=$!; ready=""
  while kill -0 "$OP" 2>/dev/null; do
    sleep 1
    if [ -z "$ready" ] && grep -q "ranks ready" "$T/runs_$id.out" 2>/dev/null; then ready=$(( $(date +%s) - t0 )); echo "   ranks ready $ready s after the request"; fi
    if [ $(( $(date +%s) - t0 )) -ge 2700 ]; then echo "   over 2700 s: ending the operator"; kill -TERM "$OP"; sleep 60; kill -9 "$OP" 2>/dev/null; break; fi
  done
  wait "$OP"; echo "   exit $? after $(( $(date +%s) - t0 )) s"
  mkdir -p "$T/runs/$id" && mv "$T/runs_$id.out" "$T/runs/$id/operator.out" && echo "${ready:-none}" > "$T/v2/$id.ready_s"
}
case "${1:-all}" in plans|all)
  plan reg_1; plan reg_2; plan reg_3
  plan fresh_1 --fresh; plan fresh_2 --fresh
  plan reg_4 ;;
esac
case "${1:-all}" in plans2|all)
  plan reg_5; plan fresh_links_1 --fresh --links "$T/v2/links_2242.json"; plan reg_6; plan fresh_links_2 --fresh --links "$T/v2/links_2242.json"; plan reg_7 ;;
esac
case "${1:-all}" in runs|all)
  run V2_auto_reg_r1
  run V2_auto_fresh_r1 --fresh --links "$T/v2/links_2242.json" ;;
esac
case "${1:-all}" in runs2|all)
  run V2_auto_reg_r2
  run V2_auto_fresh_r2 --fresh --links "$T/v2/links_2242.json"
  run V2_auto_reg_r3
  run V2_auto_reprofile_r1 --fresh --reprofile --links "$T/v2/links_2242.json"
  run V2_auto_reg_r4 ;;
esac
echo "== v2 series done $(date +%H:%M:%S)"
