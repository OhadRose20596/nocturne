#!/usr/bin/env bash
# Session 13 part 2: after the first fill pass ends, set aside the fill runs that failed at start (rank port busy on gtx), fill them again, then start the series.
# Usage: nohup bash experiments/session13_igpu_cpu/p2_refill.sh &   (from the repository root)
set -u
S=experiments/session13_igpu_cpu; B=$S/phase_b
until grep -q "fill done" $B/fill.log; do sleep 10; done
for d in $S/fill/runs/FILL_*; do
  case "$d" in *_portbusy) continue;; esac
  if ! grep -q "tokens$" "$S/fill/$(basename "$d").out" 2>/dev/null; then
    mv "$d" "${d}_portbusy"; mv "$S/fill/$(basename "$d").out" "$S/fill/$(basename "$d")_portbusy.out"; echo "set aside $(basename "$d")"
  fi
done > $B/refill.log 2>&1
bash $S/p2_fill.sh $B/ids_all.txt > $B/fill2.log 2>&1
if grep -q "exit [1-9]" $B/fill2.log; then echo "[night $(date +%H:%M:%S)] stopped: a fill run failed again" > $B/night.log; exit 1; fi
bash $S/p2_night.sh > $B/night.log 2>&1
