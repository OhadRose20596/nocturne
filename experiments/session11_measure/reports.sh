#!/usr/bin/env bash
# Session 11 part 2, phase C: the six reports of 02_EXPERIMENTS.md section 5 and the two extra figures.
# Usage: bash experiments/session11_measure/reports.sh BEST_PP BEST_TP   (from the repository root; needs .venv)
set -u
S=experiments/session11_measure
R=$S/runs
O=$S/reports
PY=.venv/bin/python
PP="$1"; TP="$2"
rep() {
  name="$1"; base="$2"; shift 2
  args=""
  for c in "$@"; do args="$args --config $c=$R/${c}_r*"; done
  # shellcheck disable=SC2086
  "$PY" -m nocturne.engines.torch_tp.report $args --baseline "$base" --out "$O/$name" || exit 1
}
mkdir -p "$O"
rep E1_shipping E1_warm E1_cold E1_warm
rep E2_pp_overlap P3_off P3_off P3_s2 P3_s3 P3_all
rep E3_pp_interleaved P3_off P3_off P3_s2 P3_s3 P3_all P6_off P6_s2 P6_s3 P6_all
rep E4_tp T3_off T3_off T3_pair T3_pair_async
rep E5_hybrid P3_off H2_off H2_best P3_off T3_off
if [ "$TP" = T3_off ]; then rep E6_pp_vs_tp S1_off S1_off "$PP" "$TP" P3_off; else rep E6_pp_vs_tp S1_off S1_off "$PP" "$TP" P3_off T3_off; fi
"$PY" $S/figs_part2.py e1 "$R/E1_cold_r*" "$R/E1_warm_r*" "$O/E1_shipping/E1_cold_warm.png" || exit 1
if [ "$TP" = T3_off ]; then "$PY" $S/figs_part2.py e6 "Best PP=$R/${PP}_r*" "Best TP=$R/${TP}_r*" "$O/E6_pp_vs_tp/E6_best_pp_best_tp.png" || exit 1
else "$PY" $S/figs_part2.py e6 "Best PP=$R/${PP}_r*" "Best TP=$R/${TP}_r*" "TP with the options off=$R/T3_off_r*" "$O/E6_pp_vs_tp/E6_best_pp_best_tp.png" || exit 1; fi
