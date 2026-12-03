# Session 12 part 1: the gate of the backtest

Written 2026-12-03 by Claude Code, before `backtest.py` was run for the first time.
This file is edited only to add. The outcome is added below after the backtest, and the gate is not changed.

## What is predicted

The workload rate (tokens per second, prefill included) of the 16 configs of session 11 part 2:
`S1_off`, `P3_off`, `P3_s2`, `P3_s3`, `P3_all`, `P6_off`, `P6_s2`, `P6_s3`, `P6_all`, `T3_off`, `T3_pair`, `T3_pair_async`, `H2_off`, `H2_best`, `E1_cold`, `E1_warm`.
The prediction of a config is the event simulation (`nocturne/placement/sim.py`) of its layout at its K.
The measured value is the mean of `throughput.tokens_per_s` over the three repeats, with the range from the lowest to the highest repeat.

## Inputs, fixed before the backtest

1. The layout and the options of each config: its placement, `--slots`, `--tp-interleave`. The model has no term for `--prefill-chunk` and `--async-send`. So `P3_all` and `P6_all` are predicted as K = 3, and `T3_pair_async` as `T3_pair`.
2. Compute per host: the session 11 hand timing (`hand_timing_7b.json`, written by `hand_timing.py`): 4.8, 3.0 and 6.5 ms per layer on the M5, gtx and the Air, head 7 ms on the M5 and 8 ms on the Air. The prefill time per further token is read from the same timing run (`TM_p3_7b_r2`). That run is not one of the 16 configs. Contention is 1.0 for every host, because session 11 did not measure it.
3. For the 1.5B model of E1: decode and prefill compute per rank of the phase A run `A5_p3_15b_wifi_r1`. E1 has the same placement as that run, so E1 is a weak test: it only checks the network terms and the simulation.
4. Links: the link probes of the config's own runs, the median per host pair. The planner will measure the links before each run in the same way.
5. Requests: the prompt tokens and the generated tokens of the config's own requests. These are properties of the workload and the model, not timing.
6. Constants: `nocturne/placement/fit.json`, fitted by `calibrate.py` on the session 10 part 3 runs only. alpha 0.667, delta 0.532 ms, hop 0.648 round trips plus 0.144 ms, pair step 1.61.
7. The M5 profile measured today (4.18 ms per layer) is not used. Only one of three hosts could be profiled, so all three use the hand timing.

## The gate

- G1, rank order. For every pair of configs whose measured ranges do not overlap, the predicted rates are in the same order as the measured means. A predicted tie counts as wrong.
- G2, error. The median over the 16 configs of the absolute error of the predicted workload rate against the measured mean is under 25 percent.

The gate passes when both hold. If it fails, the report says which term of the model is wrong, with the per host compute and wait of the runs. Nothing is fitted on session 11 to pass it.

## What I expect, written before the run

- The TP configs (`T3_*`, and `H2_*` through its group) will be predicted too fast. The fit has one TP run over Wi-Fi, a group of two. T3 is a group of three, and its measured step (about 1.6 s for 57 all-reduces) is far above alpha times a round trip of 8 ms.
- `S1_off` will be predicted about 10 to 20 percent too slow: the hand timing says 4.8 ms per layer on the M5, and the measured rate of 8.0 tokens per second needs about 4.2.
- The PP configs at K = 1 should be within 15 percent. At K = 3 the spread of the measured repeats is wide (`P3_s3` 12.1 to 18.3), so the error there may be larger.
- G1 is more likely to hold than G2 for the TP rows. I expect G2 to pass on the median, because 11 of 16 configs are PP or one rank.

## What I had seen before writing this

A smoke test of the code, run earlier today with rough constants typed by hand (alpha 1.3, delta 1.3 ms, hop 0.9 round trips), printed predictions for five layouts next to the measured means: `P3_off` 6.19, `P3_s2` 9.46, `P3_s3` 16.9, H2 2.06 to 2.39, T3 1.17.
No constant was set from those numbers. The constants above come from `calibrate.py`.
Two changes of the model were made after that smoke test, for reasons outside the 16 configs: a fixed time per hop (the one host runs of session 10 part 3 show it), and a prefill step as a decode step plus a time per further token (the timing run `TM_p3_7b_r2` shows that a prefill step is not proportional to its tokens).

## Outcome

Added 2026-12-03, after the backtest. The text above is unchanged.

**The gate failed.**

- G1, rank order: 106 of 108 pairs right. Wrong: `S1_off` against `P6_s2`, and `P6_all` against `E1_cold`.
- G2, error: the median absolute error is 32.2 percent. The limit was 25.
- Per family: one rank -14 percent. Three stage pipelines +11 to +25. Six interleaved stages +32 to +77. Hybrid +33 to +42. TP +42 to +204.
- The table is `backtest_gate_table.md`, the numbers are `backtest_gate.json`.

Which terms are wrong (`BACKTEST.md` section 4, with the per rank compute and wait):

1. The compute of a TP rank. The model has only the rank's share of the layer time. The runs show a few milliseconds more per all-reduce and rank.
2. The all-reduce of three hosts over Wi-Fi: about 18.8 ms measured, 6.6 ms modeled.
3. The interleaved pipeline: a hop takes about 9.5 ms against about 5 ms modeled, and every extra stage adds about 5 ms of compute.
4. The hand timing of the M5 (4.8 ms per layer against 4.36 needed) and of the Air's last stage.

Against what I expected: the TP rows and `S1_off` went as expected. The three stage pipelines at K = 1 were within 15 percent, except `E1_warm` at +16. I was wrong about G2: the interleaved rows are off by far more than I thought.

Nothing was fitted on session 11.

**After the gate.** One term was added: `tp_fixed_ms`, a fixed time per all-reduce in the compute of a TP rank, 3.46 ms, fitted on the one Wi-Fi TP run of session 10 part 3. This is post hoc. With it the median error is 19.2 percent and G1 still fails on the same two pairs (`backtest.json`, `backtest_table.md`). The gate outcome stays failed, and the planner's documents say so.

**Added after the review, 2026-12-03.** The text above is unchanged. One input was used and not listed in "Inputs": the head time of gtx, 4.38 ms. Session 11 never ran the head on gtx. `hand_timing.py` derives it as the M5's 7 ms times the ratio of the layer times (3.0 / 4.8). Only the last stage of the two H2 configs uses it (the TP group of the Air and gtx holds the head). It was fixed before the backtest ran, in the same file as the other hand timing numbers.
