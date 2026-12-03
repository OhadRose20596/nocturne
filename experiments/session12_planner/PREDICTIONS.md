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

## Part 2, phase B: registered before round 1 (2026-12-03, evening)

Added before any phase B run. Everything above is unchanged. Work prompt: `02_VALIDATE.md`.

**The gate, as the work prompt gives it.**

- B1. For C1 to C3 the planner's chosen layout is measured at least as fast as every other layout run in the same case, within the change rule.
- B2. The median absolute error of the predicted workload rate over all phase B configs is under 20 percent.

**How I read it, fixed now.**

- The measure is system tokens per second of the whole workload, prefill included, mean of three runs. The error is predicted minus the measured mean, over the measured mean.
- The change rule is the one of `docs/MEASUREMENT.md`: a difference counts only when the minimum to maximum ranges of the two configs do not overlap, with three runs on each side. So B1 fails for a case only when another layout of the case is faster with ranges that do not overlap.
- B1 compares configs with the same K, and only layouts that fit the budgets of the case.
- C1 runs the first three rows of the table of each K. The rows of K = 1 and K = 3 differ, because the best split and the head shares depend on K. `C1_p3_k1` is the hand placement of session 11 at K = 1. It has no prediction and counts for B1 only.
- C2: the three host pipelines of C1 (`C1_r1_k1`, `C1_r2_k1`, `C1_p3_k1`, `C1_r1_k3`, `C1_r2_k3`) fit the C2 budgets and count as the other layouts of C2.
- C3: the pipeline over the M5 and the Air needs the M5 budget of C2. It does not fit the C3 budgets. It is run to show what the TP stage costs against leaving gtx out, and it does not count for B1.
- C4 is one run. It counts for B2 with its one value.
- B2 is over the 11 configs that have a prediction.

**The cases.**

| case | budgets GB (m5, gtx, air) | K |
|---|---|---|
| C1 | 7.0, 6.5, 6.0 | 1 and 3 |
| C2 | 11.0, 6.5, 6.0 | 1 and 3 |
| C3 | 7.0, 4.0, 6.0 | asked 3, the planner lowers it to 2 |
| C4 | the machine policy (default) | 1 (recommended) |

**Inputs of the predictions.** No phase B run is read.

- Constants: `nocturne/placement/fit.json` as written by `calibrate2.py` from session 10 part 3 and the six calibration runs of phase A: alpha 0.804, delta 0.450 ms, hop 0.603 round trips and 0.214 ms, pair_step 2.10, tp_fixed 3.87 ms.
- Compute: `phase_a/profiles_qwen2.5-7b-bf16_calibrated.json`. It is the median of three profiles per host times one factor per host: m5 1.293, air 1.241, gtx 1.076. The factor is the median ratio of measured to profiled compute of the host's nine pipeline ranks in `CAL_p3_off` and `CAL_p6_off` (`phase_a_scale.py`). It is a new term. It was added because the profile is 22 to 36 percent faster than a real pipeline run on the Macs.
- The table also shows the prediction with the profile as measured, without the factor. That column is not gated.
- 32B: the median profile as measured, no factor (no 32B calibration run exists).
- Links: `phase_a/links_median.json`, the median of three link profiles of today.
- Workload: W1 as the 7B model ran it in session 11 (`workload_w1_tokens_7b.json`), and `workload_x32.json` for C4.

**The configs and their predicted rates** (`phase_b/configs.json`, tables in `phase_b/<case>/`, placements in `phase_b/placements/`).

| config | case | what | form | layout | K | predicted tok/s (gated) | with the raw profile (not gated) |
|---|---|---|---|---|---|---|---|
| C1_r1_k1 | C1 | the choice | PP | m5 0-11 / gtx 11-24 / air 24-28 | 1 | 5.91 | 6.96 |
| C1_r2_k1 | C1 | row 2 of the table | PP | m5 0-11 / air 11-18 / gtx 18-28 | 1 | 5.79 | 6.83 |
| C1_r3_k1 | C1 | row 3 of the table | hybrid | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 1 | 1.80 | 1.87 |
| C1_p3_k1 | C1 | the hand placement P3 of session 11 at K = 1; comparison only, no prediction | PP | m5 0-10 / gtx 10-22 / air 22-28 | 1 |  |  |
| C1_r1_k3 | C1 | the choice | PP | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 15.87 | 18.70 |
| C1_r2_k3 | C1 | row 2 of the table | PP | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 15.78 | 18.76 |
| C1_r3_k3 | C1 | row 3 of the table | hybrid | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 2.11 | 2.16 |
| C2_a_k1 | C2 | the choice (two hosts) | PP | m5 0-18 / gtx 18-28 | 1 | 6.58 | 7.91 |
| C2_a_k3 | C2 | the choice (two hosts) | PP | m5 0-18 / gtx 18-28 | 3 | 10.00 | 12.83 |
| C3_a_k2 | C3 | the choice (K asked 3, K used 2) | hybrid | TP(m5 18h + gtx 10h) 0-19 / air 19-28 | 2 | 1.93 | 2.00 |
| C3_pp_k3 | C3 | the best pipeline without gtx; it needs the M5 budget of C2 (11.0 GB), so it is not a candidate of the C3 table | PP | m5 0-19 / air 19-28 | 3 | 9.41 | 12.07 |
| C4_a_k1 | C4 | the choice, recommended K; the 32B profiles are not calibrated | PP | m5 0-46 / gtx 46-64 | 1 | 0.065 |  |

**What I expect.**

- B1 on C1: the two pipeline orders are predicted within 1 percent of each other at K = 3 (15.87 against 15.78), and within 2 percent at K = 1. I expect "no clear change" between them, so B1 holds on C1. The hybrid rows are far slower.
- B1 on C2: I expect it to fail at K = 3. The rule puts the size of the group before speed, and the planner itself predicts the three host pipeline at 15.9 tokens per second against 10.0 for its choice of two hosts. At K = 1 it predicts the two host choice faster (6.58 against 5.91). The run measures what the rule costs.
- B1 on C3: holds by construction if no other layout that fits is run. The pipeline without gtx is predicted 4.9 times as fast as the hybrid.
- B2: I expect it to hold. The pipelines were within 1 to 14 percent in the check against session 11 with these inputs. The hybrids are the risk: 14 percent too slow in that check. C4 has profiles that spread 29 percent on gtx.

## Part 2, phase B: outcome (2026-12-03, night)

Added after the runs. The registration above is unchanged. Full record: `PHASE_B.md`. Numbers: `phase_b/RESULT.md`, `phase_b/result.json`.

33 runs of the 7B model in three rounds and one run of the 32B model. All 33 passed their checks. The 32B check has no evaluation prompt to count, and its two long prompts are identical to the session 11 reference.

| gate | outcome |
|---|---|
| B1, C1 at K = 1 | holds. Choice 5.73 (5.12 to 6.20). Others: 5.82, 5.59, 2.43. None clearly faster |
| B1, C1 at K = 3 | holds. Choice 17.52 (15.18 to 18.75). Others: 14.42 (12.48 to 17.78), 2.79 |
| B1, C2 at K = 1 | holds. Choice 7.42 (7.36 to 7.46). The three host pipelines reach 5.59 to 5.82 |
| B1, C2 at K = 3 | **fails**. Choice 12.94 (12.80 to 13.06). The three host pipeline `C1_r1_k3` is clearly faster: 17.52 (15.18 to 18.75) |
| B1, C3 | holds. Choice 2.20 (2.01 to 2.38). No other layout fits |
| B2 | holds. Median absolute error 11.3 percent over 11 configs, limit 20 |

**The gate as registered failed on B1**, for C2 at K = 3, and passed on B2.

Against what I expected:

- B1 on C1: as expected, no clear change between the two pipeline orders.
- B1 on C2: as expected. It fails at K = 3 and holds at K = 1. The planner predicted 15.9 against 10.0. Measured 17.5 against 12.9.
- B1 on C3: as expected. The pipeline without gtx is 5.6 times as fast as the hybrid (predicted 4.9).
- B2: holds, as expected. The hybrids are predicted too slow by 12 to 26 percent, more than the 14 percent of the check against session 11. Not expected: the two stage pipelines at K = 3 are predicted 23 to 24 percent too slow.

Error per config, predicted over measured: `C1_r1_k1` +3, `C1_r2_k1` -1, `C1_r3_k1` -26, `C1_r1_k3` -9, `C1_r2_k3` +9, `C1_r3_k3` -24, `C2_a_k1` -11, `C2_a_k3` -23, `C3_a_k2` -12, `C3_pp_k3` -24, `C4_a_k1` +8.

The column that was registered as not gated (the profile as measured, without the factor per host) has a median error of 9.0 percent over the same 11 configs. The factor that phase A added helped the three stage pipelines and hurt the two stage ones. `PHASE_B.md`, finding B-1.

Nothing was fitted on a phase B run. `nocturne/placement/fit.json` is the file of commit `3903aeb`.
