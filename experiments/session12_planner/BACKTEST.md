# Session 12 part 1: the backtest of the planner's cost model

Date: 2026-12-03. Host: the M5 (operator). Engine: our torch engine. No new experiment runs of the 16 configs: the backtest predicts the session 11 part 2 runs from their records.
The gate and the inputs were written to `PREDICTIONS.md` before `backtest.py` ran for the first time.

## 1. What was predicted, and from what

- The workload rate (tokens per second, prefill included) of the 16 configs of session 11 part 2, 48 runs, three per config.
- The prediction of a config is the event simulation of its layout at its K (`nocturne/placement/sim.py`).
- Compute per host: the session 11 hand timing (`hand_timing_7b.json`): 4.8, 3.0 and 6.5 ms per layer on the M5, gtx and the Air. For the 1.5B model: the per rank compute of a phase A run with the same placement.
- Links: the link probes of the config's own runs, the median per host pair.
- Requests: the prompt tokens and generated tokens of the config's own requests.
- Constants: `nocturne/placement/fit.json`, fitted on session 10 part 3 only (`calibrate.py`).

Reproduce: `~/dev/nocturne-torch/bin/python experiments/session12_planner/backtest.py --gate-model` (the model as registered) and without the flag (the model after the gate).

## 2. The gate table: the model as registered

| config | layout | K | predicted tok/s | measured mean (min to max) | error % | steady R(K) predicted | steady measured | step ms predicted (K = 1) | step ms measured |
|---|---|---|---|---|---|---|---|---|---|
| S1_off | m5 0-28 | 1 | 6.91 | 8.01 (7.98 to 8.04) | -14 | 7.07 | 8.16 | 141 | 122 |
| P3_off | m5 0-10 / gtx 10-22 / air 22-28 | 1 | 6.43 | 5.76 (5.36 to 6.01) | +12 | 6.82 | 6.07 | 147 | 162 |
| P3_s2 | m5 0-10 / gtx 10-22 / air 22-28 | 2 | 9.91 | 8.90 (8.30 to 9.39) | +11 | 13.77 | 12.65 |  |  |
| P3_s3 | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 17.68 | 15.14 (12.08 to 18.26) | +17 | 20.67 | 17.84 |  |  |
| P3_all | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 17.55 | 14.04 (13.32 to 14.46) | +25 | 20.53 | 19.39 |  |  |
| P6_off | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 1 | 5.87 | 4.46 (3.86 to 5.13) | +32 | 6.27 | 4.51 | 160 | 212 |
| P6_s2 | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 2 | 8.98 | 6.63 (5.88 to 7.96) | +35 | 12.49 | 8.31 |  |  |
| P6_s3 | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 3 | 16.17 | 10.37 (9.65 to 11.66) | +56 | 18.75 | 11.27 |  |  |
| P6_all | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 3 | 16.11 | 9.08 (8.36 to 10.01) | +77 | 18.74 | 11.30 |  |  |
| T3_off | m5+gtx+air 0-28 | 1 | 1.92 | 0.63 (0.51 to 0.72) | +204 | 2.28 | 0.61 | 438 | 1424 |
| T3_pair | m5+gtx+air 0-28 | 2 pair | 1.06 | 0.64 (0.58 to 0.72) | +65 | 1.43 | 0.78 |  |  |
| T3_pair_async | m5+gtx+air 0-28 | 2 pair | 0.98 | 0.69 (0.68 to 0.70) | +42 | 1.36 | 0.84 |  |  |
| H2_off | m5 0-10 / air+gtx 10-28 | 1 | 3.13 | 2.36 (2.26 to 2.51) | +33 | 3.48 | 2.58 | 287 | 381 |
| H2_best | m5 0-10 / air+gtx 10-28 | 3 | 3.88 | 2.74 (2.70 to 2.76) | +42 | 4.42 | 3.13 |  |  |
| E1_cold | m5 0-9 / gtx 9-19 / air 19-28 | 1 | 12.31 | 11.04 (10.09 to 12.13) | +11 | 12.85 | 10.47 | 78 | 87 |
| E1_warm | m5 0-9 / gtx 9-19 / air 19-28 | 1 | 12.19 | 10.48 (9.92 to 10.82) | +16 | 12.73 | 9.91 | 79 | 92 |

Columns. "steady" is the rate in the middle of the workload, with K requests in flight. "step ms" is the time of one decode step with one request in flight.

## 3. The gate result: failed

| gate | limit | result |
|---|---|---|
| G1, rank order of pairs with ranges that do not overlap | every pair right | 106 of 108 right, 2 wrong |
| G2, median absolute error of the rate | under 25 percent | 32.2 percent |

The two wrong pairs:

- `S1_off` against `P6_s2`. Measured 8.01 against 6.63. Predicted 6.91 against 8.98. The one rank run is predicted too slow and the interleaved pipeline too fast.
- `P6_all` against `E1_cold`. Measured 9.08 against 11.04. Predicted 16.11 against 12.31. This pair compares the 7B model with the 1.5B model. The interleaved pipeline at K = 3 is predicted 77 percent too fast.

What I expected and what happened (`PREDICTIONS.md`, "What I expect"):

- TP rows too fast: yes, by more than I expected.
- `S1_off` 10 to 20 percent too slow: yes, -14 percent.
- Pipelines at K = 1 within 15 percent: nearly for three stages (+11, +12, +16). No for six interleaved stages (+32).
- G2 passes on the median: no. I did not expect the interleaved rows to be off by 32 to 77 percent.

Nothing was fitted on session 11 to pass the gate.

## 4. Which terms are wrong

Per rank, mean over the three repeats of the options off config, ms per decode step. "by the model" is the registered model with the hand timing.

| config | rank | compute and host copy, measured | by the model | wait in all-reduces, measured |
|---|---|---|---|---|
| S1_off | m5, 28 layers | 122.2 | 141.4 | 0 |
| P3_off | m5, 10 layers | 47.8 | 48.0 | 0 |
| P3_off | gtx, 12 layers | 38.2 | 36.0 | 0 |
| P3_off | air, 6 layers and the head | 54.7 | 47.0 | 0 |
| P6_off | m5, 5 + 5 layers | 52.5 | 48.0 | 0 |
| P6_off | gtx, 6 + 6 layers | 45.8 | 36.0 | 0 |
| P6_off | air, 3 + 3 layers and the head | 56.8 | 47.0 | 0 |
| T3_off | m5, 10 of 28 heads | 324.1 | 48.0 | 1064.7 |
| T3_off | gtx, 11 of 28 heads | 351.3 | 33.0 | 1046.8 |
| T3_off | air, 7 of 28 heads | 281.7 | 45.5 | 1101.8 |
| H2_off | m5, 10 layers | 51.4 | 48.0 | 0 |
| H2_off | air, 11 of 28 heads, 18 layers | 160.1 | 46.0 | 136.5 |
| H2_off | gtx, 17 of 28 heads, 18 layers | 102.3 | 32.8 | 195.9 |

1. **The compute of a TP rank** (the largest miss). The model said: the rank's share of the layer time. A rank of the group of three computes 282 to 351 ms per step where its share gives 33 to 48 ms. The difference is about 4 to 6 ms for each of the 57 all-reduces. In the hybrid it is about 1.9 ms (gtx) and 3.2 ms (air) for each of 36. The fit could not see this: it took the measured compute of every rank as an input.
2. **The all-reduce of three hosts over Wi-Fi.** The step takes 1424 ms. Without the slowest rank's compute that leaves about 18.8 ms per all-reduce. The model gives 6.6 ms (alpha 0.667 times a round trip of about 8 ms, plus delta). The fit has one TP run over a real link, a group of two.
3. **Hops and stages of the interleaved pipeline.** Six stages take 212 ms per step with 155 ms of compute. So a hop takes about 9.5 ms where the model gives about 5 ms. In the three stage pipeline a hop takes about 7.2 ms. The six stages also compute 14 ms more per step than the three stages with the same layers, about 5 ms per extra stage.
4. **The hand timing.** The M5 alone needs 122.2 ms per step, which is 4.36 ms per layer, not 4.8. The Air computes 54.7 ms for 6 layers and the head, not 47.

## 5. After the gate: a fixed time per all-reduce in the compute of a TP rank

One term was added for finding 1: `tp_fixed_ms`, what every all-reduce adds to the compute of a TP rank. It is fitted on session 10 part 3 only, from the one TP run over Wi-Fi: 3.02 ms on gtx and 3.90 ms on pc, mean 3.46 ms. This is a post hoc change. It does not change the gate outcome.

| config | layout | K | predicted tok/s | measured mean (min to max) | error % | steady R(K) predicted | steady measured | step ms predicted (K = 1) | step ms measured |
|---|---|---|---|---|---|---|---|---|---|
| S1_off | m5 0-28 | 1 | 6.91 | 8.01 (7.98 to 8.04) | -14 | 7.07 | 8.16 | 141 | 122 |
| P3_off | m5 0-10 / gtx 10-22 / air 22-28 | 1 | 6.43 | 5.76 (5.36 to 6.01) | +12 | 6.82 | 6.07 | 147 | 162 |
| P3_s2 | m5 0-10 / gtx 10-22 / air 22-28 | 2 | 9.91 | 8.90 (8.30 to 9.39) | +11 | 13.77 | 12.65 |  |  |
| P3_s3 | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 17.68 | 15.14 (12.08 to 18.26) | +17 | 20.67 | 17.84 |  |  |
| P3_all | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 17.55 | 14.04 (13.32 to 14.46) | +25 | 20.53 | 19.39 |  |  |
| P6_off | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 1 | 5.87 | 4.46 (3.86 to 5.13) | +32 | 6.27 | 4.51 | 160 | 212 |
| P6_s2 | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 2 | 8.98 | 6.63 (5.88 to 7.96) | +35 | 12.49 | 8.31 |  |  |
| P6_s3 | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 3 | 16.17 | 10.37 (9.65 to 11.66) | +56 | 18.75 | 11.27 |  |  |
| P6_all | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 3 | 16.11 | 9.08 (8.36 to 10.01) | +77 | 18.74 | 11.30 |  |  |
| T3_off | m5+gtx+air 0-28 | 1 | 1.39 | 0.63 (0.51 to 0.72) | +121 | 1.57 | 0.61 | 636 | 1424 |
| T3_pair | m5+gtx+air 0-28 | 2 pair | 0.90 | 0.64 (0.58 to 0.72) | +40 | 1.17 | 0.78 |  |  |
| T3_pair_async | m5+gtx+air 0-28 | 2 pair | 0.84 | 0.69 (0.68 to 0.70) | +22 | 1.12 | 0.84 |  |  |
| H2_off | m5 0-10 / air+gtx 10-28 | 1 | 2.25 | 2.36 (2.26 to 2.51) | -5 | 2.43 | 2.58 | 412 | 381 |
| H2_best | m5 0-10 / air+gtx 10-28 | 3 | 2.62 | 2.74 (2.70 to 2.76) | -5 | 2.85 | 3.13 |  |  |
| E1_cold | m5 0-9 / gtx 9-19 / air 19-28 | 1 | 12.31 | 11.04 (10.09 to 12.13) | +11 | 12.85 | 10.47 | 78 | 87 |
| E1_warm | m5 0-9 / gtx 9-19 / air 19-28 | 1 | 12.19 | 10.48 (9.92 to 10.82) | +16 | 12.73 | 9.91 | 79 | 92 |

Median absolute error 19.2 percent. G1 still fails on the same two pairs. The hybrid rows move to -5 percent. The TP rows stay too fast (+22 to +121 percent): finding 2 is not fixed, because no data outside session 11 has a group of three over a real link. The pipeline rows do not change.

## 6. What the planner chooses for the session 11 setup

Hosts m5, gtx, air. Budgets 7.0, 6.5 and 6.0 GB, as in session 11. K = 3. The 7B bf16 model. Hand timing and session 11 links, as in the backtest. Files: `plan_s11_k3/`.

| rank | chosen | form | layout | K | tau1 ms | R(1) tok/s | R(3) tok/s | recommended K | workload tok/s | bytes per token | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 145.3 | 6.88 | 20.64 | 3 | 17.68 | 14384 |  |
| 2 |  | PP | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 148.6 | 6.73 | 19.23 | 3 | 16.84 | 14384 | not chosen: predicted no faster than the chosen layout |
| 3 |  | interleaved | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 3 | 159.9 | 6.25 | 18.76 | 3 | 15.90 | 35960 | not chosen: predicted no faster than the chosen layout |
| 4 |  | hybrid | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 3 | 391.4 | 2.56 | 3.05 | 2 | 2.81 | 503440 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 453.6 | 2.20 | 2.69 | 2 | 2.42 | 568168 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | hybrid | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 3 | 457.1 | 2.19 | 2.45 | 2 | 2.29 | 539400 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | TP | TP(m5 11h + air 7h + gtx 10h) 0-28 | 3 | 652.0 | 1.53 | 1.56 | 1 | 1.34 | 2459664 | not chosen: a pipeline fits on these hosts, so no TP group is needed |

- `n_min` is 3: no two of the three hosts hold the model within these budgets.
- **The planner chooses the pipeline m5 0-10, gtx 10-22, air 22-28. This is P3 of session 11, with 10, 12 and 6 layers.** The hand made placement and the planner agree.
- Predicted workload rate 17.68 tokens per second at K = 3 (17.75 before the review fixes of section 10). Session 11 measured 15.14 (12.08 to 18.26) for this layout at K = 3.
- The recommended K is 3. At K = 4 the M5 limits the rate (48 ms per token).
- The interleaved pipeline, the hybrids and the TP group rank lower, in the order session 11 measured them. The other pipeline order (m5, air, gtx) was not run in session 11.

## 7. Checks on the M5 (the Air and gtx were off)

**The compute profile of the 7B bf16 shape on the M5.** Decode 4.18 ms per layer, fixed 0.40 ms per step, prefill 0.094 ms per layer and further token, head 10.6 ms, embedding 0.40 ms, contention 0.87. With these the one rank step is predicted 128.4 ms. Measured in session 11: 122.2 ms. The hand timing gives 141.4 ms. So the measured profile is closer (+5 percent against +16 percent), on one host.

**One real `--auto` run**: `runs/AUTO_m5_15b_k2_r1`. The 1.5B bf16 model, the M5 alone, K = 2, workload W1, the measured profile. The planner chose one rank, as the rule says when the requester holds the model.

| quantity | predicted | measured | error % |
|---|---|---|---|
| workload tokens per second | 29.09 | 29.66 | -1.9 |
| ms per decode step of a request, pooled | 57.8 | 56.6 | +2.3 |
| ms to the first token, mean | 88.0 | 92.7 | -5.1 |
| compute per token on the M5, ms | 33.96 | 32.93 | +3.1 |

One run, one host, no network. It checks the profile, the simulation and the record, not the network terms.
A second profile of the same shape 20 minutes later gave 0.87 ms per layer where the first gave 1.02. Profile repeatability is open.

## 8. What part 2 should test first

1. Profile the Air and gtx, and profile each host three times. The planner's compute input has never been measured on two of the three hosts, and the one repeat on the M5 differed by 15 percent.
2. The all-reduce of three hosts and the fixed time per all-reduce: one TP run of three and one of two over Wi-Fi with the timeline, to fit alpha and `tp_fixed_ms` on more than one run.
3. The hop: three stages against six with the same layers, to separate the hop time from a fixed time per stage.
4. Then the prediction of the planner's own choice against a fresh run of it, with measured profiles.

## 9. Files

- `PREDICTIONS.md`: the gate, written first, and its outcome.
- `backtest.py`, `backtest_gate.json`, `backtest_gate_table.md`: the model as registered. `backtest.json`, `backtest_table.md`: the model after the gate.
- `calibrate.py`, `calibration.json`, `nocturne/placement/fit.json`: the fit.
- `hand_timing.py`, `hand_timing_7b.json`, `hand_timing_15b.json`, `links_s11.json`, `workload_w1_tokens_7b.json`: the inputs.
- `plan_s11_k3/`: the planner's table and placement for the session 11 setup.
- `runs/AUTO_m5_15b_k2_r1/`: the `--auto` run.
- `backtest_gate_review.json`, `backtest_gate_review_table.md`, `backtest_review.json`, `backtest_review_table.md`: the same backtest after the Codex review fixes (section 10).
- `REVIEW_REQUEST_CODEX.md`, `REVIEW_CODEX.md`: the review request and the review.

## 10. After the Codex review (2026-12-03)

The review (`REVIEW_CODEX.md`) found faults in the simulation and the search. They are fixed (`VERIFY.md` section 9). Three of the fixes change predictions: a link carries one frame at a time, the first step of a request carries the first logits back, and a pair goes through a pipeline stage in turn.

The gate tables of sections 2 and 5 are the record of commit `6a11d2b` and are not changed. `backtest.py --write` now writes new files with `_review` in the name. Nothing was fitted again. The constants are the same.

| | registered model | with `tp_fixed_ms` |
|---|---|---|
| median error before the review fixes | 32.22 percent | 19.18 percent |
| median error after | 32.01 percent | 18.96 percent |
| pairs in the wrong order | 2 of 108, the same two | 2 of 108, the same two |
| gate | failed | post hoc, no gate |

- No prediction moved by more than 3 points. The pipelines at K = 3 went down a little: P3 at K = 3 with overlap from 17.68 to 17.61 tokens per second, measured 15.14.
- The planner's table of section 6 was made again. The choice and the order of the rows are the same. The numbers in section 6 are the new ones.
- The column "steady measured" of the tables is a proxy: the tokens of the middle of the workload over the time between two request ends. It is not a gate column and no conclusion rests on it.
- The pair factor `pair_step` (1.61) mixes paired and single steps of a run, and its single runs had other prompts. Part 2 should run one matched pair: the same placement, prompts and revision, once with pairs and once without.
