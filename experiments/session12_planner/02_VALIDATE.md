# Session 12, part 2 of 2: does the planner choose well on real machines

Work prompt for Claude Code. Written 2026-12-03 by Claude (Cowork) with Ohad. Run it on the M5 after part 1 passed its gate.
Hosts: the M5 (operator and coordinator), the Air, gtx. Home Wi-Fi. Same run flags as session 11 part 2 (`--timeline --link-probe --warmup 1 --workload ../session11_measure/workload_w1.json --network wifi`), three repeats per config, run in rounds.

## 1. Phase A

A1. Same SHA and engine hash on all three hosts.
A2. The idle link fix: `bash experiments/session11_measure/idle_pair.sh` against the Air and against gtx. Expected: the cases without keepalive fail after about 300 s as in session 11, the four with it are fine. If it fails, stop and report; part 2 needs links that survive shipping.
A3. Profiles of the three hosts for the 7B bf16 shape and the 32B Q4_K_M shape (`--reprofile`). Link profile of all six directions.
A4. One cold run of the planner's choice for 7B, to show that a cold run ships for more than 300 s and then computes (the case that hung in session 11).
A5. Calibration runs (added 2026-12-03 after the part 1 backtest, `BACKTEST.md` sections 4 and 8). These are the only runs the model may be fitted on in part 2. Write the fit before phase B and never fit on a phase B run.
- Profile every host three times (`--reprofile`). Report the spread. If one host differs by more than 10 percent between profiles, use the median and say so.
- One TP run of three hosts and one TP run of two hosts (gtx and air), 7B, options off, timeline on, short workload. Fit `alpha` and `tp_fixed_ms` on them together with session 10 part 3.
- The same layers as three stages and as six interleaved stages, options off. Fit the hop time and a fixed time per stage.
- One matched pair for `pair_step`: the same TP placement, prompts and revision, once with `--tp-interleave 2` and once without.
- Then run `backtest.py` again with the new fit and the measured profiles, against session 11, and report it as a check, not as a gate.

Pre-registered gate for phase B, written in `PREDICTIONS.md` before round 1: for C1 to C3 the planner's chosen layout is measured at least as fast as every other layout run in the same case, within the change rule; the median error of the predicted workload rate over all phase B configs is under 20 percent.

## 2. Phase B: the planner against what we know

Pre-register in `PREDICTIONS.md` before round 1: the planner's table for each case, its predicted `R(K)` per config.

| case | budgets | K | configs run |
|---|---|---|---|
| C1 | session 11 (m5 7.0, gtx 6.5, air 6.0) | 1 and 3 | the planner's choice, its second and third rows, and the session 11 best `P3_s3` if it is not among them |
| C2 | large enough that the M5 and one other host hold the model | 3 | the planner's choice: two hosts, the M5 and the better partner. Also run the three host PP, to measure what the minimum rule costs or saves on this Wi-Fi |
| C3 | gtx budget below one PP stage that the order needs, so a TP stage is required | 3 | the planner's choice (expected hybrid) and the best PP that fits without gtx |
| C4 | 32B Q4_K_M, default budgets | recommended K | the planner's choice, short workload of `../session11_measure/workload_x32.json`, one run |

## 3. Questions to answer

1. Does the planner's choice reach at least the best hand placement within the change rule (C1)?
2. Prediction error per config: predicted `R(K)` against measured mean, and where the model is wrong (explorer view of the run, per host compute against `U_h`).
3. The minimum rule (C2): the planner uses two hosts with the requester among them. What does the third host add or cost when measured, at K = 1 and K = 3?
4. Does it use TP only when memory forces it, with the smallest group (C3)? Chen's rule of 2026-12-01.
5. For 32B: the predicted step time against the measured one, and whether the profile sees the cost of the per use dequantization.

## 4. Records

`experiments/RESULTS.md` section "Session 12: the planner", `PREDICTIONS.md` with outcomes, `FOR_CHEN.md` (one page, English): how the planner decides, one table of its candidates for the three machines, predicted against measured. Explorer data for the new runs (`../session11_measure/explorer_proto/export.py`). Small commits, push.
Final message under 25 lines.

## 5. Do not

Change engine code (report; fix in a separate approved step). Bind `0.0.0.0`. Install torch. Edit old run folders. Leave processes or cold cache folders behind.
