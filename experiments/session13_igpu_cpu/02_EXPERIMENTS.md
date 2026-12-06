# Session 13, part 2 of 2: a worker with no discrete GPU inside real placements

Work prompt for Claude Code. Written 2026-12-06 by Claude (Cowork) with Ohad. Run it on the M5 after part 1 (`01_BUILD.md`) passed its checks, its review findings are closed and its M1 to M4 numbers are in `RESULTS.md`.
Hosts: the M5 (operator, coordinator, rank), the Air, gtx, and the new host (called `nd` below: the machine with an iGPU or CPU only, name it as in `peers.yaml`). Home Wi-Fi. Ohad has done the human steps in section 2.
Same run flags as session 12 part 2: `--timeline --link-probe --warmup 1 --workload ../session11_measure/workload_w1.json --network wifi`. Three repeats per config, run in rounds. `nd` plugged in, power plan recorded.

## 0. Read first

`01_BUILD.md`, `PREDICTIONS.md`, `VERIFY.md` and the reviews of this folder. `docs/BACKENDS_TORCH.md`, `docs/PLANNER.md`, `docs/MEASUREMENT.md`. `experiments/session12_planner/` (`02_VALIDATE.md`, `BACKTEST.md`, `FOR_CHEN.md`). `experiments/session11_measure/placements/README.md` (the hand timing) and the idle link notes (`idle_pair.sh`).

Rules: English, short sentences, no em dash or en dash in Markdown. No Hebrew in code or command blocks. Never bind `0.0.0.0`. Do not install or upgrade torch on any host. Do not change engine code in this part: report, and fix in a separate approved step. Never edit old run folders. Never run `git status` from a sandbox shell.

## 1. Questions

| id | question |
|---|---|
| Q1 | Does the profile of `nd` predict what a stage on `nd` costs in a real run? |
| Q2 | When the model does not fit on the three strong hosts, does the fourth, weak host make it run, and at what cost per token? |
| Q3 | When three strong hosts suffice, what does adding `nd` cost or buy? Does the planner's minimum rule leave it out, and is that right? |
| Q4 | How many layers should `nd` get? The planner's number against a measured sweep. |
| Q5 | Does the choice of dtype and weight residency on `nd` (part 1, C4 and C5) change the end to end result the way the profile says? |
| Q6 | `nd` as the requester (it holds the prompt, the embedding and the head): does the job still work, and what does it cost? |
| Q7 | A cold join: `nd` has no weights. Shipping time, then the same run warm. |
| Q8 | Mixed device TP with a CPU rank: does it run, and how large is the drift (diagnostic only, optional)? |

Chen's rule of 2026-12-01 stands: PP first, the smallest group that suffices, TP only where memory forces it. Success for a weak node is that it works and its limits are known. Speed is a second question.

## 2. Phase A: machines (human steps first)

Ohad: `nd` on power, performance power plan, no heavy apps, Wi-Fi close to the router (the same place for all runs), `peers.yaml` current, `15_join` check mode passes on `nd`. State the room and the position of `nd` in `README.md` of this folder.

A1. Same git SHA and engine hash on all four hosts. Torch versions and devices recorded. The device for `nd` is the best one found in part 1 (M1 to M3), written in `placements/README.md` with the dtype, residency and thread count.
A2. Idle link fix on `nd`: `bash experiments/session11_measure/idle_pair.sh` against `nd`. A cold shipment to `nd` is slow, so the link must survive it. If it fails, stop and report.
A3. Profiles of the four hosts for the 7B bf16 shape and the 32B Q4_K_M shape, three times each (`--reprofile`), spread reported. Link profile of all twelve directions. Warm and cold cache are recorded for each profile.
A4. The planner's tables for all cases of section 3, written to `PREDICTIONS.md` with the predicted `tau1`, `R(K)` and `U_h` per host, before round 1. No fitting on phase B runs. If `nd` needs a new term in the cost model (a dtype conversion per hop, a thread contention factor), fit it on A5 runs only.
A5. Calibration runs for `nd`: one PP of the M5 then `nd` with a few layers on `nd`, 1.5B, then 7B, options off, short workload. Fit the compute time per layer on `nd` and the fixed time per step of its rank, and compare with the profile. Write the fit before phase B.

## 3. Phase B: the cases

Budgets are set with `host_budget_gb`, recorded in the run, and each placement is checked with `--plan-only`.

| case | model | budgets | K | configs |
|---|---|---|---|---|
| D1 | 7B bf16 | m5 3, gtx 3, air 3, `nd` budget measured (part 1, C3). The sum of the three strong hosts is below the model, `nd` is needed | 1 and 3 | the planner's choice, and the same order with `nd` given 2 layers more and 2 layers fewer (memory permitting, else the nearest feasible) |
| D2 | 7B bf16 | session 11 (m5 7.0, gtx 6.5, air 6.0), three hosts suffice | 3 | the planner's choice (expected without `nd`), session 11 `P3_s3` for reference, and a four host PP with `nd` given the planner's best share |
| D3 | 7B bf16 | as D1 | 1 | the planner's choice with `nd` as the requester and coordinator (embedding and head on `nd`). Skip with a stated reason if the coordinator does not run on the OS of `nd` |
| D4 | 7B bf16 | as D1 | 1 | cold shipment to `nd` (empty cache folder), then the same config warm, three repeats of each |
| D5 | 32B Q4_K_M | default budgets plus `nd` | recommended K | the planner's choice, short workload `../session11_measure/workload_x32.json`, one run, only if the planner puts `nd` in the group |
| D6 (optional) | 1.5B bf16 | none | 1 | TP of the M5 (mps) and `nd` (cpu) with `allow_mixed_devices`, plus the same on two Macs as control. Diagnostic only: tokens against the reference, hidden state drift, step time |

Sweep for Q4 (inside D1 and D2): layers on `nd` from 0 (when memory allows) up to the largest that fits, in steps of 2, K = 1, one run each, the other hosts keeping the planner's order. Then the three nearest the optimum get 3 repeats.

For Q5, two extra configs on the best D1 placement: `nd` in the other dtype of part 1, and `nd` in the other residency mode, 3 repeats each.

Pre-register before round 1 in `PREDICTIONS.md`: the planner's table per case, the predicted layers on `nd`, the expected bottleneck (the host or link that limits `R(K)`), and these gates.
- G1: the planner's layers on `nd` is within 2 layers of the measured sweep optimum, or its measured rate is within the change rule of the sweep best.
- G2: median absolute error of the predicted workload rate over all phase B configs under 25 percent. A weak host and a fourth hop may be worse than session 12, so report the error with and without `nd` configs.
- G3: in D2 the planner's choice without `nd` is measured at least as fast as the four host PP, within the change rule. If not, the minimum rule is wrong for this link and we say so.
If a gate fails, say which term is wrong (compute per layer, hop time, dtype conversion, thread contention, thermal). Do not fit on phase B to pass it.

## 4. What to look at in every run

- Per host compute and wait from the explorer view: is `nd` the bottleneck, as predicted, or is it idle?
- Device state of `nd` in the timeline. For an iGPU the states are inferred, say so on the chart.
- CPU frequency start and end, power state, throttle flag. A run with throttling is kept, marked, and not used for the gates.
- Tokens against the reference for S1 (single machine on the M5, same revision). Any mismatch beyond the criterion of `experiments/engine_gguf/` is reported first, before any speed number.
- Link time of the hop to and from `nd` against the link profile.

## 5. Questions to answer in the final report

1. Q1: profile against the measured stage time on `nd`, per layer, with the error.
2. Q2: D1 works or not. Tokens per second and time per token, with the bottleneck. What a token costs compared with the model not running at all.
3. Q3: D2 table: three hosts, four hosts. Measured at K = 1 and K = 3.
4. Q4: the sweep as one chart: layers on `nd` against tokens per second, the planner's choice marked.
5. Q5: dtype and residency, measured against the profile's prediction.
6. Q6 and Q7: numbers or the reason for skipping.
7. Q8: drift and whether to keep TP with a CPU rank in scope. Our current answer is no.
8. The limits we now know: the smallest `nd` that is still worth adding (layers per second of its compute), the effect of the weak link, and what we would do for the next kind of host.

## 6. Records

`experiments/RESULTS.md` section "Session 13: a host without a discrete GPU" (append only), `PREDICTIONS.md` with outcomes, `VERIFY_part2.md` (gate table), `FOR_CHEN.md` (one page, English: how a CPU or iGPU host joins, one table of the planner's candidates with `nd`, predicted against measured, the sweep chart, what it cannot do). Explorer data for the new runs (`../session11_measure/explorer_proto/export.py`). Small commits, push. Final message under 25 lines.

## 7. Do not

Change engine code (report it). Bind `0.0.0.0`. Install torch on any host. Fit on a phase B run. Run on battery. Edit old run folders. Start ONNX Runtime or another engine: if part 1 step 6 triggered, stop and wait for Ohad. Leave processes or cold cache folders behind on any host.
