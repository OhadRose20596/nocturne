# Session 13 part 2, phase B: the Surface inside real placements

State on 2026-12-07 at 00:45: **not complete.** The Surface left the network at 23:54 in the third run of round 1. Everything that needs no Surface is done. The runs with the Surface wait for Ohad to bring it back (section 3). This file is rewritten when they are done; the numbers below stay.

Engine `1605aa29d6e8dd7b` on every host, git `f8e349e` at the start. Model Qwen2.5-7B-Instruct bf16, workload W1 (11 requests, 320 generated tokens), home Wi-Fi, options off, `--timeline --link-probe --warmup 1`. Predictions: `PREDICTIONS.md` block D, registered in `4863bcf` before any run. The live table is `phase_b/RESULT.md` (`p2_report.py`).

## 1. What ran

| step | when | result |
|---|---|---|
| cache fill, 12 short runs | 23:16 to 23:42 | all pass; 3 failed at first and were redone (section 4, item 1) |
| round 1, runs with the Surface | 23:42 to 23:56 | `D1_c_k1_r1` and `D1_n1_k1_r1` pass; `D1_n3_k1_r1` lost the Surface |
| three rounds of the configs without the Surface | 23:57 to 00:12 | 9 runs, all pass |
| TP control, 1.5B on the M5 and the Air (`D6_tp_m5_air_r1`) | 00:13 | pass, 1.11 tokens per second |
| residency reference, 1.5B Q4_K_M on the M5 alone (`QR15_ref_r1`) | 00:17 | completed |
| 32B profiles of the M5, the Air, gtx; the table of D5 | 00:18 to 00:40 | `PHASE_A.md`, last section. D5 is skipped: the Surface is not in the group |

## 2. Numbers so far

Tokens per second, all prompts, prefill included. "Gated" is the prediction with the calibration of phase A. "Raw" uses the profiles as measured.

| config | layout | K | predicted, gated | measured, mean (range) | error | predicted, raw | error |
|---|---|---|---|---|---|---|---|
| `D2_c_k3`, the planner's choice in D2 | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 16.36 | 13.98 (12.20 to 15.11) | +17 % | 19.50 | +39 % |
| `D2_p3_k3` | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 16.18 | 15.31 (14.06 to 16.80) | +6 % | 19.21 | +25 % |
| `D2_s0_k1`, 0 layers on the Surface | m5 0-11 / gtx 11-24 / air 24-28 | 1 | 6.00 | 5.42 (4.94 to 5.93) | +11 % | 7.08 | +31 % |
| `D1_c_k1`, the planner's choice in D1 | m5 0-8 / air 8-18 / surface 18-20 / gtx 20-28 | 1 | 2.96 | 2.09, one run | +42 % | 4.02 | +92 % |
| `D1_n1_k1` | m5 0-8 / air 8-17 / gtx 17-27 / surface 27-28 and the head | 1 | 2.62 | 2.07, one run | +27 % | 3.92 | +89 % |

What these say, with the limits of one run per Surface config:

1. **Without the Surface the planner is as good as in session 12.** The three configs are within 6 to 17 percent of the gated prediction. The two orders of three hosts do not differ clearly (their ranges overlap), as in session 12.
2. **The Surface was slower in the two W1 runs than in its calibration runs.** In `D1_c_k1_r1` its two layers took 135 ms in the median step. The calibration fit says 111 ms and the profile says 49 ms. The mean is 189 ms, because some steps took 300 to 600 ms. In `D1_n1_k1_r1` the last 60 seconds had steps of up to 1 s. The calibration runs had no such steps (largest 84 and 192 ms). The CPU read 1431 to 1561 MHz at the end of these runs, against about 2800 at the end of the calibration runs.
3. **Cause not established.** It may be heat after 25 minutes of fill runs, a power limit, or Windows work in the background before the restart of WSL. The Surface dropped while I was about to read its counters. No probe ran.
4. One layer or two on the Surface gave the same rate (2.07 and 2.09). Two more rounds are needed before anything is said about gate G1.

## 3. Open: the runs with the Surface

The Surface must be back on ssh (port 2222). Windows answers ARP, so the machine is on. WSL was shut down in an orderly way at 23:54:35: the ssh sessions closed first, and the rank was killed 90 seconds later, which is how a systemd shutdown looks. The join tool's hidden keep-alive lasts "until reboot", so a Windows restart or a sign-out ends it. The join command must run again on the Surface.

Then, in this order: the rest of round 1 and rounds 2 and 3 for the nine configs with the Surface, one more run of `D2_s0_k1` in each of those rounds as a drift anchor, the cold start D4, the weak requester D3, the residency pair (Q5), the TP pair D6, the report, the chart, the gates.

## 4. Deviations in phase B

1. **Three fill runs failed with "Address already in use" on gtx** (23:29 to 23:32). Windows on gtx used ports 50070 to 50074 as temporary ports of its own programs. With mirrored networking WSL shares the port space, so the rank could not bind. The ports were free again after about 2 minutes. The three folders are kept as `fill/runs/FILL_*_portbusy` and the fills were redone (`p2_refill.sh`, `phase_b/fill2.log`).
2. **The Surface dropped in `D1_n3_k1_r1`.** The run folder is kept as `runs/D1_n3_k1_r1_surface_dropped` (outcome error, LinkLost). The next run had started and was stopped: `runs/D1_c_k3_r1_aborted`. Both were renamed, not edited, so that the ids `_r1` are free for the real runs.
3. **The configs without the Surface ran in rounds of their own** (`p2_nosurface.sh`), not interleaved with the Surface configs as registered. Their comparison with the Surface configs is across about an hour or more. The anchor runs of item 3 above measure that drift.
4. The clock lines of those three rounds have no line for the Surface (`clocks/rounds_part2.txt`).
