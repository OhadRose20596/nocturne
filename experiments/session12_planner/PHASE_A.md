# Session 12, part 2, phase A: record

Work prompt: `02_VALIDATE.md`. Started 2026-12-03, 17:45, on the M5 (operator). Files: `phase_a/`.
State: phase A is complete. The fit and the registration of phase B were committed before any phase B run (`3903aeb`).
GlobalProtect on the M5 was connected during A1, A2 and the compute profiles, and disconnected from the link profile on (18:32). The timed runs of session 11 were made with it off.

## A1. Same code on the three hosts

| host | commit | engine hash (first 16) |
|---|---|---|
| m5 | `4bd2178` | `9818fb551d0633ca` |
| air | `4bd2178` | `9818fb551d0633ca` |
| gtx | `4bd2178` (pulled over ssh from `23d95e1`) | `9818fb551d0633ca` |

The pc (Lior's P16v) is not at home and not reachable. It takes no part in part 2.

## A2. Idle links, 390 s without traffic

`../session11_measure/idle_pair.sh`, six cases per peer at once. GlobalProtect was connected on the M5 during both tests. LAN traffic leaves through `en0`.

| peer | who connects | keepalive | result |
|---|---|---|---|
| air | air to m5 | none | ok |
| air | air to m5 | tcp, two cases | ok, ok |
| air | m5 to air | none | ok |
| air | m5 to air | tcp, two cases | ok, ok |
| gtx | gtx to m5 | none | **dead**: the first send after the idle time ended with `Operation timed out` on the M5, and gtx received nothing |
| gtx | gtx to m5 | tcp, two cases | ok, ok |
| gtx | m5 to gtx | none | ok |
| gtx | m5 to gtx | tcp, two cases | ok, ok |

- All eight cases with keepalive pass. The fix of session 11 holds between two hosts. This is the first test of it between hosts.
- The fault of session 11 came back in one of the four cases without keepalive: the link that gtx opens to the M5. The two Air cases did not die this time. In session 11 a link from the Air to the M5 did die. So the fault is not fully reproduced, and its cause is still not established.
- Files: `idle_pair_air.txt`, `idle_pair_gtx.txt`.

Two faults of the test script, both mine, both fixed in `idle_pair.sh`:
1. The command sent to the peer kept `caffeinate -i` in one variable. The login shell of the Air is zsh, which does not split it, so the Air side never started. The first attempt shows only that (`idle_pair_air_attempt1_script_fault.txt`, not a result).
2. I edited the script while the Air test was running. bash reads a script as it goes, so the run ended with a syntax error after it had printed its twelve result lines. The results are complete. The lesson: never edit a script that is running.
The script now takes `PORT_BASE`. gtx used 50071 to 50076, because the Windows firewall rule of gtx covers 50070 to 50079.

## A3. Compute profiles, three per host (`phase_a_profile.py`, `--reprofile` each time)

Decode time per layer in ms, three profiles, and the largest spread (max minus min over the median). For the 32B shape the spread is the largest over its four kinds of layer.

| shape | host | profile 1 | 2 | 3 | spread | median used |
|---|---|---|---|---|---|---|
| 7B bf16 | m5 (MPS) | 4.34 | 3.99 | 4.17 | 8.4 percent | 4.17 |
| 7B bf16 | air (MPS) | 5.37 | 5.33 | 5.11 | 4.9 percent | 5.32 |
| 7B bf16 | gtx (CUDA) | 2.92 | 2.97 | 2.88 | 3.0 percent | 2.92 |
| 32B Q4_K_M, first kind of four | m5 | 295.8 | 299.9 | 303.6 | 2.6 percent | 299.9 |
| 32B Q4_K_M, first kind | air | 424.1 | 423.9 | 424.0 | 4.7 percent (in another kind) | 424.0 |
| 32B Q4_K_M, first kind | gtx | 117.0 | 139.1 | 104.8 | **29.3 percent** | 117.0 |

- 7B: every host is within 10 percent. The medians are in `phase_a/profiles_qwen2.5-7b-bf16_median.json`.
- 32B on gtx is over the 10 percent rule, so the median is used, as the work prompt says. Its contention measurement is not usable: 1.38, 2.54 and 4.5, where a value above 1 says two processes together were faster than one. The other hosts give 0.86 to 0.93.
- The profile sees the cost of the Q4_K_M weights: about 300 ms per layer on the M5, against 4.2 ms for a bf16 layer of the 7B model. Session 11 measured 19 s per decode step for 32B on three hosts.
- Against the hand timing of session 11 (from real runs): m5 4.17 against 4.8, air 5.32 against 6.5, gtx 2.92 against 3.0. The profile is 13 to 18 percent faster than a real run on the two Macs.
- Prefill per layer and further token on the M5 is 0.028 ms here. The part 1 profile of the M5 gave 0.094. Not explained.


### Links, three profiles of the six directions (`phase_a/links_r1..3.json`, median in `links_median.json`)

| direction | round trip ms | MB/s, three profiles | median | session 11 |
|---|---|---|---|---|
| m5 to gtx | 6.0 | 15.4, 12.8, 8.1 | 12.8 | 16.6 |
| gtx to m5 | 6.0 | 18.8, 14.7, 11.9 | 14.7 | 19.2 |
| m5 to air | 10.0 | 18.2, 9.1, 9.6 | 9.6 | 25.8 |
| air to m5 | 10.0 | 15.9, 6.1, 6.1 | 6.1 | 25.6 |
| gtx to air | 6.2 | 16.9, 17.0, 19.4 | 17.0 | 24.0 |
| air to gtx | 6.2 | 7.8, 6.3, 6.2 | 6.3 | 20.0 |

- The rates are lower than in session 11 and they move by a factor of two between profiles taken minutes apart. A probe of 2 MiB is short. The link probes inside the runs of the same evening show 10 to 32 MB/s.
- **Found: the planner's own link probe cannot reach gtx.** It listens on port 50068. The Windows firewall rule of gtx covers 50070 to 50079. `plan --auto` without `--links` therefore fails on these three hosts. I measured on port 50078 with the same code (`linkprofile.measure(port=50078)`) and gave the planner the file. The port is in engine code, so it is not changed here. To decide: move the default port into the range, or widen the rule on gtx.

## A4. One cold run of the planner's choice

`A4_cold_c1`: the K = 3 choice of case C1 (m5 0-10, air 10-18, gtx 18-28), `--cold-cache`, three slots, the calibration workload.
Shipping took 405 s (3.73 GB to the Air in 142 s, then 5.75 GB to gtx). The run then computed and passed its check: 10.15 tokens per second on this short workload. This is the case that hung in session 11. The cold cache folders were removed on both hosts.

## A5. Calibration runs and the fit

Six runs, options off, timeline on, `workload_cal.json` (four prompts of W1 unchanged). All passed `check_run.py`.

| run | layout | tokens per s | ms per decode step |
|---|---|---|---|
| `CAL_p3_off` | pipeline, three stages (10, 12, 6 layers) | 6.14 | 155.3 |
| `CAL_p6_off` | the same layers as six interleaved stages | 5.14 | 185.3 |
| `CAL_h2_off` | m5, then a TP group of the Air and gtx | 1.94 | 477.3 |
| `CAL_t3_off` | one TP group of three hosts | 0.765 | 1174.8 |
| `CAL_t3_s2` | the same, two slots, no pairs | 0.783 | 1119.0 |
| `CAL_t3_pair` | the same, two slots, `--tp-interleave 2` | 0.811 | 1236.1 |

**The fit** (`calibrate2.py`, written to `nocturne/placement/fit.json`; the part 1 fit is in `calibration.json`). Session 10 part 3 plus the four options-off runs above. Nothing of session 11 and nothing of phase B is read.

| constant | part 1 | part 2 |
|---|---|---|
| alpha (round trips per all-reduce) | 0.667 | 0.804 |
| delta ms | 0.532 | 0.450 |
| hop, round trips | 0.648 | 0.603 |
| hop, fixed ms | 0.144 | 0.214 |
| tp_fixed ms per all-reduce and rank | 3.46 (two ranks of one run) | 3.87 (seven ranks of three runs: 2.2 to 6.2) |
| pair_step | 1.61 | 2.10 |

Residuals with the measured compute of every rank: `CAL_p3_off` +0.6 percent, `CAL_p6_off` +0.4, `CAL_h2_off` +9.8, `CAL_t3_off` -28.7.

What the calibration runs say:

1. **The hop is fine once the compute is right.** Three stages and six stages are both within 1 percent. The hop time and the fixed time per hop cannot be told apart on these two runs: every hop has nearly the same round trip. The loopback runs of session 10 fix the fixed part.
2. **An all-reduce of three hosts waits about twice as long as one of two.** 13.4 to 15.1 ms per all-reduce in `CAL_t3_off`, 5.5 to 7.7 ms in `CAL_h2_off`. The model has one alpha for every group size, so a group of three stays 29 percent too fast and a group of two is 10 percent too slow. A term that grows with the number of ranks minus one would fit both. Not changed: it is a change of the model's form, and no phase B config has a group of three.
3. **A fault of part 1 in `pair_step`.** The simulation takes it as the time of a pair step over the time of a single step. Part 1 fitted the ratio of the times per token, which is half of that. Today's matched pair gives 1236.1 ms per token with pairs against 1174.8 without, so a pair step takes 2.10 single steps. Pairs gained 6 percent in tokens per second against one slot and 4 percent against two slots without pairs. The planner does not plan pairs, so no choice changes.
4. **A real pipeline run computes slower than the profile says.** Measured compute over profiled compute per rank: m5 1.22, 1.29, 1.29; air 1.21, 1.36, 1.24; gtx 1.02, 1.32, 1.08. One factor per host (the median): m5 1.293, air 1.241, gtx 1.076 (`phase_a_scale.py`, `profiles_qwen2.5-7b-bf16_calibrated.json`). This is a new term of part 2. It is fitted on multi host runs. A run of one rank on the M5 does not show it: the check below is 25 percent too slow for `S1_off`.

**The check against session 11** (`backtest.py --stem ...`, not a gate; the 1.5B configs keep their part 1 inputs):

| inputs | median error | P3, four configs | P6, four configs | T3 off, pair, pair async | H2, two configs | S1 |
|---|---|---|---|---|---|---|
| part 1 fit, hand timing (the record of part 1 after the review) | 19.0 percent | +11 to +24 | +31 to +75 | +120, +40, +22 | -5, -5 | -14 |
| part 2 fit, hand timing | 15.3 percent | +11 to +25 | +33 to +75 | +98, +2, -11 | -13, -14 | -14 |
| part 2 fit, profiles as measured | 19.8 percent | +20 to +36 | +39 to +85 | +100, +2, -11 | -10, -12 | -3 |
| part 2 fit, profiles times the factor | 14.4 percent | +1 to +14 | +19 to +54 | +96, +1, -12 | -14, -15 | -25 |

The same two pairs are in the wrong order in every row. The interleaved pipeline of six stages and the TP group of three are still predicted too fast.
