# Session 13, part 2, phase A: record

Work prompt: `02_PLACEMENTS.md`. Started 2026-12-06, 22:20, on the M5 (operator). Files: `phase_a/`.
State: phase A is complete except the 32B profiles (section A3). The fit and the registration of phase B were committed before any phase B run (`0450b28`).
GlobalProtect on the M5 was connected during A1, A2 and the 7B compute profiles. Ohad disconnected it at 22:41. The link profile, the calibration runs and every later run are with it off.

## A1. Same code on the four hosts

| host | commit | engine hash (first 16) | torch | device |
|---|---|---|---|---|
| m5 | `f8e349e` | `1605aa29d6e8dd7b` | 2.14.1 | mps |
| air | `f8e349e` (through iCloud) | `1605aa29d6e8dd7b` | 2.15.0 | mps |
| gtx | `f8e349e` (pulled over ssh) | `1605aa29d6e8dd7b` | 2.14.1+cu126 | cuda |
| surface | `f8e349e` (pulled over ssh from `27c48e0`) | `1605aa29d6e8dd7b` | 2.15.0+cpu | cpu |

The Surface runs as in part 1: cpu, bfloat16, 4 threads, budget 2.13 GB. Details and what Ohad's human steps left open are in `README.md` (the power plan is Balanced; the room is not stated).

## A2. Idle links, 390 s without traffic, the M5 and the Surface

`../session11_measure/idle_pair.sh surface`, ports 50071 to 50076, six cases at once (`phase_a/idle_pair_surface.txt`).

| who connects | keepalive | result |
|---|---|---|
| surface to m5 | none | **dead**: the first send after the idle time timed out on both ends |
| surface to m5 | tcp, two cases | ok, ok |
| m5 to surface | none | ok |
| m5 to surface | tcp, two cases | ok, ok |

The four cases with keepalive pass. The engine sets keepalive on every link, so a cold shipment to the Surface is safe. The case without keepalive that died is the same one that died with gtx in session 12: the link that a WSL2 host opens to the M5.

## A3. Compute profiles and links

Three profiles per host of the 7B bf16 shape (`p2_profile.py`, the hosts at the same time, `phase_a/profile_qwen2.5-7b-bf16_r1..3.json`). Decode time per layer in ms.

| host | profile 1 | 2 | 3 | spread | median used |
|---|---|---|---|---|---|
| m5 (mps) | 4.16 | 4.19 | 4.14 | 1.3 percent | 4.16 |
| air (mps) | 5.24 | 5.26 | 5.43 | 3.6 percent | 5.26 |
| gtx (cuda) | 2.95 | 2.90 | 2.99 | 3.2 percent | 2.95 |
| surface (cpu, bfloat16) | 24.39 | 25.73 | 23.46 | 9.3 percent | 24.39 |
| surface (cpu, float32) | 60.72 | 58.96 | 59.48 | 3.0 percent | 59.48 |

- Every host is within 10 percent. The Surface in bfloat16 is at the edge of it.
- Other numbers of the Surface profile: the head 64 ms in bfloat16 and 127 ms in float32, prefill 13.8 ms per token and layer in bfloat16 and 3.2 in float32, contention 0.93.
- Against session 12: m5 4.17, air 5.32, gtx 2.92. Unchanged.
- Warm and cold: the profile builds its layers from random numbers in memory. It reads no model file, so there is no file cache to be warm or cold. The first profile of each host is the first compute after an idle evening; it is not an outlier on any host.
- The first profile of the Air took 86 s of wall time, the others 10 s. The Air was slow to answer over ssh at that moment.

**The 32B Q4_K_M profiles are not taken yet.** The first try ran the four hosts together. gtx answered after 127 s (117, 116, 109 and 112 ms per layer for its four kinds, as in session 12). The Surface in chunked mode was still running after 4 minutes. A second try with the Surface alone in dense mode did not end in 19 minutes and was stopped. The 32B profiles do not change a choice (D5 is decided by memory, `PREDICTIONS.md` D4 point 13), so they are taken at the end of the session. This is a change of the order the work prompt gives.

Links, three probes of 8 MiB each way, port 50078 (`p2_links.py`, `phase_a/links_r1..3.json`, median in `links_median.json`):

| direction | round trip ms | MB/s, three probes | median |
|---|---|---|---|
| m5 to air | 8.0 | 30.3, 22.7, 21.4 | 22.7 |
| air to m5 | 8.0 | 22.3, 20.5, 20.6 | 20.6 |
| m5 to gtx | 8.0 | 15.8, 17.2, 17.4 | 17.2 |
| gtx to m5 | 8.0 | 17.5, 17.5, 18.2 | 17.5 |
| m5 to surface | 8.8 | 13.7, 16.6, 17.6 | 16.6 |
| surface to m5 | 8.8 | 20.2, 17.8, 18.3 | 18.3 |
| air to gtx | 6.0 | 23.1, 19.9, 23.4 | 23.1 |
| gtx to air | 6.0 | 23.8, 24.5, 24.8 | 24.5 |
| air to surface | 8.4 | 18.1, 23.2, 22.1 | 22.1 |
| surface to air | 8.4 | 23.9, 23.0, 23.5 | 23.5 |
| gtx to surface | 6.1 | 14.7, 15.8, 12.0 | 14.7 |
| surface to gtx | 6.1 | 14.5, 14.4, 15.8 | 14.5 |

The link of the Surface is like the others: 6 to 9 ms and 14 to 24 MB/s. With 8 MiB probes the three repeats agree far better than the 2 MiB probes of session 12 did.

## A5. Calibration runs for the Surface

Four runs, options off, timeline on, `../session12_planner/workload_cal.json`. Layout: the M5 with the embedding, a few layers on the Surface, the M5 again with the head. The Surface is a middle stage because the head of 7B (1.09 GB) and more than one layer do not fit its budget together. All four passed `check_run.py`.

| run | model | layers on the Surface | tokens per s | ms per decode step | Surface compute per step | the M5 ranks |
|---|---|---|---|---|---|---|
| `CAL15_s2` | 1.5B bf16 | 2 | 8.04 | 114.9 | 37.3 ms | 19.3 and 30.3 ms |
| `CAL15_s8` | 1.5B bf16 | 8 | 4.78 | 181.3 | 115.2 ms | 15.9 and 29.6 ms |
| `CAL7_s1` | 7B bf16 | 1 | 3.39 | 276.3 | 67.4 ms | 59.8 and 79.5 ms |
| `CAL7_s3` | 7B bf16 | 3 | 2.85 | 304.0 | 155.7 ms | 55.6 and 75.6 ms |

**The fit** (`p2_a5_fit.py`, `phase_a/a5_fit.json`). Two runs per model give a time per layer and a fixed time per step.

| model | per layer in the runs | per layer in the profile | ratio | fixed per step in the runs | in the profile |
|---|---|---|---|---|---|
| 7B bf16 | 44.1 ms | 24.4 ms | 1.81 | 23.3 ms | 0.05 ms |
| 1.5B bf16 | 13.0 ms | 5.8 ms (part 1, M1) | 2.23 | 11.3 ms | 0.2 ms |

What the calibration runs say:

1. **The profile does not predict a stage on the Surface.** Inside a pipeline the Surface computes a layer 1.8 to 2.2 times slower than in its profile, and each step costs 11 to 23 ms more. The profile runs steps back to back. In these runs the Surface waited 70 to 210 ms between its steps. Session 12 saw the same effect at 1.1 to 1.3 on the Macs (finding B-1). On this CPU it is far larger. The cause is not established: the Windows power plan is Balanced, the threads of the pool sleep between steps, and the CPU may drop its frequency while it waits. No probe was run for it.
2. **Prefill is as the profile says.** 10.2 to 12.5 ms per prompt token and layer, against 13.8 in the profile. In a prefill step the host is busy for seconds without a gap.
3. **The time outside compute is longer than the hop model says.** 28.0, 20.6, 69.6 and 17.2 ms per step for two Wi-Fi hops, against 12 to 13 ms modeled. The run with 69.6 ms also had one link probe at 5.6 MB/s, so that run saw a bad moment of the Wi-Fi. The median excess is 12.1 ms.
4. **The M5** computed 1.09 to 1.19 times its profile in the two 7B runs.

**What goes into the gated prediction** (`phase_a/profiles_qwen2.5-7b-bf16_gated.json`, written by `p2_median.py`): for the Surface 44.1 ms per layer, 35.3 ms per step (23.3 of compute and 12.1 outside compute), prefill 10.8 ms, and the head times 1.81 (not measured, an assumption). For the strong hosts the factors of session 12: m5 1.293, air 1.241, gtx 1.076. Nothing of phase B is read.

## The 32B profiles, taken at the end (2026-12-07 00:18 to 00:40)

Three profiles of 32B Q4_K_M on the M5, the Air and gtx, after the runs without the Surface (`phase_a/profile_qwen2.5-32b-q4km_r1..3.json`, median in `profiles_qwen2.5-32b-q4km_median.json`). Decode ms per layer, the four layer kinds of the file:

| host | device | repeat 1 | repeat 2 | repeat 3 | largest spread | head ms |
|---|---|---|---|---|---|---|
| m5 | mps | 298.5, 297.2, 265.8, 266.9 | 297.9, 297.1, 265.5, 268.5 | 298.2, 297.8, 266.0, 267.1 | 0.6 percent | 598 |
| air | mps | 420.9, 418.5, 372.5, 374.8 | 421.1, 418.4, 373.6, 423.1 | 422.8, 419.0, 443.7, 436.9 | 19.1 percent | 843 |
| gtx | cuda | 115.8, 116.0, 110.6, 111.3 | 115.9, 115.8, 109.1, 114.4 | 115.7, 115.8, 110.4, 112.0 | 2.8 percent | 258 |

The Air is above the 10 percent mark on two of the four layer kinds (its third repeat was slower). It is not in the group the planner chooses for 32B, so the median stands and the spread is recorded.

**The Surface has no 32B profile.** The try at 22:50 did not end in 19 minutes (above), and at the end of the session the Surface was off the network (PHASE_B.md). This is a limit of the benchmark on this host: a quantized layer of 32B in chunked or dense form is too slow there to profile in a session.

**The table of D5** (`p2_d5.py`, `phase_b/D5_k1/`): hosts m5, gtx, air, default budgets 16.7, 7.2 and 10.6 GB, workload x32. The smallest group that holds the model has 2 hosts with the requester. The choice is PP `m5 0-46 | gtx 46-64`, predicted 0.0655 tokens per second, the same layout as C4 of session 12 (measured 0.060 there). The Surface is not in the group and cannot be: the rule takes the smallest group, two hosts hold the model, and the Surface's 2.13 GB hold no useful share of 19 GB. D5 is skipped, as the work prompt says for this case. The planner was not asked with the Surface in the host list, because it has no profile of this model.
