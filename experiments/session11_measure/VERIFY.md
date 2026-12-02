# Verification record: session 11, part 1 (2026-12-02)

Host: the M5 (Mac, 24 GB, MPS). Engine Python 3.12.15 with torch 2.14.1 (`~/dev/nocturne-torch`, not changed). Repo `.venv` with matplotlib 3.11.2 (already there) for the figures.
Start SHA `043ac92`. The runs of this part were made before its commit, so every record says `git_dirty`. Engine hash of the final code: `ca5efc57700e` (first 12 digits of the preflight value), the same in all 24 runs of the final series.
Task text: `01_BUILD_MEASURE.md`. Definitions: `docs/MEASUREMENT.md` sections 9 to 15.
Sections 1 to 7 are the state at commit `1e9821f`. The Codex review of the same day changed the code. Section 8 is the state after it: where the two differ, section 8 holds.

## Gate

| gate | result | where |
|---|---|---|
| Tests pass | yes. Engine Python: 518 passed, 8 skipped (358 s). `.venv`: 68 passed (dashboard, placement, session 11 report) | section 1 |
| Partition exact on every run | yes. Sum minus window is 0 ns on every device, for the window, the prefill window and the decode window: 10 loopback runs, 5 rebuilt runs, the synthetic and random time lines of the tests, and 64 run folders of session 10 that the reviewer recomputed | sections 2, 3, 6 |
| Tokens identical with the flags | yes. 20 of 20 flagged runs: the same tokens, first step logits with difference 0, the same frames per step, bytes per step and prefill frames as the base run | section 3 |
| Mutations caught | yes. Round 3 on the final code: 76 of 77 caught, and the one that got through is an equivalent mutant, replaced and caught (round 3b). Every test selection passed on the unchanged copy first | section 5 |
| No open high finding | yes. The fresh review found 1 high, 4 medium, 7 low. All fixed except one low that is a sentence in the plan of part 2 | section 6 |

## 1. Unit tests

```bash
~/dev/nocturne-torch/bin/python -m pytest tests -q
```

```bash
.venv/bin/python -m pytest tests/dashboard tests/placement tests/bench/test_session11_report.py -q
```

New: `tests/bench/test_session11_report.py` (32 tests, no torch) and `tests/bench/test_session11_measure.py` (19 test cases, engine). Two tests in `tests/dashboard/test_dashboard.py`.

Synthetic time lines with known answers (M2):

| time line | what the test fixes |
|---|---|
| Pure PP bubble, two stages on two machines | each wait is divided at the start of the sender's send; the parts of each device are checked to the ns |
| TP lockstep | a wait is `peer_wait` only while the peer has not started to send |
| Async send hidden under compute | the instant is `compute`; the send is reported as hidden communication |
| Two ranks on one device | one device, the union of their spans |
| One device, one rank waits with data in flight and one waits for a peer | data in flight wins |
| Priority | compute, then transfer, then the two waits, then idle |
| Clock bound | the time near the split point is reported with the bound of the pair |
| A link whose frames do not match | no split, counted as `net_wait`, the link is named |
| Fractional times, and 40 random time lines | the five parts add up with no remainder, every instant has exactly one state |
| A warm-up request | outside the window and outside every summary |

`coordinate.run_job` and the operator are not unit tested, as in session 10. The loopback runs of section 3 cover them.

## 2. Cards of five existing runs, rebuilt

```bash
.venv/bin/python -m nocturne.engines.torch_tp.card experiments/session10_cuda_pair/runs/<run> --out experiments/session11_measure/rebuilt/<run>
```

The run folders are not changed (`git status` shows nothing in them). The cards and `partition_summary.json` are in `rebuilt/`. Percent of the inference window per device. Every row is exact: sum minus window is 0 ns, also for the prefill and the decode window.

| run | split, options | window s | device | compute | transfer | net wait | peer wait | idle | hidden comm | near split | stored busy share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `K2_m5coord_gtx_air_pp3_7b_q8_r1` | PP, off | 17.99 | m5 mps | 30.16 | 0.02 | 0.99 | 68.78 | 0.05 | 0 | 0.34 | not stored |
| | | | gtx cuda | 19.09 | 0.06 | 0.71 | 73.92 | 6.22 | 0 | 0.24 | not stored |
| | | | air mps | 45.65 | 0.18 | 3.10 | 51.03 | 0.04 | 0 | 0.57 | not stored |
| `OVc3_gtx_pp4_off_l3_r1` | PP, 4 processes on one card, off | 25.94 | gtx cuda | 95.95 | 1.98 | 2.00 | 0.07 | 0.00 | 0 | 1.01 | 95.97 |
| `OVc3_gtx_pp4_s3_async_l3_r1` | PP, 3 requests in flight, background sends | 17.19 | gtx cuda | 87.64 | 12.25 | 0.10 | 0.01 | 0.00 | 59.76 | 0.02 | 87.64 |
| `OVc_pair_tp2_off_r1` | TP of two, off | 156.86 | gtx cuda | 30.91 | 8.38 | 31.32 | 29.37 | 0.02 | 11.27 | 29.09 | 30.91 |
| | | | pc cuda | 36.99 | 11.35 | 19.99 | 31.67 | 0.00 | 8.58 | 29.28 | 36.99 |
| `OVc_pair_tp2_pair_r1` | TP of two, pair interleave | 174.43 | gtx cuda | 26.61 | 7.15 | 66.23 | 0.00 | 0.01 | 9.28 | 0.00 | not stored |
| | | | pc cuda | 35.88 | 10.88 | 21.55 | 31.68 | 0.00 | not known | 27.75 | not stored |

New compute share against the stored busy share.

- Equal where both exist, except `OVc3_gtx_pp4_off_l3_r1`: 95.95 against 95.97. The stored share divides by the time in which a request is in work. The partition divides by the whole inference window, which holds the gaps between requests.
- K2 and `OVc_pair_tp2_pair_r1` were recorded before the busy share existed, so there is nothing to compare.

What the runs show under the new partition.

- K2 (three machines, PP, Wi-Fi): each machine computes 19 to 46 percent of the window. Nearly all the rest is waiting for a peer that has not started to send, 51 to 74 percent (the peer computes, or waits itself; corrected after the Codex review, section 8). Waiting with data in flight is 1 to 3 percent. This is the pipeline bubble: with one request at a time two of three stages wait. The network is a small part. gtx shows 6 percent idle, in the decode steps.
- One card, four processes: the options turn 2 percent of plain wait into nothing and raise transfer to 12 percent, and 60 percent of the window has a frame of the device in flight while it computes. Compute share falls from 96 to 88 percent while tokens per second rise from 12.3 to 18.6: the share of one device says how busy it is, not how fast the system is.
- TP of two over Wi-Fi: 31 to 37 percent compute, 8 to 11 percent transfer, about 60 percent waiting. The division of that wait into the two kinds is not reliable here: 29 percent of the window, which is 48 percent of the wait on gtx and 57 percent on pc, lies within one clock bound of the split point (corrected after the Codex review, section 8; the first text said "nearly all the wait"). Read the sum.
- `OVc_pair_tp2_pair_r1` has one link whose sends and receives do not match (`s0/1 -> s0/0`, a file from before the channel column). The wait of gtx on it is not divided and is counted as wait with data in flight (66 percent). The card and the report say so. Its record has no `timeline` key.

## 3. The flags on the M5 loopback

1.5B Q8_0 (`Qwen2.5-1.5B-Instruct-Q8_0.gguf`, sha256 `5926a692b27b`), three rank processes on the M5, placements `S10_q8_15b_pp3.yaml` and `S10_q8_15b_tp3.yaml`. Script `loopback_series.sh`, check `check_flags.py`, result `flag_check.json`. Runs `LF_*` under `runs/`.
These are function checks. Three MPS processes share one GPU, so the times say nothing about a split.

```bash
PRE=LF bash experiments/session11_measure/loopback_series.sh pp3
```

```bash
PRE=LF ~/dev/nocturne-torch/bin/python experiments/session11_measure/check_flags.py
```

Small set: 4 eval prompts with up to 16 tokens and 1 long prompt with 32 fixed tokens (47 tokens). Full set: `workload_w1.json` (8 eval prompts up to 32 tokens, 3 long prompts with 96 fixed tokens, 320 tokens).
"Same" means against the base run of the same set: every token equal, first step logits with a difference of 0, frames per decode step, bytes per decode step, prefill frames and bytes per data link per step equal, the same number of counted tokens.

| run | flags | base | same, pp3 | same, tp3 | tokens/s pp3 | tokens/s tp3 |
|---|---|---|---|---|---|---|
| `s_base` | none | | | | 2.376 | 2.336 |
| `s_tl` | `--timeline` | `s_base` | yes | yes | 2.330 | 2.293 |
| `s_probe` | `--link-probe` | `s_base` | yes | yes | 2.343 | 2.285 |
| `s_warm` | `--warmup 2` | `s_base` | yes | yes | 2.403 | 2.260 |
| `s_net` | `--network loopback` | `s_base` | yes | yes | 2.363 | 2.259 |
| `s_cold` | `--timeline --cold-cache` | `s_base` | yes | yes | 2.332 | 2.225 |
| `s_tl2` | `--timeline`, after the cold run | `s_base` | yes | yes | 2.338 | 2.249 |
| `base` | none, the full set by `--subset 8 --tokens 32 --long 3 --fixed 96` | | | | 2.407 | 2.395 |
| `wl` | `--workload workload_w1.json` | `base` | yes | yes | 2.414 | 2.348 |
| `all_r1` to `all_r3` | `--timeline --link-probe --warmup 1 --workload ... --network loopback --ship-weights` | `base` | yes, 3 of 3 | yes, 3 of 3 | 2.438, 2.426, 2.429 | 2.301, 2.325, 2.342 |

Frames per decode step: 3 for pp3 (6,208 bytes), measured equal to predicted in every run. For tp3 1,058,920 bytes per decode step in every run.

Per flag.

- **Workload file.** `wl` gives the tokens of `base`, prompt by prompt: the file is the l3 set.
- **Warm-up.** `--warmup 2` adds 2 marked requests (16 tokens). The record still has 5 prompts and 47 counted tokens, and the frames block is equal to the base.
- **Cold cache.** The cold run sent every slice: pp3 497,377,280 and 695,605,248 bytes to the two ranks, tp3 556,963,840 and 562,575,360. The cold folder held 1.19 GB (pp3) and 1.12 GB (tp3) and is gone after the run. The run after it, without the flag, shipped 0 bytes and says `warm`: the cold run did not touch the usual cache.
- **Phases.** 16 spans in a run with `--timeline`, 20 with the probe and the warm-up. No span lies inside the inference window in any of the 10 runs. Setup ends where the window starts. Every `ship` span is the coordinator's and names its target.
- **Partition.** Exact in all 10 runs with `--timeline`, worst difference 0 ns.

Cost.

- A phase span costs 0.73 microseconds when recorded (two clock reads and one list append) and 0.36 without a recorder, measured over 200,000 spans. A run has 16 to 20 of them, all outside the inference window. So the cost inside the window is zero and the cost of a run is about 15 microseconds.
- The probe took 0.10 to 0.13 s for 4 links (pp3) or 5 links (tp3) at 8 MiB each way. It ended 8.5 to 9.7 s before the inference window started. Its span is in setup. On Wi-Fi at 10 MB/s the same probe would take about 1.7 s per link.
- Loopback probe: 300 to 380 MB/s on the first link probed, 1000 to 1370 on the others; round trip 0.06 to 0.23 ms. The first link carries a one time cost (`docs/MEASUREMENT.md` section 11, limits).
- Tokens per second with a flag against the base stay within 5 percent in both directions on this shared GPU, with single runs. No claim is made from that. The claim is the one above: the same frames and tokens.
- Setup on a warm cache is 4.7 to 6.0 s, of which about 5 s was a block with no span until this session: the tokenizer load from the GGUF file. It has a `tokenizer` span now. Cold setup: 7.1 s (pp3) and 10.1 s (tp3).

First pass. The series first ran as `LV_*` (24 runs; they are on the M5 only and are not committed). All checks held there too (`flag_check_pass1.json`), but the code changed after it: the `tokenizer` span between the pp3 and the tp3 half, then the fixes of the review. So the whole series was run again on the final code. `check_flags.py` now fails unless all runs of a placement carry one engine hash.

## 4. The report on three repeats of each placement

```bash
.venv/bin/python -m nocturne.engines.torch_tp.report --config "pp3=experiments/session11_measure/runs/LF_pp3_all_r*" --config "tp3=experiments/session11_measure/runs/LF_tp3_all_r*" --baseline pp3 --out experiments/session11_measure/report_loopback
```

Output in `report_loopback/`: `report.json`, `report.csv`, `compare.html`, `compare_timeline.png`, `compare_states.png`.

- `report.csv` has 144 rows, `report.json` the same 144. Every row of the csv is in the full table of the page with the same cells (checked cell by cell). The headline table of the page shows the same means, spreads and ranges. The page holds its two figures inside it and loads nothing from the network.
- The page was also opened through the dashboard: six runs ticked in the runs list, Compare, the link opened, and its numbers were those of the command line report. The run page shows the "Open run card" button and the device states chart. No console error.

| metric | pp3, mean (min to max, n = 3) | tp3 | verdict by the change rule |
|---|---|---|---|
| tokens per second | 2.431 (2.426 to 2.438) | 2.323 (2.301 to 2.342) | lower |
| ms per decode step | 410.2 (409.0 to 410.9) | 428.2 (424.7 to 432.3) | higher |
| prefill ms per prompt token | 7.68 (7.64 to 7.70) | 8.58 (8.53 to 8.65) | higher |
| compute share of the window, m5 mps | 99.62 (99.62 to 99.62) | 93.95 (93.91 to 94.02) | lower |
| transfer share | 0.27 | 5.69 | higher |
| hidden communication share | 0 | 28.57 (27.99 to 29.22) | higher |
| bytes per decode step | 6,208 | 1,058,920 | higher |
| bytes per run, counted requests | 9,169,200 | 997,732,000 | higher |
| setup s (warm-up inside) | 8.94 (8.72 to 9.13) | 9.44 (9.04 to 9.89) | no clear change |
| warm-up s | 3.74 | 3.64 | no clear change |
| clock bound ms | 0.121 | 0.094 | no clear change |

These rows show that the tool works: the rule separates what is separate (bytes, shares) and says "no clear change" where the ranges overlap (setup). They are not a result about PP against TP: all three ranks share one GPU.

## 5. Mutations

```bash
~/dev/nocturne-torch/bin/python experiments/session11_measure/mutate.py experiments/session11_measure/mutations_round3.json
```

The tool copies `nocturne/`, `tests/` and `scripts/` to a temporary folder, so the repository is never edited. It first runs every test selection on the copy as it is and stops if one fails. Then, one mutation at a time: edit one file of the copy, run the selection, record the first failing test.

| round | when | mutations | caught | what was missed, and what was done |
|---|---|---|---|---|
| 1 | after the build | 63 | 58 | 2 did not apply (text not unique; fixed). 3 test gaps: the prefill window with a warm-up prefill, the page against the csv, the shared time scale of the report. Tests added |
| 2 | after those | 66 | 64 | 1 did not apply (fixed, round 2b: 2 of 2). 1 equivalent mutant: "the probe frame is in the data kinds". A probe frame is never sent with the decode flag, so no counter can differ. Dropped from the list |
| 3 | on the final code, after the review fixes | 77 | 76 | The 12 test selections all passed without a mutation. Missed: "the ship span is given the rank of its target" while it still names the target. That is an equivalent mutant since the review fix: `timeline.phases` no longer lets the info of a span replace its rank. Replaced by "the ship span does not name its target" (round 3b: 1 of 1 caught) |

Groups in round 3: partition priority, in flight split, phase window, phases, warm-up exclusion, grouping guard, report, card, link probe, cold cache and workload, dashboard, and the fixes after the review.

Correction to rounds 1 and 2. The reviewer found that the three dashboard mutations of round 2 were counted as caught by a test that fails in the copy for another reason (`scripts/` was missing in the copy). With only the right tests, two guards of `/compare/<id>/<file>` were not tested at all. The test and the tool are fixed (section 6, finding 2), and round 3 is the round that counts.

## 6. Review

`REVIEW.md` has the table: 1 high, 4 medium, 7 low, with what was done about each. The request for Codex is `REVIEW_REQUEST_CODEX.md`.

The high finding: the grouping guard did not hold the dtypes and the TP shares, so a bfloat16 run and a float32 run of the same placement became one config. Fixed, with tests and two mutations.

Open: finding 12, a prediction in `02_EXPERIMENTS.md` (see below).

## 7. Deviations from the task text, and what part 2 must know

1. **One SHA on all hosts.** Part 1 was committed on the M5 after this record was written. Part 2 needs that SHA and one engine hash on all three hosts (the preflight compares the hash): push, then pull on the Air and gtx. The first run on each coordinator host after that hashes the slices of a model again once, because `shipping.py` changed.
2. **Two Pythons.** The engine's Python has no matplotlib, and it was not installed there. `hybrid_run` builds the card through the repo's `.venv`. The report and the dashboard run with `.venv`.
3. **The card is built only for runs with `--timeline`.** A run without it has the config block and nothing to draw.
4. **Per phase windows go by time, not by the step tag.** The tag rule showed a waiting stage as idle (K2: gtx 43 percent idle in prefill; by time 73 percent waiting for a peer). The compute by tag is kept beside it (`tagged_compute_ns`).
5. **TP over Wi-Fi: read the sum of the two waits.** About half of that wait time is inside the clock bound of its division (section 2; 48 and 57 percent on the saved pair run). For PP it is sound. This limits what Chen's "communication against idle" can say for TP between machines; compute and transfer do not depend on it.
6. **`setup` holds the warm-up.** It ends where the inference window starts. `warmup_s` is given beside it.
7. **Workload w1** uses 96 fixed tokens for the three long prompts, as the l3 runs of session 10 did. Its sha256 is `4c2ae640f7cd`. Another number of tokens is another file and another hash.
8. **The guard is strict.** Runs with another dtype, another TP share, another cache state or another option set are another config. A cold run that did not send everything is labelled `cold asked, not all sent`.
9. **Prediction 1 of `02_EXPERIMENTS.md`** (cold ship time near shard bytes over the probe MB/s) cannot hold as written: the probe runs one link at a time, shipping sends to all ranks at once and while the coordinator loads. With the Air and gtx both behind the M5's Wi-Fi the ship rate per link will be below the probe rate. To change before round 1, if at all, by Ohad.
10. **The first probed link reads low on a fast link** by a one time cost of about 20 ms. On Wi-Fi it is a few percent of one link.
11. **One equivalent mutant** was dropped (section 5).
12. No process is left running. The dashboard was started for the check and stopped. Nothing binds `0.0.0.0`.

## 8. After the Codex review (2026-12-02, afternoon)

**Final state of part 1 and part 1b: code commit `a98d8c2`, engine hash `6c87d19856f0`.** Part 2 pulls this commit or a later one with the same engine hash. This section describes the state after the first Codex review (engine hash `8d0daed5f6a4`, series `LG`). Section 9 has what came after it and the checks on the final code.

`REVIEW_CODEX.md` has 22 findings, 5 of them high. All were confirmed and fixed. The table of answers, the fresh review of the fixes (no high, 2 medium, 13 low, all answered) and what is still not shown by a run are at the end of that file.

What changed for a reader of this record.

- **Workload.** A run is named by the prompts it executed (`workload.id`), not by its arguments. The dashboard check run and the nine prompt runs are now different experiments.
- **Guard.** It also holds the output head rows and embedding rows of every rank, the link probe with its size, and the number of warm-up requests. `cuda` and `cuda:0` are one device.
- **Report.** A run folder counts once. Runs that did not complete are left out before grouping and named.
- **Recorder.** A frame that leaves on a helper thread has its own span from the moment its transport starts. A head frame's wait ends when the reader thread has it. Timeline files recorded before this change keep the old marking.
- **Phases.** New phase `post`, from the last token to the teardown. Setup, inference, post and teardown add up to the run.
- **Peer wait.** The label is "wait, peer has not started to send". It does not say that the peer computes. Sections 2 and 7 above were corrected for this and for the share near the split (48 and 57 percent of the wait, not "nearly all").
- **Cold cache.** The folder is `<run id>.<8 hex digits>` and belongs to one invocation.
- **Card command.** It needs `--out DIR` or `--in-place`.

Checks on the final code. Engine hash `8d0daed5f6a4`, one hash in all 24 runs. The records say `git_dirty` at `1e9821f`.

```bash
PRE=LG bash experiments/session11_measure/loopback_series.sh pp3
```

```bash
PRE=LG bash experiments/session11_measure/loopback_series.sh tp3
```

```bash
PRE=LG ~/dev/nocturne-torch/bin/python experiments/session11_measure/check_flags.py
```

```bash
.venv/bin/python -m nocturne.engines.torch_tp.report --config "pp3=experiments/session11_measure/runs/LG_pp3_all_r*" --config "tp3=experiments/session11_measure/runs/LG_tp3_all_r*" --baseline pp3 --out experiments/session11_measure/report_loopback_LG
```

| gate | result |
|---|---|
| Tests pass | Engine Python: 535 passed, 8 skipped (3 need CUDA, 5 need matplotlib and run in `.venv`). `.venv`: 74 passed. Session 11 files: 38 tests in `test_session11_report.py`, 30 in `test_session11_measure.py` |
| Partition exact on every run | 12 timeline runs of `LG_*` and the 5 rebuilt runs: sum minus window is 0 ns for the window, prefill and decode |
| Tokens identical with the flags | 20 of 20 flagged runs: the same tokens, first step logits with difference 0, the same frames and bytes as the base run. `flag_check.json` is the `LG` result; the `LF` result is kept as `flag_check_LF.json` |
| The gate itself | On temporary copies of the records it fails for a missing warm-up block, a missing probe block, TP hashes that differ, no hash at all, a workload file hash that is missing, and a network label that is missing |
| Mutations caught | Round 5 on the final code: 131 of 132. The miss was a real test gap (a cold folder with the right name outside the cold root). Test added, round 5b: 8 of 8 cold cache mutations caught. Round 4 (after the Codex fixes, before the fresh review): 122 of 123, the miss an equivalent mutant, dropped |
| No open high finding | yes. Codex: 5 high, all fixed. Fresh review of the fixes: none high |

Report on three repeats of each placement (`report_loopback_LG/`, 148 rows in the csv and in the json). Function check only: three processes share one GPU.

| metric | pp3, mean (min to max, n = 3) | tp3 | verdict by the change rule |
|---|---|---|---|
| tokens per second | 2.364 (2.354 to 2.377) | 2.284 (2.245 to 2.304) | lower |
| ms per decode step | 421.8 (419.5 to 423.2) | 435.5 (431.7 to 443.2) | higher |
| compute share of the window, m5 mps | 99.62 (99.62 to 99.62) | 93.90 (93.84 to 93.99) | lower |
| transfer share | 0.27 | 5.73 | higher |
| bytes per decode step | 6,208 | 1,058,920 | higher |
| bytes per run, counted requests | 9,169,200 | 997,732,000 | higher |
| setup s (warm-up inside) | 9.11 (8.89 to 9.29) | 9.47 (8.97 to 10.11) | no clear change |
| post s (last token to teardown) | 0.664 (0.657 to 0.670) | 0.677 (0.653 to 0.721) | no clear change |
| time near the split, % of the two waits | 36.8 (14.4 to 54.9) | 58.6 (56.1 to 63.3) | higher |

The bytes and the frames are those of the `LF` series. The times are 2 to 3 percent slower than in the `LF` series. The runs with no flag at all, whose code path did not change, moved by 1 to 4 percent between the two series, and the first series of the day (`LV`) lies between them. So this is the spread between series on this machine, not a cost of the changes. Time is background (T1). On loopback the two waits together are 0.1 percent of the window in pp3, so the last row is a share of a very small time there.

What part 2 must know, in addition to section 7.

1. **New engine hash.** `8d0daed5f6a4` at the time of this section. It is `6c87d19856f0` now (section 9). Pull on the Air and gtx before any run; the preflight compares the hash.
2. **Helper thread frames.** No frame of the `LG` series left on a helper thread. The reason, corrected: an all-reduce frame of the 1.5B model is 3072 bytes per prompt token on the wire (1536 values in bfloat16), the Macs send up to 1 MiB inline, and the placements cap a prefill at 256 tokens, so the largest frame is under 1 MiB. Section 9 has a model run that does send such frames on a helper thread (`LI_tp3_hp_tl`). On gtx and pc the inline limit is 212992 bytes; no run on those hosts was made with this code.
3. **Old timeline files** keep the old marking of helper thread frames. Do not compare the wait split of a TP prefill between a run from before 2026-12-02 and a run after it.
4. **Warm-up notes** come after the counted requests and name only what the counted requests really did more than the warm-up.
5. **Compare with the same flags.** A run with `--link-probe` and one without are two configs now. So are runs with another number of warm-up requests.
6. No process is left running. Nothing binds `0.0.0.0`. No dependency was added.

## 9. After the Codex recheck, a fresh review of its fixes, and part 1b (2026-12-02, evening)

Code commit `a98d8c2`. Engine hash `6c87d19856f0`. All 30 `LI_*` runs were made after that commit, from a clean tree: every record has that SHA, `dirty` false and that one hash.

What changed since section 8.

- **Codex recheck, six findings (1 high, 3 medium, 2 low).** All confirmed and fixed. Answers at the end of `REVIEW_CODEX.md`.
- **Fresh review of those fixes.** No high, 2 medium, 6 low. All answered in the same place.
- **Part 1b (`01b_BEFORE_PART2.md`).** Work per token. The wait split rule. Rank rows in stage order. The totals at the right of a bar say compute, transfer, wait and idle.

What a reader of the numbers must know.

- **Older runs stand alone.** A record with no workload id, no job file and no workload file hash is averaged with no other run. 62 completed runs are in this state, all from before session 10. The page and the dashboard say so.
- **Work per token.** `compute_s_per_token` per device and summed, `device_s_per_token`, `useful_share`, and `efficiency_vs_single` when the baseline is one machine (`docs/MEASUREMENT.md` section 10).
- **Wait split rule.** When more than 20 percent of the two waits of a device lies within one clock bound of their split point, the bar has one wait segment and the communication and idle groups are ranges. `report.csv` has the column `split_reliable`.
- **The flag gate is stricter.** `check_flags.py` takes the intended flags from a table that mirrors the series script, needs the exact probe link set, every planned rank in the partition, no unmatched link, the base run's other arguments, and base runs with no flag.

```bash
PRE=LI bash experiments/session11_measure/loopback_series.sh pp3
```

```bash
PRE=LI bash experiments/session11_measure/loopback_series.sh tp3
```

```bash
PRE=LI ~/dev/nocturne-torch/bin/python experiments/session11_measure/check_flags.py
```

```bash
.venv/bin/python experiments/session11_measure/gate_cases.py . /tmp/gate_li LI
```

```bash
.venv/bin/python -m nocturne.engines.torch_tp.report --config "pp3=experiments/session11_measure/runs/LI_pp3_all_r*" --config "tp3=experiments/session11_measure/runs/LI_tp3_all_r*" --baseline pp3 --out experiments/session11_measure/report_loopback_LI
```

| gate | result on the final code |
|---|---|
| Tests pass | Engine Python, all of `tests/`: 539 passed, 12 skipped (3 need CUDA, 9 need matplotlib and run in `.venv`). `.venv` (report, dashboard, placement): 81 passed |
| Partition exact on every run | 12 timeline runs of the `LI` series, the 6 extra runs below and the 5 rebuilt runs: sum minus window is 0 ns for the window, prefill and decode |
| Tokens identical with the flags | 20 of 20 flagged runs of the `LI` series: the same tokens, first step logits with difference 0, the same frames and bytes as the base run. `flag_check.json` is the `LI` result; `flag_check_LG.json` and `flag_check_LF.json` are the earlier ones |
| The gate itself | `gate_cases.py` on copies of the `LI` records: the unchanged copy passes, each of 12 broken copies fails (one probe link left, a wrong link, a lost flag with its block, an extra flag, a lost rank, an unmatched link, another probe size, another argument, more slots, wrong warm-up tokens, a base run with an option, no warm-up) |
| Mutations caught | Round 8, the whole list on the final code: 164 mutations, 161 caught. The other 3 did not apply: their text was older than the code. Their text was brought up to date and round 8b caught 3 of 3. Among the 164: 14 for the recheck, 4 for the fresh review, 14 for part 1b (items 2, 3 and 4). `mutations_round6.json` to `mutations_round8b.json` |
| No open high finding | yes. Recheck: 1 high, fixed. Fresh review: none high |

Report on three repeats of each placement (`report_loopback_LI/`, 162 rows in the csv and in the json). A function check: three processes share one GPU, so there is one device.

| metric | pp3, mean (min to max, n = 3) | tp3 | verdict by the change rule |
|---|---|---|---|
| tokens per second | 2.346 (2.322 to 2.372) | 2.262 (2.223 to 2.310) | lower |
| ms per decode step | 425.2 (420.6 to 429.5) | 439.9 (430.4 to 447.8) | higher |
| compute share of the window, m5 mps | 99.57 (99.56 to 99.58) | 93.72 (93.60 to 93.86) | lower |
| transfer share | 0.32 | 5.93 | higher |
| compute seconds per token, all devices | 0.4245 (0.4199 to 0.4289) | 0.4143 (0.4063 to 0.4210) | no clear change |
| device seconds per token | 0.4263 (0.4216 to 0.4307) | 0.4421 (0.4328 to 0.4498) | higher |
| useful share, percent | 99.57 | 93.72 | lower |
| bytes per decode step | 6,208 | 1,058,920 | higher |
| bytes per run, counted requests | 9,169,200 | 997,732,000 | higher |
| time near the split, % of the two waits | 17.5 (15.7 to 20.9) | 65.2 (58.3 to 69.5) | higher |

The bytes and the frames are those of the `LG` and `LF` series. Both placements are over the 20 percent limit in the window (pp3 by its worst run, 20.9), so their wait is drawn as one segment. On loopback the two waits together are under 1 percent of the window, so this changes nothing visible. `efficiency_vs_single` is not in this report: neither config is a single machine.

Work per token checked by hand on `LI_tp3_all_r1`: window 138,506,559,958 ns, compute 130,007,707,946 ns, 320 counted tokens. Compute per token 0.40627 s, device seconds per token 0.43283 s, useful share 93.864 percent. The tool gives the same three numbers.

The five rebuilt cards (`rebuilt/`, `partition_summary.json`): the five states of every device are the numbers of section 2. New in them:

| run | compute share | compute s per token | device s per token | wait split |
|---|---|---|---|---|
| `OVc3_gtx_pp4_off_l3_r1` | 95.95 | 0.0778 | 0.0811 | not separable in the window (48.9 percent of a wait of 2 percent) |
| `OVc3_gtx_pp4_s3_async_l3_r1` | 87.64 | 0.0471 | 0.0537 | not separable (22.7 percent) |
| `OVc_pair_tp2_off_r1` | gtx 30.91, pc 36.99 | 0.3698 (sum) | 1.0893 | not separable on both devices (47.9 and 56.7 percent, bound 2.79 ms) |
| `OVc_pair_tp2_pair_r1` | gtx 26.61, pc 35.88 | 0.3785 (sum) | 1.2113 | kept on gtx, not separable on pc (52.1 percent, bound 2.96 ms) |
| `K2_m5coord_gtx_air_pp3_7b_q8_r1` | m5 30.16, gtx 19.09, air 45.65 | 2.134 (sum, 8 tokens) | 6.746 | kept on all three devices (under 1.1 percent) |

The first two rows are the example of `01b_BEFORE_PART2.md`: the compute share falls from 96 to 88 percent and the compute time per token falls from 0.078 s to 0.047 s.

Verified by a run of the 1.5B model on the M5 (commit `a98d8c2`), beyond the series.

| what | run | result |
|---|---|---|
| A large all-reduce frame leaves on a helper thread, without `--async-send` | `LI_tp3_hp_tl` against `LI_tp3_hp_base` (placement `placements/S11_q8_15b_tp3_p512.yaml`, one prompt of 415 tokens) | 342 `tx_send` spans, the largest frame 1,274,904 bytes. Tokens identical to the base, logit difference 0. Partition exact, all links matched, the four phases add up to the run. `criterion_met` is false in the record only because the workload has no eval prompt (0 of 0) |
| Two requests in flight with `--timeline` | `LI_pp3_s2_tl`, `LI_tp3_s2_tl` | 2 in flight. Tokens identical to the one slot base, logit difference 0. Partition exact, links matched |
| `--async-send` with the copy made inline (MPS) | `LI_pp3_async_tl`, `LI_tp3_async_tl` | Tokens identical, logit difference 0. The stored summary and the card both say `async_send` true. Partition exact. The compute share is 57.8 and 16.7 percent: with this option compute is the time of the compute thread (section 3.1 of the doc), so do not read it as device time |

Not verified by a run.

- Any run on the Air, gtx or pc with this code. Part 2 starts with the preflight on all three.
- Helper thread frames on Linux (limit 212992 bytes) and `tx_wait` spans on CUDA.
- The probe time limits, a hard kill of a cold run, and Python 3.11 (not installed here; the syntax is checked by a scan in the tests).
- `efficiency_vs_single` on real runs. It is tested on synthetic runs only; part 2 has the first single machine baseline.
- The Transformers reference (`--transformers`) on a model. Its loop is tested with a stand-in model.

Deviations and notes.

- The dashboard's own device state chart showed the two waits apart at commit `84ef64c`. Ohad asked for the rule there too. It is applied in a later commit that touches only `nocturne/dashboard/` (the engine hash stays `6c87d19856f0`): `runs.device_states` gives one `wait` when `timeline.split_reliable` says no, with the share and the bound. Checked: dashboard tests 29 passed, 8 mutations caught (`mutations_round9.json`). All 56 saved records with a stored partition: 47 devices get one wait, 9 keep the split, every row still adds up to its window. In the browser on `LI_pp3_all_r1` (kept), `LI_tp3_all_r1` (one wait, 58 percent, bound 0.13 ms, the numbers of the card) and a made-up page answer with one device of each kind. No saved record with a stored partition has two devices, so the mixed chart was seen only on that made-up answer. The drawing code itself has no test that runs it; the tests cover the data the server gives.
- During this work `/usr/bin/git` and `/usr/bin/python3` stopped with "You have not agreed to the Xcode license agreements". The engine calls `git` to record the SHA. The series was run with `/opt/homebrew/bin` first in `PATH`. Ohad must run `sudo xcodebuild -license` once on the M5, or a run started from a plain shell records no SHA.
- The four `LH_*` runs are a first try at the helper thread and two slot checks, on the engine before the last fixes (the `LG` hash, dirty tree). Their workload `workload_w2_long_prefill.json` has prompts of about 200 tokens, which stay under 1 MiB, so no frame left on a helper thread; the note inside that file says float32 and is wrong (the wire is bfloat16). The file is left as it is because two records hold its hash. The `LI` runs above replace them.
- No process is left running. Nothing binds `0.0.0.0`. No dependency was added.
