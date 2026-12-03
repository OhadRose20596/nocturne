# Session 12 part 1: verification record

Date: 2026-12-03. Written by Claude Code. Host: the M5. The Air and gtx were off and the M5 was not on the home network.

## 1. What was asked and where it is

| item of `01_BUILD_PLANNER.md` | state | where |
|---|---|---|
| P1 cost model | done | `nocturne/placement/cost.py`, `sim.py`, `docs/PLANNER.md` sections 3 and 4 |
| P2 compute profile, cache of 7 days, `--reprofile`, in the record | done, run on the M5 only | `nocturne/engines/torch_tp/profile.py` |
| P3 link profile, 2 MiB, both directions, not cached | done, run on loopback only | `nocturne/engines/torch_tp/linkprofile.py` |
| P4 search | done | `nocturne/placement/search.py` |
| P5 `plan --auto`, table files and the placement | done | `nocturne/engines/torch_tp/autoplan.py`, `__main__.py` |
| P6 `hybrid_run --auto`, the prediction in the record, the run card | done, one run on the M5 | `hybrid_run.py`, `card.py`, `runs/AUTO_m5_15b_k2_r1` |
| P6 dashboard New run page, v1 behind a flag | done, one run from the page on the M5 | `nocturne/dashboard/planner.py`, `docs/DASHBOARD.md` |
| P7 profile check | the M5 only | `BACKTEST.md` section 7 |
| fit on session 10 part 3 only | done; `o_h` not fitted, see section 4 | `calibrate.py`, `nocturne/placement/fit.json` |
| gate written before the backtest | done | `PREDICTIONS.md` |
| backtest of the 16 configs | done, **the gate failed** | `BACKTEST.md`, section 2 below |
| the planner for the session 11 setup | done: it chooses P3 with 10, 12 and 6 layers | `plan_s11_k3/`, `BACKTEST.md` section 6 |
| tests, property tests | done | section 5 below |
| mutations | done, 78 of 78 caught in round 3 | section 6 below |
| a fresh subagent review | done | section 7 below |
| review request for Codex | written | `REVIEW_REQUEST_CODEX.md` |
| records | done | `docs/PLANNER.md`, `BACKTEST.md`, `docs/CURRENT_CONTEXT.md`, `experiments/RESULTS.md` |

## 2. The gate table

The model as registered in `PREDICTIONS.md`, before any change. Reproduce with `backtest.py --gate-model`.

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

| gate | limit | result |
|---|---|---|
| G1, rank order of pairs with ranges that do not overlap | every pair right | 106 of 108 right. Wrong: `S1_off` against `P6_s2`, `P6_all` against `E1_cold` |
| G2, median absolute error of the rate | under 25 percent | 32.2 percent |

**The gate failed.** Nothing was fitted on session 11. The wrong terms are named in `BACKTEST.md` section 4: the compute of a TP rank, the all-reduce of three hosts, the hops and stages of the interleaved pipeline, and the hand timing of the M5 and the Air.
After the gate one term was added (`tp_fixed_ms`, fitted on session 10 only). With it the median is 19.2 percent and G1 still fails on the same two pairs. This is post hoc and does not change the outcome.

## 3. What the rule change of 2026-12-03 altered

Ohad changed the rule while the work was in progress: group size first, then speed; no gain threshold; `--allow-extra-hosts` for experiments only.

- No code for a gain threshold (`--min-gain`) existed when the change arrived. Nothing was replaced, and no such option exists now.
- `search.search` finds `n_min` with one KV slot, then builds only the groups of `n_min` hosts with the requester for the choice. Larger groups are built for the table and marked "not chosen: more hosts than needed".
- `--allow-extra-hosts` was added, off by default. The summary, the table, the record (`prediction.allow_extra_hosts`, `planner.allow_extra_hosts`) and the run card say when it was on.
- K is capped by the KV memory of the `n_min` groups: the planner lowers K until a candidate fits and says so in the reason.
- Tests added for the rule: the chosen group has exactly `n_min` hosts and holds the requester even when a larger group is predicted faster; a model that fits on the requester gives one rank even when more hosts are predicted faster. Nine mutations plant faults in the rule and all are caught (section 6).

**One reading of ours.** Line P4 of the work prompt still says a TP group is considered "where it raises `R(K)` by more than the threshold". With the threshold gone we read it as: a layout with a TP group is chosen only when no pipeline (or one rank) fits on the `n_min` hosts. A hybrid that is predicted faster than every pipeline is shown and not chosen, with the note "a pipeline fits on these hosts, so no TP group is needed". With the present model this never matters in practice, because TP is always predicted slower. Ohad should confirm the reading.
Added later on 2026-12-03: Ohad confirmed it ("Yes, keep it"). The rule stays as coded.

## 4. Deviations and things found on the way

1. **`o_h` is not fitted per host.** The work prompt asks for a fit of the per step overhead. Session 10 part 3 has too few runs per host, and the Air is in none. The profile measures the fixed time of a step on the host instead (`step_ms`).
2. **The fit could not test the compute of a TP rank.** `calibrate.py` takes the measured compute of every rank as an input, so its small residuals (median 0.19 percent) only say that the network constants reproduce the step time. The backtest then showed that the compute of a TP rank was the largest miss. I should have seen this before registering the gate.
3. **The prefill step.** The first form (tokens times a prefill time) did not match the timing run. It became a decode step plus a time per further token. This was changed before the gate and is declared in `PREDICTIONS.md`.
4. **A fault in the benchmark, found by a test.** Random bytes as quantized blocks gave infinite scales, the logits became NaN, and the head timing crashed for every quantized model. Two bits of every byte are now cleared. No quantized profile had been used before the fix.
5. **A fault in the page's check of K, found by a test.** K = 0 was read as 1. It is now refused.
6. **The run card compared apples with pears** for a run on other prompts than the workload of the prediction (every run from the dashboard page). The three workload rows now carry no error for such a run, and the card says so.
7. **The Markdown tables had pipes inside cells** (the layout). Fixed in `table.py` from the start, and in `backtest.py` after I saw the broken table.
8. **Profile repeatability.** Two profiles of the 1.5B shape on the M5 gave 1.02 and 0.87 ms per layer. Open, for part 2.
9. **The idle link fix of session 11** was committed with its tests as its own commit (`9056fe4`), as the README of this session allows. It is not tested between hosts yet.
10. Every edit under `nocturne/engines/torch_tp/` changes the engine hash. The Air, gtx and pc need `git pull` before the next run, and cached profiles are measured again.

## 5. Tests

| file | tests | Python | what |
|---|---|---|---|
| `tests/placement/test_planner.py` | 63 | either | cost model, simulation (link capacity, the local head, pairs in turn, the first logits), dynamic program against brute force (12 seeds on two numbers, 6 on three), the rule, TP shares and group leaders, interleaving, K, K with extra hosts, the memory check with the next best splits and the margins, the placement, the table |
| `tests/bench/test_session12_planner.py` | 51 | engine | the engine's bytes per rank against `plan.plan` (one rank, TP, K 1 and 3, pairs), every feasible candidate through `plan.plan` (8 seeds, bf16 and quantized), whatever `plan.plan` accepts on two hosts the search finds (10 seeds), the session 11 setup gives P3, profile and cache, the benchmark on CPU, the link probe over a real socket, `plan --auto` on files, a refused workload, `plan --help` without torch, `hybrid_run --auto`, the run card |
| `tests/dashboard/test_dashboard.py`, last section | 8 of 37 | `.venv` | the page's request, a plan and the run built from it, a failed plan, no plan during a run and no run during a plan, every spelling of all addresses, pruning, the v1 flag |

All suites on 2026-12-03, after the last code change (commit `1660a1b`, the Codex fixes): `tests/` under the engine Python 668 passed and 12 skipped; `tests/` without the engine file under `.venv` 273 passed and 11 skipped. Before the Codex fixes: 637 and 12, 255 and 11. `bash -n scripts/*.sh` is clean.

Known answers used: two equal hosts get six and six layers; a host with half the memory gets at most what it holds; a faster host gets more layers when memory allows; a model that fits on the requester gives one rank; the group has `n_min` hosts with the requester; a TP group only when no pipeline fits; interleaving loses with a large contention factor; K is lowered to what the KV memory holds.
Property tests: the dynamic program equals brute force on random costs; every feasible candidate passes `plan.plan` with K slots and every K the table marks as not fitting is rejected by it.

## 6. Mutations

`mutate.py`, in the pattern of session 11: a copy of the code in a temporary folder, a baseline that must pass, one planted fault at a time, the first failing test recorded.

| round | mutations | caught | file |
|---|---|---|---|
| 1 | 63 | 56 | `mutations_round1.json` |
| 2, after seven new tests | 63 | 63 | `mutations_round2.json` |
| 3, after the review fixes | 78 | 78 | `mutations_round3.json` |
| 4, after the Codex fixes | 105 | 105 | `mutations_round4.json` |

Missed in round 1, each now caught by a new test: the process bytes of a rank, the margins of the memory retry, the pair factor of a TP step, a pipe inside a table cell, the listener's close, the record of `--allow-extra-hosts`, a plan id that is a path.
The mutations for the rule: a larger group may win on speed; the group need not hold the requester; the requester need not hold the first stage; never one rank; the search does not stop at the smallest group; `--allow-extra-hosts` always on; a TP group may win where a pipeline fits; the lowest objective wins; K is not lowered.

Round 3 adds 15 faults for the review fixes of section 7: contention at K = 1, the five cache checks, bind `0`, the silent listener, the two checks of `--auto` with pairs, the pair work space, token counts by hand on the card, a plan during a run, two plans at once. Four older faults were rewritten because their target lines changed.

Round 4 adds 27 faults for the Codex fixes of section 9, one or more per finding that was fixed. 11 older faults were rewritten because their target lines changed.

The first run of the tool stopped at its baseline: the copy had no `scripts/` folder and a dashboard test needs it. That is the baseline check doing its work.

## 7. The subagent review

A fresh subagent read the code, the tests and the documents without my notes. It had no part in writing them. Its report is review input and nothing else.

**Its verdict.** No blocking fault in the search, the dynamic program, the rule, or the honesty of the backtest. It ran `calibrate.py` and got `fit.json` again. The gate code does what `PREDICTIONS.md` says. It found no number of session 11 in the fit.

| # | finding | rated | what I did |
|---|---|---|---|
| 1 | The contention factor is used differently by `rate()` and by the simulation. At K = 1 `rate()` applied it although one request never overlaps itself. | medium | Fixed for K = 1 (`held_ms(shared=...)`), with a test. The rest is a stated limit in `docs/PLANNER.md` section 8. |
| 2 | The profile cache: the key had no layer map for a mixed model, a broken file stopped even `--reprofile`, the device was not compared. | medium | Fixed, with tests. A one kind profile now serves any depth. The file is written through a temporary file. |
| 3 | `--bind 0` was taken as an address. It is `0.0.0.0`. | medium | Fixed: `transport.is_wildcard`, used by the engine listener and the link probe. Tested with six spellings. |
| 4 | The dynamic program keeps splits by decode time only. On long prompts with short answers the best split can be pruned (1.6 percent in its example). | low | Not changed. A stated limit. |
| 5 | The dashboard allowed a plan while a run was in flight, and two plans at once share port 50068. | medium | Fixed on the server: both are refused, with a test. The page shows the refusal. |
| 6 | `--auto --tp-interleave 2` was refused by the early check (it looked at `--slots`). The pair work space was not in the memory check. A K that the planner lowered ended the run with no record. | medium | Fixed, with tests: the check uses `--k`, the verifier passes `pair`, a lowered K gives `plan_rejected`. The rate is still planned without pairs, a stated limit. |
| 7 | `measure_pair` waited on `readline` without a time limit. | low | Fixed: a timer stops the listener after 60 s. Tested with a silent process and 1 s. |
| 8 | Only the best split of a layout goes to the memory check, then the margins. | low | Not changed. A stated limit. |
| 9 | `same_workload` accepted any run when the prediction came from `--workload-tokens`. | low | Tightened: the request count must match. Tested. |
| 10 | The head time of gtx (4.38 ms) is derived, not measured, and was not listed in the gate's inputs. | low | Declared by an addition at the end of `PREDICTIONS.md`. The text of the gate is unchanged. |

Weak tests it named, all tightened: the margin test accepted two outcomes, the K test accepted K 1 or 2, the contention test only asked for "slower". New tests: R(1) equals 1 over tau1 under contention; the chosen split against every split by the workload rate.

Not done from its list: the Plan button of the page is not greyed out while a run is in flight. The server refuses and the page shows why.

## 8. Final state

This section is the state after the Codex review (section 9).

- Tests: 668 passed, 12 skipped under the engine Python. 273 passed, 11 skipped under `.venv`. Both after commit `1660a1b`.
- Mutations: 105 of 105 caught (`mutations_round4.json`).
- The gate: failed, as registered. Nothing was fitted on session 11.
- No process is left running. The dashboard preview was stopped. No port is open.
- No torch was installed or upgraded. No old run folder was changed. Nothing binds `0.0.0.0`.
- Pushed by Ohad from his terminal: `23d95e1..ee973b2` and `ee973b2..6a11d2b` on `origin main`. My own push hung on the macOS keychain. The commits after `6a11d2b` are not pushed yet.
- The engine hash changed again with the review fixes. Every host needs `git pull`, and every cached profile is measured again on its next plan.

Commits of this part, oldest first:

| commit | what |
|---|---|
| `1905edd` | cost model, search, profiles, the fit, the gate text |
| `9056fe4` | the idle link fix of session 11 with its tests |
| `2fb812b` | the backtest, the gate failed, `tp_fixed_ms` after it |
| `22678f4` | `hybrid_run --auto`, the run card, one `--auto` run on the M5 |
| `47af84a` | the dashboard's New run page asks the planner, v1 behind a flag |
| `59506f9` | `docs/PLANNER.md`, `BACKTEST.md`, the gate outcome, results rows |
| `d2d7704` | mutation rounds 1 and 2, seven new tests |
| `52250b0` | the fixes after the subagent review, with tests |
| `f93d7dd` | the limits from the review, the gtx head time declared, the Codex request |
| `ee973b2` | mutation round 3, this record |
| `6a11d2b` | Ohad confirmed the TP reading of the rule |
| `1660a1b` | the fixes after the Codex review, with tests |
| the two commits after it | the backtest and the plan made again; the documents, the review, mutation round 4, section 9 of this record |

Open for Ohad:

1. The reading of the rule for TP (section 3): confirmed by Ohad on 2026-12-03, after this record was written. Nothing to change.
2. `git pull` on the Air, gtx and pc before part 2.
3. Paste the Codex review into `REVIEW_CODEX.md` when it comes.

## 9. The Codex review

Codex read the code at `6a11d2b` and wrote `REVIEW_CODEX.md`: 2 high, 11 medium and 6 low findings. It did not write the code. Its report is review input and nothing else. I reproduced every finding before I changed anything.

**Its verdict on the gate.** It reproduced the registered failure on its own: median 32.22 percent, 106 of 108 pairs. It changed the measured times of all 48 scored runs in memory and the 16 predictions stayed the same, so no measured time of a scored run feeds its prediction. It adds two cautions. The 1.5B configs (E1) take their compute from a run of the same placement, so they test the compute model little. The git log gives the order of the commits, not the time of the first local run of the backtest.

| # | finding | rated | reproduced | what I did |
|---|---|---|---|---|
| 1 | The search says nothing fits where the engine accepts a placement. Its byte model charged a TP rank more than the engine does. | high | yes: 1.5B on m5 1.32 GB and gtx 2.40 GB, the engine takes a TP split of 4 and 8 heads | Fixed. The search asks the engine planner for the bytes of every rank of a stage (`autoplan.rank_bytes_of`). Tested on that case and on 10 random pairs of hosts: whatever `plan.plan` accepts, the search finds. |
| 2 | The simulated rate can exceed what a link carries. | high | yes: 330 tokens per second over a link that carries 99.8 | Fixed. A directed link carries one frame at a time. The same case now gives 99.7. |
| 3 | With `--allow-extra-hosts` K was capped by the smaller group. | medium | yes | Fixed. The larger groups count when K is lowered. On the real planner K = 4 is now kept for 7B on m5 3.6 and gtx 3.0 GB with air. |
| 4 | The cut search can prune the best split for long prompts. | medium | yes: a cut at 13.70 tokens per second was lost | Fixed for this cause: the front keeps the prefill time per further token as a third number. Still a front, not every split (limit in `docs/PLANNER.md` section 8). |
| 5 | Distinct leaders of a TP group were dropped. | medium | yes | Fixed. Every member of a middle group leads once. The last stage sends nothing on, so it keeps one order. |
| 6 | The head result of a one rank layout was credited one step late. | medium | yes | Fixed. In the test the times to the first token of two requests are 10 and 20 ms. |
| 7 | With pairs a pipeline stage held both frames together. | medium | yes | Fixed. A pipeline stage takes them in turn. A TP stage waits for both. |
| 8 | The first logits were not in the way back. | medium | yes | Fixed. `Shape.first_logits_bytes`, 2 bytes per vocabulary row, on the first step of a request, by share of the rows for a TP head. |
| 9 | A plan was called feasible for a workload the coordinator refuses. | medium | yes | Fixed. The plan refuses a prompt over `prefill_max` or a request over the context, and K outside 1 to 256. Only with exact token counts. |
| 10 | The card compared runs of other workloads with the same request count. | medium | yes | Fixed. A token workload is compared by a hash of its ordered lengths. No hash, no comparison: the rows stay blank. |
| 11 | A run could start while a plan was being made. | medium | yes | Fixed. One lock for both in the dashboard. Tested in both directions. |
| 12 | A cache entry that parses but lacks numbers broke the plan or gave zeros. | medium | yes | Fixed. `profile.complete` checks every number the planner reads. |
| 13 | The pair factor mixes paired and single steps, and other workloads in the denominator. | medium | yes, from `calibration.json` | Not changed: the data for a clean factor does not exist. Stated in `docs/PLANNER.md` sections 6 and 8. The planner does not plan pairs. Part 2 needs one matched pair of runs. |
| L1 | A failed plan left an older `placement_auto.yaml` in the folder. | low | yes | Fixed, with a test. |
| L2 | "steady measured" in the backtest tables is a proxy. | low | yes | Not changed. Said in `BACKTEST.md` section 10. It is not a gate column. |
| L3 | The busy time per host in the table used contention at K = 1. | low | yes | Fixed (`busy_ms(shared=k > 1)`), with a test. |
| L4 | The docs said the fit had no interleaved run. It has one. | low | yes: `OVc_pair_il_off_r1` | The sentence is corrected in `docs/PLANNER.md` sections 6 and 8. |
| L5 | `plan --help` imported torch. | low | yes | Fixed. The options moved to `autoargs.py`. Tested in a process where torch cannot be imported. |
| L6 | The dashboard had its own check of the listen address. | low | yes | Fixed. It uses `transport.is_wildcard`. |

Notes of the review that are now stated limits in `docs/PLANNER.md` section 8: a new GPU under the same host name and backend is not seen by the cache; a listener started over ssh can live up to its own 60 s after a failed probe; the all-reduce traffic does not queue with hop frames in the simulation.

**What the fixes did to the numbers.** `BACKTEST.md` section 10. The gate tables of commit `6a11d2b` are kept. The backtest made again gives 32.0 percent (registered) and 19.0 percent (post hoc), with the same two pairs wrong. No prediction moved by more than 3 points. The session 11 plan is the same choice, P3 with 10, 12 and 6 layers, now at 17.68 predicted tokens per second (17.75 before).

**What I could not check.** The same as before: no CUDA host and no second host were on. The engine's bytes for a CUDA rank come from `plan.plan`, which needs no GPU, so the search fix is tested. A planned run on more than one host is part 2.

**Faults of my own on the way.** The first version of the new simulation tested `busy != 0`, which is true for `False`. A pair in one TP stage came back as two head events and broke up. Both were found by the tests before the commit.

The engine hash changed again (`autoplan.py`, `card.py`, `profile.py`, `runconfig.py`, `__main__.py`, the new `autoargs.py`). Every host needs `git pull`, and every cached profile is measured again on its next plan.
