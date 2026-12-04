# Session 12 part 2, phase B: the planner against measured runs

Written 2026-12-03, night. Work prompt: `02_VALIDATE.md`. Phase A is in `PHASE_A.md`. The gate and every prediction were registered in `PREDICTIONS.md` at commit `3903aeb`, before round 1.

Hosts: the M5 (operator, coordinator, requester), the Air, gtx. Home Wi-Fi, VPN off. Engine hash `9818fb551d0633ca` on the three hosts (engine files of commit `4bd2178`). Operator tree at `3903aeb`.
Flags: `--timeline --link-probe --warmup 1 --network wifi`, workload W1 (`../session11_measure/workload_w1.json`, 11 requests, 320 tokens) for the 7B model, `workload_x32.json` for 32B.
Runs: 33 of the 7B bf16 model in three rounds (11 configs, one run each per round, 19:40 to 20:45), one of the 32B Q4_K_M model (20:46 to 20:59). All 33 passed `check_run.py`. The 32B run is in section 6.

## 1. Result

Rates are system tokens per second of the whole workload, prefill included. The error is predicted minus measured mean, over the measured mean.

| config | layout | K | predicted | measured mean (min to max) | the three runs | error % |
|---|---|---|---|---|---|---|
| `C1_r1_k1` (choice) | m5 0-11 / gtx 11-24 / air 24-28 | 1 | 5.91 | 5.73 (5.12 to 6.20) | 6.20, 5.12, 5.88 | +3 |
| `C1_r2_k1` | m5 0-11 / air 11-18 / gtx 18-28 | 1 | 5.79 | 5.82 (5.45 to 6.13) | 5.45, 6.13, 5.88 | -1 |
| `C1_r3_k1` | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 1 | 1.80 | 2.43 (2.39 to 2.46) | 2.46, 2.44, 2.39 | -26 |
| `C1_p3_k1` (hand placement P3) | m5 0-10 / gtx 10-22 / air 22-28 | 1 | none | 5.59 (5.39 to 5.88) | 5.39, 5.50, 5.88 | |
| `C1_r1_k3` (choice) | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 15.87 | 17.52 (15.18 to 18.75) | 15.18, 18.64, 18.75 | -9 |
| `C1_r2_k3` (the layers of P3) | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 15.78 | 14.42 (12.48 to 17.78) | 12.99, 17.78, 12.48 | +9 |
| `C1_r3_k3` | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 2.11 | 2.79 (2.65 to 2.90) | 2.65, 2.90, 2.81 | -24 |
| `C2_a_k1` (choice) | m5 0-18 / gtx 18-28 | 1 | 6.58 | 7.42 (7.36 to 7.46) | 7.36, 7.44, 7.46 | -11 |
| `C2_a_k3` (choice) | m5 0-18 / gtx 18-28 | 3 | 10.00 | 12.94 (12.80 to 13.06) | 12.80, 12.97, 13.06 | -23 |
| `C3_a_k2` (choice) | TP(m5 18h + gtx 10h) 0-19 / air 19-28 | 2 | 1.93 | 2.20 (2.01 to 2.38) | 2.38, 2.20, 2.01 | -12 |
| `C3_pp_k3` (comparison) | m5 0-19 / air 19-28 | 3 | 9.41 | 12.37 (12.12 to 12.62) | 12.12, 12.38, 12.62 | -24 |
| `C4_a_k1` (choice, 32B) | m5 0-46 / gtx 46-64 | 1 | 0.065 | 0.060 (one run) | 0.060 | +8 |

The gate (`phase_b_report.py`, `phase_b/RESULT.md`, `phase_b/result.json`):

- **B1 holds for C1 at K = 1 and K = 3, for C2 at K = 1 and for C3.** No other layout of the case is faster with ranges that do not overlap.
- **B1 fails for C2 at K = 3.** The three host pipeline `C1_r1_k3` (15.18 to 18.75) is clearly faster than the two host choice (12.80 to 13.06). This was expected and written down before round 1: the rule puts the size of the group before speed.
- **B2 holds.** The median absolute error over the 11 configs with a prediction is 11.3 percent. The limit is 20.

So the gate as registered **failed on B1**, in the one place where the rule and the speed disagree, and passed on B2.

## 2. The five questions

**1. Does the choice reach the best hand placement (C1)?** Yes, within the change rule. At K = 3 the choice gives 17.52 and the hand placement of session 11 gives 14.42 today (15.14 in session 11). The ranges overlap, so this is not a clear change. At K = 1 the choice gives 5.73 and the hand placement 5.59, also no clear change. The planner did not find a better layout than a person did. It found the same family without a person.

**2. Where is the model wrong?** Section 3. In short: pipelines of three stages are within 9 percent. Pipelines of two stages at K = 3 are predicted 23 to 24 percent too slow, because of the factor per host that phase A added. Hybrids are predicted 12 to 26 percent too slow, because of one fixed time per all-reduce for every host.

**3. The minimum rule (C2).** At K = 1 the rule is right: two hosts give 7.42 against 5.59 to 5.82 for the three host pipelines, a clear change. The third host costs 1.6 to 1.8 tokens per second, because every token crosses one more Wi-Fi hop. At K = 3 the rule costs speed: two hosts give 12.94 against 17.52 for the best three host order, a clear change of 35 percent. Against the other three host order (14.42, range 12.48 to 17.78) it is not a clear change. The planner predicted this direction itself: 10.0 against 15.9.

**4. Does it use TP only when memory forces it, with the smallest group (C3)?** Yes. In C1 and C2 a pipeline fits, the hybrids are listed and not chosen. In C3 gtx has 4.0 GB, no pipeline fits (`phase_b/C3_k3/plan_table.md`, rows 4 and 6), and the choice is a hybrid with a TP group of two hosts, the M5 and gtx. The planner lowered K from 3 to 2, because three KV caches do not fit. The cost of that TP stage, measured: 2.20 tokens per second against 12.37 for the pipeline over the M5 and the Air. That pipeline needs 11.0 GB on the M5, so it is not allowed in C3. It shows what the memory limit costs: a factor of 5.6.

**5. 32B.** The predicted decode step is 15.38 s, the measured one 16.58 s (8 percent longer). Per host: the M5 computes 14.25 s for 46 layers against 12.98 s planned (10 percent more), gtx 2.29 s for 18 layers against 2.40 s planned (4 percent less). The profile does see the cost of the per use dequantization: it times the same quantized block, about 300 ms per layer on the M5 against 4.2 ms for a 7B bf16 layer. It is short by 10 percent on the M5. The profile uses random bytes, one run, three repeats on gtx that spread 29 percent.

## 3. Where the model is wrong

Compute per decode step and host, measured (compute plus host copy, mean of three runs) against planned `U_h`:

| config | K | m5 | air | gtx |
|---|---|---|---|---|
| `C1_r1_k1` | 1 | 54 / 60 | 44 / 42 | 43 / 42 |
| `C1_r2_k1` | 1 | 54 / 60 | 48 / 47 | 40 / 39 |
| `C1_r1_k3` | 3 | 44 / 55 | 46 / 54 | 38 / 39 |
| `C1_r2_k3` | 3 | 46 / 55 | 49 / 56 | 36 / 39 |
| `C2_a_k1` | 1 | 83 / 98 | | 38 / 39 |
| `C2_a_k3` | 3 | 74 / 98 | | 36 / 39 |
| `C3_pp_k3` | 3 | 77 / 104 | 67 / 76 | |
| `C1_r3_k1` (hybrid) | 1 | 57 / 60 | 167 / 178 | 109 / 171 |
| `C1_r3_k3` (hybrid) | 3 | 167 / 195 | 73 / 76 | 106 / 186 |
| `C3_a_k2` (hybrid) | 2 | 200 / 218 | 74 / 76 | 157 / 173 |

**Finding B-1. The factor per host is not a constant of the host.** Phase A multiplied the profile by 1.293 for the M5 and 1.241 for the Air, fitted on two calibration runs with one request in flight. Measured compute over the profile as measured, for the M5: 1.16 and 1.10 at K = 1, 1.04 to 1.08 at K = 3 with 10 layers, 0.98 and 0.96 at K = 3 with 18 or 19 layers. For the Air: 1.27 to 1.30 at K = 1, 1.06 to 1.09 at K = 3. For gtx (CUDA): 1.10 at K = 1, 0.99 to 1.05 at K = 3. So a host computes a step slower when it waits long between its steps, and close to its profile when it is busy most of the time. The effect is largest on the Air. The profile runs steps back to back. This reading is mine and is not tested by a run made for it.
The effect on the predictions: with the profile as measured (the column that was registered as not gated) the two stage pipelines at K = 3 are within 2 percent (12.83 against 12.94, 12.07 against 12.37), and the three stage pipelines are 7 to 30 percent too fast. With the factor it is the other way round. Over the same 11 configs the median error is 11.3 percent with the factor and 9.0 percent without it (the 32B config has no factor in either). So the factor did not help on phase B as a whole. The term that is missing is a cost of the idle gap, not a factor.

**Finding B-2. One fixed time per all-reduce for every host is wrong for gtx.** The gtx rank of a TP group computes 106 to 109 ms per step where the plan has 171 to 186. `tp_fixed_ms` is 3.87 ms, the median over seven ranks that range from 2.2 to 6.2 ms. gtx is at the low end. A value per host or per backend would remove most of the hybrid error. The hybrids are slower than every pipeline by a factor of 2.3 or more, so this error does not change a choice.

**Finding B-3. The order of the two pipeline orders is not decided.** The planner predicts them within 1 percent at K = 3. Measured 17.52 against 14.42, ranges overlap. The run to run spread of a three stage pipeline at K = 3 on this Wi-Fi is up to 40 percent (12.48 to 17.78), far above what separates the candidates.

**Finding B-4. The step of a pipeline at K = 3 is shorter than the plan when the M5 holds many layers.** `C2_a_k3`: 120.6 ms per step measured, 145.8 planned. This is finding B-1 seen in the step time.

## 4. Findings that need a decision

1. **The planner's link probe port.** `plan --auto` probes on port 50068. The gtx Windows firewall rule allows 50070 to 50079, so the probe to gtx times out and `--auto` without `--links` fails on these hosts. Engine code, not changed. The links of this part were measured on 50078 and passed with `--links`. Fix: probe inside the port range of the run.
2. **A term for the idle gap on MPS** in place of the factor per host (finding B-1). It needs a profile that leaves a gap between steps, and it must not be fitted on phase B.
3. **`tp_fixed_ms` per host** (finding B-2) and **a second alpha for groups of three** (`PHASE_A.md`, finding 2).
4. **The rule at K above 1.** Group size first costs 35 percent at K = 3 on this network (question 3). The rule is Ohad's decision of 2026-12-03 and is not changed here. Decided by Ohad on 2026-12-04, after reading this result: the rule stays as it is.
5. **The pc over the internet.** Today only ssh is possible (a reverse tunnel through a port forward to the Air). The engine uses one address per host to listen and to be dialed, so a rank behind another router needs an engine change or an overlay network. Not done. The forward opens the Air's ssh to the internet. Security is deferred by ADR-009, not forgotten, and the forward should be removed after the session.

## 5. Deviations and my faults

- C3: K was asked as 3 and the planner used 2. The run is `C3_a_k2`.
- `C3_pp_k3` does not fit the C3 budgets. It was run for comparison, as registered.
- C1: the second and third rows are those of each K's own table, because the rows differ with K.
- One fill run per config was made before round 1, so that every measured run starts with a warm cache (`fill/`). They are not result rows.
- The check of the 32B run printed a failure (section 6). It is a missing reference, not wrong tokens.
- My faults in phase A are in `PHASE_A.md`: an edit of a script while it ran, and a shell quoting fault in `idle_pair.sh`.
- No engine file was changed. Nothing was fitted after round 1.

## 6. The 32B run (C4)

`C4_a_k1_r1`: pipeline m5 0-46 / gtx 46-64, K = 1, default budgets, two prompts, 16 tokens.

- Shipping 6.03 GB to gtx took 342 s. The links were idle longer than 300 s and the run then computed.
- 0.0598 tokens per second, prefill included (predicted 0.0645). Decode step 16.58 s (predicted 15.38 s).
- The check line reads `FAIL: criterion (seven of eight) not met ... identical 0/0`. The rule counts the eight evaluation prompts, and this workload has none, so 0 of 0 can never pass. The two long prompts were compared with `../session11_measure/runs/X32_warm_r1`: all 8 tokens of both are identical, and the first logits differ by at most 0.375. The check tool should report "no evaluation prompt" in this case. Not changed in this part.
- The session 11 hand placement over three hosts took 18.98 s per step. One run each, so this is not a claim of a clear change.

## 7. Explorer data

`explorer_export.py` reuses `export()` of `../session11_measure/explorer_proto/export.py` without editing it. Output: `phase_b/explorer/runs.json` and `phase_b/explorer/explorer.html` (1.8 MB, opens from the file). Seven pipeline runs: the choices of C1 at K = 1 and 3, the hand placement at K = 3, C2 at K = 1 and 3, the C3 comparison, and the 32B run. The hybrid runs are left out: the prototype embeds every span and a TP run has too many.

## 8. State at the end

- No engine, probe or keep-awake process on the M5, the Air or gtx. `caffeinate` was stopped on the M5 and the Air. gtx (WSL2) never had one.
- `~/.nocturne/cache_cold` is empty on the three hosts.
- Not undone, needs Ohad: the join tool holds AWDL down on the Air (`bash scripts/15_join.sh --stop`, asks for sudo), and it set Windows on gtx to never sleep on AC power.
- Not done: the profile of the pc. It waits for Lior's public key.
