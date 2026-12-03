# Session 12, part 1 of 2: build the planner

Work prompt for Claude Code. Written 2026-12-03 by Claude (Cowork) with Ohad. Run it on the M5 inside the `nocturne` repo.
Part 1 builds, calibrates and backtests on recorded runs. It may use the Air and gtx only for the profile check in step P7, if Ohad has them on.

## 0. Read first

`README.md` of this folder. `nocturne/placement/auto.py` and `check.py` (automatic placement v1, the policy in `docs/DASHBOARD.md`). `nocturne/engines/torch_tp/plan.py` (the byte model and the budget check: it stays the authority on memory). `probe.py` (link probe), `microbench.py`. `docs/MEASUREMENT.md`, `docs/ENGINE_DESIGN.md`. `experiments/session11_measure/placements/README.md` (the hand made layer timing and choice; the planner automates exactly this). `experiments/RESULTS.md` sections of session 10 part 3 and session 11 (the numbers to backtest).

Rules: English, short sentences, no em dash or en dash in Markdown. No Hebrew in code or command blocks. Never bind `0.0.0.0`. Do not install or upgrade torch. Pure planning code has no torch import and no I/O. Every new flag is off by default; an existing run without the planner is unchanged.

## 1. The cost model (write it first, in `docs/PLANNER.md`, then code it)

Inputs.
- Per host h: memory budget `M_h` (preflight and `host_budget_gb`), and the profile (P2): decode time per layer per token `c_h`, prefill time per layer per token `p_h`, head time `head_h`, embedding time `emb_h`, fixed time per step of a rank process `o_h`, and the contention factor `x_h` for two rank processes on one GPU.
- Per directed link a to b: round trip `r_ab` and rate `B_ab` (P3).
- Per model: layer count, bytes per layer and KV bytes per token (from `plan.Dims`, the same numbers the planner uses), hidden size and dtype on the wire, so the bytes of a hop and of an all-reduce are known exactly (`plan.bytes_per_step`, `frames_per_step`).

A stage s is a range of layers on one host, or on a TP group of hosts with shares.
- PP stage on host h: `T_s = L_s * c_h + head/emb if held + o_h`.
- TP stage on group G with shares `w_g`: per layer `max_g(w_g * L_s * c_g) / L_s + 2 * A(G)`, where `A(G)` is the time of one all-reduce on that group: `A = alpha * max r + bytes * (|G| - 1) / min B + delta`. Fit `alpha` and `delta` from recorded TP runs (session 10 part 3, session 11 T3 and H2). Write the fit and its residuals in `docs/PLANNER.md`.
- Hop from stage s to s+1: `r/2 + bytes_hop / B`. Token back to the coordinator: the same with the token frame.
- Time of one token for one request: `tau1 = sum of T_s + sum of hops + return`.
- Busy time per token of host h: `U_h = sum over the stages on h of their compute`, times `x_h` when h holds more than one stage.
- Throughput at K requests in flight, no batching (the engine today): `R(K) = min(K / tau1, 1 / max_h U_h, 1 / max link time per token)`.
- Interleaved TP (`--tp-interleave 2`): use the measured factor of session 11 (a step 1.6 times longer, two tokens), as a constant in the profile file, not a guess.
- Prefill: the same structure with `p_h` and the prompt length, used for time to first token.
- `R(K)` is a steady state rate. A measured "tokens per second" also holds the prefills and the drain at the end of a workload, when fewer than K requests are left. Cowork's check on session 11: the steady state formula gives `P3_s2` 12.3 tokens per second, the measured workload rate is 8.9, while the decode step (164 ms) matches. So add a small event simulation of a workload (prompt lengths, tokens, K slots, the stage times above) that predicts the workload time, and report both: the steady state `R(K)` and the workload rate. Optimize the workload rate for the workload given (default `workload_w1.json`).

Memory: every candidate goes through `plan.plan` with `kv_slots = K`. A candidate that fails is listed with the reason and never chosen.

## 2. Build

P1. **Model of the cost**, pure: `nocturne/placement/cost.py`. Functions for `T_s`, `A(G)`, `tau1`, `U_h`, `R(K)`, with a short explanation string of the bottleneck (which stage, host or link limits `R(K)`).

P2. **Compute profile**, at preflight, cached.
- A benchmark per host that builds one decoder layer with the model's shape, dtype and quant type from random weights (no shipping, no model file needed on the worker), runs decode with a KV length of 256 and prefill of 64 tokens, 20 repeats after warm-up, and the head and embedding once. Same device, dtype and code path as the engine (reuse the engine's layer code). Also measure `x_h`: two processes on the same GPU at once.
- Cache: `~/.nocturne/profile/<host>/<shape key>.json` with the time, torch version, engine hash, device. Refreshed when older than 7 days, when the engine hash or torch changed, or with `--reprofile`.
- Recorded in `record.json` `profile` for every run that plans with it.

P3. **Link profile**, at preflight: the link probe between every pair of candidate hosts, both directions, a small size (default 2 MiB) so that it takes seconds. Not cached across runs: the Wi-Fi changes (session 11 saw up to 5.4 times between rounds).

P4. **Search**, pure: `nocturne/placement/search.py`.
- Group size: `n_min`, the smallest number of hosts whose budgets hold the model with one KV slot, counting the requester (the coordinator host) as one of them. Only subsets of size `n_min` that contain the requester are searched. If the requester alone holds the model, the answer is one rank and no network.
- Among those subsets, the fastest wins. Larger subsets are computed only for the table, marked "not chosen: more hosts than needed", so the cost of the rule can be seen.
- PP: every order of the hosts in the subset (at most 6 hosts, so at most 720 orders), the coordinator host first. For an order, the layer counts by dynamic programming over layers (linear partition): minimize `max_h U_h` subject to memory per host, then `tau1`. Embedding on the first stage, head on the last.
- Hybrid: any stage may be a TP group of 2 or 3 hosts of the subset. Shares by speed under memory (as done by hand in session 11). Consider a group only where a PP stage on one host does not fit, or where it raises `R(K)` by more than the threshold.
- Interleaved: each host holds v = 2 stages in a repeating order, same layers per host as the best contiguous split, with `x_h`.
- K: for each candidate, `R(K)` for K = 1 to `--k-max` (default 4), KV memory checked per K. The recommended K is the smallest K that reaches 90 percent of the best `R` of that candidate.
- Choice: among the candidates on `n_min` hosts with the requester, the highest workload rate at the K asked, with K capped by the KV memory of that group. No gain threshold: more hosts are never chosen for speed. A flag `--allow-extra-hosts` may lift the rule for experiments only; it is off by default and the record says when it was used.

P5. **The table.** `python -m nocturne.engines.torch_tp plan --auto --hosts m5,air,gtx --model <key> --k 3` prints and writes `plan_table.json`, `plan_table.csv` and `plan_table.md`: one row per candidate with hosts, form, order, layers per stage, TP shares, memory per host against budget, `tau1`, `R(1)` to `R(k_max)`, recommended K, bytes per token, bottleneck, feasible or the reason. Sorted by the objective. The chosen row is marked and its placement YAML is written next to the table.

P6. **Run with it.** `hybrid_run --auto ... --k 3` plans, writes the placement into the run folder, runs it with `--slots K`, and records the predicted `tau1`, `R(K)` and per host `U_h` in `record.json` `prediction`. The run card shows predicted against measured. The dashboard "New run" page calls the same planner and shows the table (replace the v1 policy; keep v1 reachable by a flag until part 2 is done).

P7. **Profile check on real hosts** (only if the Air and gtx are on): profile the three hosts for the 7B bf16 shape and compare with the hand timing in `experiments/session11_measure/placements/README.md` (4.8, 3.0, 6.5 ms per layer).

## 3. Calibrate and backtest (no new runs)

1. Fit `alpha`, `delta` of `A(G)` and the per step overhead `o_h` on session 10 part 3 runs only.
2. Predict every config of session 11 (S1, P3, P6, T3, H2 at their K) with the profile of P7 if it ran, else with the hand timing of session 11. Write a table: predicted workload rate against the measured mean and range, error in percent. Also the steady state: predicted `R(K)` against the decode rate measured where K requests are in flight (from the time line, the middle of the run).
3. Pre-registered gate, written in `PREDICTIONS.md` before step 2: the rank order of the 16 configs by tokens per second is right except for pairs whose measured ranges overlap, and the median absolute error is under 25 percent. If the gate fails, say which term is wrong (the explorer and the partition give per host compute and wait); do not fit on session 11 to pass it.
4. Ask the planner for the three hosts with the session 11 budgets and K = 3. Report its table and whether its choice is P3 with 10, 12 and 6 layers, or something it predicts to be better.

## 4. Verify

Tests for every function of P1 and P4 on synthetic hosts with known answers (two equal hosts give an even split; a host with half the memory gets at most its share; a TP group appears only when a stage cannot fit; the chosen group has exactly `n_min` hosts and always holds the requester, even when a larger group is predicted faster; a model that fits on the requester gives one rank; interleaving loses when `x_h` is large). Property tests: every chosen candidate passes `plan.plan`; the DP split is optimal against brute force on small cases. Mutations as in session 11. A fresh subagent review and a review request for Codex. `VERIFY.md` with the gate table.

## 5. Records

`docs/PLANNER.md` (the model, the fit, the limits), `experiments/session12_planner/BACKTEST.md`, `docs/CURRENT_CONTEXT.md` two lines. Small commits, push.
Final message under 25 lines: the model in three lines, the backtest table summary, the planner's choice for the session 11 setup, what part 2 should test first.

## 6. Do not

Change the compute path of the engine. Change old run folders. Bind `0.0.0.0`. Install torch. Leave processes running.
