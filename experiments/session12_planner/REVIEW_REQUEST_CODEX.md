# Review request for Codex: session 12, part 1 (the partition planner)

You did not write this code. Please look for errors, not for style. Rate each finding high, medium or low, and say how to check it.
Put your answer in `experiments/session12_planner/REVIEW_CODEX.md` (Ohad pastes it). Short sentences. No em dash, no en dash.

## What changed

A planner that decides how a model is split over the hosts for our torch engine. It profiles hosts and links, builds every layout, checks memory with the engine planner, predicts a rate per layout and chooses by a fixed rule.
Start SHA: `23d95e1`. The diff is `git diff 23d95e1 -- nocturne tests docs experiments/session12_planner`. Commit `9056fe4` in that range is the idle link fix of session 11 and is not part of this request.

1. **The cost model.** `nocturne/placement/cost.py`: stage time, all-reduce, hop, time per token of one request, compute and held time per host, the steady rate `R(K)` and what limits it.
2. **The workload rate.** `nocturne/placement/sim.py`: an event simulation of K slots over the stages.
3. **The search and the rule.** `nocturne/placement/search.py`: `n_min`, the groups of hosts, pipeline orders, a dynamic program over the cuts, TP shares by speed under memory, interleaving, K capped by KV memory, `choose`.
4. **Profiles.** `nocturne/engines/torch_tp/profile.py` (compute benchmark, cache of 7 days) and `linkprofile.py` (2 MiB, both directions, not cached).
5. **Glue.** `nocturne/engines/torch_tp/autoplan.py`: model bytes from the engine planner, the memory check, the files. `plan --auto` in `__main__.py`. `hybrid_run --auto`. "Predicted against measured" in `card.py`.
6. **Dashboard.** `nocturne/dashboard/planner.py`, the `plan` branch of `jobs.build`, `/api/placements/plan`, and in `static/app.js` the functions `plan`, `paintPlan` and `launch` of `pageRun`. Version 1 stays behind `--placement-v1`.
7. **The fit and the backtest.** `experiments/session12_planner/calibrate.py`, `backtest.py`, `hand_timing.py`.

Read `docs/PLANNER.md` first. The task text is `01_BUILD_PLANNER.md`. The gate and its outcome are in `PREDICTIONS.md`. The results are in `BACKTEST.md`. My own record is `VERIFY.md`.

## Rules the code must follow

1. Group size first, then speed. `n_min` is the smallest number of hosts whose budgets hold the model with one KV slot, counting the requester. Only groups of exactly `n_min` hosts with the requester can be chosen. The requester always holds the first stage. A model that fits on the requester gives one rank.
2. No gain threshold. More hosts are never chosen for speed. `--allow-extra-hosts` lifts this, is off by default, and the record says when it was used.
3. Our reading for TP: a layout with a TP group is chosen only when no pipeline fits on the `n_min` hosts. Please say if you read the rule differently.
4. The engine planner (`plan.plan` with K KV slots) is the authority on memory. Every chosen candidate passes it.
5. The pure files (`nocturne/placement/*.py`) import no torch and do no I/O.
6. Every new flag is off by default. A run without `--auto` is unchanged and its record has no planner fields. The compute path of the engine is not changed.
7. The constants are fitted on session 10 part 3 only. Nothing is fitted on session 11. The gate in `PREDICTIONS.md` was written before the first prediction and is not changed afterwards.
8. Never bind `0.0.0.0`. Security is deferred by ADR-009. Old run folders are never changed. No new dependency. No process is left running.

## Questions I would most like checked

1. **The gate arithmetic.** `backtest.gate`: which pairs count (ranges that do not overlap), a predicted tie counts as wrong, the median over 16 configs. Does the code do what `PREDICTIONS.md` says? The result is failed: median 32.2 percent, 2 of 108 pairs.
2. **Leaks into the prediction.** `backtest.predict` takes from the run being predicted: its placement and options, its link probes, and the prompt and generated token counts of its requests. For the 1.5B model (E1) it takes per rank compute from a phase A run of the same placement. Is any measured time of the 16 configs used as an input beyond that?
3. **The fit.** `calibrate.py` feeds the measured compute of every rank into the model and fits four network constants. I say in `docs/PLANNER.md` that the small residual (0.19 percent median) is therefore not a test of the model. Is the weighting of the two Wi-Fi runs defensible? Is `tp_fixed_ms` from one run (two ranks) worth having at all?
4. **The post hoc term.** `tp_fixed_ms` was added after the gate failed. It is fitted on session 10 only. Is it described honestly everywhere it appears (`docs/PLANNER.md` sections 6 and 7, `BACKTEST.md` section 5, `PREDICTIONS.md` outcome)?
5. **The dynamic program.** `search.partition` keeps, per prefix, the splits that no other split beats in (largest held time, sum of stage times). The objective is the simulated workload rate, which is not a function of these two numbers alone (hops, prefill, queueing). Can the best split be pruned? The test compares with brute force on the two numbers only.
6. **The simulation.** `sim.simulate` against `hybrid.Coordinator.generate_many`: slot order, what the coordinator does while a head result is on the way, a host with two stages. Is there a state in which it stops early or counts a token twice?
7. **TP shares.** `search.group_heads` and `proportional` (in `auto.py`): shares in head units, capped by memory. Do they always sum to the head count? Can a rank get zero heads?
8. **Held time of a TP group.** `cost.held_ms` holds every host of a group for the whole stage. With pairs it is half of the longer step. Is that the right bound for `R(K)`?
9. **The compute profile.** `profile.bench`: slope between one layer and three, KV of 256 tokens, random weights, random quantized blocks with two bits cleared. Is `step_ms` (the intercept) a fair fixed time per step of a rank? Is the contention measurement (two processes for 3 s) sound on MPS and on CUDA?
10. **The cache.** `profile.stale` and `cached`: age, engine hash, torch version. Should the device name or the OS version be part of the key?
11. **The link listener.** `linkprofile.listen_main`: binds the `bind` address of the peer, one connection, ends after 60 s without one. Can it be left running by a failed probe? `measure_pair` starts it over ssh.
12. **The dashboard.** `planner.read` takes a plan id from the request. `jobs.build` turns the stored request into an argv for `hybrid_run --auto`. Is there a path or an argument a caller can smuggle in? The page has no authentication (ADR-009) and listens on 127.0.0.1 by default.
13. **The card.** `card.same_workload`: a run on other prompts than the workload of the prediction gets no error for the three workload rows. Is the rule right for `--workload-tokens`?

## Already found by a first review and fixed

A subagent reviewed the same code before you. `VERIFY.md` section 7 has its ten findings and what was done. In short, so you need not find them again, and so you can check the fixes:

- Question 10: the device is now compared, a broken or incomplete cache file is measured again, the layer map of a mixed model is in the key.
- Question 11: the operator stops a silent listener after 60 s. `--bind 0` and `0x0` are refused like `0.0.0.0` (`transport.is_wildcard`).
- Question 13: a prediction from `--workload-tokens` is compared only with a run of the same request count.
- Contention is not applied at K = 1. `--auto --tp-interleave 2` is checked against `--k`, and its memory check counts the pair. The dashboard refuses a plan during a run.
- Left as stated limits (`docs/PLANNER.md` section 8): the two contention models, the decode only front of the dynamic program (question 5), only the best split is sent to the memory check.

## How to run the checks

```bash
~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_session12_planner.py tests/placement -q
.venv/bin/python -m pytest tests/placement tests/dashboard -q
~/dev/nocturne-torch/bin/python experiments/session12_planner/calibrate.py
~/dev/nocturne-torch/bin/python experiments/session12_planner/backtest.py --gate-model
~/dev/nocturne-torch/bin/python experiments/session12_planner/mutate.py /tmp/mut.json
```

The planner's table for the session 11 setup, without any host:

```bash
S=experiments/session12_planner
~/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp plan --auto --hosts m5,gtx,air --model qwen2.5-7b-bf16 --k 3 --budget m5=7.0,gtx=6.5,air=6.0 --profiles $S/hand_timing_7b.json --links $S/links_s11.json --workload-tokens $S/workload_w1_tokens_7b.json --out /tmp/plan
```

## What was not possible today

The Air and gtx were off and the M5 was not on the home network. So no profile of two of the three hosts, no link profile between hosts, and no planned run on more than one host exist. Part 2 (`02_VALIDATE.md`) does these.
