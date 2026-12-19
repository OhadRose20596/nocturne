# The partition planner

Session 12, part 1 (2026-12-03). The planner decides how a model is split over the hosts for our torch engine. This file gives the model, the fit and the limits. The backtest is in `experiments/session12_planner/BACKTEST.md`.

Status in one paragraph. The planner runs end to end: it profiles hosts and links, builds every layout, checks memory with the engine's own planner, and predicts a rate for each. Its backtest gate failed. The pipeline rows are within 12 to 25 percent at three stages. The tensor parallel rows are predicted too fast by 40 to 200 percent. So the table is a ranking with stated limits. It is not a calibrated predictor for layouts with a TP group.

## 1. The rule

1. Group size first. `n_min` is the smallest number of hosts whose budgets hold the model with one KV slot, counting the requester.
2. The requester is always a worker. It holds the first stage and the embedding. If the requester alone holds the model, the answer is one rank and no network.
3. Only groups of exactly `n_min` hosts that contain the requester can be chosen. More hosts are never chosen for speed.
4. Inside the `n_min` groups the planner chooses the layout with the highest predicted rate at the K asked. K is lowered when the KV caches of K requests do not fit that group.
5. A layout with a TP group is chosen only when no pipeline fits on the `n_min` hosts. This is our reading of the rule, see section 8.
6. Larger groups are computed for the table and marked "not chosen: more hosts than needed".
7. `--allow-extra-hosts` lifts rule 3. It is off by default and is for experiments. The record says when it was used.

The rule came from Ohad on 2026-12-03. An earlier draft of the work prompt had a gain threshold (`--min-gain`). It was never built.

## 2. Inputs

| input | where it comes from | cached |
|---|---|---|
| compute profile of a host | `nocturne/engines/torch_tp/profile.py`, run on the host | `~/.nocturne/profile/<host>/<shape key>.json`, 7 days |
| link profile of a host pair | `nocturne/engines/torch_tp/linkprofile.py`, both directions | never |
| bytes of the model | the engine planner's numbers for one rank (`autoplan.model_bytes`) | no |
| memory budget of a host | `nocturne/placement/budget.py`, or `--budget host=GB` | no |
| K, requests in flight | `--k` | no |
| workload | the workload file of the run, else the standard one (`experiments/session11_measure/workload_w1.json`) | no |

**The compute profile.** The benchmark builds one layer of the model's shape with random weights on the host's device. It is the engine's own layer code (`Qwen2TP`), with the quantization types of the model file. It measures:

- `decode_ms`: one layer, one token, with a KV cache of 256 tokens. Taken as the slope between one layer and three, median of 20 steps after 5 warm-up steps.
- `step_ms`: the fixed time of a step of a rank process. It is the intercept of the same two points.
- `prefill_ms`: what every further token of a prefill step adds to a layer, from a prefill of 64 tokens.
- `head_ms` and `embed_ms`: the output head over the whole vocabulary, and one embedding lookup.
- `contention`: two processes compute on the device at once for 3 s. The factor is their mean step time over twice the time alone. 1.0 means the device shares its time without loss.

A GGUF file may mix quantization types across layers. The profile then holds one entry per kind and the model reads one value per layer.
A cached profile is measured again when it is older than 7 days, when the engine files changed (the engine hash), when torch changed, when the device changed, when the file cannot be read or is not complete, or with `--reprofile`. Complete means: every number the planner reads is there (per kind the layers, the decode and the prefill time; the head, embedding and step times), and the kinds of a mixed model cover every layer. The run record keeps the profile under `profile`.
The cache key is the shape. For a model of one kind the layer count is not part of it, so one profile serves any depth. For a mixed model the key also holds which layers have which kind. The file is written through a temporary file, so a reader never sees half of it.

**The link profile.** For every pair of hosts, one at a time: a listener on one host, a probe on the other. It measures the round trip (median of the clock rounds) and the rate of 2 MiB in each direction. The listener binds the host's `bind` address of `peers.yaml`, takes one connection, and ends. It refuses every spelling of all addresses (`0.0.0.0`, `0`, `0x0`, `::`, empty). The operator stops a listener that does not answer in 60 s. The port has no authentication: security is deferred by ADR-009, not forgotten.

## 3. The cost model

Code: `nocturne/placement/cost.py`. It is pure: no I/O, no torch. Times are milliseconds.

A layout is a list of stages. A stage is a layer range on one host (a pipeline stage), or on a TP group of two or three hosts with a share per host.

**Compute of a rank for one step.**

```
c(rank) = share * (layers of the stage on this host) + share * embedding + share * head
          + step_ms + (all-reduces of the stage) * tp_fixed_ms
```

A decode step has one token. A prefill step of n tokens costs a decode step plus (n - 1) times `prefill_ms` per layer.

**An all-reduce of a group G.** Every rank sends its partial result to the others and waits for theirs.

```
A(G) = alpha * (longest round trip in G) + frame bytes * (|G| - 1) / (slowest rate in G) + delta
```

A TP stage has two all-reduces per layer, and one more when it holds the embedding.

**A stage.** `T_s` is the compute of the slowest rank plus the all-reduces: `T_s = max c(rank) + (all-reduces) * A(G)`. For a pipeline stage it is the compute alone.

**A hop** carries a frame from one process to the next: `hop = hop_rtt * round trip + hop_fixed_ms + bytes / rate`. There is a hop from every stage to the next and one back to the coordinator with the head result.
The head result of a decode step is a header. On the first step of a request it also carries the first logits of the rank's vocabulary rows, because a recorded run asks for them: about 304 kB for Qwen2.5 in bf16. A layout of one rank sends nothing.

**One token of one request.** `tau1 = sum of T_s + sum of hops`.

**Compute per token of a host.** `U_h` is the sum of `c(rank)` over the host's ranks. When the host holds more than one stage and K is 2 or more, it is multiplied by the host's contention factor. With one request in flight the stages of a host never overlap.

**Held time of a host.** The time per token in which the host can take no other request. For a pipeline stage it is the compute. For a TP stage it is the whole `T_s`, because a rank blocks in every all-reduce.

**The steady rate at K requests in flight.**

```
R(K) = min( K / tau1,  1 / (largest held time),  1 / (largest send time per token on a link) )
```

The table names which term is the minimum: the requests, a host, or a link. The recommended K is the smallest K that reaches 90 percent of the best R.

**Pairs.** With `--tp-interleave 2` two requests share a TP step. Such a step takes `pair_step` times a single step.

## 4. The workload rate

`R(K)` is a steady rate. A measured tokens per second also holds the prefill of every prompt and the end of the workload, when fewer than K requests are left. `nocturne/placement/sim.py` is an event simulation that follows the engine's scheduler: K slots, first ready first served, each stage serves one frame at a time, a host that holds several stages serves one of them at a time. It returns the wall time, tokens per second, the pooled time per decode step and the time to the first token of every request.

Three details, all added after the Codex review:

- A directed link between two hosts carries one frame at a time. A frame waits for the bytes of the frames sent before it. So the simulated rate never exceeds what a link can carry, which is the link term of `R(K)`.
- In a layout of one rank the coordinator has the token when the step ends. It does not wait for a head result.
- With pairs, a pipeline stage takes the two frames in turn and sends each on when it is done. A TP stage waits for both and runs them as one longer step.

When a workload is given, the objective of the search is the simulated workload rate. Without one it is `R(K)`.
The TTFT column of the table is the mean over the workload and includes queueing behind earlier requests. It is not the first token time of a request alone.

## 5. The search

Code: `nocturne/placement/search.py`. Pure. `search(hosts, requester, model bytes, world, options, workload, verify)`.

1. Hosts that cannot hold one layer as a first, a middle or a last stage are dropped. The requester is always kept.
2. `n_min`: for n = 1, 2, ... the planner builds every candidate of every group of n hosts with the requester, with one KV slot. The first n with a feasible candidate is `n_min`.
3. K: the candidates of the `n_min` groups are built again at the K asked. If none fits, K goes down by one until something fits. With `--allow-extra-hosts` the larger groups count too, because one of them may be chosen.
4. Candidates of one group of hosts:
   - Pipelines. Every order of the hosts with the requester first. For one order, a dynamic program over the cut points keeps every split that no other split beats in all three of: the largest held time, the sum of the decode times, and the sum of what a further prompt token adds. The split with the best objective is taken. The tests compare the dynamic program with a brute force over all splits.
   - TP groups. Every way to cut an order into consecutive stages of one, two or three hosts with a group in it. Inside a group the query heads go to the ranks in proportion to their speed, and no rank gets more than its memory holds. The first rank of a group leads it: it sends the hidden state to the next stage. So every member of a group leads once, except in the last stage, which sends nothing on. The requester leads the first stage.
   - Interleaving. Two stages per host in a repeating order, with the layers per host of the best pipeline.
5. Memory. The search places cuts and heads with the engine planner's own bytes for every rank of a stage (`autoplan.rank_bytes_of`: weights by share, the KV heads the rank's query heads need, its workspace, the MPS heap only where the engine counts it). So it discards no split the engine would accept. When the shares by speed do not fit a TP group, the cap of the rank that is over goes down. When that ends without a fit and the group is not far over, every allocation of the heads is tried.
   Every candidate then becomes a placement and goes to the engine planner (`plan.plan` with K KV slots). That check is the authority. When it rejects the best split, up to five more splits of the same layout are tried, best first. Then the layout is built again with 3 percent, then 8 percent, of every budget left free. If that fails it is listed as not feasible with the planner's text.
   Without an engine (the pure tests on synthetic hosts) a simple byte model in `search.py` stands in for both.
6. The choice is rule 1 to 5 of section 1. Ties go to fewer hosts, then the shorter time per token, then fewer stages.
7. For the table only: groups larger than `n_min`, with at most 24 orders each.

## 6. The fit

Code: `experiments/session12_planner/calibrate.py`. Output: `nocturne/placement/fit.json` and `experiments/session12_planner/calibration.json`.

The constants are fitted on the session 10 part 3 runs only (`experiments/session10_cuda_pair/runs/OV*`). Session 11 is not read.

| constant | value | from |
|---|---|---|
| `alpha`, round trips per all-reduce | 0.667 | least squares, 35 runs with the overlap options off |
| `delta_ms`, fixed time per all-reduce | 0.532 | the same fit |
| `hop_rtt`, round trips per hop | 0.648 | the same fit |
| `hop_fixed_ms` | 0.144 | the same fit |
| `pair_step` | 1.61 | median of 7 pair runs over the single run of the same placement (1.09 to 1.81) |
| `tp_fixed_ms`, per all-reduce and rank | 3.46 | one TP run over Wi-Fi: gtx 3.02 ms, pc 3.90 ms. Added after the gate |

How the fit works. For each run, the measured compute of every rank goes into the cost model as that rank's speed. Only the network constants are then free. They are the least squares solution for the relative error of the time per decode step. The two runs over Wi-Fi weigh as much as the 33 one host runs together.

What the fit says and does not say.

- The residuals are small: median 0.19 percent, largest 6.5 percent. This only says that the network terms, with four free constants, can reproduce the step time when the compute is given. It is not a test of the model.
- Only 2 of the 35 runs cross a real link, and only one of them is a TP group. So `alpha` over Wi-Fi rests on one group of two hosts. The other one is an interleaved pipeline of four stages on gtx and pc.
- `pair_step` is rough. A pair run contributes its mean step time over the whole run, and such a run also has single steps (one had 214 paired and 106 single units). The single runs it is divided by had other prompts and other code revisions. A matched pair of runs would isolate the factor. The planner does not plan pairs, so its choice does not use this constant.
- The fit never tested the compute term of a TP rank, because the measured compute was an input. The backtest found that term wrong (section 7).
- The per host overhead `o_h` of the work prompt is not fitted. Too few runs per host exist, and the Air is in none. The profile measures `step_ms` on the host instead.
- The rate of the Wi-Fi link was not measured in session 10. The fit assumes 30 MB/s. A frame is 3 to 7 kB, so this hardly matters.

### The fit of part 2 (2026-12-03, evening)

Code: `experiments/session12_planner/calibrate2.py`. Output: `nocturne/placement/fit.json` (the file the planner reads) and `experiments/session12_planner/calibration_part2.json`. The part 1 values stay in `calibration.json`.

It reads session 10 part 3 and six calibration runs on the M5, the Air and gtx over Wi-Fi (`experiments/session12_planner/PHASE_A.md`, A5). It reads nothing of session 11 and nothing of phase B.

| constant | part 1 | part 2 |
|---|---|---|
| `alpha` | 0.667 | 0.804 |
| `delta_ms` | 0.532 | 0.450 |
| `hop_rtt` | 0.648 | 0.603 |
| `hop_fixed_ms` | 0.144 | 0.214 |
| `pair_step` | 1.61 | 2.10 |
| `tp_fixed_ms` | 3.46 (two ranks of one run) | 3.87 (seven ranks of three runs, 2.2 to 6.2) |

- `pair_step` of part 1 was a fault. The simulation uses it as the time of a pair step over a single step. Part 1 fitted the ratio of the times per token, which is half of that. Part 2 has one matched pair of runs.
- A factor per host on the compute profile was added in phase A: m5 1.293, air 1.241, gtx 1.076 (`phase_a_scale.py`). It is in a profile file, not in the planner code. Phase B showed that it is not a constant of the host (section 11).

## 7. The backtest in short

The gate was written to `experiments/session12_planner/PREDICTIONS.md` before the first prediction: the rank order of the 16 session 11 configs is right for every pair whose measured ranges do not overlap, and the median absolute error of the rate is under 25 percent.

Result with the model as registered: **failed**. Median error 32.2 percent. 2 of 108 pairs in the wrong order. Nothing was fitted on session 11.

| family | configs | error of the predicted rate |
|---|---|---|
| one rank on the M5 | 1 | -14 percent |
| pipeline, three stages (7B and 1.5B) | 6 | +11 to +25 percent |
| pipeline, six interleaved stages | 4 | +32 to +77 percent |
| hybrid, one stage and a group of two | 2 | +33 to +42 percent |
| TP, a group of three | 3 | +42 to +204 percent |

Which terms are wrong, from the per rank compute and wait of the runs:

1. The compute of a TP rank. The model said share times layer time. In the group of three the ranks compute 324, 351 and 282 ms per step where the shares give 48, 33 and 45 ms. Every all-reduce costs a rank a few milliseconds of its own.
2. The all-reduce of three hosts over Wi-Fi. Measured about 18.8 ms each, modeled 6.6 ms. The fit has no group of three over a real link.
3. Interleaved stages. A hop costs about 9.5 ms where the model says about 5 ms. Each extra stage also adds about 5 ms of compute per step that the hand timing does not have.
4. The compute numbers themselves. The hand timing says 4.8 ms per layer on the M5 and the one rank run needs 4.36. The Air computes 54.7 ms in the three stage pipeline where the hand timing gives 47.

After the gate, `tp_fixed_ms` was added for term 1, fitted on session 10 only. It is a post hoc change and is labeled so everywhere. With it the median error is 19.2 percent, the hybrid rows are at -5 percent, the TP rows at +22 to +121 percent, and the same two pairs are still in the wrong order. The gate outcome stays failed.

Within the 7B model the order pipeline, interleaved pipeline, hybrid, TP at equal K is predicted right by both versions.

After the Codex review the simulation changed (section 4) and the first logits were added to the way back. The same backtest then gives a median error of 32.0 percent for the registered constants and 19.0 percent with `tp_fixed_ms`. The same two pairs are wrong. No prediction moved by more than 3 points. The gate outcome stays failed. The tables are `backtest_gate_review_table.md` and `backtest_review_table.md`.

## 8. Limits

- **TP predictions are optimistic.** See section 7. The planner's rule does not depend on them when a pipeline fits, because a TP group is then never chosen.
- **The rule for TP.** The rule change removed the gain threshold, and the work prompt still spoke of one for TP. We read it as: a TP group only when no pipeline fits on the `n_min` hosts. A hybrid that is predicted faster than every pipeline is listed and not chosen. Ohad confirmed this reading on 2026-12-03.
- **Contention is modeled in two ways.** The simulation scales only a step that finds its host busy. The host term of R(K) holds the factor for every step from K = 2 on, so it is the rate of a host whose stages always overlap. At K = 1 neither applies it. For a factor above 1 the simulated workload rate can lie above R(K) at a small K. A factor below 1 (the M5 measured 0.87) makes a queued step faster than a step alone in the simulation. The planner chooses by the simulation when it has a workload.
- **The cut search keeps a front, not every split.** The dynamic program keeps the splits that no other split beats in held time, decode time and prefill time per further token. The simulated workload rate chooses among them. The rate also depends on queueing between stages, which these three numbers do not hold, so a split outside the front can still be the best one. The tests compare the choice with every split on a few setups, not on all.
- **At most six splits of a layout go to the memory check**, best first, before the margins. With the engine's own bytes in the search a rejection is rare.
- **The byte model of `search.py` is not the engine.** It is used only when no engine is given (the pure tests). It charges a TP rank a whole workspace and the MPS heap for every MPS rank.
- **The all-reduce traffic of a TP group does not queue on a link with the hop frames** in the simulation. A group serves one step at a time, so its own frames do not overlap each other.
- **The profile cache does not see a new GPU** under the same host name and backend. It compares the backend string (`mps`, `cuda`), not a hardware or driver id.
- **A link listener started over ssh can outlive a failed probe** until its own time limit of 60 s. The operator stops the ssh client, not the remote process.
- **A workload is checked against `prefill_max` and the context only when its token counts are exact** (the tokenizer, or a token file). Estimated counts are too rough to refuse a workload on.
- **`--tp-interleave 2` with `--auto`.** The memory check counts the work space of a pair. The rate is planned without pairs, so the prediction of such a run is the prediction of the same layout without them.
- **Data behind the constants.** Part 1: one Wi-Fi TP run of two ranks, no group of three over a real link, one interleaved run. Part 2 added one group of three, one group of two, a three stage and a six stage pipeline and one matched pair, one run each (section 6).
- **No fixed time per stage beyond `step_ms`.** The hand timing has none. A measured profile has `step_ms`, and whether it covers the 5 ms per extra stage seen in session 11 is not tested.
- **Profiles of the Air and gtx exist since part 2** (`experiments/session12_planner/phase_a/`). The part 1 backtest and its table for the session 11 setup used the session 11 hand timing for all three hosts.
- **Profile repeatability.** Two profiles of the 1.5B shape on the M5, 20 minutes apart, gave 1.02 and 0.87 ms per layer with other apps open. In part 2 three profiles per host of the 7B shape spread 8.4 percent (M5), 4.9 (Air) and 3.0 (gtx). The 32B Q4_K_M shape on gtx spread 29 percent.
- **The profile uses random weights.** The time of a layer does not depend on the values for bf16. For quantized blocks the bytes are random with small finite scales. This was run on CPU in the tests and not yet compared with a real quantized run.
- **Options not modeled.** `--prefill-chunk` and `--async-send` have no term. A config with them is predicted as without.
- **Hosts that cannot hold one layer are dropped** before the search. A host that could only hold the embedding or the head is not considered.
- **At most three hosts in a TP group**, and at most 720 pipeline orders per group of hosts (24 for the table only groups).
- **Memory is planned bytes.** The engine planner accepts a plan by bytes. A host can still run out of memory, as the Air did on 32B.
- **The link profile is one probe before the run.** A link that changes during the run is not seen.
- **The output head stays on the last stage.** The planner does not move it to the requester.

- **The profile runs steps back to back.** A host that waits long between its steps computes a step slower than its profile: up to 30 percent on the Air, 10 to 16 percent on the M5, 10 percent on gtx, with one request in flight. With three in flight it is within 9 percent (section 11).
- **One `alpha` for every group size.** An all-reduce of three hosts waits about twice as long as one of two. A group of three is predicted about 29 percent too fast.
- **One `tp_fixed_ms` for every host.** gtx needs less than the median, so a TP rank on gtx is planned at 171 to 186 ms per step and computes 106 to 109.
- **The link probe uses port 50078** (session 14 part 7; it was 50068). It is a run port, so a host that allows only the ports of the run (gtx: 50070 to 50079) takes it, and `--fresh` finishes with such a host. Not yet repeated with gtx itself: nobody is at that home.

## 9. How to run it

```bash
# the table and the chosen placement, nothing runs
~/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp plan --auto --hosts m5,air,gtx --model qwen2.5-7b-bf16 --k 3 --out /tmp/plan

# plan, then run with the chosen placement and --slots K
~/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp.hybrid_run --auto --hosts m5,air,gtx --model qwen2.5-7b-bf16 --k 3 \
  --workload experiments/session11_measure/workload_w1.json --session-dir experiments/session12_planner --run-id MY_RUN --timeline
```

`plan --auto` writes `plan_table.json`, `plan_table.csv`, `plan_table.md` and `placement_auto.yaml`. Exit code 0 when a layout was chosen, 3 when nothing fits, 2 on an error.

`hybrid_run --auto` writes the same files into the run folder, runs with the placement and `--slots K`, and records `prediction`, `profile` and `planner` in `record.json`. If planning fails, the record has the outcome `plan_rejected` and nothing starts. The same holds when the planner lowered K below what `--tp-interleave 2` needs. The run card then has the section "Predicted against measured". A run that did not run the workload of the prediction is compared per token only.

A plan is refused (exit code 2, or `plan_rejected` in a run) when the workload has a prompt longer than `prefill_max` (256 tokens), when a prompt plus the tokens it asks for exceeds the context, or when K is not 1 to 256. The coordinator would refuse the same run. A plan that chooses nothing removes a `placement_auto.yaml` that an earlier plan left in the same folder.

Options, all off by default: `--k`, `--k-max`, `--requester`, `--budget host=GB,...`, `--allow-extra-hosts`, `--reprofile`, `--profiles FILE` and `--links FILE` (numbers from a file in place of a measurement), `--workload-tokens FILE`, `--max-seq-len`.
A run without `--auto` is unchanged, and its record has no planner fields.

The dashboard's New run page calls the same planner (`docs/DASHBOARD.md`). Version 1 of automatic placement stays behind `--placement-v1`.

## 10. Code and tests

```
nocturne/placement/cost.py      the cost model (pure)
nocturne/placement/sim.py       the event simulation of a workload (pure)
nocturne/placement/search.py    candidates, the dynamic program, the rule (pure)
nocturne/placement/table.py     the table as rows, CSV and Markdown (pure)
nocturne/placement/budget.py    the default memory budget of a machine (pure)
nocturne/placement/fit.json     the fitted constants
nocturne/engines/torch_tp/profile.py      the compute benchmark and its cache
nocturne/engines/torch_tp/linkprofile.py  the link probe between two hosts
nocturne/engines/torch_tp/autoplan.py     the glue: profiles, model bytes, the engine's memory check, the files
nocturne/dashboard/planner.py             the page's call of the planner
experiments/session12_planner/            calibrate.py, backtest.py, PREDICTIONS.md, BACKTEST.md, VERIFY.md
tests/placement/test_planner.py           pure tests, run under either Python
tests/bench/test_session12_planner.py     engine side tests, need the engine Python
```

The pure files import no torch and do no I/O. `plan.py` of the engine imports torch, so the memory check runs in the engine Python.

## 11. Part 2: the planner on three machines

Record: `experiments/session12_planner/PHASE_A.md`, `PHASE_B.md`, `PREDICTIONS.md`, `FOR_CHEN.md`. 33 runs of the 7B model and one of 32B Q4_K_M on the M5, the Air and gtx over Wi-Fi, 2026-12-03. The gate and the predictions were registered before the first run.

- **The gate.** B1 (the choice is at least as fast as every other layout run in its case) holds in four of five cases. It fails where the rule and the speed disagree: with room for 18 layers on the M5 the planner takes two hosts at K = 3 (12.9 tokens per second) and three hosts give 17.5. At K = 1 the two hosts win (7.4 against 5.6 to 5.8). B2 (median error under 20 percent) holds: 11.3 percent over 11 configs.
- **Errors by family.** Pipelines of three stages: within 9 percent. Pipelines of two stages: 11 percent too slow at K = 1, 23 to 24 at K = 3. Hybrids: 12 to 26 percent too slow. 32B: 8 percent too fast.
- **The factor per host.** With the profile as measured, without the factor, the median error over the same configs is 9.0 percent: the two stage pipelines are then within 2 percent and the three stage ones 7 to 30 percent too fast. The missing term is the cost of the idle gap between the steps of a host. It is not built.
- **TP.** Chosen only in the case where no pipeline fits, as a group of two. Measured 2.2 tokens per second against 12.4 for the pipeline that the memory limit forbids.
- **32B.** Step 16.58 s measured, 15.38 s predicted. The profile times the quantized block and is within 10 percent of the measured compute per host.
- **The rule stays.** Ohad decided on 2026-12-04 to keep "smallest group first" at every K, knowing that it costs 35 percent at K = 3 in the case above. The planner's table still lists the larger group with its predicted rate, so the cost is visible before a run.

## 12. Modes of a cpu or xpu host (session 13)

A cpu or xpu host can run a rank in more than one way: in the run's dtype or in float32, and with quantized weights chunked or dense (`docs/BACKENDS_TORCH.md` sections 5 and 6). Each way is a mode. A mode changes the time per layer and the bytes per layer, so the planner treats it as part of the host.

- **Profile.** `profile.bench` takes a mode: the weights are built in the compute dtype, dense or as blocks, with the thread count of the peer. Each mode has its own cache file (`profile.shape_key` holds the mode).
- **Which modes.** `autoplan.host_modes`: the run's dtype and float32, and for a quantized model chunked and dense. That is two modes for a safetensors model and four for a GGUF model. float16 is never planned.
- **Order.** `devices.rank_modes`: first the mode that holds the least memory among those within 10 percent of the fastest decode time, then the rest by time.
- **Search.** The search of `nocturne/placement` knows a host by one device string. A mode is passed to it as a token, `cpu+float32+dense`, and split again when the placement is written (`devices.mode_token`, `split_token`). The search code itself is unchanged.
- **Two tries.** `autoplan.search_modes` runs the search with the first mode of every such host, and once more with the mode that holds the least memory. The rule of section 1 comes first: the try that needs fewer hosts wins. Between tries with the same group size the higher predicted rate wins. The summary records the choice under `modes`.
- **Process memory.** The search counts for each rank process what the engine planner counts (`autoplan.process_bytes_of`): the process, and 512 MiB more for a cpu or xpu rank of a GGUF model.
- **Budget.** With `--auto` the budget of a cpu or xpu host is the measured one (`autoplan.measured_budget`, the arithmetic of `docs/BACKENDS_TORCH.md` section 4), unless `--budget` names the host.
- `--no-modes` plans such a host in the run's dtype with chunked weights only, as a host was planned before this session.

Limits.

- The mode is chosen per host before the layouts are searched. A layout where the fast mode fits only with fewer layers than the small mode would hold is found only if one of the two tries finds it.
- The modes were profiled on one cpu host, the Surface (2026-12-06, `docs/BACKENDS_TORCH.md` section 12): bfloat16 dense is the fastest decode mode, float32 is twice as slow for one token, chunked is 27 times slower than dense. With these profiles the search gives that host no layer of 7B (`experiments/session13_igpu_cpu/records/step6_plan.json`).
- A profile written for a float32 chunked mode lacks the keys `compute_dtype`, `resident` and `torch_threads` (`profile.bench` writes them only for dense or for a thread count). The shape key is right, so the cache is not mixed up.
- The fit of section 6 (`fit.json`) was made on mps and cuda hosts. No run with a cpu host has been predicted and then measured.

## 13. The registry (session 14)

Decision of Ohad, 2026-12-09: profile at join, decide at request. When a host joins it runs a fixed test and reports. The planner keeps the numbers of every host and every link. A request is planned at once from those numbers.

**Changed by Ohad on 2026-12-12: a join is cold.** The test when a host joins runs no benchmark. It records what the host is: its operating system, its GPU or CPU, its memory (the total, and what is free at that moment) and its links (round trip and rate to every host that answers). That takes seconds on any host. The benchmarks (the device summary and the profiles) are still there as the fixed test. They run only when the operator asks: `python -m nocturne.registry bench HOST`, or the Benchmark button of the dashboard. Nothing starts them by itself, not the join, not the tracker and not the background of the dashboard.
The reason is the Surface on 2026-12-12: its device summary alone ran for about 16 minutes, past the 15 minute limit of that step, and the join failed with nothing stored but the inventory (`experiments/session14_trust/VERIFY.md` section 22).
What follows for a plan: a host that joined and was never benchmarked has no profile and no device summary, so it falls in the last row of the table in 13.4. The planner measures the one shape the request needs on that host, at the first request, and keeps the result. An estimate of the compute rate from the cold facts alone (memory bandwidth, device kind) is not built.
Sections 2 and 9 describe the planner before this change. That behavior is still there behind `--fresh`.

### 13.1 What is stored, and where

One SQLite file on the coordinator host: `~/.nocturne/registry.sqlite` (`--registry PATH` on every command that reads it). The tracker serves the same file over HTTP (`docs/INTERNET.md` section 3). The tracker host is the M5 for now and the operator of a run sits on it (ADR-010), so the planner opens the file itself.
Schema version 1, in the table `meta`. One table `rows`: `id, t, kind, host, key, source, valid, note, body` (JSON). A write appends a row. Nothing is updated or deleted. A read returns the newest valid row of a `(kind, host, key)`. One write is one transaction. Two processes may write at once (WAL, 10 s busy wait). Code: `nocturne/registry/store.py`, pure Python and `sqlite3`.

| kind | host | key | body |
|---|---|---|---|
| `host` | the host | empty | the inventory: OS, CPU, RAM, GPU, backend, device, torch version, the hardware id, the power state, the hashes of the code it runs |
| `profile` | the host | shape key and mode | the result of `profile.py` (section 2) with the compute code hash, torch, the device and the hardware id it ran on |
| `device` | the host | empty | the device summary: what lets the planner estimate a shape it has never seen (13.4) |
| `link` | the first host | the second host and the path type | round trip, MB/s in that direction, the port, the probe size. One row per direction and path type: `lan`, `mapped`, `reverse`, `relay` |
| `shape` | `catalog` | shape key | the shape itself and the model keys that have it. Every shape here is asked of every host |
| `observation` | the host | shape key and run id | the compute per layer a rank measured in a run with `--timeline` |

A mode is how a cpu or xpu host computes (section 12): `default` is the run's dtype with chunked weights, the others are named `float32+chunked`, `bfloat16+dense`, `float32+dense`. A GPU host has the default mode only.

### 13.2 When a record is written

- **At join (cold, since 2026-12-12).** A LAN host is joined over ssh: `python -m nocturne.registry enroll HOST`. It writes the inventory (`nocturne.net.hostside inventory`), the light probe of the host (`hostprobe --light`: the RAM that is free now, the CPU, the power state) as a `probe` row, and the link to every registered host that answers. An agent host announces its inventory; `enroll HOST --tracker T` then asks its agent for the same light probe (the order `host_probe`) and probes its links. No benchmark runs on either path. `scripts/16_join_apply.py apply` ends with `enroll` (`--no-enroll` skips it). A probe that fails is said and the join goes on.
- **On the operator's word: the fixed test.** `python -m nocturne.registry bench HOST` runs the device summary and the profiles the host owes (`profile.py summary`, `profile.py bench`), over ssh for a LAN host and by the order `fixed_test` for an agent host (`--tracker T`). It measures no link. A tracker started with `--bench-at-join` asks every agent for the fixed test at its announce, as before 2026-12-12; the default is off.
- **In the background.** The dashboard joins a host that is online and has no inventory in the registry, one host at a time, never while a run is active (`docs/DASHBOARD.md`). It starts no benchmark. Every 30 minutes it refreshes the links of the online pairs (`enroll --refresh-links`).
- **At a request.** A link that fails the check of 13.5 is probed and written. A host with no record at all is measured and written. `--fresh` writes what it measured.
- **After a run with `--timeline`.** The measured compute per layer of each rank is written as an observation, only on a machine that already has a registry. The planner does not read observations in this session. Later use: compare a profile with what runs measured, and correct a profile that runs show to be wrong by more than its spread.

**The order and the time of the fixed test.** The device summary runs first, because every estimate rests on it. The profiles follow, the cheapest benchmark first. The cost of a benchmark is taken from the summary just measured: per layer kind, the fixed time of a layer plus its weights times the rate of their stored type. A stored type the summary did not measure (Q5_0 in 0.5B Q4_K_M) takes the rate of the measured type of its own family, plain or quantized, nearest in bits per weight (`enroll.stand_in`). That prices the order only; the profile is measured. A host with no summary, or with no measured type of the family of some stored type, is ordered by the bytes of the benchmark layers instead (`enroll.cheapest_first`). `bench` starts no benchmark after 300 s (`--budget-s`, 0 for no limit). What is left stays owed: an estimate serves it, and a later `bench` measures it. The device summary has no such limit inside one measurement: on a slow CPU host one reference layer of a quantized type can take minutes, and the step is cut by `enroll.py` after 15 minutes with nothing stored (seen on the Surface, 2026-12-12; not fixed, since it needs a change of `profile.py` and so of the compute code hash). The reason is the measured time of the whole catalog on the M5, which is far above the target of 5 minutes (`experiments/session14_trust/VERIFY.md` section 2).

**An observation** is, per rank, the compute time of a decode step over the layers of the rank and its share of the stage (its part of the MLP rows). It is what `decode_ms` of a profile would be if a run were a benchmark. It also holds the fixed time of a step and the work around the all-reduce, so it is not a profile.

### 13.3 When a record is stale

Code: `nocturne/registry/freshness.py`, pure. A profile or a device summary is stale when one of these holds:

1. **The compute code changed.** The record carries a hash of the files that set the time of a layer. It differs from the hash of the same files on the coordinator.
2. **Torch changed.** The torch version in the record differs from the one in the host's newest inventory.
3. **The device changed.** The backend or the hardware id differs from the inventory. The hardware id is the GPU name on CUDA, the chip name on a Mac, the CPU model on a cpu host.
4. **It is older than 30 days.**

A link record is stale after 6 hours. A record written before this session has no compute code hash and is stale by rule 1.
Rules 2 and 3 compare with the inventory, so they see a change when the host announces or is enrolled again. The checks at request time do not ask a host for its torch version.

The compute code hash covers seven files of `nocturne/engines/torch_tp/`:

| file | why it sets the time of a layer |
|---|---|
| `model.py` | the layer itself: attention, the MLP, the KV cache, the all-reduce points |
| `quant.py` | how a quantized weight is expanded and multiplied |
| `shard.py` | which heads and MLP rows a rank holds |
| `config.py` | the sizes the layer is built from |
| `arch.py` | the architecture switches (bias, QK norm) |
| `devices.py` | waiting for the device, the compute dtype and the residency per device kind |
| `profile.py` | the benchmark that produces the number |

A commit that touches none of them leaves every profile fresh. Runs still record the whole engine hash. A test runs the benchmark in a fresh process and fails when the engine files it loaded are not exactly this list (`tests/bench/test_session14_registry.py`).

### 13.4 What the planner does with a record

| the record of a host for the shape | what the planner does | source in the table |
|---|---|---|
| fresh | uses it | `registry` |
| stale | uses it and names the rule. Nothing measures it again by itself: `bench HOST` does | `registry`, stale |
| not a record of this run (13.9) | never reads it, and names it under "not used" | none |
| missing, and the host has a device summary or fresh profiles of other shapes on this device | estimates the shape (below) | `estimated` |
| nothing to estimate from | measures the host now, as `--fresh` does, and writes the result. A profile that `profile.py` answered from its cache file is said as that, with the time of the file | `fresh`, or `cache` |

A shape the registry has not seen joins the catalog before anything is asked, so the next `bench` of a host measures it and an agent can be asked for it.
Nothing blocks a request except the checks of 13.5 and a host with no usable record under `--no-checks` (13.5).

**The estimate.** Code: `nocturne/registry/estimate.py`, pure. The decode time of a layer is close to memory bound. So it is the number of weights of each stored type times a rate for that type, plus a fixed time per layer. The device summary measures both on two reference layers per stored type, with the engine's own layer code. Where the host has profiles of other shapes, the estimate is scaled by the median of measured over estimated on those shapes. A host with profiles and no device summary gets its rates from the profiles alone. The check: each shape of the host in turn is estimated from the others (leave one out). The gate: the median absolute error of `decode_ms` is 15 percent or less, over three estimates or more. Fewer than three are not a check. The gate is taken per family of shapes: unquantized (every layer kind stored as bf16 or f16) and quantized (some kind stored quantized). An estimate of a shape is trusted by the check of the shapes of its own family. The reason is measured: on the M5 the eight quantized shapes are estimated within 3 percent, and the three unquantized ones are off by 10, 38 and 56 percent, while the median over all eleven is 0.5 percent. One gate per host would hide that. The numbers are in `experiments/session14_trust/VERIFY.md` section 3; `python -m nocturne.registry check` prints them for the registry at hand. A plan that uses an estimate says so. When the gate is not met for the host and the family of the shape, it says "estimated, low confidence". An estimate is never stored as a profile.

**Links.** The registry holds a link per pair and path type. The planner takes the link of the path the run will take: the LAN link for two hosts in one home, else the first direct path in ladder order that was measured (`mapped`, then `reverse`), else the relay link. Only the steps that are on for the run count (`--paths`; a run without `--tracker` has the LAN step alone). The table names the path of every pair, in the lines under "Where the numbers come from".

- **One path per pair.** A link of a run is one connection. So the pair takes the first path of the ladder that is usable in both directions. A pair with no such path keeps, per direction, its first usable path, and the table prints each direction on its own line.
- **In one home.** The ladder of a run tries the LAN step only for two hosts in one home. The planner applies the same rule: a host of `peers.yaml` that is not behind an agent is on the LAN of the tracker, and a host behind an agent is in the home its announcement was seen from (`ladder.net_id` of the inventory). A LAN link record of a pair that is not in one home now is not read, and the line says so.
- **A probe that failed.** A probe that gives no link on a path writes a row `{"failed": why}` for that path. The older link of that path is then no longer read, in this plan and in later ones, until a probe gives a link again. A pair counts as probed only when a link was written.

**Hosts behind an agent.** `plan --auto --tracker HOST:PORT` and `hybrid_run --auto --tracker HOST:PORT` read their profiles and links from the registry as for a LAN host. The `--profiles` and `--links` files of session 14 part 0 are no longer needed. `--fresh` measures over ssh, so it refuses a host behind an agent unless both files are given. With `--no-checks` and no tracker, a host known only to the registry gets its entry from its inventory there.

### 13.5 What still runs at request time

Only cheap checks, in parallel over the hosts, with a target of 3 s for four hosts. Code: `nocturne/registry/checks.py` (pure rules) and `nocturne/engines/torch_tp/regplan.py` (`request_checks`, the I/O).

- **Reachable now.** One light host probe per host, over ssh or through the agent's order. A host that does not answer in time is left out, and the plan says so. The requester is this machine.
- **The memory budget now.** A cpu or xpu host: its free RAM by the rule of `docs/BACKENDS_TORCH.md` section 4. A GPU host: the budget of its entry, as before. A budget is never read from the registry. It moves by gigabytes in minutes.
- **Power.** A host on battery is planned. The plan says so, and the run record marks the run not valid, as before.
- **One round trip per pair.** A single small frame, for the pairs of LAN hosts, each pair on its own port of 50070 to 50078. A pair whose round trip moved by more than 50 percent from the registry, or whose record is older than 6 hours or missing, is probed with 2 MiB and written before planning. A pair with a host behind an agent has no round trip check: it is probed again by the age of its record alone, on the steps `lan` and `relay` only, so no router is asked.

`--no-checks` plans from the registry alone and measures nothing. It is for hosts that are off and for a backtest. A host with no usable record and nothing to estimate from ends the plan, with the host and the shape named. `--fresh` profiles and probes now, as before this session, and writes what it measured. `--profiles FILE` and `--links FILE` win over both, and they are held to the rules of 13.9: an entry measured on another device kind, for another shape, on another machine or with another thread count is refused, and so is a link on a path the run may not take. A hand entry and a link with no path are used and labeled as such. Every plan, also one from two files, carries its sources.

### 13.6 What the tracker serves and what an agent posts

The tracker reads and writes the same file (`docs/INTERNET.md` section 3). An agent posts the profile and the device summary of its own host with its worker key (`POST /api/registry/profile`, `/api/registry/device`). Its inventory arrives with the announcement. Links are written from the tracker host only. Anyone may read: `GET /api/registry/profiles`, `/links`, `/host/NAME`, `/history/NAME`, `/state`.
At an announcement the tracker lists what the host lacks: every shape of the catalog and every mode of the host with no fresh record, and the device summary. The agent runs them and posts each as it ends.

### 13.7 Commands

```bash
# the shapes of the models in peers.yaml, into the registry (engine Python: it reads the model files)
~/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp.autoplan catalog
# the old caches, once
.venv/bin/python -m nocturne.registry import-cache
# the join of a host: inventory, free memory, links to the hosts that answer. No benchmark. A host behind an agent: add --tracker HOST:PORT
~/dev/nocturne-torch/bin/python -m nocturne.registry enroll air
# the fixed test, when the operator wants it: device summary and profiles (no new one after 300 s)
~/dev/nocturne-torch/bin/python -m nocturne.registry bench air
# the same with the whole catalog, however long it takes
~/dev/nocturne-torch/bin/python -m nocturne.registry bench air --budget-s 0
# a name that moved to another machine: free it, or enroll the new machine under it on purpose
.venv/bin/python -m nocturne.registry release air
~/dev/nocturne-torch/bin/python -m nocturne.registry enroll air --new-machine
# what the registry holds, and the leave one out check of the estimate per host
.venv/bin/python -m nocturne.registry state
.venv/bin/python -m nocturne.registry check
# a plan from the registry; hosts that are off: add --no-checks; as before session 14: add --fresh
~/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp plan --auto --hosts m5,air,gtx --model qwen2.5-7b-bf16 --k 3
```

The link probe of `enroll` and of the checks listens on the far host's own address of `peers.yaml`, port 50078 (the round trips: 50070 to 50078), for one connection and without authentication. Security is deferred by ADR-009.

### 13.8 Limits

- The registry trusts what a host posts. A host can post a false profile for its own name (ADR-009).
- A stale record is used. The table says so, and the choice rests on an old number until the operator runs `bench` on the host.
- A host that only joined has no compute number. Its first plan for a shape waits for one benchmark of that shape on the host: seconds on a GPU host, minutes on a slow CPU host. With `--no-checks` nothing is measured and such a plan ends with an error. That error still names `enroll`; the command it means is now `bench` (the text is in an engine file, which this change did not touch).
- The free memory of the join is a note for the operator. A plan reads the memory again at request time.
- The thread count of a cpu host is part of its profile and not of the registry key. A record with another thread count than the run uses is not read (13.9), and the host owes a new one.
- A record from before the review of part 1 lacks some identity fields (the thread count, on older ones the machine or the shape key). It is read, and the table says what could not be compared.
- The round trip check uses the run ports 50070 to 50078. A firewall that drops them makes the round trip fail; the age of the link record then decides alone.
- A new shape is added to the catalog, so every host profiles it later, not only the hosts of the chosen group.
- The prefill time of an estimate is weaker than its decode time. It is not gated (`VERIFY.md` section 3).
- Between hosts, only the M5 loopback was run in part 1. The checks over ssh and through an agent are tested with stand-ins (`experiments/session14_trust/VERIFY.md`).

### 13.9 A record of this run: the identity rule (the review of part 1)

Stale and wrong are two things. A stale record is a record of this host and this run that is old, or was measured with other code. A wrong record was measured for something else. Code: `freshness.identity`, pure.

| the record | what happens |
|---|---|
| was measured on another device kind than the run uses on the host (a `cpu` record, the run on `cuda`) | not read |
| carries another shape key than the shape and mode it is filed under | not read |
| was measured on another machine than the inventory of the host names | not read |
| was measured with another thread count than the run uses (cpu) | not read |
| does not say one of these, or the inventory does not | read, and the table says "not verified" with the field |

- **The device of a run** is the device of the host's entry in `peers.yaml`, else the device the inventory found. The fixed test benchmarks on that device, with the `threads` of the entry. The inventory lists every device kind torch can use on the host, so a cpu record of a GPU host is not "the device changed".
- **The thread count of a run** on a cpu host is `threads` of its entry, else the count torch starts with there (the inventory). Every benchmark records the count it ran with.
- **The estimate** rests only on records that pass this rule and break no stale rule: the profiles of other shapes, the leave one out check, and the device summary. A record that was left out is named with its reason. With nothing left the host is measured, or the plan ends under `--no-checks`.
- **Modes of a cpu or xpu host.** A stale record of another mode does not compete with a fresh record of the default mode. When the default is stale too, every mode competes. The source line of the host is the record of the mode the search chose, with its own age and stale rules.
- **The clock of a host.** A record whose own time is later than the time of its row is cut to the row time. A time more than 5 minutes ahead of the clock that wrote the row, or a time that is not a number, makes the record stale.
- **One name, one machine.** A name belongs to the machine whose inventory holds it, whichever way it enrolled. A LAN enroll, an agent announcement or a posted profile from another machine under the same name is refused (the tracker answers 409 before it gives the name a key). `python -m nocturne.registry release NAME` frees the name, `enroll NAME --new-machine` takes it on purpose, and a host that leaves through the tracker frees its name.

### 13.10 The faults fixed in part 7 (2026-12-19)

Found while the operator sat at another home than the tracker (`experiments/session14_trust/VERIFY_DASHBOARD.md`, section D1b).

- **The home rule.** Two hosts share a home when the tracker saw them at one public address. A host of `peers.yaml` is in the operator's home, and the operator is where the tracker sees it now (`/api/whoami`). An ssh host counts only when its address is on a network this machine is on now. The rule is one pure function, `placement/paths.homes`, used by the planner and by the dashboard. Before, every host of `peers.yaml` was put in the tracker's home, so a pair from two homes was planned as a LAN pair.
- **The light probe limit.** A probe has 8 s (`registry/checks.py`, `PROBE_LIMIT_S`). It was 3 s, and a WSL2 host answers in 3.5 to 4.2 s. A good answer of a far host is kept for 60 s and the host is not asked again. The plan notes say which decided: the answer and the limit, a kept answer and its age, or no answer and no kept one.
- **A profile that contradicts itself.** `freshness.contradictions` compares the one layer time of a kind with its slope and with the time of the same step alone. A profile that fails is written as not valid with the reason and is never read; the fixed test owes that shape again. Six rows of gtx fail it (the 8 GB card timed layers while memory moved). gtx needs a new benchmark.
- **The link probe port** of `--fresh` is 50078, a run port (section 8).

### 13.11 The tracker's registry on another machine: the mirror (part 7)

Since ADR-011 the agents and the link prober write the registry of the tracker's machine, and the planner runs on the operator's machine. The tracker's registry is the one source. The operator keeps a copy.

- `nocturne/registry/mirror.py`, class `Mirror`: the interface of the local store over a local SQLite file, `~/.nocturne/registry_of_tracker_<12 hex>.sqlite`. The 12 hex digits are a hash of the tracker's address, so the file name holds no address.
- A read first pulls the rows the copy does not hold, at most once in 2 s, through the GET routes of section 13.6. It reads the hosts the tracker lists, the hosts the copy already holds, and the hosts the caller asks for. After a tracker that did not answer it waits 30 s and reads the copy as it is.
- The copy keeps the tracker's order of rows. The tracker picks the newest row of a key by its order of arrival (the row id), and the copy inserts what it reads in that order. The time a row carries decides nothing.
- The copy notes which of its rows is which row of the tracker (table `remote`). The rows of a host are read in pages (`before=<row id>`) back to the last row the copy read.
- Another registry at the same address is seen in two ways. The tracker names a generation, a random value written when a registry file is created, and the copy compares it. And the last row the copy read of a host must still be there, with the same content. When either fails, every row read from the tracker is dropped and the registry is read again. Rows written only on this machine stay.
- A profile, a device summary or a link written here goes to the tracker too, with the operator key. Until the tracker takes it, the row waits (table `waiting`): it is the newest of its key here, it is sent again before every later read (after a failure not before 30 s, unless the read was asked for by name), and it is counted as not sent. `upload` counts a record as sent only when the tracker took it, and a plan in the dashboard says how many were not taken and why.
- `open_registry` gives the plain local file on the tracker host and the copy on any other machine. `plan --auto` and `hybrid_run --auto` open the registry through it, and a run writes its observation there.

```bash
python -m nocturne.registry mirror --tracker HOST:PORT                  # pull, and say what the copy holds
python -m nocturne.registry mirror --tracker HOST:PORT --upload m5      # also send the profiles of a local host to the tracker
```

Limits. The tracker has no route that takes the inventory of an ssh host of the operator, a request probe, a run observation or a shape. Those rows stay in the copy. A tracker that runs the code from before the review of part 7 gives the newest 500 rows of a host, no page before them and no generation. Against it a host with more rows is listed as cut: the log and the plan name it, and it is read whole again at every pull until the tracker pages. The copy holds the addresses the tracker saw: it is private, as the registry is, and its file is readable by its owner alone (mode 0600). A row sent up is pulled back once, so the copy holds it twice; both are the same row. A copy file written by the older code holds rows with no note of their origin: they count as rows of this machine, and the tracker's rows, read again after them, win.

## 14. The share factor (session 14, B6)

Question: a rank of a TP group holds a share of every layer. Does half a layer cost half the time?

**What is measured.** `python -m nocturne.engines.torch_tp.profile bench --share 1,0.5,0.33` builds one layer per kind with a slice of its heads and of its MLP rows, as `shard.py` cuts them for a rank. The slice is rounded to whole heads and to whole blocks of a quantized type, and never to less than one unit. The decode step runs with a local all-reduce: sync the device, copy the partial to the host, add, copy back. That is the work a rank does around its own share, without a peer and without a link. With `plain` the same slice also runs with no all-reduce at all.

**The factor.** `factor = decode_ms(share) / (weights_share * decode_ms(1))`. A factor of 1.0 means the time follows the share. Above 1.0, a rank costs more than its share of the layer.

**Where it is stored.** The device summary of every host carries the factor per stored type at shares 0.5 and 0.33 (`types[...]["shares"]`, on the reference layers of hidden size 2560). `estimate.share_factor(summary, qtype, share)` reads it.

**What the M5 says** (2026-12-09, torch 2.14.1, mps; the full tables are in `experiments/session14_trust/VERIFY.md`):

| layer | share 1 | share 0.5 | share 0.33 | factor at 0.5 | factor at 0.33 |
|---|---|---|---|---|---|
| reference BF16, with the all-reduce work | 3.35 ms | 2.25 ms | 2.02 ms | 1.34 | 1.81 |
| reference BF16, matrix products only | 2.24 ms | 1.21 ms | 0.83 ms | 1.08 | 1.11 |
| reference Q4_K | 69.2 ms | 35.9 ms | 23.7 ms | 1.02 | 1.05 |
| reference Q8_0 | 33.4 ms | 17.3 ms | 12.2 ms | 1.04 | 1.09 |
| 1.5B bf16, with the all-reduce work | 2.10 ms | 1.62 ms | 1.50 ms | 1.54 | 2.15 |
| 7B bf16, with the all-reduce work | 5.15 ms | 3.16 ms | 2.58 ms | 1.23 | 1.51 |

**Reading.** Half a quantized layer costs half, within 2 to 5 percent. The matrix products of a bf16 layer also follow the share, within about 10 percent. Half a bf16 layer on MPS costs far more than half once the rank's own all-reduce work is counted: about 1.1 ms per layer of sync and copies that does not shrink with the share. The smaller the layer, the larger the factor.

**What it does not change.** The cost model of section 3 is not changed. It still takes the time of a rank as its share of the layer time plus the fitted `tp_fixed_ms`. The share factor is a measured input for a later change, and one more reason the TP rows of section 7 are predicted too fast.
