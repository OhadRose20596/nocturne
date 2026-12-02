# Session 11, part 2 of 2: shipping, overlap, and PP against TP on three machines

Work prompt for Claude Code. Written 2026-12-02 by Claude (Cowork) with Ohad. Run it on the M5 after part 1 passed its gate and its review findings are closed.
Hosts: the M5 (operator, coordinator, rank), the Air, gtx. Home Wi-Fi. Ohad has done the human steps in `README.md`.

## 0. Read first

`README.md`, `01_BUILD_MEASURE.md`, `VERIFY.md` and the reviews of this folder. `docs/MEASUREMENT.md`. The session 8 and engine GGUF part 2 sections of `experiments/RESULTS.md` (three machines on Wi-Fi). `experiments/session10_cuda_pair/VERIFY_overlap.md`.

## 1. Questions

| id | question |
|---|---|
| E1 | What does weight shipping cost, and does a warm cache remove it? Is the inference itself the same with a cold and a warm cache? |
| E2 | On a contiguous pipeline, how much do requests in flight, chunked prefill and background sends raise the compute utilization of each device and the system tokens per second? |
| E3 | Do interleaved pipeline stages (each host holds two stages) add anything over E2 on three machines over Wi-Fi? |
| E4 | TP over the three: how much of each device's time is compute, and how much do interleaved requests and background sends recover? |
| E5 | Hybrid with the smallest TP: PP where it fits, one stage split TP over two hosts. Where does it fall between PP and TP? |
| E6 | Best PP against best TP, with the single machine as reference: Chen's chart and totals |

## 2. Model, budgets, placements

Model: Qwen2.5 7B Instruct bf16, the file used by the B1t runs, shipped as slices. Check first that shipping supports it and that one decode step on the M5 alone takes under 300 ms. If either fails, use Qwen2.5 1.5B bf16 (the session 10 runs) and say why.

Host budgets: set `host_budget_gb` so that no single host and no pair can hold the model. The planner must need all three. This stands for the case we care about (a model larger than any machine) and follows the rule of 2026-12-01: the smallest group that suffices, here three.

Placements, in `experiments/session11_measure/placements/`, each checked with the planner (`--plan-only`):

| id | split | layout |
|---|---|---|
| S1 | single | one rank on the M5, no budget (reference tokens and the one machine utilization) |
| P3 | PP | m5 (embed) then gtx then air. Layers per host from a short per layer timing on each device, so the three stage times are about equal. Write the timing and the choice in `placements/README.md` |
| P6 | PP interleaved | the same layers per host as P3, cut into two stages per host: m5, gtx, air, m5, gtx, air |
| T3 | TP | all layers split over the three ranks, uneven if the planner allows it, by the same speed ratio |
| H2 | hybrid | stage 0 on the m5, stage 1 one TP group of air and gtx |

## 3. Phase A: machines

A1. Same git SHA on all three, engine hash equal. Torch versions recorded.
A2. Join check on the Air and gtx (`15_join.sh` check mode). Addresses in `~/.nocturne/peers.yaml` current.
A3. Clocks: `scripts/17_timesync.sh` on every host. Ask Ohad before `--set`. Record.
A4. Unit tests: the new test files of part 1 on the Air (MPS) and on gtx (`NOCTURNE_TEST_DEVICE=cuda`).
A5. One check run: P3 on 1.5B with every new flag on (`--timeline --link-probe --warmup 1 --workload workload_w1.json --network wifi`). Card renders, partition exact, probe numbers present. Not a result row. Its prefill frames from and to gtx exceed the Linux inline limit (212992 bytes), so this is the first real run of the helper thread path on Linux: check that gtx shows `tx_send` spans, every link is matched, and tokens equal the same run on the M5 loopback. Stop if not.

## 4. Phase B: runs

Every run: `--timeline --link-probe --warmup 1 --workload experiments/session11_measure/workload_w1.json --network wifi --ship-weights`, coordinator on the M5. Three repeats per config.
Run in rounds: round 1 runs every config once, then round 2, then round 3. This spreads the drift of the Wi-Fi over all configs. Check the clocks (A3, measure only) at the start of each round. If a round's link probe differs from round 1 by more than a factor of two, write it down and keep going.
Before the first round, fill `PREDICTIONS.md` (section 6). Stop at the first failing config, one diagnosed retry.

| exp | config ids | placement | options | repeats |
|---|---|---|---|---|
| E1 | `E1_cold`, `E1_warm` | P3 | off; `--cold-cache` for cold | 3 cold, 3 warm (warm after a cold run filled the cache) |
| E2 | `P3_off`, `P3_s2`, `P3_s3`, `P3_all` | P3 | off; slots 2; slots 3; slots 3, chunk 16, async send | 3 each |
| E3 | `P6_off`, `P6_s2`, `P6_s3`, `P6_all` | P6 | same four | 3 each |
| E4 | `T3_off`, `T3_pair`, `T3_pair_async` | T3 | off; slots 2 with interleave 2; the same with async send | 3 each |
| E5 | `H2_off`, `H2_best` | H2 | off; the best option set of E2 | 3 each |
| ref | `S1_off` | S1 | off | 3 |

`E1_warm` and `P3_off` are the same setting. Keep both ids; they measure on different rounds.
Correctness per run: the S1 tokens are the reference (7 of 8 eval prompts identical, report the long prompt divergence). Options against the options off run of the same placement follow the rules of session 10 part 3 (exact, except chunked prefill, which is reported). Frame formula holds.
If the total time estimate after round 1 exceeds 6 hours for three rounds, drop `H2_best` first, then `P6_s2`. Say so.

## 5. Phase C: reports and charts

Run the report tool (part 1, M7) into `experiments/session11_measure/reports/`:

| report | configs | baseline |
|---|---|---|
| `E1_shipping` | `E1_cold`, `E1_warm` | `E1_warm` |
| `E2_pp_overlap` | `P3_*` | `P3_off` |
| `E3_pp_interleaved` | `P3_*`, `P6_*` | `P3_off` |
| `E4_tp` | `T3_*` | `T3_off` |
| `E5_hybrid` | `H2_*`, `P3_off`, `T3_off` | `P3_off` |
| `E6_pp_vs_tp` | `S1_off`, best PP, best TP, `P3_off`, `T3_off` | `S1_off` |

Best PP and best TP: the config with the highest mean system tokens per second within its family; a tie under the change rule goes to the lower mean device seconds per token. Rule fixed now, before the runs. (Changed 2026-12-02 before any run: with `--async-send` on a Mac the compute span is the time of the compute thread, not device time, `VERIFY.md` section 9, so compute share and compute seconds per token of the Air and the M5 are not comparable between a config with that option and one without it. Device seconds per token and tokens per second do not depend on the spans. In every table, mark the compute numbers of Mac devices in async configs as "thread time".)
For E1, also a small chart: per rank shipped bytes and time, cold against warm, and the inference metrics side by side. It answers Chen's question directly: was the model sent again or not.
For E6, `compare.html` and one PNG for Chen: per device rows on one time scale for best PP and best TP (5 decode steps), with the totals of compute, communication and idle per device next to them.

## 6. Predictions to write before round 1 (edit only to add, never after the runs)

1. E1: warm runs ship 0 bytes. Cold shipping sends to all ranks at once from the M5, so the probe of one link is an upper bound: ship time per rank is at least shard bytes divided by the probe MB/s of its link, and the sum of all shards divided by the whole ship time is at most the M5's best single link probe. Inference metrics: no clear change between cold and warm. (Changed 2026-12-02 before any run, after `VERIFY.md` section 7 item 9.)
2. E2: `P3_off` gives each device a compute utilization near its stage time over the sum of stage times, about a third. `P3_s3` raises it by 2 to 3 times unless the network wait grows. System tokens per second rises by about the same factor.
3. E3: at the same option set, P6 shows no clear change against P3, or a loss: twice the hops per token over Wi-Fi.
4. E4: `T3_off` compute utilization under 20 percent on every device, the rest mostly wait (one segment where the split rule of part 1b says the two waits are not separable). Bytes per decode step about 100 times those of P3. Interleave 2 raises utilization by less than 2 times. Async send helps on gtx more than on the Macs.
5. E5: between P3 and T3 on every number.
6. E6: best PP compute utilization above best TP on every device. Best PP system tokens per second above best TP. S1 above both in tokens per second, as one machine needs no network.
7. Added 2026-12-02 before any run (part 1b metrics): best PP has fewer device seconds per token than best TP, and a higher `efficiency_vs_single`. Both below 1 against S1.

## 7. Records and push

- `experiments/RESULTS.md`: section "Session 11: one measurement, three machines", one table per experiment with mean and spread, the predictions with their outcome, the run ids.
- `experiments/session11_measure/FOR_CHEN.md`: one page, English, no internal ids in the text. What was measured, how the clocks are aligned and how well, the E1 answer, the E6 chart and totals, what the overlap options and interleaved stages did, open limits.
- `docs/CURRENT_CONTEXT.md` two lines. Private shared log entry. Small commits, push, same SHA on the Air and gtx.

Final message under 25 lines: per experiment the result against its prediction, the best PP and best TP, the E1 answer in one line, run time used, anything Ohad must do.

## 8. Do not

Change engine code (report bugs; fix them in a separate approved step). Bind `0.0.0.0`. Use hotspot addresses. Install or upgrade torch. Edit old run folders. Commit model files. Leave processes or cold cache folders behind.
