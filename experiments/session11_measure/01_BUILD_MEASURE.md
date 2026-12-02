# Session 11, part 1 of 2: one measurement for every run

Work prompt for Claude Code. Written 2026-12-02 by Claude (Cowork) with Ohad. Run it on the M5 inside the `nocturne` repo.
Part 1 builds and verifies on the M5 (loopback). No experiment rows. Part 2 (`02_EXPERIMENTS.md`) runs them on three machines.

## 0. Goal

Every run of our engine gives the same files and the same page, so any two runs can be compared and repeated runs can be averaged:
1. Per device: how long it computed, copied, sent, waited on the network, waited on a peer, and was idle. The parts add up to the wall time exactly.
2. Per link: bytes, frames, time in flight, and the link speed measured just before the run.
3. Aligned clocks with their bound shown on the page.
4. The time line split into phases: setup (connect, clock sync, manifest, weight shipping, load, warm-up), prefill and decode per request, teardown.
5. A tool that takes repeated runs of several configurations and gives mean, spread and a side by side comparison page on one time scale.

Chen's chart rules (2026-12-01) are requirements: one color means one thing on every device, stacked panels share the time scale, the title names the split (PP, PP with interleaved stages, TP, hybrid).

## 1. Read first

`README.md` of this folder. `docs/MEASUREMENT.md`, `docs/ENGINE_DESIGN.md` (sections on bring up, shipping, overlap), `nocturne/engines/torch_tp/`: `recorder.py`, `timeline.py`, `timeline_page.html`, `hybrid_run.py`, `coordinate.py`, `shipping.py`, `clock.py`. `experiments/session10_cuda_pair/VERIFY.md`, `VERIFY_overlap.md`. `experiments/session10_cuda_pair/deck_2026-11-30/figs.py` (how the 1.12 charts were made).

Rules: English, short sentences, no em dash or en dash in Markdown. No Hebrew in code or command blocks. T1: time is background for correctness; here it is the object of the study, so report it with its bounds. Never bind `0.0.0.0`. Do not install or upgrade torch. New dependency only `matplotlib` if the venv lacks it, after asking Ohad. Every new flag is off by default and leaves tokens, frames and bytes of the inference unchanged.

## 2. Build

### M1. Phase spans

Record setup and teardown as spans, on the raw monotonic clock of the process that does the work, converted to the coordinator clock like every other span.
- Coordinator: `connect`, `clock_sync` (start and end), `link_probe` (M3), `manifest`, `ship` per rank (bytes, slices, cached or sent), `warmup`, `inference` (first counted prefill start to last counted token), `teardown`.
- Rank: `receive_slices`, `load` (to the device), `ready`.
- Request: `prefill` and `decode` intervals per request, from the step spans that already carry the request and the step.
- Written with `--timeline` only. `record.json` gets a `phases` block with start, end and duration of each.

### M2. Device state partition

New function in `timeline.py`. For each device (the union of its ranks) and for the inference window, every instant gets exactly one state, by priority:

| state | rule | Chen's group |
|---|---|---|
| `compute` | inside a `compute` span of any rank on the device | compute |
| `transfer` | inside `host_copy`, `send`, `tx_send` or `tx_wait`, and not compute | communication |
| `net_wait` | inside a wait span, and the frame it waits for is already in flight (after the sender's send start) | communication |
| `peer_wait` | inside a wait span, before the sender started to send (the peer is still computing): a bubble | idle |
| `idle` | no span: no request in work, or coordinator Python (`other`) | idle |

- The five parts sum to the window. A test checks this to 1 microsecond on synthetic and real runs.
- Also report `hidden_comm`: transfer or in flight time of the device's own frames that falls inside its compute. That is the time the overlap options hide.
- Per phase: the same partition for the prefill steps and for the decode steps, by the step tag of each span.
- Compute utilization = `compute` / window. This is the number for "PP keeps the devices busier than TP".
- The rule that splits `net_wait` from `peer_wait` uses two clocks. Carry the alignment bound of that pair and report how much time lies within one bound of the split point.

### M3. Link probe

`--link-probe` (off by default). After the links are up and before shipping, on every data link and in both directions: 16 small frames for round trip (min and median), then a bulk transfer (default 8 MiB, `--link-probe-mib`) for MB/s. On the engine's own sockets. Recorded in `record.json` `link_probe`. Shown on the page. This labels the network of each run by measurement, not by name.

### M4. Warm-up and workload

- `--warmup N`: N short requests before the counted ones. Recorded, marked `warmup`, excluded from every summary.
- `--workload FILE`: a JSON file with the prompt set, tokens per prompt, fixed tokens and the warm-up prompt. It replaces `--subset`, `--tokens`, `--long`, `--fixed` when given. Its sha256 goes into the record. Write `experiments/session11_measure/workload_w1.json`: the 8 eval prompts with 32 tokens and the 3 long prompts of 96 tokens with 64 fixed tokens (the `l3` set of session 10 part 3), one warm-up prompt.
- `--cache-dir` already exists. Document how to make a cold run: a fresh path per run, deleted afterwards. Add `--cold-cache` that does exactly this on every rank and records it.

### M5. Config block

`record.json` gets `config`: model sha256, split kind (`pp`, `pp_interleaved`, `tp`, `hybrid`, `single`, derived from the placement), hosts and devices in stage order, layers per rank, options (slots, chunk, interleave, async), workload sha, cold or warm cache, network label given by the operator (`--network wifi`), link probe summary, git SHA. The report tool groups by this block and refuses to average runs whose model, workload or split differ.

### M6. Run card

`python -m nocturne.engines.torch_tp.card <run_dir>` writes `run_card.html` (self contained, no network) and PNG files for slides. Fixed layout, same for every run:
1. Header: model, split kind in words, hosts, options, workload, network, link probe numbers, clock bound per rank, git SHA, run id.
2. Whole run: phase bands (setup, each request's prefill and decode, teardown) over one time axis.
3. Zoom on the prefill of one request, and zoom on 5 decode steps in the middle. All device rows on the same scale.
4. Partition table per device, inference window and per phase, in ms and percent. A stacked bar per device in Chen's three groups.
5. Links: bytes, frames, time in flight, MB/s while in flight, probe MB/s.
6. Clocks: offsets at start and end, drift, bound, OS level gap.

One palette module (`palette.py`) used by the card, the report and the dashboard. State colors are fixed. The peer is shown by a label or a hatch, never by changing the state color. Every axis has a title with units. Old run folders without phase spans still render; missing parts say "not recorded".

### M7. Report across runs

`python -m nocturne.engines.torch_tp.report --config NAME=RUN_GLOB [--config ...] [--baseline NAME] --out DIR`
- Per config: n, mean, standard deviation, min, max of: system tokens per second, ms per decode step (pooled), prefill ms per prompt token, utilization and the five states per device (window, prefill, decode), hidden communication, bytes per decode step and per run per link, shipped bytes and ship time, load time, link probe numbers, clock bound.
- `report.json`, `report.csv`, `compare.html`, PNG files.
- `compare.html`: one row per config with the representative run (median tokens per second) on one shared time scale, the stacked state bars per device, a totals column (compute, communication, idle), and the table of means with spread.
- Change rule, written on the page: a difference counts only when the min to max ranges of the two configs do not overlap. Otherwise "no clear change".

### M8. Dashboard

Small: the run page links the run card; the runs list can tick several runs and open the comparison page. No new server features beyond that.

### M9. Records

- `docs/MEASUREMENT.md`: new sections for phases, the partition, the link probe, the card and the report, with limits.
- `experiments/RESULTS.md`: a correction note for the chart shown on 2026-12-01. What it showed (overlap options off against on, single runs, the run ids from `figs.py`), what it was said to show (weights resent or not), and that part 2 measures shipping and overlap separately.
- `docs/CURRENT_CONTEXT.md`: two lines.

## 3. Verify

1. Unit tests for M1 to M7, including synthetic time lines with known partitions (pure PP bubble, TP lockstep, async send hidden under compute, two ranks on one device).
2. Rebuild the card for existing runs: `K2_m5coord_gtx_air_pp3_7b_q8_r1`, `OVc3_gtx_pp4_off_l3_r1`, `OVc3_gtx_pp4_s3_async_l3_r1`, `OVc_pair_tp2_off_r1`, `OVc_pair_tp2_pair_r1`. Partition sums exact. Compare the new busy share with the stored one and explain any difference.
3. On the M5 loopback, 1.5B Q8_0, placements `S10_q8_15b_pp3.yaml` and `S10_q8_15b_tp3.yaml`: each new flag on and off, tokens and inference frames identical. Measure the cost of the phase spans and the probe; it must sit outside the inference window.
4. The report tool on 3 repeats of each of the two loopback placements. `compare.html` opens and its numbers match `report.csv`.
5. Mutations as in session 10 (`experiments/session10_cuda_pair/mutate.py`): at least the partition priority, the in flight split, the phase window, the warm-up exclusion and the grouping guard.
6. Fresh subagent review, fix, then a review request for Codex in `REVIEW_REQUEST_CODEX.md`.

Write `VERIFY.md` in this folder. Gate: tests pass, partition exact on every run, tokens identical with the flags, mutations caught, no open high finding.

## 4. Do not

Change the compute path. Change old run folders (cards for old runs go into a new folder `experiments/session11_measure/rebuilt/`). Bind `0.0.0.0`. Install torch. Leave processes running.

Final message under 25 lines: what was built, the gate table, what the rebuilt 1.12 runs show under the new partition, anything part 2 must know.
