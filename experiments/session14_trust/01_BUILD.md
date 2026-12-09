# Session 14, part 1 of 2: build

Work prompt for Claude Code. Written 2026-12-09 by Claude (Cowork) with Ohad. Run it on the M5 inside the `nocturne` repo.
Part 1 changes code and docs and runs on the M5 alone (loopback). No run between machines in this part.

## 0. Read first

`README.md` of this folder (the why, Chen's points, the defaults). `docs/CURRENT_CONTEXT.md`. `docs/PLANNER.md` (all of it, section 2 is the profile and the link probe that this session moves to join time). `docs/MEASUREMENT.md` sections 3, 3.1, 5, 10 and 13. `docs/JOIN.md`. `docs/DASHBOARD.md`. Code: `nocturne/engines/torch_tp/{profile.py, linkprofile.py, autoplan.py, recorder.py, timeline.py, card.py, palette.py, timeline_page.html, transport.py}`, `nocturne/dashboard/{peers.py, planner.py, store.py, server.py}`, `scripts/16_join_apply.py`, `experiments/session12_planner/explorer_export.py`.

Rules: English, short sentences, no em dash or en dash in Markdown. No Hebrew in code or command blocks. Never bind `0.0.0.0` (CLAUDE.md rule 7). Do not install or upgrade torch. Pure code has no torch import and no I/O. Every new flag is off by default unless this prompt says otherwise. A run without the new options sends the same frames and bytes as before. Never edit a recorded run folder. New tools get an entry in `docs/LEARNING_RESOURCES.md` first. Never reverse an ADR silently: if a step contradicts `docs/DECISIONS.md`, write a proposed ADR and stop.

Work order: write the docs section of a part first, then code, then tests. Commit per part. Keep a running `VERIFY.md` in this folder.
`03_INTERNET.md` comes before this file. Keep what it built: the tracker already serves the registry store and the worker agent already runs the fixed test at connect. Part A below completes them: what the test holds, staleness, estimates, how the planner reads them. Where this file says "over ssh", use the agent's order channel for a host that is not on the LAN of the coordinator. The registry stores a link per path type of a pair (LAN, mapped, reverse, relay).

## Part A. The registry: profile at join, decide at request

Goal (Ohad, 2026-12-09): when a host joins it runs a fixed test and reports. The planner keeps the numbers of every host and every link. A request with a model from any host is planned at once from those numbers.

### A1. Design first

Write `docs/PLANNER.md` section 13 "The registry" before code. It must answer, in short sentences:
- What is stored per host, per shape and mode, per link. Where (SQLite at `~/.nocturne/registry.sqlite` on the coordinator host, path overridable). Schema with a version number.
- When each record is written (join, background refresh, a run that measured it) and when it is stale.
- What the planner does with a fresh, a stale and a missing record. Nothing blocks a request except the checks in A5.
- How the tracker of `03_INTERNET.md` serves it over HTTP, and what the agent posts.
- What still runs at request time and why (A5).

### A2. The store

`nocturne/registry/` (new package, pure Python plus `sqlite3`, no torch, must run on a Raspberry Pi):
- `store.py`: `Registry(path)` with `put_host(inventory)`, `put_profile(host, shape_key, mode, profile)`, `put_device_summary(host, summary)`, `put_link(a, b, link)`, `get_profiles(hosts, shape_key, modes)`, `get_links(hosts)`, `host_state(host)`, `stale_reasons(...)`, `history(host)`. Every write keeps the old row (append, with time and source), and reads return the newest valid row. A writer uses one transaction. Two processes may write at once (the dashboard and a join).
- `freshness.py` (pure): the stale rules. Stale when: the compute code hash changed, torch changed, the device changed (backend plus a hardware id where the OS gives one: GPU name on CUDA, chip name on a Mac), older than 30 days. The compute code hash is a hash of the files that set the time of a layer. Find that list yourself (at least `model.py`, `quant.py`, `devices.py`, `arch.py`, `profile.py`), write it in the docs with the reason for each file, and add a test that fails when a new engine file imports into the layer path but is not in the list. This replaces the whole engine hash for profiles only. Runs still record the whole engine hash.
- Import the existing caches once: `python -m nocturne.registry import-cache` reads `~/.nocturne/profile/**` and the session 12 and 13 phase A files, marks their source, and keeps them only if they pass the stale rules.

### A3. The fixed test at join

The worker agent runs the fixed test on its own machine when it connects and when its records are stale, and posts it to the tracker. `python -m nocturne.registry enroll <host> [--shapes catalog|KEY,...] [--links online|none]` asks for the same test by hand (through the agent, or over ssh for a LAN host with no agent). It uses the existing code (`profile`, `linkprofile`):
1. The host inventory from the join report (CPU, RAM, GPU, backend, torch version, power).
2. The compute profile for every model shape in the torch engine's catalog (the keys `plan --auto --model` accepts) and for every mode the host has (`autoplan.host_modes`), with the contention factor. Skip a shape whose single layer does not fit the host's budget, and say so.
3. A device summary that does not depend on a shape: effective memory bandwidth (a large copy), the decode time of one layer per byte of weights, the fixed time of a step, and a matmul rate. This is what lets the planner estimate a shape it has never seen (A4).
4. The links: the new host against every registered host that answers within 3 s, both directions, the 2 MiB probe of `linkprofile`. Use the run port range of the target host, not 50068, when the host's firewall allows only its run ports (gtx: 50070 to 50079; see `experiments/session12_planner/PHASE_B.md` section 4). Record which port was used.
5. Print the time each part took. Target for one host with the current catalog: under 5 minutes. If it is longer, say which part and propose what to drop.

Hook it in:
- `scripts/16_join_apply.py apply` ends with `enroll` unless `--no-enroll`. The join page of the dashboard does the same and shows progress.
- The dashboard `Prober` (`peers.py`) notices a host that comes back online with stale records and enrolls it in the background, one host at a time, never while a run is active on that host.
- `enroll --refresh-links` is what the background refresher of A5 calls.

### A4. A shape the registry has never seen

`nocturne/registry/estimate.py` (pure): from the device summary and the model's bytes per layer (`plan.Dims`), estimate `decode_ms`, `prefill_ms`, `step_ms`, `head_ms`, `embed_ms` of a new shape. Decode is close to memory bound, so start from bytes over the effective bandwidth plus the fixed step time, and fit any factor on the recorded profiles.
Check it before it is used: leave one shape out on every host that has three or more shapes in the registry (the M5, the Air, gtx; the Surface if its numbers are there), and report the error of `decode_ms` and `prefill_ms` per host in `VERIFY.md`. Gate: median absolute error of `decode_ms` 15 percent or less. If the gate fails, the planner still plans with the estimate but marks the plan "estimated, low confidence", and the dashboard says so beside the chosen row. Either way the planner queues a background profile of the new shape on the hosts of the chosen group.

### A5. What runs at request time

Only cheap checks, in parallel over the candidate hosts, with a total target of 3 s for four hosts:
- Reachable now (the dashboard probe, or one ssh `true` with a 2 s timeout).
- The memory budget now: for a cpu or xpu host the free RAM rule of `docs/BACKENDS_TORCH.md`; for a GPU host the budget as today. A budget is never taken from the registry, it moves too fast (3 GB in minutes on the M5).
- Power: a host on battery is planned but the record marks the run not valid, as today.
- One round trip per pair (a single small frame, not the 2 MiB probe). A pair whose round trip moved by more than 50 percent from the registry, or whose link record is older than 6 hours, is probed now with the 2 MiB probe before planning, and the registry is updated.
- The background refresher: every 30 minutes, when no run is active, `enroll --refresh-links` for all online pairs, one pair at a time.

### A6. The planner reads the registry

- `plan --auto` and `hybrid_run --auto` take numbers from the registry by default. `--fresh` keeps today's behavior (profile and probe now). `--profiles FILE` and `--links FILE` still win over both.
- The plan table and `record.json` `profile` say for every host and link: source (`registry`, `fresh`, `estimated`, `file`), age, and the stale rule that applied. The run card shows the same in one line per host.
- After every run with `--timeline`, the measured compute per layer of each rank goes back to the registry as a run observation (not as a profile). Section 13 of `docs/PLANNER.md` says how the planner may use observations later. Do not use them in the choice in this session.
- Wall time of planning, before and after: measure `plan --auto` for the session 12 setup (`m5,air,gtx`, 7B bf16, K 3) on the M5 with the hosts off, using `--profiles` and `--links` files from the registry content for the "before" path. Report both in `VERIFY.md`. Gate: with a warm registry, the plan of four hosts takes under 5 s plus the A5 checks.
- Identity gate (pure test): the same numbers given through the registry and through `--profiles`/`--links` files give the same table and the same choice, byte for byte.

### A7. Dashboard

- Workers page: per host, the state of its records (fresh, stale with the reason, missing), the age of each link, and an "Enroll now" button.
- New run page: the plan appears from the registry with no wait. A badge says "from registry, N minutes old" or "estimated".
- The read only pages served by the tracker (`03_INTERNET.md` B9) show the same registry state and badges.

## Part B. Accounting we can defend

### B1. Compute on the critical path

Today the card adds the compute of all devices (`compute_s_per_token.sum`). Ranks of a TP group compute at the same time, so the sum is not the time the job waited for compute. Add, per run, from the recorded spans:
- `critical_compute_s`: for every decode and prefill step, the compute that lay on the path of that step. In a pipeline with one request in flight, the sum over the stages. Inside a TP group, per segment between two all-reduces, the longest compute among the ranks of the group. Write the exact definition in `docs/MEASUREMENT.md` (new section 17) before code, with a worked example of two ranks and two segments.
- `critical_compute_s_per_token`, and its share of the window.
- With several requests in flight, define it per request and give the mean, and say why the per request number is the right one.
Tests: synthetic timelines with a known answer (two ranks in one group, a pipeline of three, three requests in flight), and every recorded run of session 11 must give a critical value no larger than the window and no larger than the sum.

### B2. Absolute seconds

Every place that shows a share (card, report, timeline page, dashboard run page, explorer export) also shows seconds: per device, compute, transfer, wait with data in flight, wait for a peer that has not started to send, idle, and the window. Totals for the run. The critical compute of B1 beside the sum. Chen asked for the numbers he can multiply himself. Put seconds first and the share in brackets.

### B3. Bytes at both ends

- Per frame: the sender records the bytes it handed to the kernel (exists, `send`), the receiver records the bytes it read (wait spans carry bytes, check that every one does). The matched pair (section 3.1) must agree. `timeline.in_flight` already lists links whose totals do not agree. Make the check per frame, and make the card print the count of frames checked and the count that differ. A run with any difference is marked in the card.
- On the timeline page, the tooltip of a send block and of its receive block both show the bytes and the frame number, so a reader can see they are one frame.

### B4. Cost of the recorder itself

A TP rank syncs the device 56 times per token only because the recorder is on (`docs/MEASUREMENT.md` section 3, last point). Measure what the recorder costs. On the M5, loopback, 1.5B and 7B bf16, TP2 and PP2 and one rank: three runs with `--timeline` and three without, the standard workload. Report tokens per second and the difference. This is a function check, not an experiment row, but write it in `RESULTS.md` as a note because Chen will ask.

### B5. Where the time of one all-reduce goes

`python -m nocturne.engines.torch_tp.tpcost RUN_DIR` (new, reads a recorded run): per TP group, per all-reduce, the split into the compute before it, the device sync, the host copy, the send, the wait with data in flight, the wait for the peer, and the copy back. Median and 90th percentile per part, per rank, per phase. Output a table and a stacked bar. Run it on the session 11 TP and hybrid runs and on the B4 loopback TP runs. Put the tables in `VERIFY.md`.

### B6. Is a slice of a layer cheaper by its share

`profile.py` gains `--share 1,0.5,0.33`: one layer of the shape with the query heads and MLP columns of one TP rank at that share, same code path as a TP rank. Report decode time per layer at each share on the M5 now (the Air and gtx in part 2). If half a layer costs much more than half (small matrix products bound by launch latency, not by bytes), that is a real part of the TP compute and must be said. Add the share factor to the device summary of A3 so the planner can use it later. Do not change the cost model in this session.

### B7. The floor of the network, and a reference implementation

`python -m nocturne.engines.torch_tp.arfloor --peer HOST --hidden 3584 --count 56 --repeats 50`: on a pair of hosts, 56 back to back exchanges of one hidden state in bf16, both directions, over our transport, with no model and no device. This is the time of the all-reduces of one token with zero compute. Then the same exchange with `torch.distributed` (`gloo` backend, CPU tensors, the same pair of addresses and a port in the run range) as an outside reference. If gloo is not in the installed torch, say so and stop that half; do not install anything.
Expected use in part 2: if our transport matches gloo and the TP token time is close to compute plus this floor, our TP is implemented right and is network bound, which is the Megatron rule (TP inside a fast domain only).
Run it on loopback on the M5 now.

### B8. A ready script for an NVLink reference, not run

`experiments/session14_trust/nvlink_reference/`: a README and a script that, on a rented machine with two NVIDIA GPUs joined by NVLink, runs our engine one rank, TP2 and PP2 on 7B bf16 with the standard workload, and the same model with a reference TP implementation (vLLM `--tensor-parallel-size 2` if it installs there). Do not run it and do not rent anything. Ohad and Lior decide.

## Part C. The timeline Chen asked for

### C1. Two lanes per device

On `timeline_page.html`, the dashboard run page and the explorer export: every device gets a compute lane and a communication lane. Compute in the upper lane. In the lower lane, send blocks and receive blocks drawn apart (C2). Idle is empty space, not a block. Overlap is then visible as a compute block above a communication block. Keep the old one lane view behind a toggle so old screenshots can be matched.

### C2. Send, in flight, receive

- A send block covers the send call only, as recorded. A receive block covers the read only. The time between them is drawn as a thin line between the two device rows, labeled "in flight", with its duration.
- The wait before a read is drawn as a hatched block in the communication lane of the receiver, split into "data in flight" and "peer has not started to send" where the split is reliable (section 10), else one wait block with the existing label.
- Write the definitions as a short legend on the page: why a send block is narrow (it hands bytes to the kernel), why the receive side is wider (it includes waiting), and that the bytes are the same at both ends (B3).

### C3. Colors for every reader

- The state colors are already checked for color vision deficiency (`palette.py`). The request colors are not. Give requests a palette from the Okabe and Ito set (8 colors) and, beyond color, a pattern or a number label on every block, so a request can be followed in grayscale.
- Check every palette with a simulator of protanopia, deuteranopia and tritanopia (write the tool in `LEARNING_RESOURCES.md` first) and record the minimum difference between neighbours in `VERIFY.md`. The bar of `palette.py` (14 or more) applies.
- Every chart in the card, the report, the dashboard and the explorer uses `palette.py`. No color is defined anywhere else. Add a test that greps the HTML and Python for hex colors outside `palette.py`.

### C4. Absolute numbers on the page

A table under every timeline: per device, the seconds of B2, the critical compute of B1, the bytes sent and received per link of B3. The same table in the dashboard run page.

## Part D. Close

1. Tests: all old tests pass, new tests for A2, A4, A5 (with fake hosts), A6 identity, B1, B3, C3. Mutation check on `freshness.py` and the B1 function as in session 12.
2. Review: write `REVIEW_REQUEST_CODEX.md` and ask Ohad to run Codex. Answer every finding in `REVIEW_CODEX.md`. Fix every high finding before part 2.
3. Docs: `docs/PLANNER.md` section 13, `docs/MEASUREMENT.md` section 17 and the changes of B2, B3, C1 to C4, `docs/JOIN.md` (enroll), `docs/DASHBOARD.md` (registry badges, `--bind`), `CLAUDE.md` layout line for `nocturne/registry/`, `docs/CURRENT_CONTEXT.md` (a new top section), `RESULTS.md` (the B4 note only).
4. Print the engine hash and the compute code hash. Tell Ohad that every host needs `git pull` before part 2.
5. Stop. Do not start part 2.
