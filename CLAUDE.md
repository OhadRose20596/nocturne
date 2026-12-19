# CLAUDE.md — Nocturne

B.Sc. final project (BGU, ECE): **Distributed LLM inference over volunteer consumer GPUs**, BitTorrent-style. Read `docs/CURRENT_CONTEXT.md` first (latest handoff), then `docs/GOAL_AND_OBJECTIVES.md` (v4, five objectives), then `docs/ARCHITECTURE.md`. Decisions that must not be silently reversed are in `docs/DECISIONS.md`. Team decisions T1 to T3 are in `docs/he/SHARED_RESEARCH_AND_DECISIONS.md` section 9.2.

**Writing rule (supervisor, 2026-10-11):** Markdown in short sentences. No long dash (em or en dash) in new or rewritten text. Objectives are referred to by the v4 numbering (O1 to O5); older docs still use O1 to O10, see `docs/archive/`.

## The model in one paragraph

The **requester** (machine with the prompt) is the coordinator of its own job. A tiny **tracker** only answers "who is available for model X". **Workers** run `ggml-rpc-server` exposing one GPU each. The requester computes a layer placement and launches llama.cpp with exactly two derived flags: `--rpc <endpoints>` and `--tensor-split <proportions>`. The placement algorithm is the research contribution; everything else is plumbing.

## Current stage

O1 done on two Macs. O2 done on two Macs on the home LAN (32B runs on both, fails on each alone with full offload). O3 to O5 not started. Hardware: MacBook Air M3 16 GB and Mac M5 24 GB (Metal), both in one home; Lior's NVIDIA machine (CUDA, WSL2) not yet run. llama.cpp pinned at SHA `1e7bcf3`, built outside iCloud (`~/dev/llama.cpp`). Open: why `--split-mode tensor` failed on 32B (repeat with `SPLIT_MODE=tensor scripts/10_capacity.sh ...`).

## Repository layout

```
scripts/      bash, numbered; all source scripts/common.sh. Each file starts with a two-line usage header; keep comments minimal
  00-06                  build, list devices, local smoke test, worker, two-machine smoke test, llama-bench, net baseline
  07_preflight.sh        inventory + binary check -> experiments/inventory/
  08_r0.sh               recorded runs (worker | local | rpc | placement) -> experiments/r0/runs/<run_id>/
  09_r0_report.py        Tables A/B/C + acceptance -> experiments/r0/REPORT.md
  10_capacity.sh         capacity under memory policy P1/P2, SPLIT_MODE=layer|tensor|row -> experiments/r3/capacity/
  11_load.py, 13_serve.sh  throughput under load (split vs replicas) -> experiments/r3/load/
  12_rpc_trace.py        per-step RPC command/bytes trace -> experiments/r3/trace/
  14_build_he_html.sh    docs/he/*.md -> docs/he/html/ (RTL)
  15_join.sh, 15_join.ps1  run on a new machine: check, fix, write a report (docs/JOIN.md)
  16_join_apply.py       operator side: invite | listen | apply a join report to ssh config and peers.yaml
  17_timesync.sh, .ps1   clock offset of this host to one NTP server; --set steps the clock (sudo). docs/MEASUREMENT.md
  18_tracker_host.sh     start, stop or show the tracker and the worker agent on one host that is both (ADR-011, docs/INTERNET.md section 13)
nocturne/     Python package (O5): requester/ (stub)
  tracker/               the tracker (docs/INTERNET.md): HTTP API, order channel, relay, read only page, join script. No torch. python -m nocturne.tracker --bind ADDR
                         pushed (the line of a run in flight and the two pages of a finished run that the operator sends, docs/INTERNET.md section 14)
                         --operator-key FILE lets the operator of a run sit on another machine (ADR-011)
  worker_agent/          the agent of a volunteer host: outbound only, runs a fixed list of orders with the engine Python. python -m nocturne.worker_agent --tracker HOST:PORT
                         --retarget HOST:PORT moves a running agent to another tracker without a new join
  registry/              append-only SQLite store of hosts, profiles, device summaries and links per (pair, path) (store.py; docs/PLANNER.md section 13)
                         freshness (pure: when a record is stale), estimate (pure: a profile for a shape not measured, the gate per family), checks (pure: what still
                         runs at request time), catalog (the shapes of the fixed test), enroll (the cold join: inventory, free memory, links; and the fixed test, the benchmarks, on the operator's word)
                         python -m nocturne.registry state | import-cache | enroll HOST (join, no benchmark) | bench HOST | release HOST | check; the catalog is written by python -m nocturne.engines.torch_tp.autoplan catalog
                         mirror (the copy of the tracker's registry on the operator's machine, docs/PLANNER.md section 13.11): python -m nocturne.registry mirror --tracker HOST:PORT
  net/                   runs over the internet: ladder, handshake (pure), connector, relay, orders (pure), portmap (UPnP, NAT-PMP), client,
                         netrun (the operator of hybrid_run --tracker), netlinks (link profile per path type), pathrec and shipview (pure), linkprobe, hostside
  placement/             automatic placement v1 for our engine: auto.py (pure), check.py (engine planner). docs/DASHBOARD.md
                         the partition planner (session 12, docs/PLANNER.md): cost.py, sim.py, search.py, table.py (pure), fit.json
                         paths.py (pure): the path and rate per pair of a plan, the weights to ship per host (docs/INTERNET.md section 9)
  bench/                 experiment matrix runner (cells x decode x network). README.md there; run with .venv (uv, Python 3.12)
  dashboard/             operator console, one local web page: workers, join, start a run, runs, charts (docs/DASHBOARD.md)
                         regview (pure: the registry badges of the Workers and New run pages)
                         trackerview (tracker mode, --tracker HOST:PORT), push (the guest view), site (the explorer as a static site: python -m nocturne.dashboard.site --site DIR RUN_DIR ...)
  engines/torch_tp/      our torch engine (docs/ENGINE_DESIGN.md). Operator: hybrid_run. Measurement (docs/MEASUREMENT.md 9 to 15):
                         timeline (phases, device states, critical compute, bytes at both ends), probe, runconfig, card (run card), report (across runs),
                         palette (every color of every page and chart) and palette_check, lanes.js (two lanes per device: timeline.html, the dashboard run page,
                         the explorer export), explorer, tpcost (the parts of one all-reduce), arfloor (the all-reduce floor with no model)
                         Planner (docs/PLANNER.md): profile (compute benchmark, cached; --share), linkprofile, autoplan (plan --auto, hybrid_run --auto),
                         regplan (profiles and links of a plan from the registry by default, the checks at request time, run observations back)
                         Hosts with no discrete GPU (docs/BACKENDS_TORCH.md): devices (sync, memory, dtype and residency per device kind), hostprobe (RAM, power, frequency)
experiments/  RESULTS.md (append-only), R0_PROTOCOL.md, r0/, r3/, inventory/. Raw run folders are evidence; never edit them
docs/         CURRENT_CONTEXT, GOAL_AND_OBJECTIVES (v4), FLOW, PLATFORM, BACKGROUND_AND_DESIGN, ARCHITECTURE,
              DECISIONS, SETUP_GUIDE, LEARNING_RESOURCES, BACKENDS (background), archive/ (superseded versions)
              ENGINE_DESIGN (how a run of our torch engine works, step by step), MEASUREMENT (where every number comes from), JOIN,
              DASHBOARD (the operator console), PLANNER (the partition planner: the model, the fit, the limits),
              BACKENDS_TORCH (cpu and xpu ranks of our engine: what each backend needs, the RAM budget, compute dtype, residency)
              INTERNET (tracker, worker agent, the connectivity ladder, the relay, port mapping; what is open to the network),
              GUEST_JOIN (one line to join a session with your own machine, one to leave; Hebrew in docs/he/GUEST_JOIN.md)
docs/he/      Hebrew: MEETING_CHEN_2026-10-11, NEXT_STEPS_2026-10-17, CONNECTIVITY, RUNBOOK_R0, GUIDE_R0_TO_R3,
              STATUS/ONE_PAGER (11.10 snapshots), PARTITIONING_DEEP_DIVE, SHARED_RESEARCH_AND_DECISIONS (private, gitignored)
third_party/  llama.cpp checkout (gitignored)
.env          local config (gitignored); template in env.example; per-machine overrides in ~/.nocturne.env
```

## Rules for working in this repo

1. **Never reverse an ADR silently.** If a change contradicts `docs/DECISIONS.md`, propose a new ADR in the same file and stop for review.
2. **New tool ⇒ new entry in `docs/LEARNING_RESOURCES.md` first.** Supervisor's rule. One link with a tag and a one-line "why".
3. **Every measurement goes to `experiments/RESULTS.md`** with host, date, llama.cpp commit, model, device/split. Append-only; never edit old rows.
4. **Verify llama.cpp flags against the checked-out version** (`$BIN/llama-cli --help`, `$BIN/ggml-rpc-server --help`) before assuming. Scripts were written against llama.cpp 0.4.0 (Sept 2026): `-st` single-turn, `--device`, `--rpc`, `-ts`, `ggml-rpc-server`. When a flag drifts, fix the script **and** docs/SETUP_GUIDE.md §7 in the same commit — people run the guide without an assistant.
5. **Scripts must run on macOS bash 3.2 and Linux bash 4+.** No associative arrays, no `mapfile`, no `${var,,}`. Test with `bash -n` at minimum.
6. **Placement is a pure function**: `place(peers: list[Peer], manifest: Manifest, policy) -> Placement` returning the `--rpc` string and `--tensor-split` list. No I/O inside. Unit-test it with synthetic peers.
7. **Exposure**: workers bind to the address chosen on purpose (loopback, the LAN address; reached from outside through a mapped port or the relay per docs/INTERNET.md; no VPN since the ADR-009 amendment of 2026-12-09). Never `0.0.0.0` in committed defaults. Security is deferred by ADR-009, not forgotten: say so wherever a port is opened.
8. **Language**: code, comments, docs in English. Hebrew only in `docs/he/`. Avoid Hebrew in shell files and command blocks; RTL characters have corrupted pasted commands before. `docs/he/SHARED_RESEARCH_AND_DECISIONS.md` is the private working log with Codex: gitignored, never link to it from public docs as if readers can open it.
9. **Python**: 3.11+, `uv` or `pip`, FastAPI + SQLite for the tracker, `httpx` for agents, `pytest`. Keep dependencies minimal; the tracker must run on a Raspberry Pi.
10. **Don't optimize what isn't measured.** Baselines from O1 and O2 come before any placement cleverness.
11. **Comments**: a script carries a two-line header (purpose, usage) and nothing else unless a line is a trap. Explanations go in docs, not in code.

## Common commands

```bash
cp env.example .env && $EDITOR .env          # set MODEL, LLAMA_DIR
bash scripts/00_build_llamacpp.sh             # BACKEND=cuda|metal|cpu to force
bash scripts/01_list_devices.sh
bash scripts/02_run_local.sh MTL0             # use the listed device name; or CUDA0 / CUDA1 / none
bash scripts/03_start_worker.sh CUDA0         # on the worker machine
bash scripts/04_run_two_machines.sh <worker-ip> 0,1   # on the requester machine
bash scripts/05_bench.sh
bash -n scripts/*.sh                          # syntax check
.venv/bin/python -m nocturne.dashboard        # operator console on http://127.0.0.1:8095 (docs/DASHBOARD.md)
.venv/bin/python -m nocturne.dashboard --tracker HOST:PORT   # the same in tracker mode: the tracker's hosts and registry, orders with the operator key (docs/DASHBOARD.md section 13)
.venv/bin/python -m nocturne.tracker --bind 127.0.0.1 --engine-python ~/dev/nocturne-torch/bin/python   # tracker on port 50080 (docs/INTERNET.md); guests install that Python's torch version; security deferred by ADR-009
```

## What to do next (in order)

The live list is docs/he/NEXT_STEPS_2026-10-17.md. In short:

1. First git commit from a Mac (iCloud holds some run files only in the cloud).
2. TP on 32B with logs, both directions: `SPLIT_MODE=tensor scripts/10_capacity.sh split ...` (supervisor question Q7).
3. Recollect Table B in the Air to M5 direction (`08_r0.sh rpc`, then `09_r0_report.py`).
4. NVIDIA machine: `07_preflight.sh`, build with `BACKEND=cuda`, Table A. WSL2 needs mirrored networking.
5. Runs between two homes without a VPN: `experiments/session14_trust/03_INTERNET.md` section 3 (tracker, agent, ladder; built and tested on the M5 only, docs/INTERNET.md section 12).
6. O5 code, in this order: `nocturne/manifest.py` (GGUF header -> manifest), `placement/` v1 (memory-feasible, output layer local),
   `requester/cli.py` with a static `peers.toml`, heartbeat + replay, then `tracker/` and `worker_agent/` with the connectivity ladder.
