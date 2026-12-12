# Dashboard: the operator console

Status: first version, 2026-11-28. One local web page on the operator machine (today the M5).
It reads what already exists: `~/.nocturne/peers.yaml`, the join reports, and the run records under `experiments/*/runs`.
It starts runs through the existing operator (`hybrid_run`) and joins machines through the existing join tool.
It is a first step toward a service that wraps the project. It is not the tracker and it adds no engine code.

## Start it

```bash
.venv/bin/python -m nocturne.dashboard
```

Then open http://127.0.0.1:8095/. Flags: `--port`, `--bind` (the address to listen on, default `127.0.0.1`; `--host` is the older name of the same flag), `--peers`, `--probe-interval` (seconds, 0 turns the probes off), `--state`, `--registry` (the registry file, default `~/.nocturne/registry.sqlite`), `--no-enroll` (no background enroll).
`--bind` takes one address chosen on purpose. Every spelling of all addresses (`0.0.0.0`, `::`, empty) is refused: the page starts processes and has no sign-in (ADR-009).
The server loads its Python code once, at start. After the code changes, a copy that is still running is an older copy: the command says so and names its pid. Add `--restart` to stop that copy and take its place. With the same code running, the command only prints the address.
In Claude Code the launch configuration `dashboard` starts the same server.

The base environment is enough: Python 3.11 or newer and `pyyaml`. The server is the standard library (`http.server`, `sqlite3`).
No new tool was added, so `docs/LEARNING_RESOURCES.md` has no new entry.

## The pages

| page | what it shows | where the data comes from |
|---|---|---|
| Overview | Machines reachable, runs, tokens, the largest model completed. Runs per day, runs per machine, where a decode step goes per machine, and one panel per model that compares one machine with many for each split | the run index and the probe store |
| Workers | Every peer of `peers.yaml`, split into available and not available. Address, GPU, memory, torch version, the last join report, a reachability strip, the runs it took part in, the state of its registry records and the button "Enroll now" | `peers.yaml`, `~/.nocturne/join/*.txt`, the probe store, the run index, the registry |
| Connect a device | Four steps: start the receiver, run one command on the new machine, pick the report, add the machine to the peer list | `scripts/16_join_apply.py` (invite, listen, apply) |
| New run | Choose a model of this machine and the machines to use. The engine decides the split and shows why. Write prompts or take the evaluation set, see a time estimate, start. A panel follows the run in flight. A placement file written by hand can be used instead | `~/models`, `nocturne/placement`, the engine planner, `hybrid_run` |
| Runs | Every recorded run, with filters. A run page shows the machines and the split, the time per decode step per rank, memory, shipped weights, every prompt with its answer, and the files of the run | `record.json`, `job.json`, `coordinator.log` of each run folder |

Every chart has a table view with the same numbers.

Session 11 added two things to the Runs page and nothing else.

- A run page has a button "Open run card" when the run folder holds `run_card.html` (a run with `--timeline`, `docs/MEASUREMENT.md` section 13). It also shows a chart "Where the time of each device went": the five device states of section 10, from `timeline.partition` in the record.
- The runs list has a Compare column. Tick two or more runs and press Compare. The server runs the report tool of section 14 over them and gives a link to the page. Runs that did not complete are left out and named next to the link; if none of the ticked runs completed the server answers with that reason. Runs of the same experiment become one config, and the config of the oldest run is the baseline. "The same experiment" goes by the prompts that were executed, so a run with prompts of your own is never averaged with a run of the default set. A run from before session 10 has no record of its prompts (no workload id and no job file). Such a run becomes a config of its own with one run, and the page and the line next to the link say so. The files go to `experiments/dashboard/compare/<id>/`; no run folder is touched. If the runs cannot be grouped, the page shows the reason the report tool gave.

- Since session 14 a run page with a timeline has a section "Timeline": two lanes per device, compute above communication, send and receive blocks, the frames in flight between the rows, and under it the table of seconds per device and bytes at both ends of every link. It is drawn by `/lanes.js`, the renderer of `timeline.html`, from `GET /api/runs/<session>/<run>/lanes`. A run with more than 150,000 recorded spans is shown one request at a time; a box picks the request. Reading a long TP run takes some seconds; the last three answers are kept. The definitions are in `docs/MEASUREMENT.md` section 23.

Colors. Every color of the page comes from `nocturne/engines/torch_tp/palette.py`, served as `/palette.css`: the device states, the request colors, and since session 14 the page colors for light and dark too. `app.css` holds no color. So the page, the run card and the report agree. The older chart of the four parts of a step per rank takes the series colors of the same file (`palette.SERIES`): it shows span kinds per rank, not device states. Its third series was green until session 14 and is violet now, because green and the orange beside it differ by 9 for deuteranopia.

## One machine against many

The overview has one panel per model. Models are not compared with each other.
Inside a panel every row is a split (one rank, PP, TP, hybrid) on a number of machines, with the time per decode step.
The dot is the median over the completed runs of that row and the line is their range. The axis is logarithmic.
The rule marks one rank on one machine. The factor on a row is its median divided by that value.
A model with no run on one rank has no rule and no factor. The 32B model is such a case: it does not fit on one machine.
Several ranks on one machine are loopback runs. They show what the split costs before any network is involved.
Runs with different rank counts share a row. The table view lists the rank counts, the number of runs and the bytes sent per decode step.
The panels follow the date and model filters. With a split chosen, the one-rank row stays as the reference.

## What "reachable" means

Every 60 s the server opens a TCP connection to the ssh port of each peer and closes it. It does not log in.
The address and port come from the ssh configuration (`ssh -G <alias>`). A failed connect is tried once more before it counts.
The answers go to `~/.nocturne/dashboard/state.sqlite` and are kept for 90 days. The strip on a worker card is built from them.
The history starts when the dashboard first runs, and it has holes when the dashboard is off.
"Check engine" on a card is the deeper check. It logs in over ssh, loads torch with the engine Python of that peer, and compares a hash of the engine files with this machine. Preflight makes the same comparison before every run.

This is not the tracker of ADR-008. The peer list is still the static `peers.yaml`. The probe history lives on the operator only.

## The registry on the page (session 14)

The registry of `docs/PLANNER.md` section 13 holds the compute profiles and the links a plan reads. The page shows it and keeps it fresh. Code: `nocturne/dashboard/regview.py`.

**Workers page.** Every machine has a badge:

| badge | meaning |
|---|---|
| Records fresh | every profile and the device summary pass the stale rules. The text beside it gives the age of the newest profile and how many benchmarks of the catalog are not measured yet |
| Records stale | a profile or the device summary breaks a rule. The text names the rule: the compute code changed, torch changed, the device changed, older than 30 days |
| Joined | the machine joined and was never benchmarked: the registry holds its inventory and its links. The planner measures a shape on it at the first request |
| No records | the machine has not joined |

Under the badge, "Registry" opens the list: every profile with its state, age and source, the device summary, and every link with its state, age, round trip and rate. A link is stale after 6 hours.
Under the badge the page shows the memory that was free when the machine joined.
"Join now" joins that machine again: `python -m nocturne.registry enroll NAME` in the engine Python, as a child process of the dashboard. It reads the inventory, the free memory and the links, takes seconds and runs no benchmark (Ohad, 2026-12-12). "Benchmark" runs the fixed test on that machine: `python -m nocturne.registry bench NAME --budget-s 0`, the device summary and every profile of the catalog it lacks. It takes minutes on a GPU and far longer on a slow CPU. The box at the top of the page shows the log of the job and a Stop button. One job runs at a time. No run and no plan starts while it runs, and it does not start while a run is in flight: a benchmark would time the machines the run is measuring.

**In the background.** After every round of reachability probes the page looks at the registry. A machine that answers and has no inventory in the registry is joined, one machine at a time, and not again within 6 hours. The background starts no benchmark: stale records and benchmarks that were never run wait for the Benchmark button. Every 30 minutes the links of the online pairs are probed again (`enroll --refresh-links`). Neither starts while a run is in flight. Neither happens on a machine that has no registry file yet: the first join is always asked for by a person. `--no-enroll` turns both off. `--probe-interval 0` turns them off too.

**Connect a device.** After Apply the page enrolls the new machine (300 s of benchmarks) and shows the progress. The rest of the catalog follows in the background.

**New run page.** A plan reads the registry, so it appears after the checks at request time and not after a benchmark. Beside "Fits" a badge says where the numbers came from:

| badge | meaning |
|---|---|
| from registry, N minutes old | every profile was read from the registry. N is the age of the oldest one. The badge turns yellow when a record that was read is stale |
| estimated | a machine has no profile of this model shape; the planner estimated it from the device summary and the machine's other profiles. The shape is measured in the background |
| estimated, low confidence | the same, and the estimate of that machine did not pass its check (`docs/PLANNER.md` section 13.4). A callout says so beside the chosen layout |
| measured now | a machine with no record at all was measured for this plan |

Under the table, "Where the numbers come from" lists every machine and every pair with its source, its age and the stale rule that applies.

## The partition planner on the New run page

Since session 12 the New run page asks the partition planner of `docs/PLANNER.md`. It is the same code as `python -m nocturne.engines.torch_tp plan --auto` and `hybrid_run --auto`.

- You choose a model, tick machines, set a budget per machine, the context length and K (requests in flight, 1 to 4). Then you press Plan.
- The page does not plan on every change. A plan asks every machine a few cheap things (reachable, free memory, power, one round trip per pair; `docs/PLANNER.md` section 13.5) and probes a link again only when its record is old or its round trip moved. The server makes one plan at a time and refuses a plan while a run is in flight: a probe would disturb what that run measures. It also refuses to start a run while a plan is being made. One lock covers both, so a second browser tab cannot slip in between. Before session 14 every plan probed every link and the first plan on a machine timed a layer there for about a minute; a machine with no record at all is still measured that way.
- The server runs `plan --auto` with the engine Python (`nocturne/dashboard/planner.py`). The plan files go to `~/.nocturne/dashboard/jobs/plans/<plan id>/`. The newest 30 plans are kept.
- The page shows the chosen layout, the predicted rate, the time per token of one request, the mean time to the first token, the bytes per token, and the table of every layout the planner compared with the reason each one was not chosen.
- The rule is the planner's rule: the smallest group of machines that holds the model, always with this machine, and inside it the highest predicted token rate at the K asked. "Allow more machines than needed" is off by default and is for experiments.
- Start run starts `hybrid_run --auto` with the same request and the link numbers of the plan shown (`--links`). The compute profiles come from the registry. The run writes `placement_auto.yaml` and the plan table into its own folder, runs with `--slots K`, and records `prediction`, `profile` and `planner`.
- The run card of such a run has the section "Predicted against measured". The planner predicts the rate for the standard workload. A run on your own prompts is compared per token only (compute per token per machine, bytes per token), and the card says so.
- The predictions are those of a cost model whose backtest gate failed on tensor parallel groups (`experiments/session12_planner/BACKTEST.md`). Read the table as a ranking with stated limits, not as a promise.

Version 1 stays reachable: start the dashboard with `--placement-v1`. The page then works as described below.

## Automatic placement (version 1, behind `--placement-v1`)

On the New run page you choose a model and tick machines. The engine decides how to split the model. This is version 1 of the placement algorithm of objective O5. It is a proposal for the team to review, not a settled result.

**Inputs.**
- The model: a file on this machine. GGUF files under `~/models` and `~/models/gguf`, safetensors directories under `~/models/hf`. This machine holds the file, so it is the coordinator and ships each worker its slice.
- The machines: the peers you tick. A peer that does not answer is not ticked by default.
- A memory budget per machine, in GB. It is what a rank may plan there. You can change it on the page.
- The context length: 512, 2048 or 4096 tokens. A shorter context needs less memory for the KV cache.

**The default budget (the memory policy).**
- A Mac: the Metal working set from `peers.yaml` (else 75% of the memory), minus 1.5 GB. MPS held 1.3 to 1.5 GB above the plan in the 32B runs.
- A CUDA card: 90% of its memory. The three machine placements used 7.2 GB of an 8 GB card.
- A raised GPU limit on the M5 (`iogpu.wired_limit_mb`) is a separate policy. The page cannot see it. Type the larger budget yourself.

**The candidates.** `nocturne/placement/auto.py` builds one placement per split. It is a pure function and has unit tests with synthetic machines.
- One rank: the whole model on this machine.
- PP: one stage per machine. This machine is first and holds the embedding. The others follow by budget, largest first. The last one holds the output head. Layers are shared in proportion to the budgets, and no machine gets more than fits.
- Hybrid: a TP group of this machine and the largest machine of the same device type, then one pipeline stage per other machine.
- TP: one group. The engine needs one device type inside a group, so a Mac and a CUDA machine cannot share one.
- With the split on Automatic, each candidate uses the fewest machines that fit it. A split you force uses every ticked machine.

**The check.** Every candidate goes to the engine planner (`nocturne/placement/check.py`, run with the engine Python). The byte model of `auto.py` is taken from the planner's own numbers for one rank, and on the 7B and 32B files its estimate matched the planner's. A candidate the planner rejects is built again with 3%, then 8%, of every budget left free. If that fails it is shown as not fitting, with the planner's text.

**The choice** (`choose`).
1. The model fits on this machine: one rank. No split is needed.
2. Else, among the splits that fit: the lowest expected time per decode step.
3. With nothing measured: PP, then hybrid, then TP. That is the order of blocking waits per step.

**The expected time** comes from the recorded runs (`autoplace.py`):
- runs of this model, this split and exactly these machines, when they exist. The page says "measured" and how many runs;
- else the typical cost of that split across machines: the median, over every measured configuration on more than one machine, of time per step divided by the one rank time of the same model. On 2026-11-28 that is about 1.4x for PP (11 configurations), 1.7x for hybrid (3) and 8.7x for TP (7).
So today the engine takes one rank when the model fits and PP when it does not. It takes hybrid or TP only when runs of that model on those machines show a lower time. Every decision is shown with its reason and with the table of what was compared.

**What a decision does not know.**
- The speed of each machine. Layers follow memory, not speed. On 7B Q8_0 the GTX 1070 ran a layer faster than both Macs, so a speed-aware split is the next step.
- The link. The typical costs were measured on the home Wi-Fi.
- Whether the run survives. The planner accepts a plan by bytes. A machine can still run out of memory, as the Air did on 32B.
- The output head stays on the last machine, not on the requester.

The chosen placement is saved as `experiments/dashboard/placements/auto_<model>_<split>_<n>m_c<context>.yaml` when the run starts.

## Starting a run

The page builds one command and starts it as a background process:

```
<engine python of the operator> -m nocturne.dashboard.launch_run --placement <file> --session-dir experiments/dashboard --run-id <id> ...
```

A run planned on the page carries `--auto --hosts ... --model ... --k K --budget ... --links <plan folder>/links.json` in place of `--placement <file>`.

`launch_run` calls `hybrid_run.main` with the same arguments. With prompts of your own it replaces `hybrid_run.load_prompts` in that operator process only, and passes `--reference` with no value, so the run is compared with no reference.
No file under `nocturne/engines/torch_tp/` changes, so the engine hash that preflight compares on every host stays the same.
A cleaner way is a `--prompt-file` option in `hybrid_run`. That is an engine change and needs a pull on every host, so it is left for a later commit.

- Runs go to `experiments/dashboard/runs/<run_id>/`, with the same files as any other run. The default run id is `D_<placement>_<date>-<time>`.
- A dashboard run is a query, not an experiment row. A run that is meant as a measurement still needs its row in `experiments/RESULTS.md`.
- One run at a time. The ranks share ports, so the page refuses to start while any operator process is alive, also one started from a terminal.
- "Stop run" sends an interrupt to the operator, which stops its ranks and its coordinator. The page stops only the runs it started.
- "Use a placement file" keeps the old way: a placement written by hand. "Edit as a new placement" saves a YAML file under `experiments/dashboard/placements/`. The planner checks it when the run starts.

## The time estimate

`jobs.estimate` is a pure function of the placement, the prompt list and the completed runs.

1. It takes the closest history that exists: runs of the same placement file, else runs of the same model, split and machines. At most the eight latest.
2. Time = setup + prompts x first token + decode steps x time per step.
   Setup is the median of (total time, minus generation, minus weight shipping). First token and time per step are medians over those runs.
3. The range uses the lowest and the highest time per step of those runs.
4. With prompts of your own the token count is the limit you set, so the page says "at most". With the evaluation set it uses the mean number of tokens the short prompts produced in those runs.
5. Weight shipping is left out. A machine with its slice in the cache receives nothing. The page shows the longest shipping time seen in those runs.

With no such history the page says "no estimate". It does not guess from another model or other machines.
The estimate describes a run. By team decision T1 it is not a target.

## Where the run numbers come from

The definitions are in `docs/MEASUREMENT.md`. The run page adds only these:

- Total time: from the `date` of the record to the last stamped line of `coordinator.log`.
- Generation: the sum over prompts of request end minus request start. Older records have no request times. There it is decode steps x time per step, which leaves the prefill out.
- Per decode step: pooled over prompts. A prompt of n tokens has n - 1 decode steps.
- The four parts of a step, per rank: compute (with "other"), copy to host and send, wait for the group (all-reduce), wait for input. They exist only for runs recorded with a timeline.
  Wait for input is mostly the time the other stages compute. It is not network time alone.
- Device states: `timeline.partition` of the record, the inference window, in ms per device. The wait is split into "wait, peer has not started to send" and wait with data in flight (`docs/MEASUREMENT.md` section 10).
  The wait rule of the run card applies here too (`timeline.split_reliable`, 20 percent). When more of the two waits of a device lies within one clock bound of their split point, the chart has one wait segment for that device, named as in the card, and the note gives the share and the bound. Compute and transfer do not depend on it.
  The page reads the summary stored in the record; the card computes it again from the timeline files. A record from before the share was stored has the time near the split, and the page divides it by the two waits. A record with a wait and neither number gets one wait segment.

## Files

```
nocturne/dashboard/
  __main__.py     start the server
  server.py       HTTP layer and routes
  runs.py         run index; summarize() is a pure function of one record
  peers.py        peers.yaml, probes, join reports, the engine check
  jobs.py         placements, runs in flight, estimate, start and stop
  autoplace.py    local models, machine budgets, expected cost from the run history, the decision
  planner.py      the partition planner for the page: one `plan --auto` call, its table, the request of the run
  launch_run.py   the process the page starts: hybrid_run with an optional prompt list
  join.py         wrapper around scripts/16_join_apply.py
  regview.py      the registry for the page: state and badges, Join now, Benchmark, the background join and link refresh
  store.py        SQLite: probe history and the runs the page started
  static/         index.html, app.css, app.js, charts.js (no library, no build step)
nocturne/placement/
  auto.py         the placement function (pure): candidates and choice
  check.py        asks the engine planner about every candidate (engine Python)
tests/dashboard/, tests/placement/    .venv/bin/python -m pytest tests/dashboard tests/placement
```

The API functions return plain dictionaries, so moving the HTTP layer to FastAPI later is a small change.

## Security

Deferred by ADR-009, not forgotten. The page has no sign-in. It can start processes on every joined machine and edit `~/.ssh/config` and `peers.yaml`.

- It binds `127.0.0.1` by default. `--bind` (or `--host`) takes one address chosen on purpose. `0.0.0.0` is refused.
- Every request must carry the Host the server was started on. A POST also needs the header `X-Nocturne-Dashboard`, which a page of another site cannot send.
- Run files are served only from `experiments/*/runs/*`, and only `.html`, `.json`, `.log`, `.csv`, `.yaml`, `.txt`.
- Comparison files are served only from `experiments/dashboard/compare/<12 hex digits>/`, and only the five files the report writes. A compare request takes 2 to 60 run ids, and each must be a run of the index.
- An enroll and a plan open a link probe: a listener on the far machine's own address, port 50070 to 50078, for one connection, without authentication.
- The receiver of the join step is the join tool's own. It binds the LAN address on port 50079 and has no authentication. Use it only on a network you trust (`docs/JOIN.md`).

## Not done yet

- No sign-in, no users, no remote access. This is the gap between this page and a hosted service.
- The live panel reads the operator log every few seconds. It does not stream tokens.
- llama.cpp bench records (`nocturne/bench/results`) are not in the run index. Only runs of our engine are.
- No queue. One run at a time.
- The Apply step of "Connect a device" was checked in preview mode only. The join tool itself has applied reports before.
