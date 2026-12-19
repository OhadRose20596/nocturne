# Session 14, part 7: the dashboard. D0, what is broken

Written 2026-12-19 on the M5, at Lior's home, in the worktree `~/nocturne_dash` (branch `dashboard-tracker`, base `a826bf0`).
This file is the D0 table of `07_DASHBOARD.md`. D5 adds a column: what changed for each row.

## How it was checked

- The dashboard ran from the worktree, twice, on spare ports, with `--probe-interval 0 --no-enroll` and with copies of the registry and of the page state in a scratch folder. No background job ran.
  - Pass 1, "as today": the default `~/.nocturne/peers.yaml` (the home LAN file), port 8101.
  - Pass 2, today's layout: `--peers ~/.nocturne/net/away_peers.yaml` (the M5 and the Air as `agent: true`), port 8102. The dashboard has no `--tracker` flag, so this file is the closest it gets.
- The live tracker was asked with the operator key, GET only: `/api/whoami`, `/api/hosts`, `/api/registry/state`, `/api/registry/links`, `/api/view/runs`, `/api/view/active`, `/`, `/join`. No order was given.
- Every page was opened in a browser and every control was pressed, except the ones below.
- Two masked records of the away runs (`away/records/*.record.json`) were copied into their run folders for the Runs page, then removed. The worktree is clean again.

**Not pressed, read from the code instead.** Part 6 ran in the main checkout the whole time (`arfloor --serve` on ports 50076 and 50077, its handoff tool on 50079, then runs `T6_*`).

| control | why not |
|---|---|
| Join now, Benchmark on `m5` | an enroll probes links on ports 50070 to 50078; part 6 holds two of them |
| Start receiver | the receiver binds this machine's LAN address on port 50079; part 6 holds it |
| Apply (Connect a device) | it writes `~/.ssh/config` and `peers.yaml` |
| Plan, with the planner at work | a run of part 6 was in flight at every try, and the page refused, as it should |
| Start run, Stop run, Save as a new placement | a run must not start; a call to `/api/runs/launch` was refused by the permission check of this session and was not tried another way |

## The table

"LAN" is pass 1, "away file" is pass 2.

### Start

| # | page | action | what happens | what should happen |
|---|---|---|---|---|
| 1 | start | `python -m nocturne.dashboard --tracker HOST:PORT` | `error: unrecognized arguments: --tracker`. The dashboard holds no tracker code | tracker mode: hosts, registry, orders and runs go through the tracker with the operator key (D1) |
| 2 | start | default `peers.yaml`, away from home | 1 of 5 machines reachable, the M5 itself. The four LAN peers are home addresses and the probe times out. The M5's own card shows its home address `192.168.1.242`; the machine is at `10.100.102.201` | the list of the tracker; the operator's own address read from the machine |
| 3 | start | `--registry FILE` | Workers, Join now and Benchmark use FILE. Plan and Start run do not pass it on: `plan --auto` and `hybrid_run --auto` read `~/.nocturne/registry.sqlite` | one registry for the page, the plan and the run |
| 4 | any | a request with another Host header, a POST without the page header | 403 and 403 | as now |

### Overview

| # | page | action | what happens | what should happen |
|---|---|---|---|---|
| 5 | Overview | range, model and split filters, Show table (9 charts), Latest runs, All runs | all work. 542 runs in the index | as now |
| 6 | Overview | tile "Machines reachable" | counts `peers.yaml` only: "1 of 5" | counts the agent hosts too |

### Workers

| # | page | action | what happens | what should happen |
|---|---|---|---|---|
| 7 | Workers | the list, LAN | the tracker has `air`, `lior`, `lior2` online (silent 9 to 21 s). The page shows neither `lior` nor `lior2`. `air` reads "Not reachable, last seen 12 days ago", beside "Runs: last 19 Dec, 10:19" | one list of the LAN hosts and the tracker's hosts, with state and seconds since the last sign |
| 8 | Workers | the list, away file | `air` (an agent host, no `ssh`) is drawn as "This machine, operator", "Last seen: always, it runs this page", under "Not available". The page takes "no ssh" to mean "the operator" | an agent host is its own kind: reached through its agent, state from the tracker |
| 9 | Workers | Check engine | `m5`: works, 1.3 s, engine files match. LAN host away: "ssh: connect to host ... timed out" after 8.5 s. Agent host: the page runs the peer's `python3` on the M5 and prints `No module named 'torch'`. It compares the engine hash only | an agent host: the three hashes it announced (engine, net, compute) against the operator's, with the name of the one that differs. Today all three are equal on `air`, `lior`, `lior2` |
| 10 | Workers | Join now, Benchmark | LAN host away: off (not reachable). Agent host: the command the page sends, `registry enroll air` with no `--tracker`, ends with "air is not a LAN host ...; for a host behind an agent give --tracker HOST:PORT". The command line already takes `--tracker` for `enroll` and `bench` | the page sends the order through the agent for an agent host and over ssh for a LAN host |
| 11 | Workers | the join report of a card | `gtx` shows the report of the Surface: "GPU n/a, torch 2.15.0+cpu". Both Windows machines are named `Ohad`, and the match goes by host name before it looks for an address match on another peer | the report whose address is the peer's address; the host name only when no peer has that address |
| 12 | Workers | "Software" and "Address" | from the join report and `peers.yaml`. The Air reads torch 2.15.0 (report of 2026-12-06); its agent announces 2.14.1 | from the inventory the host announced |
| 13 | Workers | power, free memory | not shown. "Memory at join: not read" for `m5` and `air`. The tracker says `lior` is on battery now | power and free memory per host |
| 14 | Workers | "Registry" under a card | the operator's file: `m5` 12 profiles, links to `air`, `gtx`, `surface` on the LAN path only. The tracker's registry: `air`, `lior`, `lior2` are "Joined" with 0 profiles each, one pair with links (`air` and `m5`: lan, relay), and no host `m5`. Two registries that do not agree | one source, the tracker's; the path of each pair from the last link measurement |
| 15 | Workers | Probe now, 24 hours and 7 days | work. A probe round takes 6 s when four hosts time out | as now |

### Connect a device

| # | page | action | what happens | what should happen |
|---|---|---|---|---|
| 16 | Connect | the page | the ssh receiver flow only, with `--coordinator 10.100.102.201`. No join line of a tracker | in tracker mode: the one line `curl -fsSL http://TRACKER:PORT/join \| bash` with Copy, and the new host appears when its agent announces. The ssh flow stays for LAN mode |
| 17 | Connect | macOS and Windows switch, Copy | work | as now |
| 18 | Connect | Start receiver | not pressed. By the code it binds port 50079 of the LAN address. That is also the port of part 6's handoff tool, so today it would end with "address in use" in the log box | as now |
| 19 | Connect | Select a report, Preview changes | work, 0.5 s, nothing written. **Bug:** the newest report is the Surface's (host `Ohad`, `192.168.1.147`). The page names its peer `gtx` and fills "Peer name" with `gtx`. The preview then rewrites the address of `gtx` to the Surface's in `~/.ssh/config` and `peers.yaml`, and Apply turns on. One more click and a confirm would point `gtx` at the Surface | the same rule as row 11: the peer whose address the report carries |
| 20 | Connect | Apply | not pressed | as now, after row 19 |

### New run

| # | page | action | what happens | what should happen |
|---|---|---|---|---|
| 21 | New run | the machine list | LAN: the five peers of `peers.yaml`, four "Not reachable". No agent host. Away file: `air` reads "this machine: holds the model, coordinates", ticked, and the tick is locked | every chosen host, agent hosts too, with how it is reached |
| 22 | New run | Plan, while a run of part 6 is in flight | refused at once: "run T6_15b_single_lior_r2 is in flight; a plan probes the links ...". The guard works | as now |
| 23 | New run | Plan with an agent host | the command the page sends, run by hand for `m5,air`: `plan --auto: ValueError: hosts behind an agent are reached through the tracker: give --tracker HOST:PORT`. It stops before any probe. `plan --auto` takes `--tracker`; the page never gives it | the page gives `--tracker`, and the profiles and links come with no `--profiles` or `--links` file |
| 24 | New run | the planner's home rule (`regplan.homes`) | a peer without `agent: true` is put in the tracker's home. Computed now from what the tracker sees: the planner allows the LAN step for `m5` and `air` (two homes apart) and refuses it for `m5` and `lior`, `m5` and `lior2` (one LAN). Three of five pairs wrong | two hosts share a home when the tracker saw them at the same public address; the operator's own address is the one `whoami` returns |
| 25 | New run | the light probe limit | 3 s (`registry/checks.py`, `TARGET_S`). Recorded, not run again today: `lior` answered in 4.1 s through its agent and was left out (`VERIFY_INTERNET.md` section 11); the Air and `gtx` were left out at 4.0 s in three of seven plans of part 2 (`VERIFY.md` section 25). A host left out is not named as "the limit decided" beside the layout | a limit a WSL2 host meets, the last good answer kept for 60 s, and a line that says which of the two decided |
| 26 | New run | Start run | off while a run is in flight, as it should. By the code the page starts `launch_run` with `--placement` or `--auto` and `--peers`, never `--tracker`. A placement with `lior` is refused: "hosts not in peers.yaml: lior". A placement of `m5` and `air` starts as a LAN run and its preflight goes to the Air's home address over ssh | a net mode run (`hybrid_run --tracker`) when any chosen host is an agent host |
| 27 | New run | Use a placement file | 123 files in 7 groups, the diagram, "Not reachable now: air". The list is ordered by file time, which in a fresh checkout is the checkout time | as now |
| 28 | New run | prompts, evaluation set, Add and Remove a prompt, the estimate | work. The away placements read "No estimate": their runs are not in the index (row 31) | as now, after row 31 |
| 29 | New run | the live panel | it shows the run of part 6, "Started from a terminal. Stop it there". It reads "0 of 3 prompts" and no log line to the end: the log path is taken from the dashboard's own checkout, not from the folder the operator runs in. Seen because this copy runs from the worktree | the folder of the operator process. Phases, shipping bars and tokens of a net mode run: not checked, no such run may start now |

### Runs

| # | page | action | what happens | what should happen |
|---|---|---|---|---|
| 30 | Runs | list, search, four filters, Compare of two runs | work. The comparison is built in 1.0 s and opens | as now |
| 31 | Runs | the 16 runs between homes (`AW_net_*`) | not in the list in a clean checkout. Their `record.json` is not committed, because it holds the public addresses; the copies with names are in `away/records/`. In the main checkout, which has the files, they are listed | the index reads the masked record of a run folder that has none of its own |
| 32 | Runs | a net mode run page (with the masked record copied in) | tiles, the split with `lior`, device states, the timeline, prompts and files all render. Nothing about the network. The record holds it: `network` (steps, the candidates of each host, each router's answers before, during and after, the cleanup) and `link_counters` | the path of each pair, the router answers, and that every link was on its final path before the first request |
| 33 | Runs | "Total time" | "n/a" for the away runs in a clean checkout: `coordinator.log` is not committed | as now; a note that the log is not there |
| 34 | Runs | outcome `shipped` (4 runs `AW_ship_*`) | a red pill with the raw word, as if the run failed | a neutral pill, "Weights shipped" |
| 35 | Runs | the timeline of a run page | every button works: two lanes, one lane, whole window, zoom in and out, earlier and later, the request box, double click. "Drag to move. Double click, or Ctrl and the wheel, to zoom." The wheel alone scrolls the page. No shared axis, no end line | the explorer's interaction (D2) |
| 36 | Runs | two runs on one time axis | no such action | "Open on one time axis" (D2) |
| 37 | Runs | Open run card, Open timeline, the file links | all answer 200 | as now |
| 38 | any | the browser console | one warning when a timeline mounts: "ResizeObserver loop completed with undelivered notifications". No error | as now |

### The tracker's own page

| # | page | action | what happens | what should happen |
|---|---|---|---|---|
| 39 | tracker `/` | the live tracker, read only | the page and the workers answer. `/api/view/runs` gives 0 runs and `/api/view/active` gives none. The page reads the run index of the tracker host's own disk, and the runs are made on the operator's machine | the operator pushes the live line and the two pages of a finished run (D4) |

## What changes the plan

Three points need Ohad's word before D1. Rows 11, 19, 29, 33 and 34 are small and fit into D1 as they are.

1. **The home rule and the probe cache are in a hashed file.** `regplan.py` is in `nocturne/engines/torch_tp/`, so it is in the engine hash, and rule 2 of the prompt says not to touch it. The limit itself (`TARGET_S`) is in `nocturne/registry/checks.py`, outside every hash. Two ways:
   - (a) The page starts the planner through a module of its own that replaces `regplan.homes` and `regplan.light_probe` in the planner process only. This is how `launch_run` already replaces the prompt list. The engine hash stays, every host keeps running. `plan --auto` typed in a terminal keeps the old rule until the engine file is fixed.
   - (b) Write both fixes down and make them in `regplan.py` on a day when every host can pull.
   My choice is (a) now, with (b) written down for later.
2. **"One source" needs a mirror, and the tracker's registry is empty of profiles.** The planner reads a SQLite file; reading HTTP would again be a change to hashed code. So the page copies the tracker's registry into a local file through the GET routes that exist and gives it to the planner with `--registry` (this also fixes row 3). The M5's own 12 profiles go up to the tracker with the operator key. `air`, `lior` and `lior2` have no profile there, so a plan with them estimates or measures until Benchmark has run through their agents. That benchmark cannot run today on the hosts of part 6. It is tested with scratch agents only.
3. **Anything new on the tracker waits for the Air.** If the mirror needs a route the live tracker lacks, and for all of D4, the code is built and tested here on a loopback tracker and works against the live one only after the restart at home.

## Ohad's answers to the three points (2026-12-19)

1. Not (a). The home rule and the probe limit are fixed in `regplan.py` itself, as `[hash]` commits on the branch (rule 2 of `07_DASHBOARD.md` allows it). No module replaces planner functions at run time. The limit stays in `registry/checks.py`.
2. Yes to the mirror. The tracker is the one source. The local file is a copy, refreshed before every plan and passed with `--registry`. The M5's 12 profiles go to the tracker with the operator key.
3. Yes. A tracker change is built and tested on a loopback tracker and deployed when Ohad is home.

Row 19 was fixed first (`72c030b`): a report is matched to the peer that holds its address. The host name decides only when no peer holds the address and exactly one peer fits.

## D1b. The planner faults

Each fault has a test that fails before the fix. The tests are in `tests/bench/test_session14_registry.py` (engine Python), `tests/tracker/test_mirror.py` and `tests/tracker/test_registry.py` (`.venv`). A `[hash]` commit changes the engine hash.

| # | fault | the fix | where | commit | the test | checked how |
|---|---|---|---|---|---|---|
| 1 | The home rule put every host of `peers.yaml` in the tracker's home. The M5 and the Air were planned as a LAN pair from two homes, and the M5 and Lior's laptop were refused a LAN path on one LAN | Two hosts share a home when the tracker saw them at one public address. A host of `peers.yaml` is in the operator's home, and the operator is where the tracker sees it now (`/api/whoami`). An ssh host counts only when its address is on a network this machine is on now. The plan notes name the homes, with no address | `regplan.homes`, `operator_who`, `home_groups`, `lan_ok`; `autoplan` passes `who` | `38562bf` `[hash]` | `test_d1b1_*` (3) | the tests. Not yet repeated against the live tracker (D1 does) |
| 2 | A light probe had 3 s. A WSL2 host answers in 3.5 to 4.2 s and was left out | A probe has 8 s (`PROBE_LIMIT_S`). A good answer of a far host is kept for 60 s (`KEEP_S`) and the host is not probed again. This machine is always asked. The log and the notes say which decided: "answered in 3.9 s (limit 8 s)", "the answer of 23 s ago is kept", or "no answer in 8 s, and its last answer is older than 60 s". The round trip of a pair keeps its 3 s | `registry/checks.py` (`kept`, `decided`), `regplan.request_checks` | `603b229`, `38562bf` `[hash]` | `test_d1b2_*` (2) | the tests, with a stand-in host that answers in 3.9 s |
| 3 | A plan on another machine than the tracker had no record of a host behind an agent and asked for `--profiles` and `--links` files. The agents and the link prober write the tracker's registry, and the planner read the operator's own file | `registry/mirror.py`: `Mirror` has the interface of the local store. A read pulls the rows the copy does not hold. A profile, a device summary or a link written here goes to the tracker too. `open_registry` gives the local file on the tracker host and the copy on another machine. `python -m nocturne.registry mirror --tracker HOST:PORT [--upload HOST,...]` | `registry/mirror.py`, `registry/__main__.py`; one line in `autoplan`, one in `hybrid_run` | `9d24e1f`, `8a75e41` `[hash]` | `test_d1b3_*`, `tests/tracker/test_mirror.py` (10) | against a real tracker on loopback in the tests. Against the live tracker in D1 |
| 4 | `--fresh` probed the link on port 50068. gtx opens 50070 to 50079 | The probe listens on run port 50078, the port `enroll` already uses | `linkprofile.PORT` | `d5fe1ca` `[hash]` | `test_d1b4_*` | the test. Not repeated with gtx: nobody is at that home |
| 5 | gtx holds 32B Q6_K at 50.9 ms per layer. Two repeats by hand gave 137 and 145 | `freshness.contradictions`: the one layer time of a kind against its slope (more than 15 percent of the layer and more than 5 ms apart), and against `alone_ms` (more than half apart). Such a profile is written not valid with the reason. A row written before the check is not read. The state of the host names it, and the fixed test owes the shape again | `registry/freshness.py`, `registry/store.py` | `7906f65` | `test_d1b5_*` (4) | the rule was run over the 36 profile rows of the M5's registry: it marks 6 rows of gtx and none of the M5, the Air or the Surface |
| 6 | The rate is 4 to 39 percent too high | not in this part, on purpose. The calibration comes after part 6 | | | | |

Notes on the rows.

- Row 3, what stays in the copy alone. The tracker takes a profile, a device summary and a link from the operator. It has no route for the inventory of an ssh host of the operator, a request probe, a run observation or a shape. Those rows stay in the copy. `mirror --upload` puts the inventory of the operator's own hosts into the copy from the local registry. A route for them on the tracker is a small change and is left open.
- Row 3, the limit of a pull. The tracker gives at most 500 rows of a host. The first pull reads those. A host with more rows at the tracker is named in the log.
- Row 5, the six rows of gtx: Qwen2.5 14B Q4_K, 32B Q4_K, Q5_K, Q6_K and Q8_0, and Qwen3 8B Q4_K. In the 32B Q6_K row one layer took 406.7 ms, the slope gives 50.9 ms, and the same step alone took 178.5 ms. The card has 8 GB and these layers were timed while memory moved. **A new benchmark on gtx is needed** (`python -m nocturne.registry bench gtx`). It was not run: nobody is at that home, and rule 3 forbids it now. Until then the planner estimates these shapes on gtx from its sane rows or measures at the first request.
- Row 2, one older test changed its expected text, and one keeps `m5` probed: this machine answers at once, so its answer is never kept.
- `tests/tracker/test_tracker.py::test_an_agent_does_not_move_while_a_rank_of_a_run_is_alive` failed once in a full run while part 6 loaded the M5 and passes alone. It is a timing test and no file of it changed.
- `tests/bench/test_session14_measure.py::test_every_recorded_run_of_session_11_...` fails in the worktree before and after: it wants 100 recorded runs and a clean checkout holds 99.
