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

## D5. What changed for each row of the table

"Tests" are `tests/dashboard/test_tracker_mode.py` unless another file is named. "Browser" is the page in a browser against a tracker on loopback with stand-in agents (ports 50181 and 50182; the dashboard on 8103 and 8105). "Live, read only" is the tracker on the Air asked with GET requests and the operator key.

| # | what changed | commit | checked how |
|---|---|---|---|
| 1 | `--tracker HOST:PORT` exists. The page reads the tracker's hosts and registry and gives orders with the operator key. Without a key it is read only and says why | `dca6bb0`, `f61580c` | tests; browser; live, read only |
| 2 | The list is `peers.yaml` and the tracker's hosts, merged. The operator's card shows the address this machine has now | `dca6bb0` | tests; live, read only |
| 3 | One registry for the page, the plan and the run: the copy of the tracker's registry, passed with `--registry` | `9d24e1f`, `8a75e41` `[hash]`, `dca6bb0` | `tests/tracker/test_mirror.py`, `test_d1b3_*`; live: the pull read 13 rows of `air`, `lior`, `lior2` |
| 4 | no change | | the older tests |
| 5 | no change | | |
| 6 | The tile counts the merged list, and its caption says "and on the tracker" | `f61580c`, D5 commit | browser (4 of 5 after a host announced) |
| 7 | One list. A host behind an agent reads "Agent online" or "Agent gone" with the seconds since its last sign | `f61580c` | tests; browser (a silent agent turned to "Agent gone", a late one appeared by itself) |
| 8 | A host behind an agent is its own kind, never "This machine" | `f61580c` | tests; browser |
| 9 | "Check code" of an agent host compares the three announced hashes and names the one that differs | `dca6bb0`, `f61580c` | tests; live: every agent host reads "differs: engine", which is right, because this branch changes engine files |
| 10 | Join now and Benchmark of an agent host go through the tracker; off when the page is read only | `dca6bb0` | the test reads the command the page builds. **Not pressed against a real host** |
| 11 | A join report belongs to the peer that holds its address | `72c030b` | tests of `tests/dashboard/test_dashboard.py` |
| 12 | Software of an agent host comes from the inventory it announced | `f61580c` | browser; live, read only |
| 13 | Power and free memory have rows. Free memory of an agent host reads "not read": the tracker's registry holds no probe row, and it has no route that takes one | `f61580c` | browser. **Open:** a probe route on the tracker |
| 14 | One source, the tracker's registry. "Links between the hosts" gives the path of each pair from the last measurement | `dca6bb0`, `9d48ec0`, `f61580c` | tests; live: `air` and `m5` take the relay (the LAN path was measured and failed, 3.75 h old) |
| 15 | no change | | |
| 16 | "Join through the tracker": the line, Copy, the leave line, the hosts as they arrive | `f61580c` | browser |
| 17, 18 | no change. Start receiver was not pressed | | |
| 19 | The same rule as row 11. The preview names the peer that holds the address | `72c030b` | tests |
| 20 | no change. Apply was not pressed | | |
| 21 | The list holds every host, with how it is reached (ssh or agent) | `f61580c` | browser |
| 22 | no change | | |
| 23 | The page gives the planner `--tracker` and `--registry` when a chosen host is behind an agent | `dca6bb0` | the test reads the command. **Plan was not pressed with real hosts:** it times the M5's GPU |
| 24 | The home rule goes by the address the tracker saw | `38562bf` `[hash]`, `7ab51a8`, `7a58507` `[hash]` | `test_d1b1_*`; live: `air` with `m5` in the operator's home, `lior` and `lior2` in two other homes (they were seen at two addresses) |
| 25 | A probe has 8 s, a good answer is kept 60 s, the notes say which decided | `603b229`, `38562bf` `[hash]` | `test_d1b2_*` |
| 26 | A run with a host behind an agent starts as a net mode run | `dca6bb0`, `f61580c` | the test reads the command. **No run was started** |
| 27 | no change | | |
| 28 | no change in the code. The away runs are in the index now (row 31), so their placements can get an estimate. Not looked at again | | |
| 29 | The live panel reads the log in the folder the operator runs in. It shows the phase and tokens per second so far | `dca6bb0`, `f61580c`, `dd2f74a` | tests; seen with a real run of part 6 in flight (phase "generating", 10 of 11 prompts) |
| 30 | A comparison refuses a run read from a masked copy, with a sentence | `f61580c` | tests |
| 31 | The index reads the masked record of a run folder that has none | `f61580c` | the test counts the 16 away runs |
| 32 | The run page has a section "Network": paths, routers, the final path check, with no address | `f61580c` | tests; browser (0 addresses on the page of `AW_net_pp2_15b_ladder_upnp_r1`) |
| 33 | "Total time" says when the log is not there | `f61580c` | browser |
| 34 | `shipped` is a neutral pill, "Weights shipped" | `f61580c` | browser |
| 35 | The interaction of the explorer is in `lanes.js`: the wheel zooms, a drag moves, Shift and a drag marks a range, a finger drags | `5cf692c`, `350b86e` `[hash]` | `tests/bench/test_session14_pages.py` (4 new tests; 6 fail against the old file); browser |
| 36 | "Open on one time axis" for two ticked runs | `8cccd19` | a test of the page data and of the script; browser (both panels move by wheel, buttons, bar and keys) |
| 37 | no change | | |
| 38 | no change: the one ResizeObserver warning stays | | |
| 39 | The operator pushes the line of the run in flight and the pages of a finished run (D4) | `dd2f74a` | `tests/tracker/test_pushed.py`, `tests/dashboard/test_push.py`; browser. **Not on the Air** |

## D2. The interaction and two runs on one axis

- `lanes.js` took the three additions of the explorer copy (a time axis longer than the run, panels that tell their view, the end line of a run) and the pointer handling. The file holds no color: the outline of a marked range is `palette.SELECT`, and `palette_check` holds it against every color it can lie on (smallest difference 40.1).
- The test harness `tests/bench/lanes_harness.js` sends pointer and wheel events to the renderer under Node and reads the views it took.
- Tokens per second on the pair page is tokens over the window: 5.85 and 14.64 for `V5_k1_r1` and `V5_k3_r1`, the numbers of the hand made site.

## D3. The explorer site from one command

`python -m nocturne.dashboard.site --site DIR RUN_DIR [RUN_DIR ...] [--presets FILE]` (`7f97524`, `docs/DASHBOARD.md` section 15).

- Built from the eleven run folders of the hand made site in 28 s: 126.4 MB of run data, the largest part 15,000,000 bytes, 8 presets.
- Against the hand made site: every number of `index.json` agrees to four digits for all eleven runs; the table and the scope of every run are equal; the lanes are equal but for the two new colors of the range selection.
- One number needed a rule the task text does not give. `V3_r1_tp2_m5_loop_tl_r1` runs two ranks on one GPU. The hand made site has 44.38 s of compute for it, and the sum over the ranks is 83.66 s. The builder counts per device the time in which any of its ranks computes, which gives 44.38 s.
- Tokens per second in the index is the number of the record, as in the hand made site (14.634 for `V5_k3_r1`). The pair page of the dashboard divides by the window (14.64).
- The check for private content: 21 tests in `tests/dashboard/test_site.py`. With the check switched off, 9 fail. It finds an IPv4 address, an IPv6 address in full or with `::`, a hardware address, a home folder path, and a prompt or output text. The check passed on the real build, and the page in a browser holds no address.
- Three of the eleven runs (`AW_net_*`) have no `record.json` in a clean checkout and are built from their masked copies.
- The page was opened from a local web server: the presets, both panels, the wheel and "Up to the faster run's end" work, with no console message.
- Not done: the site was not put on a public host, and the hand made folder was not replaced.

## D4. The guest view

`dd2f74a`, `docs/INTERNET.md` section 14, amendment 1 to ADR-011 (proposed).

- Tracker side: `nocturne/tracker/pushed.py` and four requests in `pages.py`. 7 tests. Without the operator key each of the four answers 403; a guest reads the line, the list and the two pages.
- Operator side: `nocturne/dashboard/push.py`, the flag `--publish`, a row on the run page. 12 tests against a tracker on loopback. With the masking or the operator check switched off, 5 tests fail.
- Browser, scratch tracker on port 50182: the page showed a stand-in run with its phase, its shipping bar and its rate, and the row of two real runs. The run card (4 pictures) and the timeline (10 canvases) of `V5_k3_r1` opened from the tracker. Inside such a page the origin is `null`, storage is refused and a request to the tracker's API is blocked.
- **A run of part 6 was seen by the scratch scene.** The dashboard of the scene ran with the default `--publish pages` on the M5, so it sent the line of `T6N_15b_tp2_m5_lior_lgc_r1` to the scratch tracker on loopback. Nothing left the machine and nothing was run on a host. It read the process list and the log of that run every 2 s for about four minutes.
- The pages of real runs held no address (0 masked). The masking is tested with a page that holds three, and with an IPv6 and a hardware address.

## What was not checked, and what stays open

- No button that starts something on a real host was pressed: Join now, Benchmark, Plan, Start run, Start receiver, Apply.
- Nothing was deployed. The tracker on the Air runs the code of before part 7.
- The page script (`app.js`) is checked in a browser by hand and by tests that read its source. No test drives a browser.
- The upload to the live tracker sent the device summary of `m5` with its 12 profiles. Ohad's word named the 12 profiles.
- Before a plan the page sends the profiles of every ssh host of `peers.yaml` to the tracker (`upload_own`), not of `m5` alone.
- The tracker takes no inventory of an ssh host, no probe, no run observation and no shape. These stay in the copy.
- A pull reads at most 500 rows of a host.
- The copy holds a row that was sent up twice.
- gtx needs a new benchmark: six of its profile rows contradict themselves and are not read.
- `experiments/dashboard/` of the main checkout holds net mode runs whose records carry public addresses. They must not be committed as they are.
- The tracker's own page shows the address it saw every host at ("Seen from"). That is older than part 7 and was left as it is.
- The rate of the planner is 4 to 39 percent too high (row 6 of D1b): left for after part 6.

## The `[hash]` commits

Seven, all of the engine hash: the five of the part and two of the review (`fca44f1`, `0077d4f`). None changes a file of the networking hash or of the compute hash, so the profiles of the registry stay fresh.
The table with what each changes is in `DEPLOY_DASHBOARD.md` section 1. A script over `a826bf0..HEAD` found 12 changes of hashed files, all inside these seven.

| commit | files |
|---|---|
| `38562bf` | `regplan.py`, `autoplan.py`: the home rule, the probe limit |
| `8a75e41` | `autoplan.py`, `hybrid_run.py`: the registry is opened by the mirror rule |
| `d5fe1ca` | `linkprofile.py`: the link probe port 50078 |
| `7a58507` | `regplan.py`: the home rule calls `placement/paths.homes` |
| `350b86e` | `palette.py`, `palette_check.py`: the color of the range selection |
| `fca44f1` | `regplan.py`, `autoplan.py`: a profile measured for a plan is validated (review H6) |
| `0077d4f` | `regplan.py`, `autoplan.py`: the copy reads the tracker at once after an agent wrote it (review M5) |

Hashes of the branch at `fb8f846`: engine `7e28cb8292a6`, networking `80afab2f2052`, compute `dad1580611c2`. The hosts on the tracker (`air`, `lior`, `lior2`) announce engine `1ef69edc03ea` and the same two others (read 2026-12-19 15:40, a GET).

## What needs Ohad at home

The exact order, one block per machine, is `DEPLOY_DASHBOARD.md`. In short:

1. The merge of `dashboard-tracker` into `main`, by his word, after part 6 has stopped. The branch holds `main` up to `b7bbf53`, so it is a fast forward when `main` has not moved.
2. The Air: its tracker and agent run from the code copy `~/.nocturne/src`, not from a git checkout. The new code is copied from the M5 over the LAN, then the tracker is restarted from Terminal. An earlier version of this section said "pull"; that would change nothing there.
3. The restart is the Air's join. The join line must not be pasted on the Air against its own tracker (it empties the code folder the tracker serves). `lior` and `lior2` join again with the one line.
4. `--publish` is a dashboard flag on the M5. The tracker gets no new flag.
5. His decision on amendment 1 to ADR-011: as written, with `--publish live` as the default, or rejected.
6. A new yes for port mappings on Lior's router before a plan or a run with `lior`.
7. A new benchmark on gtx when somebody is at that home.

## The suites, in the worktree (2026-12-19)

Both ran at low priority (`nice -n 19`), because runs of part 6 were in flight on the M5.

| suite | command | when | result |
|---|---|---|---|
| the repository suite | `.venv` Python, `pytest tests` | 14:24 to 14:27, on the last code commit (`66074f9`) | 619 passed, 19 skipped, 1 failed |
| the engine suite | the engine Python, `pytest tests/bench tests/placement tests/net` | 14:16 to 14:24 | 940 passed, 12 skipped, 1 failed |

- The one failure is the same in both and is older than this part: `tests/bench/test_session14_measure.py::test_every_recorded_run_of_session_11_...` wants 100 recorded runs of session 11, and a clean checkout holds 99.
- The engine Python has no `fastapi` and no `uvicorn`, so `tests/tracker` and the tests of the dashboard that start a tracker run under `.venv` only. `pytest tests` under the engine Python stops at collection for that reason.
- The engine suite was running while `66074f9` was made. That commit changes files of `nocturne/dashboard` only, which no test of the engine suite reads.
- Part 6 was measuring during both. If a run of part 6 between 14:12 and 14:28 looks slower than its neighbors, these suites are a possible reason.

## After the close: the review, the mutation check, the merge (2026-12-19, 14:50 to 16:00)

Ohad's list of six steps. All in the worktree. Part 6 ran in the main checkout the whole time. Nothing was merged into `main`, nothing pushed, no host touched. The live tracker was read with GET only.

### Step 1. The Codex review

- Codex reviewed `1c0ccf7` and wrote `REVIEW_DASHBOARD.md`: 8 high, 9 medium, 2 low. Its word: hold the merge and the guest deployment.
- Every finding has an answer in that file ("Answers"), with the commit and the tests. All 19 are fixed, each with a test. What stays open is listed there and in `DEPLOY_DASHBOARD.md` section 11.
- The commits, oldest first: `041c534` (H1, H2), `43a5840` (H3), `166362e` (H4), `f96b46d` (H5), `fca44f1` `[hash]` (H6), `d9c45a9`, `e582158` (H7, H8), `e617890` (M3, M4), `0077d4f` `[hash]` (M5), `aee1d54`, `af2b8c4` (M9, L2), `7b290b9` (M6), `44ca47d` (M7), `fd281f6` (M8), `dab7926` (L1), `a5fd613` (M1, M2), `a6895ba` (the answers).
- The fixes were not reviewed again by Codex.

### Step 2. The mutation check

The tool is `mutate_dashboard.py`, as `mutate.py` of part 1: it copies `nocturne/` and `tests/` to a scratch folder, makes one change, runs the tests of that code, and writes which test failed first. The result is `mutation_dashboard.json`.

| file | mutations | caught at first | caught at the end |
|---|---|---|---|
| `nocturne/registry/mirror.py` | 56 | 55 | 56 |
| `nocturne/registry/checks.py` | 25 | 25 | 25 |
| `nocturne/registry/freshness.py` (the contradiction rule) | 10 | 10 | 10 |
| `nocturne/registry/store.py` | 3 | 3 | 3 |
| `nocturne/placement/paths.py` (the home rule) | 11 | 11 | 11 |
| `nocturne/engines/torch_tp/regplan.py` (`homes`, the probe limit, the measured profile) | 12 | 12 | 12 |
| `nocturne/dashboard/push.py` | 40 | 39 | 40 |
| `nocturne/dashboard/site.py` | 48 | 47 | 48 |
| all | 205 | 202 | 205 |

- **First round, on `1c0ccf7`:** 155 mutations, 129 caught, 26 survived (mirror 8, checks 3, the contradiction rule 2, the home rule 1, regplan 3, push 5, site 4). Each survivor got a test (`0f89b07`).
- **Second round, on `0f89b07`:** 200 mutations (the 155 and 45 of the review fixes), 197 caught. The three survivors:
  - a tracker that names no generation and holds no row of a host the copy read was taken for the same registry: `test_h7_a_registry_that_holds_no_row_of_a_host_the_copy_read_is_another_registry`;
  - a run with no readable record was checked as if it had no text: `test_a_run_with_no_readable_record_is_a_run_whose_texts_are_not_known`;
  - a warm-up request of the record was not looked up in the prompt sets: `test_h3_a_warm_up_request_of_the_record_is_looked_up_in_the_prompt_sets`.
- The three were run again with the new tests: caught. Five mutations of the workload file rule (below) were added after the round: caught at first.
- No mutation was called equivalent. The rounds ran at low priority.

### Step 3. `main` merged into the branch, in the worktree

- `fb8f846`: `main` up to `b7bbf53`. No conflict. `main` had changed `docs/CURRENT_CONTEXT.md`, `docs/LEARNING_RESOURCES.md` and files under `experiments/` only, no code.
- Both suites on the merged branch, at low priority:

| suite | when | result |
|---|---|---|
| the repository suite (`.venv` Python, `pytest tests`) | 15:34 to 15:37, at `fb8f846` | 679 passed, 20 skipped, 1 failed |
| the engine suite (the engine Python, `pytest tests/bench tests/placement tests/net`) | 15:37 to 15:45, at `fb8f846` | 950 passed, 12 skipped, 1 failed |
| the repository suite again, after the four tests and the site rule added later (`9eb654e`, `59ee39a`) | 15:49 to 15:52 | 683 passed, 20 skipped, 1 failed |

- The engine suite was not run again after `fb8f846`: the commits after it change `nocturne/dashboard/site.py`, tests and Markdown, which no test of the engine suite reads. The hashes did not move (engine `7e28cb8292a6`).
- The one failure is the old one in both (`test_every_recorded_run_of_session_11_...`: 99 recorded runs where it wants 100).
- **Repeated after part 6 stopped** (Ohad's word, 2026-12-19): `a96816f` holds `main` up to `0ea1073`, no conflict, files under `experiments/` only. On it: the repository suite 15:53 to 15:56, 683 passed, 20 skipped, 1 failed; the engine suite 15:56 to 16:03, 950 passed, 12 skipped, 1 failed. The same old failure in both.
- The fix list that is not part of the merge day is in `DEPLOY_DASHBOARD.md` section 11. Added on Ohad's word: a rank that dies before it dials leaves the coordinator waiting 600 s.

### Step 4. No record with a public address from `experiments/dashboard/`

- `841ce10`: git ignores `record.json` and `job.json` under `experiments/dashboard/runs/`. The dashboard writes a masked copy to `experiments/dashboard/away/records/` (`runs.keep_masked`), and a checkout without the record reads the copy. `docs/DASHBOARD.md` section 17.
- `tests/dashboard/test_private_records.py`, four tests: git ignores the two files and not the copy; no file of `experiments/dashboard` that git holds has a public address; the copy has none and keeps the rest; the dashboard writes it.
- **The limit.** The rule is on the branch. Until the merge, the main checkout has no such rule, and its untracked `experiments/dashboard/` holds 156 files, 7 of them (`record.json`) with a public address (read only, names only). A `git add -A` there before the merge would take them. `git add -f` passes the ignore rule at any time; the second test then fails.

### The explorer site, built again

- The eleven run site was built again on the final code: 126.4 MB, 17 data files, byte equal with the build after H3. `index.json` differs in one field: `prompts_id` is now the workload id (M9), the same for all eleven.
- **Found on the way.** In a clean checkout the three `AW_net_*` runs have no `job.json` (it holds a public address and is not committed), so the build refused them: the text of their warm-up request was not known. Fixed outside the hashes: the check also reads the workload file a record names, when this checkout holds that file with the sha256 the record wrote (`site.workload_prompts`). A file with another hash, or outside the checkout, gives nothing. The build now passes without `--unchecked-inputs`. The same rule serves the guest view (`push.texts_of`).

### Step 5. `DEPLOY_DASHBOARD.md`

Written. What was run for it, all on the M5 and on loopback:

- The code archive a tracker serves, `join.sh`, `page.html` and the start script were unpacked into a scratch folder. A tracker started from that folder on `127.0.0.1:50591` served `healthz`, the page, `/join`, the archive (136 files) and the registry state with its generation. The hashes of the folder equal the branch's.
- A tracker whose code folder is gone serves an archive of 0 files. That is why the join line must not be pasted on the Air against its own tracker.
- The bundle steps for gtx were run on a scratch clone (`a826bf0` to `fb8f846`, 20 MB).
- The hash check block was run against the live tracker (a GET): `differs: engine` for the three hosts, as expected before a deploy.
- Not run: any `ssh` or `scp` line, any line on the Air, on `lior`, `lior2` or gtx, the dashboard against the live tracker with the new code, a plan, a run.

### Not done, not shown

- No merge into `main`, no push, no deploy. The tracker on the Air runs the code of before part 7.
- No second Codex review of the fixes.
- Amendment 1 to ADR-011 is still proposed. The default of `--publish` is still `pages`.
- The checks of `DEPLOY_DASHBOARD.md` section 9 need the real hosts.
- The main checkout's `.git` folder shows files that iCloud duplicated (names ending in " 2") and leftover `tmp_obj_*` files (`git count-objects -v`). Not touched. Worth a look by Ohad before the merge.

## The merge and the deploy (2026-12-19, 16:03 to 16:25)

On Ohad's word, after part 6 stopped. The order is `DEPLOY_DASHBOARD.md`. Each block was done with him, one machine at a time.

| step | who | result |
|---|---|---|
| The merge into `main` | Claude Code, in the main checkout | A fast forward to `01c0917`. The three files Ohad holds modified there were not touched. Hashes of `main`: engine `7e28cb8292a6`, networking `80afab2f2052`, compute `dad1580611c2`. Not pushed |
| The Air: stop | Ohad, in Terminal on the Air | The tracker no longer answered on the LAN; no Nocturne process on the Air |
| The Air: new code | Claude Code, from the M5 over ssh and scp (files only) | The archive of 136 files, `join.sh`, `page.html`, the start script. The old code is kept in `~/.nocturne/src_before_part7`. The three hashes read on the Air equal the M5's |
| The Air: start | Ohad, in Terminal on the Air | `air` online, "same" on the three hashes. The M5 is still the operator. The registry state names a generation. The guest view routes answer |
| `lior` joins again | Ohad, in a shell on `lior`, with a line that reads the tracker address from the agent's own config | `lior` online, "same" on the three hashes |
| `lior2` | not done | Listed as gone since the restart. Its engine hash is the old one |
| gtx | not done | ssh from the M5 timed out. The pull waits |
| The dashboard on the M5 | Claude Code, `--tracker` on the LAN address, `--publish live --no-enroll` | Tracker mode with the operator key, not read only. No public address on Overview, Workers, Connect a device and New run. No console error |

### The checks

- **Equal hashes:** `air` and `lior` equal the M5. `lior2` and gtx are not checked (off or not reachable).
- **A plan from the page, 1.5B, `m5` and `air`:** a layout, "One rank on m5", from the tracker's registry. The plan card says: "air: 12 profiles sent to the tracker". Those are the Air's profiles of the M5's own registry (the Air is also an ssh host of `peers.yaml`), sent up before the plan as `upload_own` does for every ssh host.
- **One 1.5B run from the page:** `D_auto_Qwen2.5-1.5B-Instruct_single_1m_k1_20261219-162018`, one rank on the M5, 1 prompt, 128 tokens, 29.86 tokens per second, completed. A function check, not a result row.
- **Live on the tracker:** the tracker's `/api/view/active` was read once a second from the M5 during the run. 13 of 32 reads held the run: planning, ranks ready, generating, writing the record (1 of 1 prompts, 128 tokens, 32.0 tokens per second), then gone. No public address in any line. This is the data the tracker's page draws. The page itself was not looked at in a browser during the run.
- **A plan from the page, 7B, `m5`, `air`, `lior`** (16:23 to 16:24, 93 s, on Ohad's yes for Lior's router that day): a layout, "One rank on m5". The M5's budget of 16.7 GB holds the model (15.8 GB planned), so the smallest group is one host. 14 layouts compared, 11 fit; the best with more hosts is PP `m5 0-27 / air 27-28` at 6.74 tokens per second against 7.59 for the M5 alone.
  - No host was left out. `lior` (WSL2) answered the light probe inside the limit.
  - Homes as the tracker sees them: `m5`, `air` in one, `lior` in another. `m5 - air` is priced on the LAN (8.0 ms, 15.7 to 17.2 MB/s), which is the home rule fix at work.
  - `lior` had no profile: the plan measured the 7B shape on it now, through its agent, and its device summary. Both are in the tracker's registry.
  - `m5 - lior` and `air - lior` had no link record: probed now, both on the relay (20.8 ms and 2.0 to 3.4 MB/s; 14.0 ms and 8.7 to 9.1 MB/s). No link on a mapped port was recorded. Whether Lior's router was asked cannot be read from here.
  - **Seen, not fixed:** the Air's profile was priced from a row that the registry itself calls stale ("torch changed (2.15.0 to 2.14.1)"). The 12 rows were measured over ssh with the Air's other Python and went up to the tracker before the first plan. The plan table says so in its "where the numbers come from" lines; it did not measure the Air again. The choice here does not hang on it (the Air is in no chosen stage).

- **A plan from the page, 32B Q4_K_M, `m5`, `air`, `lior`** (16:26, 10 s, plan only): the model does not fit one host, and the plan is PP `m5 0-44 / lior 44-64`. Predicted 0.06 tokens per second (17 s per token), "estimated, low confidence": `lior` has no profile of this shape, and the page says to benchmark it and plan again. Shipping to `lior`: 6.58 GB over the relay at 3.39 MB/s, about 32 minutes, with the planner's warning to ship once with `--ship-only`. Every layout of the table is between 0.05 and 0.08 tokens per second; PP `m5 0-50 / air 50-64` is 0.05. Not run.

- **One 7B run from the page over `m5` and `air`** (16:31 to 16:33): `D_auto_Qwen2.5-7B-Instruct_PP_2m_k1_20261219-163119`, completed. A function check, not a result row.
  - How the Air got layers. With "Allow more machines than needed" alone the plan stays "One rank on m5" (4 layouts, 3 fit; 7.59 tokens per second against 6.74 for PP `m5 0-27 / air 27-28`), because the M5 alone is predicted faster. The M5's budget was then set to 12 GB on the page. The model no longer fits one host, and the plan is PP `m5 0-22 / air 22-28` (3 layouts, 2 fit), predicted 6.50 tokens per second and 150 ms per decode step.
  - The run: 1 prompt, 83 tokens (it stopped at the end of text), 5.55 tokens per second, 164 ms per decode step, 7,208 bytes per step (7,192 predicted), 2 frames per step as predicted. 166 frames checked at both ends, none differ. Nothing shipped: the Air took its 3.887 GB from its slice cache. Total time on the run page 1 min 51 s, of which 84 s pass between the plan and the first rank.
  - The stale row of the Air was wrong by a wide margin. The plan priced the Air at 5.27 ms per layer; the run observed 9.09 (the M5: 4.28 priced, 4.43 observed). The observation went to the registry. This is the item of the fix list at work: the plan did not measure the Air again.
  - **This was not a net mode run.** The Air is also an ssh host of `peers.yaml`, so the page started its rank over ssh on the LAN, and the record has `network: None`. A rank started through an agent from the page is still not shown. Only a plan that takes `lior` gives that.
  - Live on the tracker: 99 of 124 reads of `/api/view/active` held the run: planning, hashing the weights, ranks ready, generating, writing the record (1 of 1 prompts, 83 tokens, 5.53 tokens per second). No address in any line. The token count stayed 0 while the one prompt was generating; it moves when a prompt ends.

- **One 1.5B run from the page over `m5` and `lior`, a net mode run** (16:38 to 16:39, on Ohad's word): `D_auto_Qwen2.5-1.5B-Instruct_PP_2m_k1_20261219-163822`, completed. A function check, not a result row.
  - The plan. `m5` and `lior` ticked, the M5's budget set to 3.2 GB on the page so the model needs two hosts: PP `m5 0-25 / lior 25-28`, predicted 13.1 tokens per second and 69 ms per decode step. "Estimated, low confidence": `lior` has no profile of this shape, its time per layer (2.45 ms) comes from its device summary and its 7B profile. A first plan with 2.5 GB gave `m5 0-18 / lior 18-28` and was not run.
  - The page started `hybrid_run --tracker`, and the rank of `lior` was started through its agent. Three run files of `lior` came back through the tracker (30,720 bytes).
  - The run: 1 prompt, 128 tokens, 13.15 tokens per second, 67 and 69 ms per decode step on the two ranks, 3,112 bytes per step (3,096 predicted), 2 frames per step as predicted. 256 frames checked at both ends, none differ. Observed: `m5` 1.31 ms per layer, `lior` 2.46. Total time on the run page 48 s.
  - Nothing shipped: `lior` held the 0.748 GB of its slice in its cache from the runs of part 6. The plan had priced 3.7 minutes of shipping through the relay.
  - Paths: both links (`c1`, `d0.1`) took the relay and stayed on it. Neither router answered UPnP or NAT-PMP, so no port was mapped on either side. Every link was on its final path 2.2 s before the first request. Both ends are away from the tracker host, so every byte crossed the Air's link twice.
  - The run page has the section "Network" (a net mode run, the ladder, the path of each pair and why) and shows no public address. `record.json`, `job.json` and `coordinator.log` of this run hold public addresses; `record.json` is ignored by git (the rule of step 4), and the run folder is not committed.
  - Live on the tracker: 46 of 65 reads of `/api/view/active` held the run: planning, opening ports, connecting the hosts, ranks ready, generating, writing the record (1 of 1 prompts, 128 tokens, 12.8 tokens per second), with the shipping line of the rank of `lior` (0 of 0 bytes to send). No address in any line.

### Found in the checks, fixed

- The run page read "Total time 24 h 0 min" for the 1.5B run. The log of a run started from the page begins with the lines of the plan, one second before the start the record names, and `runs.log_end` took that step back for midnight. Now a day is counted only when the clock moves by more than half a day between two lines, in either direction. Test: `test_log_end_does_not_take_a_plan_line_a_second_before_the_start_for_midnight` (fails without the fix). Outside the code hashes. After a restart of the dashboard the page reads 14 s.

### Not done

- The push, `lior2`, gtx, and the pages of a run on the tracker (the dashboard runs with `--publish live`). The tracker's page itself was not looked at in a browser during a run; its data route was read.
- No run from the page shipped weights through the relay, and none took a mapped port: every host had its slice in the cache, and no router answered.
- The tracker port of the Air is open to whoever reaches it. No sign in. Security is deferred by ADR-009.
