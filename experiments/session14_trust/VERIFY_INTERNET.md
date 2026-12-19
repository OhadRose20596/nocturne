# Session 14, part 0: verification record

Kept while the work of `03_INTERNET.md` goes on. Written by Claude Code on the M5. Line numbers are those of commit `580f79d`, before any change of this part.

## 1. What the engine does today (section 0 of the prompt)

| point of the prompt | found | where |
|---|---|---|
| A rank binds the `bind` address of its host, and every peer connects to that same address | Holds. One address per host. It is used to listen and to connect | `launch.py:46` (`host_addrs` reads `bind`), `plan.py:585` (`listen_addrs`), `hybrid.py:880` (`address`: `127.0.0.1` on the same host, else `hosts[host]`), `hybrid.py:894` and `hybrid.py:1114` (the two connects) |
| There is no address for reaching a host from outside its home | Holds. `networks` in `peers.yaml` is read by the bench and the join tool only, never by the engine | `operate.py:99` |
| The coordinator starts remote ranks, the profile and the link probe over ssh | Corrected. It is the operator that does this. The coordinator process needs no ssh | ranks: `operate.py:244` and `bench/runner.py:38`. Profile: `profile.py:315`. Link probe: `linkprofile.py:59`. Preflight, collect, stop: `hybrid_run.py:294`, `operate.py:305`, `operate.py:328` |
| The listeners accept any peer | Holds. A connection needs only a HELLO frame with a role and a gid | `hybrid.py:846` to `hybrid.py:862`, `transport.py:248` |
| No frame is deserialized with pickle | Holds for every frame kind. Table below | section 1.1 |
| Weight slices are cached by sha256, a cut shipment resends only the missing slices | Holds, per slice. A slice that was cut in the middle is dropped and sent again whole | `shipping.py:296` (`cached`), `shipping.py:317` (the need list), `shipping.py:348` (temporary file), `shipping.py:373` (rename after the sha256 matched), `shipping.py:378` (the part file is removed on any abnormal end) |

Two things that the last point hides, for B7:

1. The unit of a resend is the slice, not the chunk. The largest slice of Qwen2.5 7B in bf16 is the embedding, about 1.09 GB when one rank holds all of it. At a home upload of 2.5 MB/s that is 7 minutes of work lost by a cut near its end.
2. Nothing resumes by itself. A cut shipment ends the run (`ENGINE_DESIGN.md` section 8). The next run sends what is missing.

### 1.1 How every frame kind is decoded

Searched `nocturne/` and `scripts/` for `pickle`, `marshal`, `dill`, `shelve`, `torch.load`, `allow_pickle`, `yaml.load(`, `eval(` and `exec(`.
Hits: `np.load` of `first_logits.npz` in `hybrid_run.py:395` and `hybrid_run.py:740` (a local file written by the same run, `allow_pickle` stays at its default, False), and `exec` in `bench/check/graders/code.py:22` (the code grader of the bench, not on any link). Every YAML read is `yaml.safe_load`.

| kind | payload | decoded by | where |
|---|---|---|---|
| every frame | 16 byte header, dims | `struct.unpack` | `transport.py:201`, `transport.py:202` |
| HELLO | JSON | `json.loads` | `hybrid.py:862` (hybrid), `engine.py:359` (the two rank engine), `microbench.py:60` |
| PLAN | JSON | `json.loads`, then `RankSpec.from_json` (a dataclass constructor) and `config_from_json` | `hybrid.py:947`, `plan.py:236` |
| WEIGHTS manifest | JSON, sha256 fields checked as 64 hex digits before they name a file | `json.loads`, `check_manifest` | `shipping.py:312`, `shipping.py:273` |
| WEIGHTS need | JSON list of integers, range checked | `json.loads` | `shipping.py:246` |
| WEIGHTS chunk | raw bytes, CRC32 in the header | written to a file | `shipping.py:352` |
| WEIGHTS end, done | none | header fields | `shipping.py:338` |
| WEIGHTS ack | a reason as text | `bytes.decode` | `shipping.py:265` |
| READY, ERROR | JSON | `json.loads`; an ERROR text is also only decoded | `hybrid.py:1152`, `hybrid.py:1198`, `hybrid.py:1400`, `shipping.py:243`, `probe.py:50` |
| CLOCK | two int64 | `struct.unpack` | `clock.py:53` |
| TOKEN | int64 values | `numpy.frombuffer` | `hybrid.py:742` |
| HIDDEN | raw values in the dtype of the header | `numpy.frombuffer` (dtype name from a fixed table) | `hybrid.py:743`, `engine.py:57`, `transport.py:48` |
| ALLREDUCE | raw values | `torch.frombuffer` | `hybrid.py:462`, `hybrid.py:147` |
| HEAD | index and value in the header, optional logits | header fields, `torch.frombuffer` | `hybrid.py:1203`, `hybrid.py:1205`, `hybrid.py:1410`, `hybrid.py:1412` |
| METRICS, RESET, SHUTDOWN | none | | `hybrid.py:822` to `hybrid.py:830` |
| METRICS_REPLY | JSON | `json.loads` | `hybrid.py:1467`, `engine.py:315` |
| PROBE | random bytes, or a JSON command, or a JSON result | none, `json.loads` | `probe.py:126`, `probe.py:141`, `probe.py:174` |
| STEP (the two rank engine of session 4) | raw values | `numpy.frombuffer` | `engine.py:383` |

Result: no frame is deserialized with pickle. The stop condition of the prompt does not apply.

Found on the way, and handled in this part because the port will face the internet:

- `Link.recv` allocates the payload length of the header before it knows who sent the frame (`transport.py:167`). One 16 byte header can ask a rank for 4 GiB. The new handshake reads the first frame of a connection with a size limit, before anything else is read from it (`docs/INTERNET.md` section 5). The old path is unchanged.
- A dtype code outside the table raises `KeyError` in `transport.py:215`. That ends the link, which is the right outcome.

## 2. What was built (section 2 of the prompt)

Design first: `docs/INTERNET.md`. Decisions: `docs/DECISIONS.md` (ADR-005 superseded, ADR-009 accepted with an amendment, ADR-010 accepted by Ohad on 2026-12-09).
Everything below was built and tested on the M5 alone, on loopback. Nothing crossed a home router.

| step | where | how it was checked |
|---|---|---|
| B1 tracker | `nocturne/tracker/`, `nocturne/registry/store.py` | `tests/tracker/test_tracker.py`, `test_registry.py`; a tracker on `127.0.0.1:50181` used by every run of section 5 |
| B2 worker agent | `nocturne/worker_agent/`, `nocturne/net/orders.py`, `hostside.py` | `tests/tracker/` with a stub engine; a real agent on the M5 under the name `guest` (runs I0_guest_cold_r1, I0_joined_r1); one `fixed_test` order of the 1.5B shape, 8.6 s, profile read back from the registry |
| B3 engine over the ladder | `nocturne/net/ladder.py`, `handshake.py`, `connector.py`; net mode in `hybrid.py` | `tests/net/test_net.py`; `tests/bench/test_session14_net.py` (a net mode run on every step equals a LAN run in tokens and link counters) |
| B4 relay | `nocturne/net/relay.py` | `tests/net/test_net.py`; the overhead in section 5 |
| B5 port mapping | `nocturne/net/portmap.py` | `tests/net/test_portmap.py` with a fake NAT-PMP router on loopback UDP and a fake UPnP client. **No real router was asked** (section 7) |
| B6 planner and record | `nocturne/net/netlinks.py`, `pathrec.py`, `nocturne/placement/paths.py`, `autoplan.py`, `card.py` | `tests/net/test_paths.py`, one test in `tests/bench/test_session14_net.py`; `netlinks` on loopback; the run card of I0_guest_cold_r1 |
| B7 weights | `shipping.py` (progress lines), `hybrid.py` (`--ship-only`), `nocturne/net/shipview.py`, the dashboard bar | `tests/bench/test_session14_net.py` (ship only, then a run that ships nothing; a cut shipment sends only the missing slices) |
| B8 join and leave | `nocturne/tracker/join.sh` | `tests/tracker/test_join.py` (`--leave` on a scratch HOME); section 6 |
| B9 read only page | `nocturne/tracker/pages.py`, `page.html` | `tests/tracker/test_tracker.py`; opened in a browser against real runs |
| B10 guest page | `docs/GUEST_JOIN.md`, `docs/he/GUEST_JOIN.md` | read against what the script prints. The rehearsal with a real guest is step 4 of section 3 |

Deviations from the prompt, each on purpose:

1. **Every link starts on the relay.** The prompt lists the relay as the last step. The two ends cannot agree on time limits alone, so both dial the tracker first and negotiate the direct steps over that channel (`docs/INTERNET.md` section 7). The order in which paths are preferred is the prompt's.
2. **Hole punching is not built.** The step exists and reports "not built", as the prompt allows.
3. **PCP is not built.** A PCP router answers a NAT-PMP request, so NAT-PMP covers it.
4. **The tracker serves its own read only page**, not the dashboard's pages. It reads the dashboard's run index. The dashboard itself stays on `127.0.0.1` and is the only place a run can be started from.
5. **A scratch home folder stands in for a scratch user.** A new macOS user needs sudo. The join script uses only `$HOME`, so a changed `HOME` exercises the same code.
6. **The operator of a net mode run must sit on the tracker's machine**, and the coordinator on a host the operator reaches over a shell. Orders are accepted from the tracker's own machine only.
7. **The agent can be told never to ask the router** (`--no-map`). The prompt does not ask for it. A guest should be able to say no.
8. **Orders `host_probe`, `map_ports` and `unmap_ports`** were added to the list of the design. `start_rank` no longer asks the router by itself.
9. **`launch.py` is unchanged.** It is the in-process launcher of the bench adapter. Since session 10 a run of `hybrid_run` starts its coordinator through `coordinate.py`, and that is where net mode enters.

The WSL2 question of B2: outbound connections need no mirrored mode. A mapped port does. The reasoning is in `docs/INTERNET.md` section 4. It comes from documentation and was not run on a WSL2 host.

## 3. The old gate: a run without the new options is the run of before

The same loopback run on two engines. Placement `placements/I0_pp2_15b_bf16_loop.yaml` (1.5B bf16, PP 2, both ranks on the M5), `--subset 4 --tokens 16 --long 1 --fixed 64 --reference`, no new option.

| run | engine |
|---|---|
| `runs/G0_gate_580f79d_r1` | commit 580f79d, the last one before this part, unpacked with `git archive` into a scratch folder and run from there (so its record has no git sha) |
| `runs/G0_gate_newcode_r1` | the working tree at the end of this part, run id of the same length |
| `runs/G0_gate_new_r1` | the same working tree, a run id 4 characters shorter |

Result, old against new with the run id of the same length:

- Outcome completed in both. 5 prompts, 79 tokens, the tokens are equal.
- `frames` of the record is equal: 2.0 frames and 3112 bytes per decode step over 74 decode steps. Prefill frames as predicted in both.
- The links are the same, and 38 of the 40 counters of the two ranks are equal: frames sent and received on every link, frames per kind, bytes on the data link, bytes of the decode steps, bytes from the coordinator to the rank on the control link (52,613 in both).
- 2 counters differ by 2 bytes: the bytes from the rank to the coordinator on the control link (1,524,814 against 1,524,816, the same frame from both ends). This direction carries READY and METRICS_REPLY, which are JSON text of measured values (pid, load time, memory). Their length changes from run to run on one engine. `G0_gate_new_r1`, the new code again, has 1,524,814, the old engine's number.
- With the shorter run id the coordinator's bytes are 52,609: 4 bytes less for 4 characters less. The run tag travels in the PLAN frame, on both engines.
- The keys of `record.json` and of its `args` are equal. `job.json` and `plan.json` are equal apart from the run id. The two run folders hold files of the same names.

So a run without `--tracker` sends the frames of before, and the bytes of before wherever the bytes do not depend on a measured value or on the run id.
Beside this measurement, `tests/bench/test_session14_net.py` holds the gate for net mode itself: a net mode run on each step (`lan`, `mapped`, `reverse`, `relay`) gives the tokens and the data link counters of the LAN run of the same tiny model. The one difference is by design: a LAN data link starts with a 42 byte HELLO frame, and in net mode the handshake takes its place.

An earlier measurement of the same gate in the middle of the work (run id `gate_r1` on both engines, in a scratch folder, not kept) had no difference in any counter.

## 4. Tests

| suite | Python | what | result on the final code |
|---|---|---|---|
| `tests/net/test_net.py` | `.venv` | ladder with fake hosts with every step failing in turn, candidates and homes, handshake (good token, bad token, wrong job, too long, too slow), relay splice, counters, cap, third connection, a half without a partner, the connector on every step, reverse dial for control and data links | pass |
| `tests/net/test_portmap.py` | `.venv` | NAT-PMP client against a fake router (add, another outside port, remove, refusal, silence), the mapper (state file, renew at half the lease, a failed renewal, cleanup after a crash, a router that is gone, remove at stop, a refusing router, no router, carrier NAT, a mapping by hand), UPnP through a fake client | pass |
| `tests/net/test_paths.py` | `.venv` | pairs of a layout, path and rate per pair, bytes and time to ship, the plan table with and without paths, the link profile per path type, the record of a run's paths, the warnings, the run card | pass |
| `tests/tracker/` | `.venv` | registry store; announce, a gone host stays listed, a tracker restart; bad names; who is local; the front keeps the real peer; an outside peer cannot give orders, open jobs or read blobs; the order channel (at once, checked, expiry, newest poll, redelivery, never twice); job, relay and blob on one port; registry API; the catalog; the join script, the tarball and its engine hash, the page; the agent with a stub engine (start, status, collect, stop, remove, a listen address that is not its own, mapping off); reconnect after a tracker restart; the fixed test at first connect; `--leave` on a scratch HOME (removes what the join made, keeps what was there before, a bad pid file); the agent's mapping orders with a fake router | pass |
| `tests/bench/test_session14_net.py` | engine | net mode against LAN on every step, a wrong token, steps off, ship only and the run after it, a cut shipment, progress lines, the paths in a plan, the flags absent from a record without them | pass |
| everything else | both | the suites of sessions 4 to 13 | pass |

Totals on the final code, 2026-12-09:

- `.venv/bin/python -m pytest tests/dashboard tests/placement tests/net tests/tracker tests/bench/test_session11_report.py`: 239 passed.
- `~/dev/nocturne-torch/bin/python -m pytest tests/bench tests/placement tests/net`: 747 passed, 11 skipped (the skips are tests that need a model file or a host that is not here, as before).
- `bash -n nocturne/tracker/join.sh`: ok.

No test asks a real router for a mapping, and none leaves the loopback interface.

One old test failed on the way and showed a real slip: the record's list of optional arguments of session 13 had grown by the four net flags. They now have their own list (`S14_ARGS`) and their own test.

## 5. The relay's overhead on loopback (B4)

Function checks, not result rows. The table with every run is in `experiments/RESULTS.md`, section of 2026-12-09. Run folders: `experiments/session14_trust/runs/I0_*`.

Link probe, 64 MiB each way, three probes each, the M5 to itself:

| path | round trip, median | out | back |
|---|---|---|---|
| direct (`linkprofile` on `127.0.0.1`) | 0.19 to 0.29 ms | 754 to 783 MB/s | 1122 to 1147 MB/s |
| relay (`netlinks --paths relay`) | 0.43 to 0.54 ms | 486 to 504 MB/s | 572 to 621 MB/s |

PP 2 of 1.5B bf16, both ranks on the M5, two runs per configuration, mean ms per decode step over 5 prompts:

| configuration | run 1 | run 2 | mean |
|---|---|---|---|
| no tracker | 33.3 | 34.0 | 33.7 |
| `--tracker --paths lan,relay` (both links took `lan`) | 36.4 | 33.9 | 35.1 |
| `--tracker --paths relay` (both links relayed) | 35.8 | 37.4 | 36.6 |

What this shows:

- Tokens are equal in all six runs. Frames and bytes per decode step are 2.0 and 3112 in all six.
- The relay adds about 0.25 ms to a round trip on loopback. A relayed probe kept about 62 to 67 percent of the direct rate outbound and about 50 to 55 percent on the return. It is one Python process copying bytes.
- Against the runs with no tracker, the relayed runs are 2.9 ms per step slower in the mean (2.95 from the unrounded means). Against the runs of the same tracker setup that ended on `lan`, they are 1.5 ms slower. Two runs of one configuration differ by up to 2.4 ms, so two runs do not establish either size. The probe predicts about 0.5 ms for the two frames of a step.
- These are loopback figures: no byte crossed a physical link. The cost of the relay on a home link is a prediction, not a measurement. A relayed pair with both ends away from the tracker host crosses that host's link twice; a pair with one end on the tracker host crosses it once. That is for section 3 to measure.
- The second, third and fourth points were reworded on 2026-12-09 after the review (L4). The table is unchanged.

## 6. A host that only the tracker knows, and the one line join (B2, B8)

- **I0_guest_cold_r1.** A worker agent on the M5 under the name `guest`, with its own root folder. The placement puts the second stage on `guest`. The rank was started by the order `start_rank`. 1.777 GB of weights went over the control link through the relay in 3.07 s. The cold cache was removed by the order `remove_cache`. Three run files came back through the tracker (`collect`). The run card has the section "Paths" and both relay warnings.
- **The ladder on that pair.** `lan` failed after 3.01 s and the link went to the relay. The agent's rank listened on `192.168.1.242`. The macOS application firewall is on and drops an incoming connection to a Python the user has not allowed. A guest who answers "Deny" gets the same.
- **Join.** `curl -fsSL http://127.0.0.1:50181/join | bash -s -- --name guest --no-map` with `HOME` set to a scratch folder: 19 s. It made a venv of 656 MB (torch 2.15.0, Python 3.12.15), 726 MB of installer downloads, 1.4 MB of code. `uv` was already on the machine, so the branch that downloads `uv` did not run.
- **I0_joined_r1.** A run through that host completed. Tokens are equal to I0_guest_cold_r1, with torch 2.15.0 on the guest and 2.14.1 on the coordinator.
- **Leave.** `... | bash -s -- --leave` stopped the agent, ran the mapping cleanup (nothing to remove), removed the venv, the code, the installer folder, the slice cache of 1.7 GB, the run files and the agent folder, then `~/.nocturne` itself. The scratch home was empty after it and no process was left.
- **The fixed test.** One order `fixed_test` with the shape of 1.5B bf16 ran the engine's compute benchmark on the `guest` agent in 8.6 s and wrote the profile into the registry. A test checks that an agent runs it by itself at first connect and not again while the record is fresh.

## 7. Found on the M5, and one thing that was not done

1. **No real router was asked for a port mapping.** A command that would have called the real UPnP and NAT-PMP code on Ohad's router was refused by the permission check of the assistant's session, and I did not work around it. All mapping code ran against fake routers only. The function check runs use `--paths lan,relay` or `--paths relay`, which ask no router. The default of `hybrid_run --tracker` and of the agent is to ask. The first real mapping is for section 3, with Ohad's word.
2. **The default route of the M5 goes through a VPN tunnel** (`utun4`) while the work VPN is on. NAT-PMP asks the default router, which is then the tunnel. The agent's own address list skips tunnel interfaces. For section 3 the VPN on the M5 must be off.
3. **`~/.nocturne/peers.yaml` gives m5 the bind address 172.20.10.3**, an address of an old phone hotspot. In net mode the operator checks that the address is its own and falls back to loopback with a log line. Fix the entry before section 3.
4. **The macOS application firewall** (point 6 above).
5. **A stuck order.** An order was once handed to the long poll of an agent process that had already been replaced, and never ran. Fixed: only the newest poll of a host takes orders, and an order the agent does not name as running is queued again after 5 s. Tests cover both.
6. **A tracker that did not stop.** uvicorn waited for the held polls at SIGTERM and kept the port. Fixed with a 1 s limit, and the front now drops its open connections when the tracker stops, so agents notice at once.
7. **The peer list in a run folder.** An early build wrote the merged peer list (with ssh targets) into the run folder. It is now a private file under `~/.nocturne/net` that is removed at the end of the run. The copies in the first six I0 run folders are kept out of git by `.gitignore`.
8. **Request bodies** of the tracker's open endpoints are now read with a size limit before they are held in memory.

## 8. Ohad's answers before section 3, and what was built for them (2026-12-09)

Section 3 has not started. It waits for the Codex review (`REVIEW_REQUEST_CODEX_INTERNET.md`); every high finding is fixed first.

| answer | what it says | what was done |
|---|---|---|
| 1 | Section 3 may ask Ohad's and Lior's home routers for real port mappings: run ports only, the lease as built. The router's mapping list is recorded here before and after every run | The run now reads the router's table before it asks for a mapping and after it removed its own. Section 8.3. No real router was asked yet |
| 2 | The supervisor joins the meeting with `--no-map` | The join line for the supervisor is `curl -fsSL http://TRACKER:PORT/join \| bash -s -- --no-map`. With it the agent never asks its router, not even for the table (test) |
| 3 | ADR-010 is accepted by Ohad. The tracker host is the M5 for now. The operator of a net mode run must sit on the tracker's machine | `docs/DECISIONS.md` ADR-010: status, decision point 5, one more consequence. Lior has not signed |
| 4 | A link moves from the relay to a direct path during setup, never during decode. Record the moment per link. Count tokens per second only after every link is final, and say so in the card | Section 8.1 |
| 5 | The join script installs the coordinator's torch version, not the latest | Section 8.2 |
| 6 | The guest rehearsal (3.4) hides `uv` from `PATH`, so the branch that downloads it runs | A rule for section 3.4. Not run yet |
| 7 | Wait for the Codex review, fix every high finding, then start section 3 | Waiting. No `REVIEW_INTERNET.md` exists yet |

### 8.1 A link moves once, during setup

What the code does, read again for this answer:

- `Endpoint.open` (`nocturne/net/connector.py`) walks the ladder and returns one socket. The relayed channel carries only the ladder's own messages. When a direct step passes, the relayed channel is closed before `open` returns.
- The engine makes one `transport.Link` from that socket and keeps it. `hybrid.py` has no code that opens a link again. (The word "reconnect" appears only in `engine.py` and `server.py`, the two rank engine of before session 6, which net mode does not use.)
- The order of a run: every control link, the plan, every data link, the link probe, weights, load, READY from every rank, the clock measurement, the first request. A rank cannot say READY before its links are open.

What is new:

- Each end of a link records when its relayed channel came up and when the final path was agreed (wall clock and the engine's raw monotonic clock).
- `record.json`, `network.paths`, per link: `moved`, `on_relay_s`, `final_wall_ns`, `final_mono_ns` (on the coordinator's clock), `final_before_first_request_s`.
- `record.json`, `network.final`: the last link's moment against the start of the first request, warm-up included. `before_first_request` is true, false, or null when a record has no moments.
- The coordinator refuses to start a request when a rank did not report the path of its links.
- The run card: the header line of the whole system rate ends with "counted only after every link was on its final path". The section "Paths" has the moment per link and one sentence with the gap. When the check fails both carry a warning that the rates are not valid.

Two runs on the M5, loopback, 1.5B bf16 PP 2, `--subset 4 --tokens 32 --long 1 --fixed 128 --timeline`. They are function checks. The test suite was running on the machine at the same time, so their times per step are not measurements.

| run | paths | link | final path at (UTC) | s on the relay before the move | s before the first request | bytes through the relay |
|---|---|---|---|---|---|---|
| I0_final_r1 | `lan,relay` | c1 | 09:14:53.045 | 0.0014 | 5.32 | 472 |
| I0_final_r1 | `lan,relay` | d0.1 | 09:14:53.140 | 0.0012 | 5.23 | 471 |
| I0_final_relay_r1 | `relay` | c1 | 09:15:22.823 | stayed | 3.65 | 1,582,988 |
| I0_final_relay_r1 | `relay` | d0.1 | 09:15:22.888 | stayed | 3.59 | 1,226,742 |

- In the first run each link passed 471 or 472 bytes through the relay: the handshake and the ladder's messages. Every frame of the run went on the direct socket (1.23 MB on d0.1).
- Both runs: tokens identical to the reference on 4 of 4 prompts, 2.0 frames and 3112 bytes per decode step, `network.final.before_first_request` true.
- The seconds before the first request are the load time. On a real run they are longer (weights are shipped in that window).

Limits: on loopback the move takes about a millisecond. The move of a link between two homes has not been seen. The conversion of a rank's moment to the coordinator's clock uses the offset measured after READY, so its error is half that round trip plus the drift over the load time. The gap is seconds, the error is milliseconds.

### 8.2 The join script pins torch

- The tracker takes `--torch VERSION` or `--engine-python PATH`. With the second it asks that Python for `torch.__version__` once, at start. The build tag is dropped (`2.14.1+cu121` gives `2.14.1`). A string that is not a version is refused.
- `join.sh` installs `torch==VERSION`, reads the version back from the new environment, and stops when it differs. The package list can no longer be replaced through the environment.
- With no version the script installs nothing and says what the operator must do. `--leave` still works.
- Checked on the M5: a tracker started with `--engine-python ~/dev/nocturne-torch/bin/python` logged "guests install torch 2.14.1, the coordinator's version", and `/join` carried `TORCH="2.14.1"`.
- Tests run the join half of the script with a fake `uv`, a fake `curl` and a fake Python: the install line has `torch==2.14.1`, another installed version stops the join before the agent starts, an unknown version installs nothing.
- Not done: a real install with the pin. The join of section 6 installed torch 2.15.0, before the pin existed. Section 3.4 is the first real one.

### 8.3 The router's table before and after a run

- `PortMapper.router_list()` reads the router's own table through UPnP (`GetGenericPortMappingEntry`). It adds and removes nothing. NAT-PMP has no call that lists; the answer is then "no list" with that reason, and the proof left is that the process holds no mapping.
- An agent host answers the new order `list_ports`. The operator's own machine uses the same code directly.
- A run with the step `mapped` or `reverse` on reads the table before it asks for a mapping, and again after it removed its own. Both are in `record.json` under `network.mapping[host]`: `router_before`, `router_after`, `cleanup`. `cleanup.clean` is true when no port of the run is left in the table and the process holds none. A mapping that is left is a warning in the log.
- `python -m nocturne.net.portmap md RECORD.json` prints the two tables of a run as Markdown for this file. It leaves the router's outside address out.
- Three gaps were found while this was built, and closed. All three could have left a mapping on a real router:
  1. An order `map_ports` could name any port from 1024 up. An agent now maps only inside its run port range (50070 to 50078) and refuses the whole order otherwise. The link probe's two ports moved into that range (50077, 50078; they were 50066 and 50067).
  2. A run that failed between the mapping request and the start of the ranks (tracker error, plan rejected, preflight failed) never told its agent hosts to remove the mappings, and an agent renews at half the lease for as long as it runs. Now the operator sends `unmap_ports` on every way out, and the agent removes a mapping by itself when every rank of its run has ended or when none started within 30 minutes.
  3. An operator process that was killed left its own mappings to their lease. Its state file now carries its process id, and the next run that maps removes the mappings of operator processes that are gone before it asks for its own.
- Tested against fake routers only: a table with another device's mapping stays as it was, a mapping of the run shows while it is held and is gone after, a mapping that is left fails the check, NAT-PMP says it has no list, `--no-map` asks nothing.
- Unknown until a real router answers: whether Ohad's and Lior's routers allow the list call at all (some refuse it), and how many entries they return.

- Not covered: a mapping that the router keeps although it answered the removal with success. The table after the run would show it, and the check would fail.

The tables of section 3 go below, one block per run and host, as the `md` command prints them.

### 8.4 Tests after these changes

Totals on the final code of this section, 2026-12-09 (engine hash `e839b2e4d3824ce94a7bb5bb43832ea4eac6518e73c5fb05e697086d49108f26`; every host needs `git pull`):

- `.venv/bin/python -m pytest tests/dashboard tests/placement tests/net tests/tracker tests/bench/test_session11_report.py`: 260 passed (239 before).
- `~/dev/nocturne-torch/bin/python -m pytest tests/bench tests/placement tests/net`: 765 passed, 11 skipped (747 before; the skips are the same ones).
- `bash -n nocturne/tracker/join.sh`: ok.

No test asks a real router for anything, and none leaves the loopback interface. A run without `--tracker` is untouched: the new code in the engine runs only when the job carries `net`, and the tests of the old gate pass.

Not tested by a test: the tracker option `--engine-python` (checked by hand on the M5, section 8.2). The guard in the coordinator is tested by taking the control link's record away from a rank.

## 9. After the Codex review of `a17024d` (2026-12-09)

The review is `REVIEW_INTERNET.md`: 11 high, 15 medium and 4 low findings. The answer to each finding, with the name of its test, is at the end of that file. This section records the state of the code after the fixes.

**Section 3 has not started and is on hold.** No real router was asked for anything in this work. Every router in the tests is a fake, and the loopback run below asked no router.

### 9.1 What changed in how a run behaves

- **Who may give orders.** The inner HTTP server ignores forwarding headers. A request that the front has no record of is nobody's, never local.
- **Worker key.** A host name belongs to the first worker key that announced it. Orders, results, heartbeats and uploads of a name need that key. The key is sent in clear text: it is not a sign in (ADR-009).
- **Run ports.** The whole placement is checked against ports 50070 to 50078 before the job opens and before any router is asked, on the operator's host as on an agent's. A mapper refuses any other port by itself. An outside port that a router grants outside the range is released and declined.
- **A mapping stays on record until its removal is proven.** The journal is written before the request. A removal that the router does not confirm stays in the journal and is tried again. A renewal that fails keeps the record until the lease ends. No journal file means nothing is outstanding.
- **Every way out releases.** `hybrid_run` has one guard around the whole run. An error, an interrupt and a normal end all close the job, remove the token files, remove the mappings here and on the agent hosts, read the routers again and write the record. The release runs once, and a step that fails does not stop the others.
- **The cleanup verdict has three answers.** Clean, not clean, not proven. A table that could not be read whole proves nothing. The table during the run is the control: it must show the mapping, or an empty table after the run proves nothing. A mapping is matched by outside port, protocol, LAN address and inside port, not by its description.
- **A mapping order that lost its answer.** The operator still unmaps that host and reads its router again. The agent refuses a mapping order for a job that it has unmapped in the last 10 minutes.
- **The agent and its stop.** A mapping order and the stop take one lock. An order that waited while the agent stopped maps nothing. A rank starts only on the port that its own candidate names.
- **The link probe** unmaps always, reads the routers after it, keeps the evidence, and exits with code 2 when a mapping is left. It now asks for a mapping for `reverse` as a run does.
- **Collection.** The operator takes from an agent host only the files of that host's ranks, never replaces a file, and puts anything else under `from_<host>/` or refuses it. Extraction has a budget. The tracker serves `run_card.html` and `timeline.html` of a run and nothing else.
- **Join and leave.** Leave removes only what the join recorded that it made. With no record it removes nothing. A pid is signalled only when it is the agent. The agent runs with the interpreter that the join checked.
- **Finality.** A link needs a path record from both of its ends, data links included. Its moment is the later of the two.
- **Code check.** An agent announces a hash of its engine and of its networking code. The operator refuses a host with other hashes before any port is mapped. **Every guest and agent must join again after this commit.**
- **The log** of a run holds a summary of each mapping. The router's table and outside address are in `record.json` only.

### 9.2 Deferred, with the reason in the review answers

M1 (handshake deadline, admission limit), M2 (a waiting half of a closed job), M3 (an order can run twice after an agent restart), the rest of M10 (blob quota and expiry), M11 (a budget for benchmark shapes), and the heartbeat half of M5. They are listed as limits in `docs/INTERNET.md` section 12. None of them gives out a job token.
One of them touches a mapping. With M3 open, an agent that restarts while a `map_ports` order is marked sent can get that order again and map the port a second time, after the run has ended. The agent's sweep removes such a mapping when no rank of its job starts within 30 minutes, and the lease ends it within two hours. For section 3 this means: do not restart an agent during a run, and read the router's table again 30 minutes after a run in which an agent restarted.

### 9.3 The loopback figures of section 5, restated (L4)

- Relay against no tracker: 2.9 ms per decode step in the mean of two runs (2.95 from the unrounded means).
- Relay against the same tracker setup ending on `lan`: 1.5 ms.
- A relayed probe kept about 62 to 67 percent of the direct rate outbound and about 50 to 55 percent on the return.
- All of it is loopback. The cost on a home link is a prediction until section 3 measures it.

### 9.4 Tests after the fixes

Totals on the final code, 2026-12-09, on the M5 (engine hash `5759dbf49612d7bf21199a304c0843dec608b4dc279ef8c19c255ef928f4ac67`, networking code hash `3caecb20a2225e36dfdb31f64075afffe2712aef340e1f826bebe21efd4b972d`):

- `.venv/bin/python -m pytest tests/dashboard tests/placement tests/net tests/tracker tests/bench/test_session11_report.py`: 298 passed (260 before the review).
- `~/dev/nocturne-torch/bin/python -m pytest tests/bench tests/placement tests/net`: 808 passed, 11 skipped (765 before; the skips are the same ones).
- `bash -n nocturne/tracker/join.sh` and `bash -n scripts/*.sh`: ok.

Mutation checks, each on a scratch copy that was restored after it:

- H1: with `proxy_headers` on in the inner server, `test_forwarding_headers_do_not_make_an_outside_request_local` fails.
- H5: with the guard of `hybrid_run.main` switched off, both cases of `test_an_exit_after_mapping_that_no_block_guards_still_releases_everything` fail.

What only a fake has shown, and section 3 must show on a real router: the three answers of the cleanup verdict against a real table, the control read during the run, a removal that a real router confirms, the lifetime a real NAT-PMP router grants, and the answer of a real router to a port that is not mapped.

### 9.5 Two loopback runs on the fixed code

Both on the M5, 2026-12-09, qwen2.5-1.5b-bf16, PP 2, both ranks on mps, working tree on commit `a17024d` with the fixes. Function checks, not result rows. No router was asked: the first run has no tracker, and the second ran with `--paths lan,relay` and an agent started with `--no-map`.

- **`G0_gate_review_r1`, the old gate again.** No tracker, the arguments of `G0_gate_new_r1` (`--subset 4 --tokens 16 --long 1 --fixed 64`). Against `G0_gate_new_r1`: tokens equal (5 prompts, 79 tokens), the frames object equal, 74 decode steps, 2.0 frames and 3112 bytes per decode step, `job.json` and `plan.json` equal apart from the run id. 36 of 40 link counters are equal. The four that differ are the two directions of the one control link, each seen from both ends: 52,609 against 52,612 bytes from the coordinator (the run id in the PLAN frame is 3 characters longer), and 1,524,814 against 1,524,816 from the rank (READY and METRICS_REPLY, JSON text of measured values, as in section 3).
- **`I0_review_guest_r1`, a host that only the tracker knows.** A scratch tracker on `127.0.0.1:50181` and a scratch agent named `guest`. Completed, 264 tokens, identical to the R0 reference on 2 of 2 prompts and on the long prompt, 2.0 frames and 3112 bytes per decode step. The two prompts it shares with `I0_guest_cold_r1` have equal tokens. Both links stayed on the relay (`lan` failed after 3.01 s, the firewall of section 7). Every link was on its final path 5.68 s before the first request, with a record from both ends of both links. 1.777 GB of weights went through the relay. Three run files of the guest's rank came back through the tracker, and nothing went to `from_guest/`.
- **On the live tracker of that run:** a poll for the orders of `guest` with no worker key got 403, and so did a poll with another key. The agent announced both code hashes and the operator accepted them. After the run `~/.nocturne/net` on the operator's side was empty (no token file, no peer list). The worker key is in no file of the run folder. The 64 hex strings in `record.json` are hashes of the model, of the engine and of the workload.
- Not shown by these runs: any mapping, since none was asked. The mapping paths are covered by the tests with fake routers only (section 9.4).

## 10. Part 5, part A: the away layout, built and rehearsed at Ohad's home (2026-12-19)

The prompt is `05_AWAY_RUN.md`. Part A ran on the M5 and the Air on the home Wi-Fi, 06:58 to 07:55 (read from the clock). The M5's work VPN was on the whole time (the LAN route was not affected). The layout changed during the part, on Ohad's word.

### 10.1 What Ohad decided, and what it replaced

- Step A1 asked for Lior's public address and the WAN address of his router. Ohad's answer: no such research between the homes; the machines should find each other like BitTorrent peers.
- Asked which address the Air should hold, he answered: "make the air the always awake tracker for now and in Lior I'll just be the requestor". This is the alternative of section D of the prompt. It is recorded as ADR-011 (accepted by Ohad, Lior has not signed), which amends point 5 of ADR-010.
- So step A5 as written (point the Air's agent at Lior's tracker) was not done. The Air's agent points at the Air's own tracker on loopback.

### 10.2 What was built

| piece | code | test |
|---|---|---|
| The agent follows a tracker address in its config; `--retarget HOST:PORT`; a start without `--tracker` reads the config | `nocturne/worker_agent/agent.py`, `__main__.py` | `tests/tracker/test_tracker.py`: the agent moves between two trackers with the same key and an untouched cache; the command waits for the move; no move while a rank is alive; the start reads and writes the config |
| Every failed try is one numbered log line; the agent never gives up | `agent.py` (`serve`) | a tracker that does not answer: tries 1 to 4 with waits 1, 2, 2, 2 s under a cap of 2 s |
| The operator key: `--operator-key FILE` on the tracker, `~/.nocturne/operator_keys.json` on the operator's machine | `nocturne/tracker/app.py`, `__main__.py`, `nocturne/net/client.py` | an outside request with the key is the tracker host's; a wrong key, no key, a worker key, and a key at a tracker without the option are refused; the client sends the key to its own tracker only; a remote operator runs an order through an agent |
| A process of the operator's machine dials a tracker that is elsewhere at the operator's address, not on loopback | `nocturne/net/netrun.py`, `netlinks.py` | `tests/bench/test_session14_net.py` |
| One script for a host that is tracker and worker | `scripts/18_tracker_host.sh` | run on the Air |
| The start time of a process is read in the C locale | `nocturne/tracker/join.sh`, the script above | the join tests |

`--retarget` was built for step A5 before the layout changed. It stays: it is how an agent moves to another tracker without a new join.

Hashes after the part, equal on the M5 and the Air: engine `1ef69edc03ea`, compute `dad1580611c2`, networking `80afab2f2052` (it was `d0e1b5bc6724`). The engine and compute hashes did not change. Every agent of another host must join again before it runs with this code.

### 10.3 The steps of part A

| step | result |
|---|---|
| A1 | Not done as written (10.1). The check moved to Ohad's line: the home's public address is not in a private or carrier range. His router answers neither UPnP nor NAT-PMP (`portmap list` on the Air: "UPnP: Miniupnpc Unknown Error; NAT-PMP: the router did not answer"), so its WAN address was not read. The port forward and the test from outside decide |
| A2 | The Air's cache by model, before: 7B bf16 19.7 GiB, 32B Q4_K_M 6.1 GiB, 7B Q8_0 4.7 GiB, 1.5B bf16 3.6 GiB, 1.5B Q8_0 1.3 GiB; 6.5 GiB free. Ohad said yes to deleting the three that are not bf16 (12.2 GiB). After the join and the shipping: 7B bf16 21 GiB, 1.5B bf16 4.1 GiB, 18 GiB free |
| A3 | Tracker on the M5 at `192.168.1.242:50080`. The Air joined with the one line as `air` in 21 s (torch 2.14.1, Python 3.12 under `~/.nocturne`). The name was accepted (the registry held `air` for the same machine). The three hashes on the Air equal the M5's |
| A4 | Shipped over the LAN with `--ship-only` through the Air's tracker: 1.5B PP2 (Air 14 to 28): 0.468 GB sent, 1.309 GB were cached. 7B PP2 (Air 20 to 28 and the output layer): all 4.819 GB were cached. 7B layers 6 to 20 (a ship only placement, so any stage of the Air inside 6 to 28 is cached): 0.932 GB sent. 7B TP2 share 7 of 28: all 3.808 GB cached. Then the run `AW_lan_pp2_15b_relay_r1`, see 10.4 |
| A5 | Replaced by 10.1. The retry rule was seen on the Air by accident: the agent of the first join lost the LAN (10.5) and logged tries 1 to 9 with waits 1, 2, 4, 8, 16, 32, 60, 60, 60 s. Its cache was not touched |
| A6 | `pmset -g` on the Air at 07:46: `sleep 1 (sleep prevented by Claude, powerd, caffeinate, caffeinate)`, `displaysleep 10 (display sleep prevented by caffeinate)`, `womp 1`, `powernap 1`, `standby 1`, `hibernatemode 3`; AC power, battery 91 percent, lid open. The idle sleep timer is 1 minute, so only `caffeinate` keeps the Air awake. `AutomaticallyInstallMacOSUpdates` read 1 at 07:46 and macOS 27.3 was offered that morning; turning it off is Ohad's step |
| A7 | `AWAY_CHECKLIST.md`, for the new layout. The repo is reached at `~/nocturne_repo` (a symlink) |

### 10.4 The rehearsal run on the LAN

`AW_lan_pp2_15b_relay_r1`, 2026-12-19 07:35, working tree on commit `692f816` with the changes of this part. qwen2.5-1.5b-bf16, PP 2: M5 layers 0 to 14, Air 14 to 28, both mps. Tracker on the Air (`192.168.1.219:50080`), the M5 as operator with the operator key, the Air's rank started by its agent. `--paths relay --workload W1 --warmup 1 --link-probe --timeline --network wifi`. A function check of the layout, not a result row.

- Completed. 320 tokens, 11.29 tokens per second over the workload. Identical to the R0 reference on 8 of 8.
- Shipped bytes 0; 1.777 GB served from the Air's cache.
- Both links: `relay (tracker on one end's host)`, final 8.33 s before the first request. 656 frames checked at both ends, none differs.
- Link probe of the control link: round trip 8.0 ms median, 31.6 MB/s out, 23.4 MB/s back.
- The Air's tracker and agent ran inside an ssh session that was kept open for this run (10.5).

### 10.5 Found

- **macOS takes the local network from a process started over ssh, seconds after the ssh session ends.** Seen on the Air (macOS 27.2.1): a detached Python got "No route to host" for the M5's LAN address 5 s after the session closed, while a public address kept answering. The agent of the first join lost its tracker that way. Started from Terminal on the Air, a process keeps the local network. `docs/INTERNET.md` section 13.
- **A first try through the Air's tracker failed**: the operator told the M5's coordinator that the tracker was on 127.0.0.1. True only when the tracker is on the operator's machine. Fixed in `netrun.py` and `netlinks.py`, with a test.
- **The start script compared process start times across locales.** `ps -o lstart` prints "Sat Dec 19" over ssh and "Sat 19 Dec" in a Terminal with the en-IL locale. Ohad's start in Terminal did not recognize the tracker I had started over ssh, left it running, and the new tracker could not bind. Fixed (C locale, and the command line is checked); `join.sh` had the same comparison and has the same fix.
- `--ship-only` through an agent reported "0 slices verified by hash" for placements whose slices were all cached. Whether cached slices are hashed again in net mode was not checked.
- The planner from the registry on the LAN refused the Air once more for the 4.0 s probe limit (the known trap of part 2), and for 1.5B it prefers one host. The two PP2 placements of the away run are split by hand and say so in their first line.

### 10.6 Not done, not shown

- No run between two homes yet. The tracker port was not reached from outside the home during this part: the router forward is Ohad's step, and it was not in at 07:55 (a request to the home's public address from the M5 through the work VPN timed out; a phone on cellular got no answer either).
- Later the same morning, after the lines above: Ohad added the forward by hand (TCP 50080 to the Air, one port, in the router's port forwarding table) and opened `/healthz` of the home's public address on his phone on cellular. He reported `ok` at 08:03. That is his report, not a reading of mine. From the M5 the same address still gave no answer at 08:02 (the M5 leaves through the work VPN, and it sits inside the home, behind the same router). So the tracker port is reached from outside, by one check from one phone. A request with the operator key from outside, and a run, are still not shown. The port is open to the internet until Ohad removes the forward; security is deferred by ADR-009.
- State of the Air at 07:55: tracker pid 92908 and agent pid 92919, started by Ohad from Terminal at 07:48:55. From the M5 over the LAN: `healthz` ok, the M5 is the operator, `air` online with the three hashes of the M5, a `preflight` order answered. `AutomaticallyInstallMacOSUpdates` still read 1.
- `plan --auto` in this layout (the registry is on the tracker's machine) was not rehearsed.
- The mapped and reverse steps were not used: `--paths relay` only. No router was asked for a mapping.
- No mutation check and no Codex review of the operator key code.

## 11. Part 5, sections 4 and 5 of the checklist: runs between two homes (2026-12-19)

Ran from 09:54 to 10:30 (read from the clock), from the M5 at Lior's home. Order as Ohad asked: C1, C2, C4, then C3. Predictions: `PREDICTIONS.md` block I, each committed before its step (`7d1e324`, `9423ce2`, `12b19bc`, `1474dad`, `2bc53b1`, `d841928`). Rows: `experiments/RESULTS.md`, the block of 2026-12-19 "runs between two homes". The table as data: `away/table.json`, built by `aw_table.py`.

### 11.1 The layout and the checks before the runs

- The Air at Ohad's home: tracker and worker agent, started by Ohad from Terminal at 07:48. One forward on his router, by hand, TCP 50080. Security is deferred by ADR-009.
- The M5 at Lior's home: operator, coordinator, first stage. Work VPN off. Wi-Fi. On battery the whole time.
- `lior`: Lior's laptop, RTX 2000 Ada (8.6 GB), WSL2. Joined with the one line at about 10:07. On power from before C3 (Ohad's word; the host probe at 10:18 read `ac`).
- No ssh and no VPN between the homes. Everything on the Air and on `lior` was done through orders to their agents.

| check (checklist section 4) | result |
|---|---|
| 4.1 `healthz` of the tracker through the public address | `ok` |
| 4.2 the M5's address at Lior's in `~/.nocturne/peers_away.yaml` | set |
| 4.3 the M5 is the operator, from outside, with the key | `True`; the tracker saw the M5 at a public address; clock of the tracker 0.05 s from the M5's |
| 4.3 an order to the Air | `status` and `preflight` answered |
| 4.4 the join of `lior` | online, the three code hashes equal the M5's and the Air's |
| 4.5 the link M5 to Air, steps `lan` and `relay` | no LAN link (not in one home); relay: round trip 14.18 ms, 9.05 MB/s out, 10.28 MB/s back |

This is the first time the operator key was used from outside the tracker's home.

### 11.2 The steps

| step | runs | what it showed |
|---|---|---|
| C1, relay only, 1.5B PP 2 | 3 | 11.97 to 13.03 tokens per second. Both links through the relay on the Air. 0 bytes shipped. Identical 8 of 8. |
| C2, the ladder, 1.5B PP 2, no UPnP module on the M5 | 3 | 12.26 to 13.01. The ladder fell to the relay: the M5 asked by NAT-PMP only (11.5). |
| C2, the ladder, 1.5B PP 2, UPnP on | 3 | 12.61 to 12.82. Data link `mapped`, control link `reverse`. Router table 0 entries before and after. |
| C2, the ladder, 7B PP 2 | 3 | 5.35 to 5.40. Same paths. 0 bytes shipped. Identical 8 of 8. |
| C4, 7B TP 2, shares 21 and 7 | 1 | 1.14. 116 frames and 819,932 bytes per decode step. Step 796 ms, of which 452 ms (M5) and 508 ms (Air) waiting in the all-reduces. |
| C3, 7B PP 3 at K 3, by hand | 3 | 18.21 to 19.10. M5 to lior `lan`, M5 to Air `reverse` and `mapped`, Air to lior through the relay on the Air. 5.751 GB shipped to lior once, over the LAN. |

All 16 runs completed and all pass the token check against the bf16 reference on one device (8 of 8). In every run all links were on their final path before the first request (4.5 to 16 s before; 197 s in the run that shipped). Frames per step hold the formula in all 16.

A decode step of a pipeline of two, split into compute and the rest: 1.5B 74 to 81 ms with 60 to 66 ms compute; 7B 178 to 181 ms with 159 to 163 ms compute. The rest, 14 to 19 ms, is about one round trip between the homes (12 to 14 ms) and the two Wi-Fi ends.

In C3 the devices compute for most of the window: the M5 78 to 80 percent, the Air 89 to 90 percent, lior 60 percent. The Air's stage is the limit.

### 11.3 Predictions against measured

| step | number | prediction | measured | |
|---|---|---|---|---|
| links | round trip M5 to Air through the relay | 15 to 35 ms | 13.8 to 14.2 ms | just under |
| links | rate out, M5 to Air | 1 to 12 MB/s | 9.05 (netlinks), 11.1 to 11.8 (run probes) | held |
| links | rate back, Air to M5 | 0.3 to 6 MB/s | 10.28 (netlinks), 19.6 to 22.2 (run probes) | missed, too low |
| C1 | paths, relay on the Air's host, 0 bytes shipped, identical, 2 frames and 3.1 kB per step | as written | all as written | held |
| C1 | workload rate | 8.5 to 10.8 | 11.97, 12.68, 13.03 | missed, too low |
| C1 | spread | within 10 percent of the mean | minus 4.7 to plus 3.7 percent | held |
| C2 | Lior's router maps a run port for the M5 | yes, 60 percent | yes, by UPnP, once the M5 had the module | held |
| C2 | path if it maps | mapped on both links | data link mapped, control link reverse | half |
| C2 | cleanup verdict | clean | clean, 10 of 10 runs with a mapping | held |
| C2 | 1.5B rate on the ladder | 11.5 to 13.5, within 5 percent of C1 | 12.61 to 12.82, mean 1.0 percent above C1 | held |
| C2 | time to the final path | under 15 s | the ladder itself took 0.05 to 0.19 s per link | held |
| C2 | 7B: seconds before the first line | 60 to 210 | setup 11.8 to 19.8 s | missed, too slow |
| C2 | 7B rate | 6.0 to 9.5 | 5.35, 5.37, 5.40 | missed, too high |
| C4 | paths direct, 116 frames per step, output | as written | as written | held |
| C4 | rate | 0.52 to 0.75 | 1.14 | missed, too low |
| C4 | against the home Wi-Fi | within 20 percent of 0.67 | 1.7 times | missed |
| C4 | against PP 2 on the same pair | 7 to 10 times slower | 4.7 times slower | missed |
| C4 | wall time | 430 to 620 s | 280 s | missed |
| C3 | the planner ends with a layout | 50 percent | no | |
| C3 | the homes in the plan table | wrong | wrong: "m5 - air: lan link from the registry" | held |
| C3 | path M5 to lior | lan | lan | held |
| C3 | path M5 to Air | reverse or mapped | reverse (control), mapped (data) | held |
| C3 | path Air to lior | relay on the Air, 60 percent | relay on the Air | held |
| C3 | weights shipped to lior | 4.5 to 6.5 GB over the LAN in 2 to 10 minutes | 5.751 GB, 189 s, about 30 MB/s | held |
| C3 | rate at K 3 | 9 to 14 | 18.21, 18.61, 19.10 | missed, too low |
| C3 | router table after | empty | empty | held |

Why the rates missed. C1: the compute per step was 60 ms, not the 71 ms of the rehearsal at home, and the round trip was at the low edge. C2 on 7B: I assumed 100 to 125 ms compute per step; it was 160 ms (the M5 92 to 95 ms for 20 layers on battery). C4: I priced an all-reduce at a round trip plus the Wi-Fi; it cost about half a round trip (11.5). C3: I took the Air's stage from C2 (68 ms, with the output layer); with 8 layers and no output layer it is 45 to 47 ms.

### 11.4 The routers

- **Lior's router** answers UPnP. The M5 asked it for port 50070 in 10 runs (after Ohad's yes of this morning for run ports there). Each time: 0 entries before, the mapping during, 0 after, verdict clean. Read by hand before and after each step (`away/portmap_*.txt`). The first two reads, before the module was installed, got no answer. Every read after that: empty and complete. It does not answer NAT-PMP.
- **From WSL2 on `lior`** no router answered UPnP or NAT-PMP. So `lior` cannot be dialed from outside, and the pair Air and lior took the relay.
- **Ohad's router** answers neither, as in part A. The Air cannot be dialed on a run port.
- The relay is on the Air, which is one end of every relayed link here. So a relayed link crossed the internet once, like a direct one. This is why C1 and C2 give the same rate. It says nothing about a relay on a third machine.

### 11.5 Found

1. **The engine Python of the M5 had no `miniupnpc`.** The operator's own mapper runs in that Python. Three ladder runs ran without UPnP before I saw it. Installed 2.3.5 with `uv pip install` at 10:03. The setup of an operator host must list the module, and the run should say loudly that it asks by NAT-PMP only. Not fixed today: the code was frozen so that the hashes stay equal.
2. **The planner left `lior` out.** Its light probe through the agent has a limit of 3 s; on that WSL2 machine it takes 4.1 s. Same kind as the refusals of part 2. With two hosts under these budgets nothing fits, exit code 3 (`away/plan_c3.out`). The run of C3 used a placement by hand.
3. **The planner's home rule is wrong when the operator is not on the tracker's machine.** It places a host of `peers.yaml` in the tracker's home. Today it named the M5 and the Air a LAN pair. The run's own ladder reads the address the tracker saw and got every pair right. To fix after the away day, with a test.
4. **An all-reduce cost about half a round trip.** In C4 the M5 waited 452 ms per step in 57 all-reduces, 7.9 ms each, at a round trip of 14 ms. Both ends send at once, so the wait is one way. On Ohad's home Wi-Fi the same placement waited 965 to 1154 ms per step. One run, and no floor measurement (`arfloor`) between the homes, so this is an observation, not a result.
5. **The control link and the data link of one pair took different steps** (`reverse` and `mapped`) in every run with a mapping. Both are direct. Why the control link does not take the mapped port was not looked into.
6. **The records hold the public addresses of both homes** (`record.json`, `job.json`, and the ignored `coordinator_record.json`). I did not commit those two files. `away/records/` has a copy of each record with the addresses replaced by `HOME_PUBLIC_ADDR` and `LIOR_PUBLIC_ADDR`, and `SHA256SUMS` of the raw files. The raw files stay on the M5. No other file of the run folders holds an address (scanned, the compressed ones too).
7. **A cold volunteer's first run.** `lior` held nothing. Its first run needed 204 s before the first request, 189 s of it shipping 5.751 GB from the requester over the LAN. The next run needed 13 s.
8. The join of `lior` overlapped `AW_net_pp2_7b_ladder_r1`. The probe of that run read 17.6 ms on the data link and 20.8 ms on the control link. The rate did not move.
9. The clock of `lior` is 0.34 s from the M5's and the operating system's own estimate disagrees with the run's by 15 to 29 ms. The timeline aligned all ranks (`not_aligned` is empty).

### 11.6 Not done, not shown

- **The M5 was on battery in all 16 runs.** No run on power for comparison.
- **No planner's choice between homes.** C3 is a hand placement at one K.
- C5 (the live page from a phone during a run) and C6 (the guest rehearsal) were not part of this request and were not done.
- C4 is one run. No `arfloor` between the homes. No TP run through the relay.
- No 7B run on the relay only. No run with the relay on a third machine. The `punch` step is not built.
- The mapped step was shown for the M5 behind Lior's router only.
- The new code of part A (operator key, retarget) still has no Codex review and no mutation check.
- The forward of port 50080 on Ohad's router is still in. Remove it when home (checklist section 7).
