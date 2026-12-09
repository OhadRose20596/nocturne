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

Design first: `docs/INTERNET.md`. Decisions: `docs/DECISIONS.md` (ADR-005 superseded, ADR-009 accepted with an amendment, ADR-010 proposed).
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
- The relay adds about 0.25 ms to a round trip on loopback and halves the loopback rate. It is one Python process copying bytes.
- The relayed runs are 2.9 ms per step slower in the mean. Two runs of one configuration differ by up to 2.4 ms, so two runs do not establish the size. The probe predicts about 0.5 ms for the two frames of a step.
- On a real home link of a few MB/s and tens of ms the relay's own cost is small against the link. What a relayed pair pays there is the second crossing of the tracker host's link. That is for section 3 to measure.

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
