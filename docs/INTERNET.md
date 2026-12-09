# Runs over the internet: tracker, worker agent, the connectivity ladder

Status: design written on 2026-12-09, before the code (session 14, part 0, `experiments/session14_trust/03_INTERNET.md`). The page was corrected the same day to what was built.
Section 12 says what is built and what is tested. Nothing here has run between two homes yet. Decisions: ADR-009 (accepted 2026-12-09, no VPN) and ADR-010 (accepted by Ohad 2026-12-09: the tracker host is the M5, the operator of a net mode run sits on it).
A run on one LAN does not use anything on this page. It sends the frames and bytes it sent before.

Security is deferred by ADR-009, not forgotten. Every port named here accepts any peer that knows a job token. Nothing is encrypted. Nobody is authenticated. Section 11 lists what that means.

## 1. The idea

A volunteer joins like a BitTorrent client. One install. No router setup, no VPN, no account.
The machines find each other through a tracker. They connect directly where they can, and through a relay where they cannot.

Two things in the old engine stood in the way (`VERIFY_INTERNET.md` section 1):

1. A host had one address. A rank listened on it and every peer connected to it. A host behind a home router has no such address.
2. The operator reached every host over ssh. ssh into a home needs a forwarded port, which a volunteer will not set up.

So this part adds an address list per host with a way to try it (the ladder), and a process on every host that needs no inbound port (the agent).

## 2. The roles

| role | where | what it does | what it never does |
|---|---|---|---|
| **Tracker** | one host with one TCP port open to the internet | Keeps the registry (hosts, profiles, links). Takes announcements. Hands orders to agents. Tells peers how to reach each other. Relays the links that cannot be direct. Serves the join script and the read only pages | It never plans. It never sees a prompt or a token, except as relayed bytes it does not read (ADR-001) |
| **Worker agent** | every volunteer machine | Opens one outbound HTTP connection to the tracker and keeps asking for orders. Runs the fixed test and posts it. Starts and stops rank processes. Asks its router for a port | It opens no inbound port by itself and needs no ssh. It runs no command that is not in its fixed list |
| **Coordinator** | the requester's machine, as before | Plans, ships weights, runs the generation loop | |
| **Operator** | the machine that starts a run, as before | Reaches a LAN host over ssh as before, and a remote host through its agent | |

ssh stays for runs on one LAN, unchanged.

## 3. The tracker

`python -m nocturne.tracker --bind ADDR --port P`. FastAPI and SQLite. It must run on a Raspberry Pi, so it imports no torch.
`--bind` is an address chosen on purpose, never `0.0.0.0`.

One port carries everything. The first five bytes of a connection decide what it is:

- an engine frame of kind HELLO (a length under 4096, then the kind byte 7): a relay connection, section 6;
- anything else: HTTP, passed to the FastAPI application inside the same process.

HTTP API (JSON):

| path | who | what |
|---|---|---|
| `POST /api/announce` | agent | Host inventory, agent version, code hashes, the addresses the agent sees (LAN, gateway, mapped public address), its NAT guess. The answer holds the address the tracker saw, the settings, and which records are stale |
| `POST /api/orders/poll` | agent | A long poll. It is the heartbeat. It returns the orders for this host, or nothing after the wait. The body names the orders the agent is working on |
| `POST /api/heartbeat` | agent | The same sign of life without asking for orders |
| `POST /api/orders/{id}/result` | agent | The result of an order |
| `GET /api/hosts` | anyone | Every host with its state: `online` or `gone`. A gone host stays in the list |
| `POST /api/orders`, `GET /api/orders/{id}` | the tracker host only | Give an order to an agent, read its result |
| `POST /api/jobs`, `GET /api/jobs/{job}`, `DELETE /api/jobs/{job}` | the tracker host only | Register a job and its token for the relay, read the relay counters, end it |
| `/api/registry/...` | agent writes, anyone reads | The registry of `01_BUILD.md` part A: hosts, profiles, device summaries, links per path type |
| `PUT /api/blobs/{job}/{host}`, `GET` | agent with the job token; the tracker host | The run files of a remote host, as one tar file |
| `GET /join`, `GET /dist/nocturne.tar.gz` | anyone | The join script with this tracker's address filled in, and the code it installs |
| `GET /`, `/api/view/active`, `/api/view/runs`, `/view/files/{session}/{run}/{page}.html` | anyone | The read only page, section 10 |
| `GET /api/whoami` | anyone | The address the tracker sees the caller at, and whether the caller is the tracker host |

"The tracker host only" means the request came from a loopback address of the tracker's machine, or from the address the tracker is bound to. The tracker knows the real peer of every HTTP request, because its own front end accepted the connection.

**Orders are not lost and not run twice.** Only the newest poll of a host takes orders. An older poll that is still open (a connection that may be dead) is answered with `superseded`. An order that was handed out and that the agent does not name as running in a later poll is queued again after 5 s. The agent keeps the ids it has taken and never runs one a second time. An order that no agent takes ends as `expired` after its time to live (120 s by default).

Settings, all on the command line:

| setting | default | meaning |
|---|---|---|
| `--poll-s` | 25 | how long an order poll waits. It is the heartbeat interval |
| `--gone-s` | 90 | a host with no poll and no heartbeat for this long is shown as gone |
| `--relay-cap-gib` | 64 | bytes one job may pass through the relay, both directions together. 0 is no cap |
| `--pair-s` | 600 | how long a relay connection waits for its other half |
| `--registry` | `~/.nocturne/registry.sqlite` | the SQLite file |
| `--port` | 50080 | the one port |
| `--public` | none | `HOST:PORT` under which the outside reaches the tracker. The join script and the page print it. Without it they print the address of the request |
| `--blob-dir` | `~/.nocturne/tracker_blobs` | where the run files of remote hosts wait for the operator |
| `--torch` | none | the torch version of the coordinator, for example `2.14.1`. The join script installs exactly it |
| `--engine-python` | none | instead of `--torch`: the engine Python of this host. The tracker asks it for its torch version once, at start |
| `--catalog` | none | a JSON list of `{shape_key, mode, shape}`: the shapes of the fixed test. An agent is asked for every one the registry lacks or holds stale |

With neither `--torch` nor `--engine-python` the join script installs nothing and says why. Leaving still works.

When `--bind` is not a loopback address the tracker also listens on `127.0.0.1`, so the operator on the same machine always reaches it.

**Where it runs now.** On the M5 at Ohad's home, with one port forwarded on the home router by hand, or by UPnP. That is the only port of the system that must face the internet. Later it moves to a public host. The address is a setting everywhere.
The operator of a net mode run sits on the same machine (ADR-010, accepted 2026-12-09): `hybrid_run --tracker` and `nocturne.net.netlinks` run on the M5.

## 4. The worker agent

`python -m nocturne.worker_agent --tracker HOST:PORT`. Outbound only. It runs on macOS, Linux and WSL2.

1. It announces itself and learns the address the tracker saw.
2. On the first connection, and when the tracker says its records are stale, it runs the fixed test with the engine Python and posts the results. This is "test at connect, report to the planner". What the test holds is completed by `01_BUILD.md` A3. In this part it is: the host inventory, the compute profile of every shape the tracker lists, and a link probe against every online host.
3. It polls for orders. An order is one of a fixed list, with checked arguments:

| order | what the agent does |
|---|---|
| `fixed_test` | profile the shapes it is given, post them |
| `probe_link` | open one link to a named peer over one path type and measure it (section 8) |
| `preflight` | engine hash, torch version, clock offset, power, free disk |
| `host_probe` | RAM, power and frequency of the host (the probe of session 13) |
| `map_ports` | ask the router for the ports of a run, answer with the public address of each or the reason there is none |
| `unmap_ports` | remove such mappings |
| `list_ports` | read the router's own table of mappings and answer with it. Changes nothing. With `--no-map` the router is not asked |
| `start_rank` | start one rank process with the engine Python, answer with its pid and its first log lines |
| `status` | which processes of a run are alive, the last lines of their logs |
| `stop_run` | end every process of a run, remove its port mappings |
| `collect` | pack the run files of this host and upload them to the tracker |
| `remove_cache` | delete the cold cache folder of one run |

There is no order that runs a shell command.

4. When the connection drops it tries again by itself: after 1 s, then 2, 4, up to 60 s. Then it announces again.
5. It logs to `~/.nocturne/agent/agent.log`. Its state (pid, port mappings) is in `~/.nocturne/agent/`.
6. `--no-map`, or `"map_ports": false` in `~/.nocturne/agent/config.json`, means the agent never asks its router for a mapping. The same file holds mappings made by hand: `"mapped": {"50071": ["84.1.2.3", 40071]}`.
7. A rank may listen only on loopback and on the host's own addresses. The agent refuses any other listen address. It always uses its own tracker address, not one an order names.

The model weights of an agent host are always shipped. Such a host needs no model file.

**WSL2.** Outbound connections work in the default NAT mode, so the agent, the relay path and a reverse dial out of WSL2 need no mirrored mode.
A mapped port does need it. In NAT mode the WSL machine sits behind a second, virtual NAT inside Windows. The router's discovery messages do not reach it, and a port mapped to the Windows address is not passed on to WSL without `netsh portproxy` and a firewall rule, both of which need an administrator. In mirrored mode WSL shares the Windows interfaces and a mapping can work. Status of this answer: from the Microsoft documentation and from how the join tool already treats WSL2 (`docs/JOIN.md`). It was not run on a WSL2 host in this part.

## 5. The handshake

Like BitTorrent's handshake with its info hash. The first frame on every connection of an internet run is a HELLO frame whose JSON holds the job id, the job token and the link id.

- The job id is the run tag.
- The job token is 32 random bytes in hex, made by the operator for one run. The operator registers it at the tracker. An agent gets it in the `start_rank` order and keeps it in a file only its user can read, which is removed with the run. A rank on a shell host reads it from such a file too. The token is not in the PLAN frame and not in the run folder.
- The link id names the two ends: `c3` is the control link of rank 3, `d1.2` the data link between ranks 1 and 2.

A listener, or the relay, reads that first frame with a size limit of 4096 bytes and a time limit of 10 s, before it reads anything else. It drops a connection whose first frame is not a HELLO, is too long, names another job, or carries another token. It answers a good one with a HELLO frame that says `ok`.
This is how the relay knows which two connections belong together, and how a rank knows that a connection belongs to its job.

It is not encryption. It is not authentication of people. The token travels in the clear. Security beyond it stays deferred by ADR-009.

## 6. The relay

In the tracker process, asyncio. Both ends of a link dial the tracker and send the handshake. When two connections carry the same job and link id and the job's token, the relay answers both with `ok` and copies bytes in both directions until one side closes. One splice per link.

- A third connection for a link that is already spliced is dropped.
- A connection that finds no partner in `--pair-s` is closed.
- Counters per link: bytes in each direction, start and end. `GET /api/jobs/{job}` returns them. They go into the record of the run.
- The cap per job closes every link of a job that passed more than the cap.
- The copy keeps back pressure: it reads from one side only as fast as the other side takes the bytes.

Cost: one more hop, and the tracker host's bandwidth is the ceiling. When the tracker runs on the machine of one end, that hop is a loopback hop.

## 7. The ladder

For every pair of processes that must talk: coordinator to rank (control), rank to rank in a group or between stages.
The steps are tried in this order. The first that works is used and recorded, with the time every step took.

| step | name | what happens | time limit |
|---|---|---|---|
| 1 | `lan` | The dialing side connects to the LAN address of the other side. Tried when both are in the same home (the tracker saw the same public address for both), and to `127.0.0.1` on the same host | 3 s |
| 2 | `mapped` | The dialing side connects to the public address and port the other side's router mapped (UPnP, NAT-PMP, or a mapping made by hand and written in the agent's config) | 5 s |
| 3 | `reverse` | The roles swap. The side that would have listened dials the LAN or mapped address of the other side | 5 s per address |
| 4 | `punch` | TCP simultaneous open through the tracker. Not built. The step exists in the list and always reports "not built" | |
| 5 | `relay` | Both sides are connected through the tracker (section 6). Always works, also behind CGNAT | `--pair-s` to find the partner |

**How the two sides stay in step.** They cannot agree on time limits alone, because they start at different moments. So every link starts on the path that always works:

1. Both sides dial the tracker for the link and are spliced. They now have a channel.
2. On that channel the dialing side says which step it tries and what came of it. The steps 1 to 3 are attempts to open a second, direct connection, each with its own handshake.
3. When a direct connection passes its handshake, both sides move to it and close the relayed channel. Nothing of the run has been sent yet.
4. When no direct step works, the relayed channel is the link.

This is the idea of ICE (a path that always works first, then a better one), with our own few messages. With `--paths relay` steps 1 to 3 are skipped.

**A link moves once, during setup, never during decode.** The move is inside the call that opens the link (`Endpoint.open` in `nocturne/net/connector.py`). The relayed channel carries only the few messages of the ladder. The call returns one socket, and the engine keeps that socket to the end of the run. There is no code that reopens a link or changes its path later. The order of a run is fixed: every link is opened, then the plan is sent, then weights, then each rank says READY, then the clocks are measured, then the first request starts.

- Each end records two moments per link: when its relayed channel came up, and when the final path was agreed. Both as wall clock and on the engine's raw monotonic clock.
- `record.json` holds them per link (`network.paths`): `final_wall_ns`, `on_relay_s` (how long the link was on the relay before it moved), `moved` (false for a link that stays on the relay), and `final_before_first_request_s`.
- `network.final` compares the last link's moment with the start of the first request, warm-up included, on the coordinator's clock. A rank's moment is converted with the clock offset measured right after READY. The error is half that round trip plus the drift since the link came up.
- Tokens per second count requests only. So every counted token ran after every link was on its final path. The run card says so in its header and in the section "Paths". When the check fails, the card and the log carry a warning that the rates are not valid.
- The coordinator also refuses to start a request when a rank did not report the path of its links.

**The engine does not care who dialed.** After the ladder a link is one connected socket. Which side opened it is not visible to the code above. A rank finds a link by its link id, not by the order in which connections arrived. Checked for every link type by a test.

**What a path means for the numbers.** The run's record names the path of every pair (section 9). A relayed pair is marked: its rate is the tracker host's rate, not the pair's.

## 8. Port mapping

The agent asks the router, in this order: UPnP IGD (with `miniupnpc`), then NAT-PMP (our own client, RFC 6886). A router that answers neither gives "no mapping" in the record. A mapping made by hand is read from the agent's config and is never removed by the agent.

- A mapping is asked for before the ranks of a run start (order `map_ports`), or when a probe of the `mapped` step needs it, for the ports of that run, with a lease of 2 hours. It is asked only when the step `mapped` or `reverse` is on.
- The operator's own machine has no agent in the way. Its ranks' ports are mapped by the operator process itself, with the same code, and removed when the run ends.
- A host reached over ssh has only the mappings made by hand in `peers.yaml` (`mapped: {port: [address, port]}`).
- `hybrid_run --paths lan,relay` asks no router for anything.
- The agent renews at half the lease.
- It removes the mapping when the run ends or the agent stops.
- It writes every mapping it holds to `~/.nocturne/agent/mappings.json`. After a crash the next start removes what that file lists.
- Run ports only. An agent maps a port only inside its run port range (50070 to 50078, or `port_range` in its config). An order that names another port is refused and nothing of it is mapped. The link probe of the `mapped` step uses two ports of that range (50077 and 50078) for the seconds of the probe.
- A mapping does not outlive its run. The operator sends `unmap_ports` on every way out, also after a failed setup. The agent removes a mapping by itself when every rank of its run on that host has ended, or when no rank of the run started within 30 minutes. An operator process that was killed leaves a state file; the next run that maps removes what it names before it asks for anything.
- The router's own table is read before a run asks for a mapping and again after the run removed its own (UPnP only; NAT-PMP has no call that lists). Both lists are in `record.json` under `network.mapping[host]` (`router_before`, `router_after`), with `cleanup`: `clean` is true when no port of the run is left in the table and the process holds none. A mapping that is left gives a warning in the log.
- `python -m nocturne.net.portmap list` prints the table of this host's router now. `python -m nocturne.net.portmap md RECORD.json` prints the before and after of a run as Markdown, without the router's outside address. Both read only.
- The public address the router reports is compared with the address the tracker saw. When they differ, or the router's address is in a private or shared range (RFC 6598), the mapping cannot be reached from outside (CGNAT or a second NAT). The agent says so and does not offer the mapped step.

## 9. The planner and the record

- A link is measured per path type. `python -m nocturne.net.netlinks --tracker T --hosts a,b,c` walks every pair on every step asked. Both ends run the engine's own link probe on a link that has only that step on (order `probe_link` on an agent host, a shell on the others). The registry stores `(a, b, path)` with round trip and rate.
- `--out FILE` writes the file `plan --auto --links FILE` reads. It holds, for every direction, the link of the first path in ladder order that worked. That is the path a run takes.
- `--peers-out` and `--profiles-out` write the other two files the planner needs for hosts that only the tracker knows: the peer list merged with what the agents announced, and the compute profiles of the registry. `hybrid_run --auto --tracker` merges the peer list by itself and refuses to plan agent hosts without `--profiles` and `--links`.
- When the link profile names paths, the plan table gets a block "Paths of the chosen layout": a line per pair that holds a link, with the path and the rate each way. Then a line per host with the weight bytes to ship and the time at the probed rate. A relayed pair gets a warning. With a LAN link profile the plan table is the table of before.
- `record.json` gains `network`: the steps that were on, the candidates of every host, what each router answered, and `paths`. `paths` has one entry per link: the two hosts, the path used, who dialed, the time of every ladder step, the moment the link took its final path, the bytes, and for a relayed link the relay's own counter. `final` says whether every link was final before the first request (section 7).
- The run log prints one line per link. The run card has a section "Paths" and the relay warnings at its top.

## 10. Weights, joining, pages

**Weights over a home upload.** The plan gives an estimate per host (section 9). Before shipping starts, the coordinator knows from the need list of every rank which bytes its cache lacks and prints them (`[ship] need <rank> <bytes> of <total>`). Then it prints a progress line every 2 s: bytes, rate, time left. The dashboard and the tracker's page draw the bar from these lines.
`hybrid_run --ship-only` brings the links up, ships and verifies the slices of a placement, and stops. So a remote host gets its weights the day before.
A shipment that is cut loses at most the slice in flight. The next run sends only what is missing. Shipping through the relay is allowed and is warned about.

**One command to join.** The tracker serves the script:

```bash
curl -fsSL http://TRACKER:PORT/join | bash
```

It installs everything under `~/.nocturne`: `uv` when the machine has none (one file, no shell profile is changed), a Python 3.12 when the machine has none, a venv with the coordinator's torch version (pinned, `torch==X`; never the latest), the engine and the agent as served by the tracker, so the guest runs the tracker's commit and passes the engine hash check. After the install it reads the version back and stops when it is another one. It starts the agent and prints what it did. No sudo. No Remote Login. No ssh key.
Options go after `bash -s --`: `--name NAME` (the name in the host list), `--no-map` (never ask the router for a port).
`--leave` stops the agent (which ends its ranks and removes its port mappings), then removes the venv, the code, `uv`, the agent folder, and the slice cache and run files when the join created them. What was in `~/.nocturne` before the join stays. It prints what it removed.

**The pages from anywhere.** The tracker serves one read only page on its public port: workers, the live run with its shipping bars, and the runs with links to their run card and timeline. It reads the dashboard's own run index. A run row has a fixed list of fields: no path, no error text. Only HTML pages of a run folder are served, never a record or a log. The tracker has no request that starts a run. A run can be started only from the dashboard, which listens on `127.0.0.1` of the coordinator's machine. The page has no sign in.

## 11. What is open to the network, and what that means

| what | reachable from | what a stranger can do |
|---|---|---|
| The tracker port | the internet | Read the host list, the registry and the read only pages. Announce a host that does not exist. Write a false profile or link of any host into the registry (every row keeps the address it came from). Download the code. With a job token: join that job's links |
| A rank port, mapped by the router | the internet, while a run holds the mapping | Nothing without the job token. With it: act as a rank of that job |
| The agent | nothing inbound | The tracker can order the agent to run the engine. Whoever controls the tracker controls what the agents start, inside the fixed order list |

The token is sent in the clear, so anyone on the path can read it. All of this is the known limit of ADR-009. It must be fixed before any public release.

## 12. What is built and what is tested

State on 2026-12-09, after section 2 of the part and Ohad's answers before section 3. Details and numbers: `experiments/session14_trust/VERIFY_INTERNET.md`.

| piece | code | state |
|---|---|---|
| Tracker: announce, heartbeat, hosts, registry API, order channel, relay, jobs, blobs | `nocturne/tracker/`, `nocturne/registry/`, `nocturne/net/relay.py` | built, tested on loopback |
| Worker agent and its orders | `nocturne/worker_agent/`, `nocturne/net/orders.py` | built, tested on loopback (macOS). Not run on Linux or WSL2 |
| Handshake and ladder: `lan`, `mapped`, `reverse`, `relay` | `nocturne/net/handshake.py`, `ladder.py`, `connector.py`, net mode in `hybrid.py` | built. Every step tested with fake hosts on loopback. `lan` and `relay` used by real runs on the M5 |
| `punch` (TCP hole punching) | | not built. The step reports "not built" |
| Port mapping: UPnP, NAT-PMP, by hand; the router's table before and after a run | `nocturne/net/portmap.py` | built, tested against a fake router only. No real router was asked. PCP is not built (a PCP router answers NAT-PMP). Ohad allowed real mappings for section 3 (2026-12-09): his and Lior's home routers, run ports only, with the table recorded before and after every run |
| The moment a link takes its final path, and the check against the first request | `connector.py`, `pathrec.py`, `card.py` | built, tested on loopback |
| Link profile per path type, paths in the plan, the record and the run card | `nocturne/net/netlinks.py`, `pathrec.py`, `nocturne/placement/paths.py` | built, tested, run on loopback |
| `--ship-only`, progress lines, the bar | `shipping.py`, `nocturne/net/shipview.py`, dashboard | built, tested. A cut shipment sends only the missing slices again |
| Join and leave | `nocturne/tracker/join.sh` | run on the M5 in a scratch home folder, not as another macOS user (that needs sudo). The branch that downloads `uv` was not run: the rehearsal of section 3.4 hides `uv` from `PATH` so that it runs. The torch pin is tested with a fake `uv`; no real install was repeated with it |
| Read only page | `nocturne/tracker/page.html`, `pages.py` | built, opened on the M5 |

Limits that a reader must know:

- The operator of a net mode run must run on the tracker's machine, because only that machine may give orders. The coordinator must be on a host the operator reaches over a shell (its own machine, or ssh).
- The home of a host without an agent is guessed: the operator's machine, and ssh hosts in the same /24 as it, are taken to share the tracker's home.
- On macOS the application firewall blocks an incoming connection to a Python that the user has not allowed. The `lan` step then fails after 3 s and the link goes on to the next step. Seen on the M5.
- The WSL2 answer of section 4 is from documentation. It was not run.
- The order channel is HTTP in clear text. So is the token. ADR-009.
