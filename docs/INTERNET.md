# Runs over the internet: tracker, worker agent, the connectivity ladder

Status: design written on 2026-12-09, before the code (session 14, part 0, `experiments/session14_trust/03_INTERNET.md`).
Section 12 says what is built and what is tested. Decisions: ADR-009 (accepted 2026-12-09, no VPN) and ADR-010 (proposed).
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
| `GET /api/orders?host=H&wait=25` | agent | A long poll. It is the heartbeat. It returns the orders for this host, or nothing after `wait` seconds |
| `POST /api/heartbeat` | agent | The same sign of life without asking for orders |
| `POST /api/orders/{id}/result` | agent | The result of an order |
| `GET /api/hosts` | anyone | Every host with its state: `online` or `gone`. A gone host stays in the list |
| `POST /api/orders`, `GET /api/orders/{id}` | the tracker host only | Give an order to an agent, read its result |
| `POST /api/jobs`, `GET /api/jobs/{job}`, `DELETE /api/jobs/{job}` | the tracker host only | Register a job and its token for the relay, read the relay counters, end it |
| `/api/registry/...` | agent writes, anyone reads | The registry of `01_BUILD.md` part A: hosts, profiles, device summaries, links per path type |
| `PUT /api/blobs/{job}/{host}`, `GET` | agent with the job token; the tracker host | The run files of a remote host, as one tar file |
| `GET /join`, `GET /dist/nocturne.tar.gz` | anyone | The join script with this tracker's address filled in, and the code it installs |
| `GET /`, `/api/runs`, `/api/peers`, `/files/...` | anyone | The read only pages of the dashboard, section 10 |

"The tracker host only" means the request came from the loopback address of the tracker's machine. The tracker knows the real peer of every HTTP request, because its own front end accepted the connection.

Settings, all on the command line:

| setting | default | meaning |
|---|---|---|
| `--poll-s` | 25 | how long an order poll waits. It is the heartbeat interval |
| `--gone-s` | 90 | a host with no poll and no heartbeat for this long is shown as gone |
| `--relay-cap-gib` | 64 | bytes one job may pass through the relay, both directions together. 0 is no cap |
| `--pair-s` | 600 | how long a relay connection waits for its other half |
| `--registry` | `~/.nocturne/registry.sqlite` | the SQLite file |

**Where it runs now.** On the M5 at Ohad's home, with one port forwarded on the home router by hand, or by UPnP. That is the only port of the system that must face the internet. Later it moves to a public host. The address is a setting everywhere.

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
| `start_rank` | ask the router for the rank's port, start one rank process, answer with its addresses |
| `status` | which processes of a run are alive, the last lines of their logs |
| `stop_run` | end every process of a run, remove its port mappings |
| `collect` | pack the run files of this host and upload them to the tracker |
| `remove_cache` | delete the cold cache folder of one run |

There is no order that runs a shell command.

4. When the connection drops it tries again by itself: after 1 s, then 2, 4, up to 60 s.
5. It logs to `~/.nocturne/agent/agent.log`. Its state (pid, port mappings) is in `~/.nocturne/agent/`.

**WSL2.** Outbound connections work in the default NAT mode, so the agent, the relay path and a reverse dial out of WSL2 need no mirrored mode.
A mapped port does need it. In NAT mode the WSL machine sits behind a second, virtual NAT inside Windows. The router's discovery messages do not reach it, and a port mapped to the Windows address is not passed on to WSL without `netsh portproxy` and a firewall rule, both of which need an administrator. In mirrored mode WSL shares the Windows interfaces and a mapping can work. Status of this answer: from the Microsoft documentation and from how the join tool already treats WSL2 (`docs/JOIN.md`). It was not run on a WSL2 host in this part.

## 5. The handshake

Like BitTorrent's handshake with its info hash. The first frame on every connection of an internet run is a HELLO frame whose JSON holds the job id, the job token and the link id.

- The job id is the run tag.
- The job token is 32 random bytes in hex, made by the operator for one run. The operator registers it at the tracker. An agent gets it in the `start_rank` order. It is in the PLAN frame too.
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

**The engine does not care who dialed.** After the ladder a link is one connected socket. Which side opened it is not visible to the code above. A rank finds a link by its link id, not by the order in which connections arrived. Checked for every link type by a test.

**What a path means for the numbers.** The run's record names the path of every pair (section 9). A relayed pair is marked: its rate is the tracker host's rate, not the pair's.

## 8. Port mapping

The agent asks the router, in this order: UPnP IGD (with `miniupnpc`), then NAT-PMP (our own client, RFC 6886). A router that answers neither gives "no mapping" in the record. A mapping made by hand is read from the agent's config and is never removed by the agent.

- A mapping is asked for when a rank starts or a probe needs it, for that one port, with a lease of 2 hours.
- The agent renews at half the lease.
- It removes the mapping when the run ends or the agent stops.
- It writes every mapping it holds to `~/.nocturne/agent/mappings.json`. After a crash the next start removes what that file lists.
- The public address the router reports is compared with the address the tracker saw. When they differ, or the router's address is in a private or shared range (RFC 6598), the mapping cannot be reached from outside (CGNAT or a second NAT). The agent says so and does not offer the mapped step.

## 9. The planner and the record

- A link is measured per path type. `probe_link` forces one path and runs the engine's own link probe on it. The registry stores `(a, b, path)` with round trip and rate.
- The planner takes, for every pair, the first path in ladder order that the registry holds. The plan table has a line per pair: the path and its rate. A relayed pair gets a warning.
- `record.json` gains `network.paths`: per pair the path used, the time of every ladder step, the bytes, and for a relayed pair the relay's own counters.
- The run card prints one line per pair.

## 10. Weights, joining, pages

**Weights over a home upload.** Before shipping starts, the coordinator knows from the need list of every rank which bytes its cache lacks. It prints them with the time at the probed rate of that link, and then a progress line every few seconds: bytes, rate, time left. The dashboard shows the bar.
`hybrid_run --ship-only` brings the links up, ships and verifies the slices of a placement, and stops. So a remote host gets its weights the day before.
A shipment that is cut loses at most the slice in flight. The next run sends only what is missing. Shipping through the relay is allowed and is warned about.

**One command to join.** The tracker serves the script:

```bash
curl -fsSL http://TRACKER:PORT/join | bash
```

It installs everything under `~/.nocturne`: `uv` (one file, no shell profile is changed), a Python it downloads, a venv with torch, the engine and the agent as served by the tracker, so the guest runs the tracker's commit. It starts the agent and prints what it did. No sudo. No Remote Login. No ssh key.
`--leave` stops the agent, removes its port mappings, the venv, the agent folder, and the slice cache when the join created it. It prints what it removed.

**The pages from anywhere.** The tracker serves the dashboard's read only pages on its public port: workers, runs, a live run. Every request that would change something is refused there. A run can be started only from the dashboard on `127.0.0.1` of the coordinator's machine. The pages have no sign in.

## 11. What is open to the network, and what that means

| what | reachable from | what a stranger can do |
|---|---|---|
| The tracker port | the internet | Read the host list, the registry and the read only pages. Announce a host that does not exist. Download the code. With a job token: join that job's links |
| A rank port, mapped by the router | the internet, while a run holds the mapping | Nothing without the job token. With it: act as a rank of that job |
| The agent | nothing inbound | The tracker can order the agent to run the engine. Whoever controls the tracker controls what the agents start, inside the fixed order list |

The token is sent in the clear, so anyone on the path can read it. All of this is the known limit of ADR-009. It must be fixed before any public release.

## 12. What is built and what is tested

Filled in at the end of the part. See `experiments/session14_trust/VERIFY_INTERNET.md`.
