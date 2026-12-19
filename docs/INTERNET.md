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
| **Worker agent** | every volunteer machine | Opens one outbound HTTP connection to the tracker and keeps asking for orders. Runs the light host probe at join, and the fixed test when the operator orders it, and posts the result. Starts and stops rank processes. Asks its router for a port | It opens no inbound port by itself and needs no ssh. It runs no command that is not in its fixed list |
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
| `POST /api/orders/poll` | agent, with the worker key of the host | A long poll. It is the heartbeat. It returns the orders for this host, or nothing after the wait. The body names the orders the agent is working on |
| `POST /api/heartbeat` | agent, with the worker key of the host | The same sign of life without asking for orders |
| `POST /api/orders/{id}/result` | agent, with the worker key of the host the order was given to | The result of an order |
| `POST /api/leave` | agent, with the worker key of the host | Give the host name back, so that a later join may take it with a new key |
| `DELETE /api/hosts/{host}/key` | the tracker host only | Release a host name whose key is lost |
| `GET /api/hosts` | anyone | Every host with its state: `online` or `gone`. A gone host stays in the list |
| `POST /api/orders`, `GET /api/orders/{id}` | the tracker host only | Give an order to an agent, read its result |
| `POST /api/jobs`, `GET /api/jobs/{job}`, `DELETE /api/jobs/{job}` | the tracker host only | Register a job and its token for the relay, read the relay counters, end it |
| `/api/registry/...` | an agent writes the profile and the device summary of its own host, with its worker key; the tracker host writes links; anyone reads | The registry of `01_BUILD.md` part A: hosts, profiles, device summaries, links per path type |
| `PUT /api/blobs/{job}/{host}`, `GET` | the agent of that host with its worker key and the job token, while the job is open; the tracker host reads | The run files of a remote host, as one tar file |
| `GET /join`, `GET /dist/nocturne.tar.gz` | anyone | The join script with this tracker's address filled in, and the code it installs |
| `GET /`, `/api/view/active`, `/api/view/runs`, `/view/files/{session}/{run}/run_card.html` and `timeline.html` | anyone | The read only page, section 10 |
| `GET /api/whoami` | anyone | The address the tracker sees the caller at, and whether the caller is the tracker host |

"The tracker host only" means the request came from a loopback address of the tracker's machine, or from the address the tracker is bound to, or carries the operator key of a tracker that was started with one (ADR-011, section 13). The tracker knows the real peer of every HTTP request, because its own front end accepted the connection.
The inner HTTP server takes no client address from a request header: `X-Forwarded-For` and `Forwarded` are ignored (`proxy_headers` is off). A request on a connection the front end has no record of is treated as a stranger's.

**A host name belongs to the first key that announces it.** An agent makes a random key once (`~/.nocturne/agent/worker.json`, readable by its user only) and sends it with every request in the header `X-Nocturne-Worker`. The tracker stores a digest of it beside the registry (`<registry>.workers.json`), so the binding survives a restart. A request for that host with another key, or with none, gets 403: it takes no orders, posts no results, uploads no run files and writes no profile for the host. So a caller who only knows a worker's name does not get the job token that a `start_rank` order carries. The key is not a login. It travels in the clear like the job token (ADR-009), and whoever is first to announce a free name holds it. `--leave` gives the name back; the tracker host can release a name whose key is lost.

**A host name also belongs to one machine** (the review of session 14 part 1). The registry keeps the machine of a name: the hostname of its newest inventory, whether the host enrolled over ssh on the LAN or announced through an agent. An announcement under that name from another machine gets 409, before the name is given a key. The answer does not say which machine holds the name; the tracker log does. `--leave` and a released key also free the name in the registry, `python -m nocturne.registry release NAME` frees it on the tracker host, and `enroll NAME --new-machine` takes it on purpose (`docs/PLANNER.md` section 13.9).

**Orders are not lost and not run twice.** Only the newest poll of a host takes orders. An older poll that is still open (a connection that may be dead) is answered with `superseded`. An order that was handed out and that the agent does not name as running in a later poll is queued again after 5 s. The agent keeps the ids it has taken and never runs one a second time while it lives. The ids are in memory: an agent that restarts may run again an order that was handed out to it (section 12). An order that no agent takes ends as `expired` after its time to live (120 s by default).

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
| `--catalog` | none | a JSON list of `{shape_key, mode, shape}`: shapes of the fixed test, beside those of the registry |
| `--operator-key` | none | a file with 64 hex digits, made when it is missing. A request that carries this key is treated as the tracker host's own, so the operator of a run may sit on another machine (ADR-011, section 13). Off without the option |
| `--bench-at-join` | off | ask an agent for the fixed test when it announces: every item the registry lacks or holds stale. Off: a join is cold and runs no benchmark (Ohad, 2026-12-12) |

With neither `--torch` nor `--engine-python` the join script installs nothing and says why. Leaving still works.

When `--bind` is not a loopback address the tracker also listens on `127.0.0.1`, so the operator on the same machine always reaches it. `--bind` must be one numeric address. "All addresses" is refused in every spelling (`0.0.0.0`, `0`, `::`, `0::0` and the like), because the address is resolved before it is compared.

**Where it runs now.** Until 2026-12-19: on the M5 at Ohad's home, with one port forwarded on the home router by hand, or by UPnP. That is the only port of the system that must face the internet. Later it moves to a public host. The address is a setting everywhere.
The operator of a net mode run sits on the tracker's machine (ADR-010, accepted 2026-12-09), or on another machine that holds the tracker's operator key (ADR-011, accepted by Ohad 2026-12-19). Section 13 is that second layout: the tracker on the Air at Ohad's home, the M5 as the requester anywhere.

## 4. The worker agent

`python -m nocturne.worker_agent --tracker HOST:PORT`. Outbound only. It runs on macOS, Linux and WSL2.

1. It announces itself and learns the address the tracker saw.
2. Its announce carries the host inventory (with the hardware id, the power state and the hashes of its code). That is its join, and the join is cold: the tracker asks for no benchmark (Ohad, 2026-12-12; `docs/PLANNER.md` section 13). The operator completes the join from the tracker host with `python -m nocturne.registry enroll HOST --tracker T`: the light probe of the host (the memory that is free now) and its links, on the steps `lan` and `relay` unless `--paths` says more. The fixed test (the device summary, and the compute profile of every shape and mode the registry lacks or holds stale, the cheapest first) runs when the operator orders it: `python -m nocturne.registry bench HOST --tracker T`. A tracker started with `--bench-at-join` lists those items in its answer to the announce, and the agent then runs them by itself, as before that date.
3. It polls for orders. An order is one of a fixed list, with checked arguments:

| order | what the agent does |
|---|---|
| `fixed_test` | profile the shapes it is given, post them |
| `probe_link` | open one link to a named peer over one path type and measure it (section 8) |
| `preflight` | engine hash, torch version, clock offset, power, free disk |
| `host_probe` | RAM, power and frequency of the host (the probe of session 13) |
| `map_ports` | ask the router for the ports of a run, answer with the public address of each or the reason there is none, and with the router's table as it is while the agent holds them. Refused for a job whose mappings were removed here in the last 10 minutes (an order that arrives late), and while the agent stops |
| `unmap_ports` | remove the mappings of one job. A port that is mapped for another job is not touched. The answer names what was removed and what is still outstanding |
| `list_ports` | read the router's own table of mappings and answer with it, and read each named run port on its own. Changes nothing. With `--no-map` the router is not asked |
| `start_rank` | start one rank process with the engine Python, answer with its pid and its first log lines. The port must be a run port of the host and the port the rank's own candidate names |
| `status` | which processes of a run are alive, the last lines of their logs |
| `stop_run` | end every process of a run, remove its port mappings |
| `collect` | pack the run files of this host and upload them to the tracker |
| `remove_cache` | delete the cold cache folder of one run |

There is no order that runs a shell command.

4. When the connection drops it tries again by itself: after 1 s, then 2, 4, up to 60 s. Then it announces again.
5. It logs to `~/.nocturne/agent/agent.log`. Its state (pid, worker key, port mappings) is in `~/.nocturne/agent/`.
6. `--no-map`, or `"map_ports": false` in `~/.nocturne/agent/config.json`, means the agent never asks its router for a mapping. The same file holds mappings made by hand: `"mapped": {"50071": ["84.1.2.3", 40071]}`.
7. A rank may listen only on loopback and on the host's own addresses. The agent refuses any other listen address. It always uses its own tracker address, not one an order names.
8. It announces two hashes of the code it runs: the engine (`engines/torch_tp/*.py`) and the networking code (`net/*.py`, `worker_agent/*.py`). The operator compares both with its own before it asks any router for a mapping, and refuses a host whose code differs. The host installs the code again with the join line.
9. When it stops it takes no new order. An order that waited for the agent's lock while it stopped maps nothing and starts nothing. Then every rank is ended and every mapping removed.

10. **Another tracker without a new join** (session 14 part 5, 2026-12-19). The agent keeps its tracker address in `~/.nocturne/agent/config.json` (`"tracker": "HOST:PORT"`). A start with `--tracker` writes it. A start without `--tracker` reads it. `python -m nocturne.worker_agent --retarget HOST:PORT` writes a new address and exits. The running agent reads the config before every poll and before every try, so it moves by itself, within one poll or one wait. Nothing is stopped and nothing is installed. The worker key, the name and the slice cache stay as they are. The agent does not move while a rank of a run is alive on the host or an order is in flight; it logs that once and moves after. Port mappings it still holds are removed before the move. The name is not given back at the old tracker, where the host shows as gone. The last word wins: a later start with `--tracker` writes its own address again.
11. It never gives up on a tracker that does not answer. Every failed try is one log line with its number and the wait before the next (1, 2, 4 up to 60 s).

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

**A link moves once, during setup, never during decode.** The move is inside the call that opens the link (`Endpoint.open` in `nocturne/net/connector.py`). The relayed channel carries only the few messages of the ladder. The call returns one socket, and the engine keeps that socket to the end of the run. There is no code that reopens a link or changes its path later. The order of a run is fixed: the control links are opened, the plan is sent on them, the data links are opened, then weights, then each rank says READY, then the clocks are measured, then the first request starts. The coordinator starts no request before both ends of every control link and every data link of the plan have reported the path they took.

- Each end records two moments per link: when its relayed channel came up, and when the final path was agreed. Both as wall clock and on the engine's raw monotonic clock.
- `record.json` holds them per link (`network.paths`): `final_wall_ns`, `on_relay_s` (how long the link was on the relay before it moved), `moved` (false for a link that stays on the relay), and `final_before_first_request_s`.
- The moment of a link is the later of its two ends. A link with only one end on record cannot pass the check.
- `network.final` compares the last link's moment with the start of the first request, warm-up included, on the coordinator's clock. A rank's moment is converted with the clock offset measured right after READY. The error is half that round trip plus the drift since the link came up.
- Tokens per second count requests only. So every counted token ran after every link was on its final path. The run card says so in its header and in the section "Paths". When the check fails, the card and the log carry a warning that the rates are not valid.
- The coordinator also refuses to start a request when a rank did not report the path of its links.

**The engine does not care who dialed.** After the ladder a link is one connected socket. Which side opened it is not visible to the code above. A rank finds a link by its link id, not by the order in which connections arrived. Checked for every link type by a test.

**What a path means for the numbers.** The run's record names the path of every pair (section 9). A relayed pair is marked: its rate is the tracker host's rate, not the pair's.

## 8. Port mapping

The agent asks the router, in this order: UPnP IGD (with `miniupnpc`), then NAT-PMP (our own client, RFC 6886). A router that answers neither gives "no mapping" in the record. A mapping made by hand is read from the agent's config and is never removed by the agent.

- A mapping is asked for before the ranks of a run start (order `map_ports`), or when a probe of the `mapped` or `reverse` step needs it, for the ports of that run, with a lease of 2 hours. It is asked only when the step `mapped` or `reverse` is on.
- The operator's own machine has no agent in the way. Its ranks' ports are mapped by the operator process itself, with the same code, renewed by it during a long run, and removed when the run ends.
- A host reached over ssh has only the mappings made by hand in `peers.yaml` (`mapped: {port: [address, port]}`).
- `hybrid_run --paths lan,relay` asks no router for anything.
- **Run ports only, in one place.** The mapper itself refuses a port outside the run port range (50070 to 50078) before the router hears of it, whoever calls it: the agent, the operator, the link probe. The operator checks every port of every host of the placement before the first router call of a run; one port outside the range refuses the run. An agent also keeps to the range of its own config (`port_range`), and the operator to the range the agent announced. When a NAT-PMP router offers an outside port that is not a run port, the mapping is released and declined. The link probe uses two ports of the range (50077 and 50078) for the seconds of the probe.
- The mapper renews at half the lease the router gave (NAT-PMP may give less than was asked). A renewal that fails keeps the mapping on record, and is tried again each minute.
- **A mapping stays on record until the router confirms it is gone, or its lease has ended.** The record is a state file: `~/.nocturne/agent/mappings.json` for an agent, `mappings_operator_<run>.<host>.<pid>.json` in the same folder for an operator. A mapping is written there before the router is asked. A removal the router does not confirm (no answer, a negative answer) leaves it there as unresolved; it is tried again each minute and at the next start. A request whose answer was lost is looked up at the router (UPnP: one call for that port) and removed when it is this host's own. No file means nothing is mapped and nothing is unresolved.
- **A mapping does not outlive its run.** The operator sends `unmap_ports` on every way out: the normal end, a failed setup, an exception anywhere after the job was opened, an interrupt. It sends it also to a host whose `map_ports` order got no answer, because that order may have run. The agent removes a mapping by itself when every rank of its run on that host has ended, or when no rank of the run started within 30 minutes. An operator process that was killed leaves its state file; the next run that maps removes what it names before it asks for anything, and leaves alone a port that a live process on that machine holds now.
- **The router's own table** is read before a run asks for a mapping, again while the run holds its mappings, and again after it removed them. All three are in `record.json` under `network.mapping[host]` (`router_before`, `router_during`, `router_after`), with what the removal answered (`unmap`) and the check (`cleanup`). A table is `complete`, `partial` (a call failed part way, the table is longer than 256 entries, or it does not show a mapping the process holds) or `unavailable` (NAT-PMP has no such call). Each run port is also read on its own.
- **The check has three answers.** `clean` is false when the process that asked still holds a mapping, or one is unresolved, or the router shows an entry on a run port of this run. An entry is known by its outside port, protocol, address and inside port, not by its description. `clean` is true only when none of that holds, the table after is complete (or every run port was read alone), and the same reading showed the mappings while the run held them. Otherwise `clean` is null, "not proven", with the reason: a NAT-PMP router, a table that was cut, a request whose outcome is unknown. False and not proven both print a warning in the log and on the run card.
- The log of a run is shown on the tracker's page. It gets one line per host with what was mapped, never the router's table and never its outside address.
- `python -m nocturne.net.portmap list` prints the table of this host's router now. `python -m nocturne.net.portmap md RECORD.json` prints the before and after of a run as Markdown, without the router's outside address. Both read only.
- The public address the router reports is compared with the address the tracker saw. When they differ, or the router's address is in a private or shared range (RFC 6598), the mapping cannot be reached from outside (CGNAT or a second NAT). The agent says so and does not offer the mapped step.

## 9. The planner and the record

- A link is measured per path type. `python -m nocturne.net.netlinks --tracker T --hosts a,b,c` walks every pair on every step asked. Both ends run the engine's own link probe on a link that has only that step on (order `probe_link` on an agent host, a shell on the others). The registry stores `(a, b, path)` with round trip and rate. For the steps `mapped` and `reverse` the probe asks the routers as a run does. It removes the mapping, reads the router again and prints the same check as a run; a mapping that is left gives exit code 2. `--cleanup-out FILE` writes the tables (private).
- `--out FILE` writes the file `plan --auto --links FILE` reads. It holds, for every direction, the link of the first path in ladder order that worked. That is the path a run takes. A plan reads such a file only when its own paths allow the path of every link in it: give `--tracker` (and `--paths` when the run has fewer steps on). A plan with no `--tracker` is a LAN plan and refuses a link measured on another path, with the link named (`docs/PLANNER.md` section 13.9).
- `--peers-out` and `--profiles-out` write two files a plan from files needs for hosts that only the tracker knows: the peer list merged with what the agents announced, and the compute profiles of the registry. Since session 14 part 1 they are not required: `plan --auto --tracker` and `hybrid_run --auto --tracker` merge the peer list by themselves and read the profiles and the links from the registry, the link of the path the run will take (`docs/PLANNER.md` section 13.4). `--fresh` refuses a host behind an agent unless both files are given.
- `GET /api/registry/state` gives every host with the state of its records (fresh, stale with the rule, missing) and the badge the dashboard shows. The read only page of the tracker shows it in the table "Registry".
- When the link profile names paths, the plan table gets a block "Paths of the chosen layout": a line per pair that holds a link, with the path and the rate each way. Then a line per host with the weight bytes to ship and the time at the probed rate. A relayed pair gets a warning. With a LAN link profile the plan table is the table of before.
- `record.json` gains `network`: the steps that were on, the candidates of every host, what each router answered, and `paths`. `paths` has one entry per link: the two hosts, the path used, who dialed, the time of every ladder step, the moment the link took its final path, the bytes, and for a relayed link the relay's own counter. `final` says whether every link was final before the first request (section 7).
- The run log prints one line per link. The run card has a section "Paths" and the relay warnings at its top.

## 10. Weights, joining, pages

**Weights over a home upload.** The plan gives an estimate per host (section 9). Before shipping starts, the coordinator knows from the need list of every rank which bytes its cache lacks and prints them (`[ship] need <rank> <bytes> of <total>`). Then it prints a progress line every 2 s: bytes, rate, time left. The dashboard and the tracker's page draw the bar from these lines.
`hybrid_run --ship-only` brings the links up, ships and verifies the slices of a placement, and stops. So a remote host gets its weights the day before. In this mode a slice that is already in the cache is hashed again, so a damaged cache file is sent again and not counted as present.

**Run files of a volunteer's host.** After a run the agent packs its run folder and the operator unpacks it. From an agent host only the files of that host's own ranks go into the run folder (`rank_<name>.log`, `timeline_<name>.jsonl.gz`, `samples_rank_<name>.jsonl.gz`), and a file that is already there is never replaced. Anything else it sent is kept apart in `from_<host>/`. The archive must be a plain tar of at most 4096 members that unpacks to at most 1 GiB; otherwise nothing of it is written.
A shipment that is cut loses at most the slice in flight. The next run sends only what is missing. Shipping through the relay is allowed and is warned about.

**One command to join.** The tracker serves the script:

```bash
curl -fsSL http://TRACKER:PORT/join | bash
```

It installs everything under `~/.nocturne`: `uv` when the machine has none (one file, no shell profile is changed), a Python 3.12 when the machine has none, a venv with the coordinator's torch version (pinned, `torch==X`; never the latest), the engine and the agent as served by the tracker, so the guest runs the tracker's commit and passes the engine hash check. After the install it reads the version back and stops when it is another one. It starts the agent with that same Python as its engine Python, whatever an older config names, and prints what it did. No sudo. No Remote Login. No ssh key.
Options go after `bash -s --`: `--name NAME` (the name in the host list), `--no-map` (never ask the router for a port).
`--leave` stops the agent (which ends its ranks and removes its port mappings), gives the host name back to the tracker, and removes what the join made. The join writes down, per folder, whether it made it (`~/.nocturne/agent/joined.env`): the venv, the code, `uv`, `bin`, `net`, the slice caches, the run files, the agent folder. Leave removes only those. A folder that was there before the join stays, with every file in it. With no such record on the machine, leave removes nothing. The join does not replace a `src/nocturne` or a `venv` that it did not make; it stops and says so.
A pid file is not trusted by its number alone. The join writes the start time of the agent process next to its pid, and a process with another start time is left alone.
When the router did not confirm that a mapping is gone, leave stops before it removes anything else, so that the same line can try again; the mapping ends with its lease within two hours.

**The pages from anywhere.** The tracker serves one read only page on its public port: workers, the live run with its shipping bars, and the runs with links to their run card and timeline. It reads the dashboard's own run index. A run row has a fixed list of fields: no path, no error text. Of a run folder only the two pages this code generates are served, `run_card.html` and `timeline.html`, and only when they are plain files of that folder. No other HTML, no record, no log. The tracker has no request that starts a run. A run can be started only from the dashboard, which listens on `127.0.0.1` of the coordinator's machine. The page has no sign in.

## 11. What is open to the network, and what that means

| what | reachable from | what a stranger can do |
|---|---|---|
| The tracker port | the internet | Read the host list, the registry and the read only pages, among them the run card and the timeline of every run the operator sent (section 14: the model, the placement, the host names and the times of that run). Announce a host under a name that no agent holds, and write a false profile for that name. Download the code. With a job token: join that job's links. It cannot take the orders, the results, the uploads or the name of a host that announced before it, and it cannot write links |
| A rank port, mapped by the router | the internet, while a run holds the mapping | Nothing without the job token. With it: act as a rank of that job |
| The agent | nothing inbound | The tracker can order the agent to run the engine. Whoever controls the tracker controls what the agents start, inside the fixed order list |

The token is sent in the clear, so anyone on the path can read it. All of this is the known limit of ADR-009. It must be fixed before any public release.

## 12. What is built and what is tested

State on 2026-12-09, after section 2 of the part, Ohad's answers before section 3, and the fixes for the Codex review of commit `a17024d` (`experiments/session14_trust/REVIEW_INTERNET.md`: every high finding fixed, each with the regression test the review names; section 3 still on hold until Ohad says so). Details and numbers: `experiments/session14_trust/VERIFY_INTERNET.md`.

| piece | code | state |
|---|---|---|
| Tracker: announce, heartbeat, hosts, registry API, order channel, relay, jobs, blobs | `nocturne/tracker/`, `nocturne/registry/`, `nocturne/net/relay.py` | built, tested on loopback |
| Worker agent and its orders | `nocturne/worker_agent/`, `nocturne/net/orders.py` | built, tested on loopback (macOS). Not run on Linux or WSL2 |
| Another tracker without a new join (`--retarget`, the address in the agent's config) | `nocturne/worker_agent/` | built 2026-12-19, tested on loopback with two trackers |
| Handshake and ladder: `lan`, `mapped`, `reverse`, `relay` | `nocturne/net/handshake.py`, `ladder.py`, `connector.py`, net mode in `hybrid.py` | built. Every step tested with fake hosts on loopback. `lan` and `relay` used by real runs on the M5 |
| `punch` (TCP hole punching) | | not built. The step reports "not built" |
| Port mapping: UPnP, NAT-PMP, by hand; the router's table before and after a run | `nocturne/net/portmap.py` | built, tested against a fake router only. No real router was asked. PCP is not built (a PCP router answers NAT-PMP). Ohad allowed real mappings for section 3 (2026-12-09): his and Lior's home routers, run ports only, with the table recorded before and after every run |
| The moment a link takes its final path, and the check against the first request | `connector.py`, `pathrec.py`, `card.py` | built, tested on loopback |
| Link profile per path type, paths in the plan, the record and the run card | `nocturne/net/netlinks.py`, `pathrec.py`, `nocturne/placement/paths.py` | built, tested, run on loopback |
| `--ship-only`, progress lines, the bar | `shipping.py`, `nocturne/net/shipview.py`, dashboard | built, tested. A cut shipment sends only the missing slices again |
| Join and leave | `nocturne/tracker/join.sh` | run on the M5 in a scratch home folder, not as another macOS user (that needs sudo). The branch that downloads `uv` was not run: the rehearsal of section 3.4 hides `uv` from `PATH` so that it runs. The torch pin is tested with a fake `uv`; no real install was repeated with it |
| Read only page | `nocturne/tracker/page.html`, `pages.py` | built, opened on the M5 |

Limits that a reader must know:

- The operator of a net mode run must run on the tracker's machine, or hold its operator key (section 13). The coordinator must be on a host the operator reaches over a shell (its own machine, or ssh).
- The home of a host without an agent is guessed: the operator's machine, and ssh hosts in the same /24 as it, are taken to share the tracker's home.
- On macOS the application firewall blocks an incoming connection to a Python that the user has not allowed. The `lan` step then fails after 3 s and the link goes on to the next step. Seen on the M5.
- The WSL2 answer of section 4 is from documentation. It was not run.
- The order channel is HTTP in clear text. So is the token, and so is the worker key. ADR-009.
- The operator's own mapper has no outside observer of its public address (the tracker is on the same machine). Carrier NAT is seen there only when the router's outside address is itself in a private or shared range.
- A reading of a UPnP table cannot tell "no more entries" from a call that timed out (`miniupnpc` returns nothing in both cases). That is why the cleanup check needs the control: the same reading must have shown the run's mappings while the run held them.
- Known and not fixed in this part (the review's medium findings M1, M2, M3, M10 in part, M11): a stranger can hold connections open without a token (no admission limit, several timeouts in place of one deadline); closing a job does not wake a relay half that still waits for its pair; an order whose result could not be posted five times stays "sent", and an agent that restarts may run such an order again (a `map_ports` order that runs again after its run ended leaves a mapping until the agent's sweep removes it, within 30 minutes); uploaded run files have no quota or expiry beyond 512 MiB per upload; the fixed test bounds its JSON, not the memory its shapes ask for. Each has its reason in the review file.

## 13. The tracker on a machine that stays, the requester anywhere (ADR-011, 2026-12-19)

Built on 2026-12-19 for the away run (`experiments/session14_trust/05_AWAY_RUN.md`, `AWAY_CHECKLIST.md`). Run at Ohad's home on the LAN only. Not yet run between two homes.

**The layout.** The tracker runs on the Air at Ohad's home. The Air is always awake and is also a worker. One port of Ohad's router is forwarded by hand to the Air (TCP 50080). The M5 is the requester: operator and coordinator, on any network. Every other machine joins with the one line and dials out only.

**The operator key.** `python -m nocturne.tracker ... --operator-key FILE` makes the key file when it is missing (64 hex digits, readable by its user only). A request with the header `X-Nocturne-Operator` and that key is treated as the tracker host's own: it may give orders, open and close jobs, write links, read collected run files and release a name. The operator's machine holds the key in `~/.nocturne/operator_keys.json`, a map from `HOST:PORT` to the key. `nocturne.net.client.Tracker` sends the key only to the tracker it is written for. An agent sends its worker key and never the operator key. A wrong key, or a key at a tracker started without the option, is only text: the request stays a stranger's.
It is not a sign in. The key travels in clear text (ADR-009). Whoever reads it can give the agents of that tracker the orders of the fixed list. A new key file and a restart of the tracker end an old key.

**One script on the tracker's machine.** `scripts/18_tracker_host.sh start --name NAME` starts the tracker on the LAN address of the machine and on loopback, then the worker agent against `127.0.0.1`, and keeps the Mac awake while they run. `stop` ends both, `status` shows them. It needs a join first (the venv, the code) and installs `fastapi` and `uvicorn` into that venv. Run it in Terminal on that machine, not over ssh: see the limit below.

**What changes for a run.**
- The tracker sees the operator at its real address, so the home of the operator's machine is right without a guess. A host in the same home as the operator (same address at the tracker) takes the LAN step with it.
- The agent of the tracker's own machine is seen at `127.0.0.1`. It is in no other host's home, and its router mapping is not offered (the router's outside address differs from what the tracker saw). Its links take the relay, which is a loopback hop on that machine: the bytes cross the internet once, directly between the two homes. The record says `relay (the tracker is on one end's host)`.
- A process of the operator's machine dials the tracker at the address the operator was given, not on loopback.

**Limits.**
- The planner reads the registry of the operator's machine. The agents' inventories and the links of `netlinks` are stored in the tracker's registry, on the other machine. So `plan --auto` for hosts that only the tracker knows needs the files of `netlinks --out`, `--peers-out` and `--profiles-out` in this layout.
- The read only page of the tracker shows the workers. It shows no runs: the run index is on the operator's machine. Section 14 (part 7, not deployed) lets the operator send the run in flight and the pages of a finished run.
- macOS, found on the Air on 2026-12-19: a process started over ssh loses the local network a few seconds after the ssh session ends (connections to LAN addresses fail with "No route to host"; the internet and loopback still work). An agent started that way cannot reach a tracker on the LAN, cannot ask its router for a mapping, and its ranks cannot take the LAN step. Started from Terminal on the machine, it keeps the local network. The join line pasted into Terminal is not affected.
- Ohad's router answers neither UPnP nor NAT-PMP (2026-12-19, asked from the Air, read only). The tracker port is forwarded by hand, and no host in that home gets a mapped run port.
- A slice cache check: `--ship-only` through an agent reported "0 slices verified by hash" for a placement whose slices were all cached. Whether cached slices were hashed again in that mode was not checked.

## 14. The guest view: the live line and the pages of a run on the tracker's page (part 7, proposed amendment to ADR-011)

Built in part 7 of session 14 on the branch `dashboard-tracker`. Tested against a tracker on loopback only. The tracker on the Air does not run it yet. The decision is written as amendment 1 to ADR-011 in `docs/DECISIONS.md`, proposed and not accepted.

**Why.** In the layout of section 13 the dashboard is on the operator's machine and listens on loopback. The run index is there too, so the tracker's page showed workers and no runs. A guest should watch from anywhere without reaching the operator's machine.

**What the operator sends, with its key.**

| request | body | what the tracker does |
|---|---|---|
| `POST /api/view/live` | the line of a run in flight: `run_id`, `session`, `phase`, `elapsed_s`, `prompts_total`, `prompts_done`, `tokens_done`, `tokens_per_s`, and per rank the shipping bytes | keeps it in memory; a line older than 10 s is not shown; `"ended": true` drops it. At most 8 runs at once |
| `PUT /api/view/runs/SESSION/RUN_ID` | the row of a finished run: date, outcome, model, mode, host names, ranks, ms per decode step, tokens per second, tokens | writes it under `--pages-dir` (default `~/.nocturne/tracker/pages`) |
| `PUT /api/view/runs/SESSION/RUN_ID/run_card.html` and `/timeline.html` | the page, at most 16 MiB | writes it beside the row. No other file name is taken |
| `DELETE /api/view/runs/SESSION/RUN_ID` | none | removes the row and the pages |

Every field is checked: names are plain, numbers are not negative, a text is one short line. A field that is not in the list is dropped, so a log line or an error text cannot ride along. Without the operator key, and from any address that is not the tracker host, each of the four is refused with 403.

**What the operator's side does** (`nocturne/dashboard/push.py`, started by the dashboard in tracker mode). Every 2 s it reads the runs in flight on its machine. With none it sends nothing. The line is built from the coordinator log: the phase, the counts, tokens per second from the first request that counts to the newest finished prompt. When a run ends it sends the row and the two pages. Before a page leaves the machine every IPv4, IPv6 and hardware address and every home folder name in it is replaced (`(address)`, `/Users/(user)`). A run that ends while the tracker does not answer is sent when it answers again, for ten minutes. `--publish live` sends the line only, `--publish off` nothing. The run page of the dashboard has two buttons, "Show on the tracker's page" and "Remove from the tracker's page". The same from a terminal: `python -m nocturne.dashboard.push --tracker HOST:PORT RUN_DIR`, `--remove SESSION/RUN_ID`, `--follow`.

**What a guest sees.** The tracker's page shows the run in flight with its phase, its progress and its shipping bars, and how long ago the operator sent the line. The list of runs links to the run card and the timeline. A run page is served with a `Content-Security-Policy` of `sandbox allow-scripts` and `default-src 'none'`: its own scripts draw the page in an origin of their own, it loads nothing from anywhere, and it cannot read the tracker's API or its storage. The scripts still control what the page shows and can navigate the tab they are in.

**The size cap.** `--pages-cap-gib` (default 1). The folder never passes it: before a line or a page is written, the runs pushed first are removed until it fits, and the tracker's log names them. The line of a run counts as its pages do. A run that does not fit alone is refused before anything is removed, and a run that could not be removed frees nothing. A run whose line is there and whose pages are still on the way can be removed for another run; its pages are then refused, and the operator's side says so. **No link is followed.** The pages folder, the session folder and the run folder must be real folders, for a write, the list, a read and a removal alike. A write goes to a new file beside the target and then in its place. The folders are made for their owner alone. A run card and a timeline of a run of 320 tokens take about 0.8 MB together.

**What this widens.** ADR-001 says the tracker answers who is available and nothing else. ADR-010 added the opaque relay and the measurements. Now the tracker also holds two pages per finished run. They contain the model, the workload name, request labels and counts, the placement, the host names and the clocks of the run. The pages written so far hold no prompt or answer text, and the operator's side does not send a page that holds one (docs/DASHBOARD.md section 16). Anyone who reaches the tracker's port can read the pages: there is no sign in, and security is deferred by ADR-009, not forgotten. Whoever reads the operator key on the path can also put a page of their own under the tracker's address; the sandbox keeps it from reading the tracker's data, and it can still show false content and navigate the visitor's tab.

**Not done.** A run started from a checkout whose experiments folder the dashboard does not index is shown in flight, and its pages are not sent. The live line needs the dashboard (or `push --follow`) running on the operator's machine. Nothing here was run against the tracker on the Air.
