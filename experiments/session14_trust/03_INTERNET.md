# Session 14, part 0: over the internet, the BitTorrent way

Work prompt for Claude Code. Written 2026-12-09 by Claude (Cowork) with Ohad. Run it on the M5 inside the `nocturne` repo.
It runs first, before `01_BUILD.md`, because the next supervisor meeting is a live run between homes, with the supervisor's own Mac joining on the spot.
Owner by the division of work: Lior (cross-home network). Ohad and Claude Code build. Lior runs the steps on his side.

## Ohad's decision, 2026-12-09

No VPN on any host. Not Tailscale, not for experiments either. A volunteer joins like a BitTorrent client: one install, no router setup, no VPN, no account anywhere. The machines find each other through a tracker and connect directly where they can, and through a relay where they cannot.
Record it first in `docs/DECISIONS.md`: ADR-009 becomes accepted (Ohad, 2026-12-09) with point 3 removed, and ADR-005 is marked superseded by ADR-009 (keep its text, change its status line). Do not change any other ADR.

## 0. Read first

`README.md` of this folder. `docs/DECISIONS.md` ADR-001 (the tracker only stores announcements), ADR-005, ADR-009. `docs/he/CONNECTIVITY.md` (the ladder). `docs/JOIN.md`. `docs/ENGINE_DESIGN.md` (control, pipeline and group links; the PLAN frame with host addresses; weight shipping and the slice cache). Code: `nocturne/engines/torch_tp/{launch.py, transport.py, hybrid.py, hybrid_run.py, operate.py, linkprofile.py, shipping.py, clock.py}`, `nocturne/tracker/`, `nocturne/worker_agent/` (stubs), `scripts/15_join.sh`, `15_join.ps1`, `16_join_apply.py`, `nocturne/dashboard/`.

Rules of `01_BUILD.md` section 0 apply. Python 3.11+, FastAPI and SQLite for the tracker, `httpx` for the agent, minimal dependencies, the tracker must run on a Raspberry Pi (CLAUDE.md rule 9). New tools (miniupnpc, NAT-PMP, any relay code you take) get a `LEARNING_RESOURCES.md` entry first.

What the engine does today. Confirm each point in the code first and correct it here if wrong:
- A rank binds the `bind` address of its host in `peers.yaml`, and every other rank and the coordinator connect to that same address (`launch.py`). There is no address for reaching a host from outside its home.
- The coordinator starts remote ranks, runs the profile and the link probe over ssh. ssh to a home machine from outside needs a port forward, which is what a BitTorrent client never asks for.
  Corrected by Claude Code, 2026-12-09: since session 10 it is the operator (`hybrid_run`, `operate.py`) that does these over ssh, not the coordinator process. The coordinator needs no ssh. The rest of the point holds. See `VERIFY_INTERNET.md` section 1.
- The listeners accept any peer (ADR-009). No frame is deserialized with pickle. Confirm the second point for every frame type, with file and line, in `VERIFY_INTERNET.md`. If one is, stop and tell Ohad.
- Weight slices are cached by sha256 on the rank, so a shipment cut in the middle resends only the missing slices.

## 1. The design, written first

Write `docs/INTERNET.md` (English) and a proposed ADR-010 "Tracker, worker agent and the connectivity ladder" in `docs/DECISIONS.md` before code. They answer:

**The roles.**
- The tracker: a small public service, one TCP port reachable from the internet. It keeps the registry of `01_BUILD.md` part A (hosts, profiles, links, as an HTTP API), receives announcements, tells peers how to reach each other, and relays the links that cannot be direct. It never plans and never sees a prompt (ADR-001), except as relayed bytes it does not read.
- The worker agent: a process on every volunteer machine. It opens an outbound connection to the tracker and keeps it (heartbeat). It needs no inbound port and no ssh. Through that connection it receives orders: run the fixed test (the enrollment of `01_BUILD.md` A3), probe a link to a named peer, start a rank with a PLAN, stop it, report. It replaces ssh for every remote action of a run over the internet. ssh stays for runs on one LAN, unchanged.
- The coordinator: the requester's machine, as today. It talks to remote ranks over links that the ladder below opens.

**The ladder for every pair of processes that must talk** (coordinator to rank, rank to rank in a pipeline or a group), tried in this order, with a time limit per step, the first that works is used and recorded:
1. Same LAN: the LAN address, as today.
2. Direct to a mapped port: the listening side has a public address and port, by UPnP IGD or NAT-PMP/PCP on its router (the agent asks for it), or by a mapping made by hand and written in its config.
3. Reverse dial: if only one side of the pair is reachable, the other side dials it. The engine must not care which side opened the TCP connection. Check every link type for this.
4. Hole punching through the tracker: optional, try TCP simultaneous open only if steps 1 to 3 and 5 work and time is left. Record the success rate. Do not make the run depend on it.
5. Relay through the tracker: both sides dial the tracker, which splices the two connections by job and link id. Always works, also behind CGNAT. It costs a hop and the tracker host's bandwidth.

**The handshake.** Like BitTorrent's handshake with its info hash: the first frame on every connection carries the job id and a random job token from the PLAN, and the link id. A listener or the relay drops a connection whose first frame is wrong. This is how the relay knows which two connections belong together, and how a rank knows a frame belongs to its job. It is not encryption and not authentication of people. Security beyond it stays deferred by ADR-009.

**Where the tracker runs now.** On the M5 at Ohad's home, with one port forwarded on the home router by hand, or by UPnP if the router allows it. That is the only port of the system that must face the internet. The coordinator of the demo runs on the same M5, so a guest's coordinator link is its own outbound connection to the M5 and needs no relay. Later the tracker moves to a public host (a small cloud machine or a Raspberry Pi with a forwarded port). Which one is a decision of Ohad and Lior. Keep the tracker address a setting.

## 2. Build, in this order

The order puts a working run between homes first (everything relayed), then makes it faster.

**B1. The tracker, minimal.** `python -m nocturne.tracker --bind ADDR --port P`. FastAPI and SQLite. Endpoints: announce (host inventory, agent version, the addresses the agent sees: LAN, mapped public address, NAT type guess), heartbeat, list hosts, the registry API of `01_BUILD.md` A2 (build the store here if part 1 has not run yet, and part 1 extends it), the order channel to an agent, and the relay. Heartbeat interval and the time after which a silent host is marked gone are settings, written in the docs. A gone host is shown as gone, not deleted.
**B2. The worker agent.** `python -m nocturne.worker_agent --tracker HOST:PORT`. Outbound only. On first connect and when its records are stale it runs the fixed test locally and posts the results (this is Ohad's "test at connect, report to the planner"). It executes orders from the tracker with the engine Python. Reconnects by itself with backoff. Logs to `~/.nocturne/agent/`. Runs on macOS, Linux and WSL2 (in WSL2 no mirrored mode is needed for outbound connections; check whether mapping a port still needs it, and write the answer).
**B3. The engine over the ladder.** Ranks and the coordinator reach each other through a `Connector` that tries the ladder and returns a socket and the path it used. `launch.py` and `hybrid.py` use it when the run is not on one LAN. The PLAN frame carries, per host, its ladder candidates instead of one address. Reverse dial and relay need the job token handshake. A run on one LAN sends the same frames and bytes as before (the old gate).
**B4. The relay.** In the tracker process, asyncio, one splice per link, byte counters per link, a cap per job that is a setting. Measure the overhead on loopback: a link probe and a PP2 run of 1.5B directly and through the relay on the M5.
**B5. Port mapping.** The agent asks the router for a mapping of the ports it needs (UPnP IGD with `miniupnpc`, NAT-PMP/PCP for routers that speak it), reports the public address and port, renews the lease, and removes the mapping when the run ends or the agent stops, also after a crash on the next start. A router that refuses gets "no mapping" in the record. A mapping made by hand is read from the agent config.
**B6. The planner and the record.** The link profile is measured per path type of a pair. The plan table shows the path per pair and its rate. `record.json` `network.paths` holds, per pair, the path used, the time each ladder step took, and the bytes. The run card prints it. A relayed pair gets a warning: its rate is the tracker host's.
**B7. Weights over a home upload.** The plan shows per rank the bytes to ship (the slices its cache lacks) and the time at the probed rate. A progress bar with bytes, rate and time left on the dashboard. `hybrid_run --ship-only` ships and verifies the slices of a placement and stops, so a remote host gets its weights the day before. Test a cut shipment: only the missing slices go again. Shipping through the relay is allowed but is warned about.
**B8. One command to join, one to leave.** The tracker serves the install script. A guest pastes one line: it creates a venv under `~/.nocturne`, installs the engine and the agent, starts the agent, and prints what it did. No sudo unless a check really needs it, and then it says why. No Remote Login, no ssh key. macOS may ask to allow incoming connections for Python: the page says what to answer and that the run works through the relay if the answer is no. `--leave` stops the agent, removes its mapping, the venv, the slice cache and the agent folder, and prints that it did. Test both on a scratch user.
**B9. The dashboard from anywhere.** The tracker serves the dashboard's read only pages (workers, runs, a live run) on its public port. Starting a run stays possible only from the coordinator's own machine (127.0.0.1). This answers Chen's "make it global" without a hosting service. The page has no sign in; write that security is deferred by ADR-009.
**B10. The guest page.** `docs/GUEST_JOIN.md` (English) and `docs/he/GUEST_JOIN.md` (Hebrew): for a person who joins one session with their own Mac. Paste the line, what it changes, how long, the URL of the live page, how to leave.

Tests on the M5 alone: the ladder with fake hosts (every step failing in turn), reverse dial for every link type, the relay splice and its counters, the handshake (good token, bad token, wrong job), the agent reconnect, mapping renew and cleanup with a fake router, `--leave`. All old tests pass. A loopback run with every new option off sends the same frames and bytes as before.

Review: `REVIEW_REQUEST_CODEX_INTERNET.md`, ask Ohad to run Codex, answer every finding, fix every high one before the runs.

## 3. Runs

Predictions in `PREDICTIONS.md` block I before each step. Every run: `--timeline --link-probe --warmup 1 --network internet`, the standard workload, path per pair in the record.

1. Relay only, two homes: the M5 (tracker and coordinator) at Ohad's, Lior's machine at Lior's, with mapping and reverse dial switched off. Join with the one line, fixed test, PP2 of 1.5B bf16 cold (ship) and warm. This is the minimum for the meeting.
2. The same with the ladder on. Which step won for each pair. Three warm runs of 1.5B and of 7B bf16 (after `--ship-only`), against step 1.
3. Three hosts in two homes: the M5 and the Air at Ohad's, Lior's machine at Lior's. The planner's choice from the registry, three runs. One TP2 run between homes, only to place the point on the curve.
4. Guest rehearsal: the Air plays the guest on a phone hotspot (cellular, likely CGNAT, so the relay is expected), logged in as a fresh macOS user, following `docs/GUEST_JOIN.md` word for word. Time from pasting the line to the first token of a 1.5B run. Gate: 15 minutes or less. Fix the page wherever it was not enough.
5. The live page opened from Lior's home during a run.
6. `RESULTS.md` rows with `--network internet` and the path per pair. `FOR_CHEN.md` gets a section "Between homes". `docs/CURRENT_CONTEXT.md` a new top section. Remove the port forward to the Air's ssh that is still open since session 12 (`experiments/session12_planner/PHASE_B.md` section 4) once step 2 works; tell Ohad to remove it in the router.

Stop after step 6. Tell Ohad what is ready for the meeting, which ladder steps worked on which networks, and what failed.

## 4. Human steps

- Ohad: forward one port on the home router to the M5 for the tracker (or check that UPnP works), and give its number. The M5 on power, no sleep during the runs.
- Lior: his machine at his home, on power. He pastes the join line when asked.
- For the rehearsal: a phone hotspot and a fresh macOS user on the Air.
- A few days before the meeting: send Chen the guest page and the line, so his install is done before the meeting.
