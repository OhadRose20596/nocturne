# Session 14: numbers we can trust, and a planner that already knows the hosts

Written 2026-12-09 by Claude (Cowork) with Ohad, after the supervisor meeting of 2026-12-07 (T8).
Part 1 builds on the M5 alone. Part 2 runs on the M5, the Air, gtx and, for one step, the pc.

## Why

On 2026-12-07 Chen saw the dashboard and the timeline of two runs of the same workload (319 tokens): PP on three hosts in 21 s, TP on three hosts in 480 s. His points, in his order of weight:

1. "I want to know that we can trust this." The TP run shows a compute share of about 14 percent of 480 s, so about 67 s of compute. That is more than the whole PP run. Either the accounting adds ranks that run at the same time, or our TP is not implemented right. Ohad said the cost comes from mixing CUDA and MPS. Chen: "I don't think so. Show me." He wants a baseline on one architecture, and a reference like NVLink if we can reach one.
2. Check the hybrid split again, as in the Megatron paper, and show that we tried it the right way.
3. The timeline. One lane for compute and one for communication per device, so overlap can be seen. Send and receive drawn apart. The bytes at both ends of a frame (what was sent must be what was received). Absolute seconds, not only percent. Why a send block and its receive block have different widths.
4. Colors that a reader with a color vision deficiency can tell apart, in every chart. The three request colors of the pipeline view could not be told apart in the meeting.
5. More room for requests in flight (K was 3 because there were 3 workers).

Ohad's decision of 2026-12-09 on the planner: profile at join, not at run. Today `plan --auto` profiles every host and probes every link before it decides (the compute profile is cached per host and shape for 7 days, the link probe runs every time). Ohad wants the order reversed. When a host joins, it runs a fixed test and reports to the planner. The planner keeps the numbers of every host. When a request with a model arrives from some host, the planner decides at once from what it holds. The run starts much sooner.

## What already exists that answers part of point 1

- TP2 on loopback on the M5, 7B bf16: 8.7 tokens per second against 8.1 for one rank, output identical, 56 all-reduces per token (28 layers times 2, the Megatron count). `experiments/RESULTS.md`, 2026-10-31.
- Session 11 E4: TP compute per token 0.76 s against 0.125 s for one machine. This is the number that does not fit and must be explained.
- `docs/MEASUREMENT.md` section 3: with the recorder on, every `compute` span ends with a device sync, so time moves from `host_copy` into `compute`. A TP rank syncs 56 times per token.

## Defaults Cowork chose (change before part 1 if you disagree)

| question | default |
|---|---|
| Where the host numbers live | A registry in the tracker: SQLite behind a small Python API, served over HTTP by the tracker of `03_INTERNET.md`. The tracker runs on the M5 for now |
| Who runs the fixed test | The worker agent on the joining machine, right after it connects to the tracker, and again when its records are stale. It posts the results. No ssh |
| What the fixed test at join measures | The compute profile for every model shape in the torch engine's catalog and its modes, plus a shape free summary of the device (effective memory bandwidth and a matmul rate), plus the links between the new host and every registered host that is online |
| A model whose shape is not in the registry | The planner decides at once from a scaled estimate, marks the plan "estimated", and profiles that shape in the background for the next request |
| Links | Probed at join and refreshed in the background every 30 minutes while no run is active. At request time only a short round trip check (one ping per pair). A pair whose round trip moved by more than 50 percent is probed before planning |
| When a profile is stale | The compute code changed (a hash of the files that set the compute of a layer, not the whole engine), torch changed, the device changed, older than 30 days. Not on every commit |
| Hosts for the CUDA rung of the TP ladder | gtx and the pc, both CUDA. Lior brings the pc |
| Internet | No VPN, like BitTorrent (Ohad, 2026-12-09). A tracker with one public port, a worker agent that only dials out, and per pair the ladder: same LAN, a port mapped by UPnP or NAT-PMP, reverse dial, relay through the tracker. A job token in the first frame of every connection, like the info hash of BitTorrent |
| Weights for a remote host | Shipped the day before with `--ship-only`; the live demo uses 1.5B so a cold guest gets its slices in minutes |
| Thunderbolt cable | Optional. If you have one, the M5 and the Air get a cable rung. Wired links stay diagnostic only (connectivity decision of 2026-10-24) |

## Order

| part | file | where |
|---|---|---|
| 0 | `03_INTERNET.md` | Tracker, worker agent, the connectivity ladder, one line to join, the live page from anywhere. Claude Code on the M5, runs with Lior. First, because the next meeting is a live run between homes |
| 1 | `01_BUILD.md` | Claude Code on the M5. Registry, accounting, display. No run between machines |
| 2 | `02_VALIDATE.md` | Claude Code on the M5 with the Air and gtx on, the pc for one step |

Part 0 answers the team's first priority agreed with Chen on 2026-12-07: at the next meeting every one of us connects from his own place, Chen with his own Mac, and watches a run live.

## Human steps before part 0

1. Ohad: one port forwarded on the home router to the M5 for the tracker, or a check that UPnP works on the router.
2. Lior: his machine at his home, on power, for the runs of `03_INTERNET.md` section 3.
3. For the guest rehearsal: a phone hotspot and a fresh macOS user on the Air.
4. A few days before the meeting: send Chen `docs/GUEST_JOIN.md` and the join line, so his install is done before the meeting.

## Human steps before part 2

Same as `../session11_measure/README.md`: the Air on power with Remote Login, gtx with the Ubuntu terminal open, the M5 on power with the VPN client disconnected. `git pull` on every host after part 1 (the engine hash will change).
For step V3 rung 4: the pc on the same network as gtx, joined, WSL mirrored mode.
For rung 2 (optional): a Thunderbolt or USB4 data cable between the M5 and the Air, Thunderbolt Bridge with manual addresses `10.10.0.1` and `10.10.0.2` (`docs/he/CONNECTIVITY.md`).

## What comes out for Chen

`FOR_CHEN.md` in this folder at the end of part 2: one page. The TP ladder table, the answer to "is our TP right", the compute accounting with the critical path, the hybrid per Megatron, the K sweep, and screenshots of the new timeline.
