# For Chen: is our TP right, and where does its time go (session 14 part 2, 2026-12-12)

One model on every row: Qwen2.5 7B bf16, 28 layers. One workload: W1, 11 requests, 320 generated tokens. Hosts: the M5 (mps), the Air (mps), gtx (GTX 1070, cuda), one home Wi-Fi. Tokens per second are for the whole workload, prefill included. Every run passes the token check against the one rank reference. Predictions were committed before each step. The full record with every miss is `VERIFY.md` sections 23 to 28; the tables are in `experiments/RESULTS.md`.

## The TP ladder

| rung | config | tokens per second (three runs) | decode step, ms | compute on the critical path per step, ms | floor of the link per step, ms | one all-reduce, mean ms |
|---|---|---|---|---|---|---|
| 0 | one rank on the M5 | 7.85, 7.90, 7.89 | 124 | 124 | | |
| 1 | TP2 on the M5, loopback | 6.03, 6.04, 6.02 | 162 | 132 | 3 | 2.7 |
| 3 | TP2 M5 and Air | 0.57, 0.67, 0.67 | 1426 to 1676 | 383 to 451 | 428 before, 1059 after | 24 to 29 |
| 5 | TP2 M5 and gtx | 1.77, 1.83, 1.07 | 497 to 505 (847 disturbed) | 227 to 229 (299 disturbed) | 263 to 267 | 8.5 (14.4 disturbed) |
| 6 | TP3 M5, gtx, Air | 0.53, 0.64, 0.59 | 1308 to 1628 | 334 to 453 | 995 to 1032 | 22 to 28 |

A decode token has 57 all-reduces (two per layer and one for the output). The floor is 57 times one exchange of the same size with no model, measured on the same link before and after the rung: 0.05 ms on loopback, 4.6 to 4.7 ms between the M5 and gtx, 16 to 18.6 ms between the two Macs (7.5 ms once, just before rung 3; the link has two states). Not run: the cable rung (no cable), gtx with the pc (not there), TP2 of the Macs with equal shares (the Air's disk is full; it ran with shares 21 and 7).

**Q1. Is our TP right?** The outputs match the one rank reference in all 20 runs of the ladder. The counts are the Megatron counts: 57 all-reduces and 819,932 bytes per decode step in a group of two. On one machine TP2 gives 0.77 of one rank (0.82 without the recorder), and the two ranks share one GPU there. One criterion is not checked: our transport against gloo on a real link. gloo did not connect on any pair of our hosts (it hangs between the Macs, and the firewalls of the WSL hosts stop its ports). On loopback our transport is 52 µs per exchange.

**Q2. Does mixing CUDA and MPS cost?** We see no cost. The mixed pair (rung 5) spends 8.5 ms per all-reduce and the two Macs (rung 3) 24 to 29 ms. The link explains the difference: 4.7 ms per exchange against 16 to 18 ms. The claim of 2026-12-07 that the mix itself is slow does not hold in this data. The pure CUDA pair was not run, so the comparison rests on rung 3 alone.

**Q3. Why did TP show more compute than the whole pipeline run?** In rung 6 the compute summed over the three devices is 218 to 265 s, and the compute on the critical path is 117 to 153 s. The difference, 101 to 113 s, is devices that compute at the same time. Of what remains above the pipeline: a slice of a layer costs more than its share (about 12 s), the recorder adds at most 3 s, bf16 on gtx adds nothing. The largest part, 74 to 110 s, is that a device that waits for the network between two all-reduces computes its next piece 2 to 4 times slower than it does back to back.

**Q4. Is TP network bound here?** Yes. The floor of the link alone is 52 to 79 percent of the decode step in the Wi-Fi runs. The simple model, compute on the path plus 57 times the floor, is within 5 percent of the measured step in six of nine runs.

## The hybrid, as Megatron would place it

Megatron puts TP inside a node with a fast link and PP between nodes. We have no fast link: the best pair (the Air and gtx) costs 4.6 ms per exchange, about 90 times loopback. The hybrid with the TP group on that pair, `m5 0-11, TP(air + gtx) 11-28`, gives 1.94 to 2.30 tokens per second at K 1 and 2.61 to 2.74 at K 2. The planner predicted 2.37 and 2.75. The pipeline of three on the same hosts gives 5.85 to 5.90 at K 1, 2.5 to 3.0 times more. The planner lists the hybrid and does not choose it, because a pipeline fits.

## Requests in flight, the pipeline the planner chose

`m5 0-10, air 10-18, gtx 18-28`, chosen from the registry in 6 to 13 s.

![Tokens per second against K](for_chen/k_curve.png)

The rate rises to K 3 or 4 and not after. The model says why: from K 4 the compute of one host (the M5, 44 ms per token) is the limit. So K above the number of hosts does not help beyond one step, and that step is inside the spread between runs (13.9 to 18.6 over eight runs at K 3). The planner is 8 to 31 percent above the measured median at every K. At K 6 the run needs 0.03 GB more than gtx's budget; those two runs had the budget raised.

## The same request in TP3 and in the pipeline, same time scale

![Request 10 in rung 6 and in the pipeline at K 3](for_chen/tl_req10_both.png)

Top: rung 6 (TP3), request 10, 96 tokens, 141.5 s. Bottom: the pipeline at K 3, the same request, 18.5 s, with two more requests in flight beside it. Both are whole and at the same 26.7 pixels per second. The full window of rung 6 is over the page's limit of 400,000 spans, so the picture shows one request of each run and not the whole runs. Blue is compute, orange is communication, hatched is waiting. In the top strip the devices wait most of the time; in the bottom strip they compute most of the time.

## What is open

- The planner's rate is too high by 4 to 39 percent in five runs of its own choice (measured 13.9 to 18.6 against 19.3). The profiles are measured back to back; in a run a device waits between turns and gtx is 20 percent slower.
- Five of eleven planner requests from the registry were refused because a host did not answer a probe in 4 s. On WSL the probe itself takes 3.5 to 4.2 s.
- The link between the two Macs has two states, 7.5 and 16 to 18 ms per exchange. AWDL was up; it was not held down tonight.
- The cable rung and the CUDA pair are not measured.

## Between homes (session 14 part 5, 2026-12-19)

Two homes, two routers, no VPN and no ssh between them. The tracker runs on the Air at Ohad's home; one port of that router is forwarded to it by hand. The M5 sat at Lior's home and was the requester. Lior's laptop (RTX 2000 Ada, WSL2) joined with one line and held no weights. The link between the homes: 14 ms round trip, 11 MB per second one way and 20 the other. 16 runs, all complete, all pass the token check. The M5 was on battery in every run. Full record: `VERIFY_INTERNET.md` section 11; rows in `experiments/RESULTS.md`.

| what | path of each pair | tokens per second | the nearest run inside one home |
|---|---|---|---|
| 1.5B, pipeline of two (M5, Air), relay only | M5 to Air: relay | 11.97, 12.68, 13.03 | 11.29, one run, same morning |
| 1.5B, the same, with the ladder | M5 to Air: direct (a port mapped on Lior's router by UPnP) | 12.61, 12.62, 12.82 | |
| 7B, pipeline of two (M5 20 layers, Air 8) | M5 to Air: direct | 5.35, 5.37, 5.40 | not run |
| 7B, TP2 (M5 and Air, shares 21 and 7) | M5 to Air: direct | 1.14, one run | 0.57, 0.67, 0.67 (rung 3 above) |
| 7B, pipeline of three (M5, Air, Lior's laptop), 3 requests in flight | M5 to laptop: LAN; M5 to Air: direct; Air to laptop: relay | 18.21, 18.61, 19.10 | 13.9 to 18.6 with gtx as the third host |

What this shows.

- **It runs between homes with one open port in one home.** Each pair of hosts finds its own path: the LAN inside a home, a port the router maps on request, or the relay on the tracker. The path of every pair is in the record of every run.
- **For a pipeline the link between the homes costs one round trip per token.** A decode step of the 7B pipeline of two is 179 ms, of which 160 ms is compute. The pipeline sends 7 to 14 kB per token, so the rate of the line does not matter; the delay does.
- **Relay and direct gave the same rate here** (12.56 against 12.68). The relay sits on the Air, which is one end of the link, so the bytes cross the internet once either way. A relay on a third machine was not measured.
- **The point for the T3 chart.** At 14 ms round trip, TP2 gives 1.14 tokens per second and the pipeline of two on the same pair gives 5.37. One all-reduce waited 7.9 ms, about half the round trip, because both ends send at once. Inside Ohad's home the same placement waited 17 to 20 ms per all-reduce. So this link between two homes was better for TP than the Wi-Fi of one home. One run, the M5 on battery, no floor measurement between the homes.
- **A volunteer with nothing.** Lior's laptop got 5.75 GB of weights from the requester over the LAN in 189 s before its first token. The next run started in 13 s.

What it does not show.

- The planner did not plan this. It left the laptop out (its probe limit is 3 s, the laptop answers in 4.1 s), and it places the requester in the tracker's home, which was wrong today. The pipeline of three is the choice of 2026-12-12 with the laptop in place of gtx, by hand.
- The comparison with the runs at home is loose: another day, the M5 on power there, and another third host.
- Security is still deferred (ADR-009). The tracker's port was open to the internet for the day.
