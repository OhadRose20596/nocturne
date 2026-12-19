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

## Work against latency (session 14 part 6, 2026-12-19, at Lior's home, and between the homes in the afternoon)

The question: data centres prefer TP, yet in our runs every device spends more compute seconds per token in TP than in PP. Is the measurement wrong, or does the extra come from our setting?

**The frame.**

- Work is device seconds per token, summed over the devices. One machine needs W. Splitting does not remove work, so TP and PP both need about W at best. TP is not expected to need less.
- Latency is the wall time per token of one request. In PP at one request in flight the devices take turns: about W plus the hops. In TP the devices work at once: about W / N plus the all-reduces, 57 per token.
- A data centre uses TP inside a node because the same work finishes N times sooner and each device holds 1 / N of the weights. Its all-reduce of one hidden state takes 2 to 11 µs (sources in `docs/LEARNING_RESOURCES.md`).

**The answer in five sentences.**

1. TP needs more device seconds here because a device computes 57 small pieces per token with a wait of 4 to 20 ms between them, and after a wait of 1 to 10 ms its GPU has dropped its clock, so the next piece takes 3 to 5 times longer.
2. This is measured with no network at all: on the M5 the clock falls from 1620 to 338 MHz, on Lior's RTX 2000 Ada from about 2000 to 210 MHz, and a piece that takes 1.3 ms back to back takes 4 ms after a wait.
3. It is our setting and not TP: with no wait (TP2 on one M5) the work is 1.09 W, and when both devices were kept awake in real TP2 runs (the laptop's GPU clock locked, a warmer process beside the engine on the M5) the device seconds per token fell by half, from 323 to 152 ms.
4. On a fast link the extra goes away, because the wait is shorter than the time the clock takes to drop; the model puts the point where TP2 beats one machine at 0.33 ms per exchange for our engine and at 0.70 ms with the devices kept awake.
5. A data centre sits a hundred times below that point, so there TP gives the same work in about half the time on two devices; on home Wi-Fi the link alone is more than half of the step, so the pipeline stays the right split for us.

**The table.** W1, 320 tokens, medians. Latency per token is the time of the requests divided by their tokens, as one request sees it. Device seconds per token is the compute of all devices in the inference window divided by the tokens. A piece is a stretch of compute between two messages.

Qwen2.5 7B bf16, against one rank on the M5:

| configuration | runs | pieces per device per token | latency per token, ms | against one machine | device seconds per token, ms | against one machine |
|---|---|---|---|---|---|---|
| one machine (M5), part 2 | 3 | 1 | 126.8 | 1.00 | 126.8 | 1.00 |
| one machine (M5), today | 3 | 1 | 124.9 | 0.99 | 124.9 | 0.99 |
| PP3, 1 request in flight, home Wi-Fi (part 2) | 2 | 1 | 170.3 | 1.34 | 150.3 | 1.19 |
| PP3, 3 requests in flight, home Wi-Fi (part 2) | 3 | 1 | 201.2 | 1.59 | 136.9 | 1.08 |
| PP2, 1 request in flight, between homes (part 5) | 3 | 1 | 186.2 | 1.47 | 166.4 | 1.31 |
| TP2 on one M5, loopback (rung 1) | 3 | 57 | 165.8 | 1.31 | 138.7 | 1.09 |
| TP2, M5 and gtx, home Wi-Fi, 4.7 ms per exchange (rung 5) | 2 | 57 | 554.9 | 4.38 | 348.9 | 2.75 |
| TP2, M5 and Air, home Wi-Fi, 17 ms per exchange (rung 3) | 3 | 57 | 1487.2 | 11.73 | 563.1 | 4.44 |
| TP2, M5 and Air, between homes (part 5) | 1 | 57 | 873.5 | 6.89 | 447.6 | 3.53 |

Qwen2.5 1.5B bf16, today, the M5 and Lior's laptop (RTX 2000 Ada) on his Wi-Fi, 4.2 ms per exchange, against one rank on the M5:

| configuration | runs | pieces per device per token | latency per token, ms | against one machine | device seconds per token, ms | against one machine |
|---|---|---|---|---|---|---|
| one machine (M5) | 3 | 1 | 37.3 | 1.00 | 37.3 | 1.00 |
| one machine (the laptop) | 3 | 1 | 29.7 | 0.80 | 29.6 | 0.79 |
| TP2 on one M5, loopback (part 1) | 3 | 57 | 70.8 | 1.90 | 46.0 | 1.23 |
| TP2, M5 and the laptop, equal shares | 3 | 57 | 462.0 | 12.39 | 241.4 | 6.47 |
| the same, the laptop's GPU clock locked at its top | 1 | 57 | 325.6 | 8.73 | 149.0 | 3.99 |

- With three requests in flight the pipeline needs 1.08 W of work and gives 14.6 tokens per second. That is the row that wins on work.
- TP on one machine is close to W (1.09). TP over Wi-Fi needs 2.75 to 6.5 W. The extra grows with the wait, not with TP.
- One run with the clock locked: the laptop's compute went from 151 to 51 ms per token, the step from 430 to 303 ms, the tokens identical. The M5's compute stayed at 93 ms, because nothing kept the M5 awake in that run.

The same pair in the afternoon, with the M5 back at Ohad's home: every message goes through the relay at Ohad's home and the internet, and one all-reduce waits 24 to 29 ms. Four states, no engine change. The laptop is kept awake by a locked GPU clock, the M5 by a separate process that issues tiny kernels all the time (0.24 of one CPU core):

| configuration | runs | pieces per device per token | latency per token, ms | against one machine | device seconds per token, ms | against one machine |
|---|---|---|---|---|---|---|
| TP2, plain | 2 | 57 | 1840.1 | 49.3 | 323.2 | 8.66 |
| TP2, the M5 kept awake | 1 | 57 | 1828.6 | 49.0 | 255.8 | 6.86 |
| TP2, the laptop kept awake | 2 | 57 | 1780.9 | 47.8 | 234.4 | 6.28 |
| TP2, both kept awake | 2 | 57 | 1616.1 | 43.3 | 152.1 | 4.08 |

- Each device answers to its own fix. Per decode step the M5 computes 34 to 38 ms with the warmer and 75 to 129 ms without it (27 ms is the same work back to back). The laptop computes 109 to 122 ms with the lock and 214 to 217 ms without it.
- Both together halve the work, and the latency moves by 12 percent only: on this link a step is 1.6 to 1.8 s and the devices compute 0.15 to 0.35 s of it.
- The laptop stays at 3.6 to 4 times its back to back time even with the clock locked. The rest is on its host side (the time to issue the kernels after a wait), and nothing we ran removes that part.
- All eight runs give identical tokens.

**The wait test (no network).** One slice of one layer, 500 pieces, a wait between pieces. Factor of the median piece against back to back:

| device | slice | back to back | wait 1 ms | 5 ms | 20 ms | with tiny kernels during the wait |
|---|---|---|---|---|---|---|
| M5 | 7B | 1.30 ms | 2.9 | 3.1 | 3.3 | 1.0 |
| M5 | 1.5B | 0.47 ms | 3.1 | 4.5 | 5.0 | 1.1 |
| RTX 2000 Ada (laptop) | 7B | 1.1 ms | 1.1 | 1.5 | 4.5 | 1.3 |
| RTX 2050 (second laptop) | 7B | 2.4 ms | 1.04 | 1.2 | 1.8 | 1.1 |
| RTX 2000 Ada, clock locked | 7B | 1.1 ms | 1.0 | 1.3 | 1.6 | |

A host thread that spins in place of sleeping removes the slowdown on the M5 only up to a wait of 1 ms, and not at all on the NVIDIA laptops. So the first cause is the GPU clock. On the M5 a separate process that issues tiny kernels holds the clock up for another process: 4.3 times becomes 1.1.

**The chart.** `tp_close/s4/t3_chart.png`: the decode step against the time of one exchange, log scale, one panel per model.

![decode step against the latency of the link](tp_close/s4/t3_chart.png)

| at one exchange of | one machine | PP2, 1 in flight | TP2, our engine | TP2, devices kept awake | TP2, data centre engine |
|---|---|---|---|---|---|
| 0.005 ms (NVLink class) | 124 ms | 126 | 92 | 85 | 62 |
| 0.05 ms (loopback) | 124 | 126 | 100 | 88 | 65 |
| 0.2 ms (Thunderbolt) | 124 | 127 | 110 | 96 | 74 |
| 4.7 ms (Wi-Fi) | 124 | 136 | 502 | 352 | 330 |
| 18 ms (Wi-Fi) | 124 | 162 | 1278 | 1111 | 1088 |

- Measured inputs: the step of one machine (124 ms), 57 all-reduces per token, the back to back piece (1.30 ms), the slowdown curve of the wait test, the fixed work around an all-reduce (0.18 ms, from rung 1), every point.
- Assumed: two equal devices of the M5's class; the wait before a piece equals the time of one exchange; a data centre engine does the work W with no host copy and no gap; PP2 pays two hops and 2 ms per token.
- The model against the runs: rung 5 within 1 percent (502 against 502 ms). The afternoon runs at 26 ms per exchange: both kept awake 1570 ms against 1522 on the kept awake line, plain 1798 against 1627. Rung 3 and the run between homes are 15 to 18 percent above the line; their second device is the Air, which is slower than the M5. Today's 1.5B run is 18 percent above its line; the laptop's pieces slowed more in the run than in the wait test.
- For the 1.5B model our engine never beats one machine, on any link: 57 pieces of 0.47 ms and the fixed work already cost more than the 37 ms of one machine. A half slice of a small layer costs more than half a layer.
- The crossing was not seen on real hardware. No cable and no second GPU in one machine were at hand.

**What is not shown.**

- The pair of two CUDA laptops (rung 4) gave no tokens. The second laptop has no shell access and cannot be dialed, and the coordinator must sit on a host the operator reaches. In the afternoon the pair was tried behind one layer on the M5: the two laptops connected on Lior's LAN, the weights arrived, and then the GPU of the second laptop failed inside WSL after that laptop had slept.
- TP2 with both devices kept awake was not run on Lior's Wi-Fi alone: the home's power fell at about 12:25 and its Wi-Fi did not hold after that. The locked clock result on that link is one run. The four states exist only on the longer link between the homes.
- TP2 of the 7B model on this pair was not run.
- Why the host on the NVIDIA laptops takes longer to issue kernels after a wait, even with the clock locked (0.5 against 1.1 ms), is not found.
