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
