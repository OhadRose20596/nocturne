# Session 11 part 2: predictions

Written 2026-12-02 before round 1 of phase B. The text of predictions 1 to 7 is section 6 of `02_EXPERIMENTS.md`.
This file is edited only to add. The outcomes are added below each prediction after the runs, and the predictions are not changed.

What was known when this was written: the phase A check runs on the 1.5B model (`A5_*`), and nothing of the 7B model on this code.
Phase A numbers that the predictions lean on: link probe 11 to 31 MB/s per direction, round trip 5.5 to 9.5 ms, clock bound 2.9 ms (gtx) and 3.9 ms (air).

## Predictions

1. **E1.** Warm runs ship 0 bytes. Cold shipping sends to all ranks at once from the M5, so the probe of one link is an upper bound: the ship time per rank is at least its shard bytes divided by the probe MB/s of its link, and the sum of all shards divided by the whole ship time is at most the M5's best single link probe. Inference metrics: no clear change between cold and warm.
2. **E2.** `P3_off` gives each device a compute utilization near its stage time over the sum of stage times, about a third. `P3_s3` raises it by 2 to 3 times unless the network wait grows. System tokens per second rises by about the same factor.
3. **E3.** At the same option set, P6 shows no clear change against P3, or a loss: twice the hops per token over Wi-Fi.
4. **E4.** `T3_off` compute utilization under 20 percent on every device, the rest mostly wait (one segment where the split rule of part 1b says the two waits are not separable). Bytes per decode step about 100 times those of P3. Interleave 2 raises utilization by less than 2 times. Async send helps on gtx more than on the Macs.
5. **E5.** H2 is between P3 and T3 on every number.
6. **E6.** Best PP compute utilization above best TP on every device. Best PP system tokens per second above best TP. S1 above both in tokens per second, as one machine needs no network.
7. **Part 1b metrics.** Best PP has fewer device seconds per token than best TP, and a higher `efficiency_vs_single`. Both below 1 against S1.

## Numbers added before round 1 (Claude Code, from the phase A runs)

These make the predictions above checkable. They are guesses from the 1.5B check runs and from the 7B runs of session 8b.

- P3 on the 1.5B check run: compute share 21, 26 and 32 percent on the M5, gtx and the Air, 11.5 tokens per second. For 7B the compute per step is larger and the network time per step is the same, so the shares should be the same or higher.
- T3 on the 1.5B check run: compute share 11, 17 and 11 percent, 0.94 tokens per second, about 1.0 s per decode step, 1,058,920 bytes per decode step against 6,208 for P3 (171 times). For 7B the frames are 7168 bytes against 3072, so the ratio stays near 171 and the bytes per step are about 2.46 MB.
- Guess for 7B: `P3_off` 4 to 6 tokens per second, `T3_off` 0.7 to 1.0, `S1_off` 6 to 8.

## Outcomes

Added after the runs.
