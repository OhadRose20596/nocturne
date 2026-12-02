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
Added 2026-12-02 after round 3 (48 runs, three per config). The tables are in `experiments/RESULTS.md`, section "Session 11: one measurement, three machines".
Best PP is `P3_s3`. Best TP is `T3_pair_async`. E1 ran on the 1.5B model (`VERIFY_part2.md` section 3).

1. **E1. Partly.**
   - Warm runs ship 0 bytes: holds, 3 of 3.
   - No clear change in tokens per second, ms per decode step, prefill ms per prompt token, device seconds per token: holds.
   - Ship time per rank at least shard bytes over the probe of its link: holds for gtx in 3 of 3 runs. Fails for the Air in 2 of 3. The Air received at 24.6, 29.0 and 35.6 MB/s; its probe in the same runs was 29.7, 22.8 and 28.7 MB/s.
   - All shards over the whole ship time at most the best probe: 23.4 against 29.7, 22.3 against 22.8, 29.3 against 28.7 MB/s. Fails in round 3 by 2 percent.
   - So the probe (8 MiB, about 0.3 s) is not an upper bound of the rate of a transfer that lasts a minute.
2. **E2. Holds.** `P3_off` compute share 28, 25, 32 percent (m5, gtx, air). `P3_s3` 68, 62, 73 percent, 2.3 to 2.5 times. Tokens per second 5.76 to 15.14, 2.6 times.
3. **E3. Holds, as a loss.** P6 is below P3 at all four option sets with ranges that do not overlap (4.46 against 5.76, 6.63 against 8.90, 10.37 against 15.14, 9.08 against 14.04).
4. **E4. Partly.**
   - Compute share under 20 percent: m5 14.9, gtx 19.6, air 12.4. gtx reached 20.4 in one run.
   - The rest mostly wait, and the two waits not separable: holds on all three devices.
   - Bytes per decode step: 2,459,750 against 14,400 for P3, 171 times. The prediction said about 100. The number added before round 1 said 171 and 2.46 MB.
   - Interleave 2 raises the compute share by less than 2 times: holds in the weak sense. It does not raise it at all (14.9, 18.9, 10.9 percent).
   - Async send helps gtx more than the Macs: cannot be decided from these runs. Tokens per second show no clear change, and the compute shares of that config are thread time.
5. **E5. Holds, with one exception.** H2 is between P3 and T3 in tokens per second (2.36), ms per decode step (381), bytes per step (532,240), device seconds per token (1.275) and the compute share of gtx and the Air. The compute share of the M5 is 12 percent, below both P3 (28) and T3 (15).
6. **E6. Partly.**
   - Best PP compute share above best TP on every device: holds (68, 62, 73 against 5, 6, 3 thread time; against 15, 20, 12 for `T3_off`, device time).
   - Best PP tokens per second above best TP: holds, 15.14 against 0.69.
   - S1 above both: fails for best PP. `S1_off` gives 8.01. It serves one request at a time and best PP has three in flight. It holds for the pipeline with the options off (5.76).
7. **Part 1b metrics. Holds.** Device seconds per token 0.204 against 4.333. Efficiency against one machine 0.63 against 0.03. Both below 1.

The numbers added before round 1.

- `P3_off` 4 to 6 tokens per second: 5.76, holds. Compute shares the same or higher than on 1.5B (21, 26, 32): 28, 25, 32.
- `T3_off` 0.7 to 1.0: 0.63 (0.51 to 0.72), below.
- `S1_off` 6 to 8: 8.01, at the edge.
- TP bytes per decode step about 2.46 MB and 171 times P3: holds.
