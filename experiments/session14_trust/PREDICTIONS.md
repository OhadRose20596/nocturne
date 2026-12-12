# Session 14, part 2: predictions

Written before the first run of each step and committed then (`02_VALIDATE.md` section 0, item 4). A prediction written after a run is marked and does not count.
Hosts on 2026-12-12: the M5 (coordinator), the Air, the Surface. gtx does not answer. Ohad's word of that evening: start without gtx, with the Air and the Surface. Every row that needs gtx or the pc waits.

## V1, written 2026-12-12 19:33, before B6 and B7 on these hosts

The heading first said 19:45, which was my guess of the time. The commit `60b8390` is from 19:33:47, and the first B6 run (the Air) ended at 19:35:42. Corrected after the run; nothing else in this section was changed.

### Step 2: the 7B bf16 profiles against session 12 phase A

Not a prediction. The profiles of the M5 and of the Air were measured earlier today (the fixed test), before this file existed. The expected spread is the one `02_VALIDATE.md` states: 8.4 percent on the M5, 4.9 percent on the Air.

### Step 3: B6, a slice of a layer against its share (7B bf16, 20 repeats, KV length 256)

The Air's device summary of today already holds a share factor. I did not read it before writing this.

| host | number | prediction | why |
|---|---|---|---|
| Air, mps | matrix products only, share 1 | 5.3 ms per layer (4.8 to 5.8) | its profile says 5.30 |
| Air, mps | factor, matrix products only | 1.00 to 1.10 at share 0.5, 1.05 to 1.30 at 0.33 | the M5 gave 1.03 and 1.11 |
| Air, mps | with the all-reduce work, share 1 | 6.3 to 7.8 ms per layer | a fixed part of 1.0 to 2.5 ms per layer; the Air's step cost is twice the M5's |
| Air, mps | factor with the all-reduce work | 1.15 to 1.45 at share 0.5, 1.35 to 1.95 at 0.33 | the M5 gave 1.23 and 1.51; a larger fixed part gives a larger factor |
| Surface, cpu (stands in for gtx, not asked by the file) | with the all-reduce work, share 1 | 24 to 45 ms per layer | 25.4 ms in its session 13 profile |
| Surface, cpu | factor with the all-reduce work | 0.95 to 1.15 at share 0.5 and at 0.33 | a cpu rank has no device sync and no copy to the host, and its time follows the bytes read |

### Step 4: B7, the floor of the all-reduces of one token (`arfloor`, hidden 3584, 57 exchanges per round, 50 rounds, home Wi-Fi)

| pair | number | prediction | why |
|---|---|---|---|
| M5 and Air | our transport, per exchange, median | 3 to 8 ms (a round of 57: 170 to 460 ms) | the wait per all-reduce in session 11 was 3.7 to 7.2 ms on pairs and triples with the Air; the idle round trip today is 8.8 ms |
| M5 and Surface | our transport, per exchange, median | 2.5 to 7 ms | idle round trip 6.1 ms |
| Air and Surface | our transport, per exchange, median | 3 to 8 ms | idle round trip 8.0 ms |
| every pair | 90th percentile of a round | at least 1.3 times its median | the tail of the Wi-Fi link in session 11 |
| every pair | gloo against our transport, per exchange | 0.8 to 2.5 times ours | on loopback gloo was 9.6 times ours, which is system calls and not a wire; on Wi-Fi the wire dominates both |
| every pair | the Q1 criterion | our transport is not more than 20 percent slower than gloo | same reason |
| pairs with the Air | AWDL on the Air down against up | the median moves by less than 20 percent, the 90th percentile drops by 20 percent or more with AWDL down | AWDL makes the radio leave the channel for short times, which hits the tail |

AWDL on the Air is up tonight and was down in sessions 11 and 12. It takes sudo on the Air to hold it down. Rows measured with AWDL up say so.

## V1, the gtx rows, written 2026-12-12 19:49, before any run on gtx

gtx came on at about 19:47 (Ohad). Its hashes agree with the other hosts and it is on `07dcb00`. Nothing was run on it before this section.
Known when writing: B6 on the Air and on the Surface is done (the Air inside every range; the Surface missed at share 0.33 with 1.36). No B7 number exists yet (the first try on the M5 and the Air broke when the Air fell asleep).

| host or pair | number | prediction | why |
|---|---|---|---|
| gtx, cuda | B6, matrix products only, share 1 | 4.0 to 4.9 ms per layer | 4.45 ms alone in session 12 |
| gtx, cuda | B6, factor, matrix products only | 1.00 to 1.15 at share 0.5, 1.05 to 1.35 at 0.33 | as the Macs |
| gtx, cuda | B6, with the all-reduce work, share 1 | 4.8 to 6.0 ms per layer | the copies around an all-reduce cost less on CUDA than on MPS in session 11 (0.2 against 0.7 ms to the host) |
| gtx, cuda | B6, factor with the all-reduce work | 1.08 to 1.30 at share 0.5, 1.15 to 1.60 at 0.33 | a smaller fixed part than on the Macs |
| gtx, cuda | the dtype of the layer | the tensors are bfloat16 on the device, nothing is converted | the engine sets no other compute dtype for cuda |
| gtx, cuda | one decode step of a 7B layer in float32 against bfloat16 | float32 takes 0.8 to 1.6 times the bfloat16 time | one token is bound by reading the weights; float32 reads twice the bytes, bf16 pays for arithmetic the card has no fast path for |
| gtx, cuda | prefill of 64 tokens of a 7B layer in float32 against bfloat16 | bfloat16 is 2 to 20 times slower | prefill is bound by arithmetic, and a Pascal card has no fast half precision |
| M5 and gtx | B7, our transport, per exchange, median | 2.5 to 7 ms | idle round trip 6.0 ms in session 12 |
| Air and gtx | B7, our transport, per exchange, median | 3 to 8 ms | idle round trip 6.2 ms in session 12 |
| pairs with gtx | gloo against ours | 0.8 to 2.5 times ours | as the other pairs |
