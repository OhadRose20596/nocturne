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

## V3, written 2026-12-12 20:15, before the first run of the ladder

Known when writing. The floors of tonight with our transport, per exchange: M5 and gtx 4.8 ms, Air and gtx 4.7 ms, M5 and Air 16.6, 7.6 and 18.1 ms in three takes (it moves by itself). AWDL is up on both Macs: the hold-down loop is not running on the Air (it was down on the Air in sessions 11 and 12). B6 of tonight: the Air 4.72 ms per layer at share 0.5, gtx 2.73. Part 1 on the M5 loopback: one rank 7.76 tokens per second (step 126 ms), TP2 5.98 with the recorder and 6.40 without (step 163 ms). Session 11, TP3 over Wi-Fi: step 1244 to 1254 ms, 0.67 to 0.72 tokens per second.
The simple model of a decode step: the compute on the critical path plus 57 times the floor of one exchange.
Rung 2 (cable) and rung 4 (the pc) are not run: no cable, no pc. Rung 0 on gtx: I expect the planner to refuse it, since 7B bf16 plans at 15.6 GB and the card has 8 GB.
Flags of every run: `--timeline --link-probe --warmup 1 --workload experiments/session11_measure/workload_w1.json`, one request in flight, `--reference` the one rank run `S1_off_r1` of session 11. Three runs per rung with the recorder, one without.

| rung | config | decode step, ms | tokens per second (whole workload) | time per all-reduce, ms | share of the step that is the floor |
|---|---|---|---|---|---|
| 3 | TP2 M5 and Air, shares 14 and 14 | 600 to 1300, my guess 1100 | 0.64 to 1.45 | 10.5 to 23 | 65 to 85 percent |
| 5 | TP2 M5 and gtx, shares 17 and 11 | 370 to 520 | 1.55 to 2.4 | 6.5 to 9 | 50 to 70 percent |
| 6 | TP3 M5, gtx, Air, shares 10, 11, 7 (the session 11 file) | 1100 to 1700 | 0.5 to 0.75 | 19 to 30 | 70 to 90 percent |
| 1 | TP2 on the M5, loopback | 150 to 176 | 5.7 to 6.3 with the recorder, 6.1 to 6.7 without | 2.6 to 3.1 | under 3 percent |
| 0 | one rank on the M5 | 120 to 132 | 7.5 to 8.0 | none | none |

Other predictions:

- Every run passes the token check against the one rank reference.
- Every TP rung has 57 all-reduces per decode token, in a group of two and in a group of three, and 0.82 MB per decode step in a group of two.
- The measured decode step of rungs 3, 5 and 6 is within 25 percent of the simple model, with the floor measured beside the rung. For rung 6 the floor is that of the slowest pair.
- The compute on the critical path per step over Wi-Fi is 1.3 to 2.2 times the back to back number of B6 (the idle gap of session 12).
- The recorder: between machines the run without it is inside the spread of the three runs with it (on loopback it costs 6 percent on TP2).
- Q1: rung 1 runs at 0.74 to 0.80 of rung 0. The count and the bytes match. The gloo criterion cannot be checked between the Macs: the gloo half hangs there (found tonight, before this section).
- Q2: the time per all-reduce of rung 5 (mixed) is lower than that of rung 3 (two Macs), because the mixed pair has the faster link tonight. So mixing CUDA and MPS does not show as a cost.
- Q4: TP is network bound on every Wi-Fi rung: the floor is more than half of the step.

### Rung 3, changed at 20:20, before any rung 3 run computed a token

The equal shares failed at shipping: the Air's disk has 5.6 GB free and its half needs 7.6 GB of new slices (`PRE_r3_tp2_m5_air`, `V3_r3_tp2_m5_air_tl_r1` and `_tl_r2`, all ended before the ranks were ready). So the disk forces the shares: the M5 holds 21 of 28 and the Air 7 of 28, which is the slice the Air already holds from session 11. Run ids `V3_r3_tp2_m5_air_21_7_*`.
The prediction of the row stays: decode step 600 to 1300 ms, 0.64 to 1.45 tokens per second. The rank on the critical path is now the M5 (three quarters of every layer, about 116 ms per step back to back) and not the Air.

## V2, V4 and V5, written 2026-12-12 20:46, before any planner run or run of these steps

Known when writing: two runs of rung 3 of the ladder are done (0.57 tokens per second, slower than predicted). No planner command has run tonight. gtx is in the registry as a host that only joined, with no profile. The planner command is that of session 12: hosts `m5,air,gtx`, model `qwen2.5-7b-bf16`, budgets m5 7.0, gtx 6.5, air 6.0 GB, the workload W1.

### V2

| step | number | prediction | why |
|---|---|---|---|
| 1 | the choice from the registry and with `--fresh` | the same form (a pipeline over the three hosts) and the same order of hosts; cuts within 2 layers | the profiles moved by under 2 percent since session 12; the links moved more, and a pipeline feels them little |
| 1 | workload rate of the chosen row, registry against `--fresh` | within 10 percent | same reason |
| 1 | wall time of the first plan from the registry | 30 to 150 s | gtx has no profile, so the planner measures the 7B bf16 shape on it now |
| 1 | wall time of the next plan from the registry | 3 to 20 s | the checks: one round trip per pair and one probe per host over ssh |
| 1 | wall time with `--fresh` | 60 to 300 s, at least 5 times the second registry plan | a profile on three hosts and three link probes |
| 2 | predicted against measured workload rate of the one `--auto` run | measured 12 to 19 tokens per second; error 21 percent or less | session 12: 17.5 measured against 15.9 predicted |
| 3 | the estimate for the Air with its 7B bf16 profile removed from a copy of the registry | estimated decode within 25 percent of the measured 5.30 ms per layer; the choice does not change | the estimate scales the device summary of the same family |
| 4 | request to first token, registry against `--fresh` | `--fresh` is later by its own planning time, 60 to 300 s | nothing else differs |

### V4 (no cable, so step 2: the hybrid with the TP group on the pair with the best link)

| number | prediction | why |
|---|---|---|
| the pair | a pair with gtx (4.7 to 4.8 ms per exchange tonight against 8 to 18 ms for the two Macs) | section 23.5 of VERIFY |
| the hybrid, K 1 | 1.8 to 2.8 tokens per second | sessions 11 and 12: 2.2 to 2.7 for the two hybrids of this kind |
| the pipeline of three against the hybrid at the same K | the pipeline is 2 to 4 times faster at K 1 | 5.7 against 2.2 in session 12 |
| the planner | lists the hybrid and does not choose it: a pipeline fits | its rule |

### V5 (the planner's pipeline, K 1 to 6)

| K | prediction, tokens per second | why |
|---|---|---|
| 1 | 5.0 to 6.3 | session 12: 5.7 |
| 2 | 8.5 to 12.5 | |
| 3 | 13 to 19 | session 12: 15.2 to 18.8 |
| 4, 5, 6 | each within 10 percent of K 3, no gain | three stages hold three requests; the planner's R(K) is flat from K 3, limited by the compute per token of the slowest stage |

### V5, K 6: a note written 2026-12-12 23:51 (commit `187c811` at 23:51:26, the same second the series script started, so before any token; I first wrote 23:53 by guess), before any K 6 token

Both K 6 runs of the series were refused at the start: on the chosen layout K 6 plans 6.528 GB on gtx against its budget of 6.5 GB (the KV cache of six slots). The planner itself, asked for K 6, moves to another layout (`m5 0-10, gtx 10-22, air 22-28`), whose slice is not in the Air's cache; the Air has 5 GB of free disk. So K 6 runs on the same layout with the budget of gtx raised to 6.6 GB for these runs only (`placements/V5_pp3_choice_gtx66.yaml`, runs `V5_k6_b66_r1`, `_r2`). This is outside the budget the planner was given, and is said so wherever the K 6 point appears. The prediction for K 6 stays: within 10 percent of K 3.

Known when writing: K 1 to 5 are done (K 2 320 tokens in 35.6 and 45.6 s, K 3 in 21.1 to 21.9 s, K 4 in 16.3 and 18.5 s, K 5 in 16.9 and 20.0 s).

## Block I: between two homes (part 5, the away run). The Air is the tracker at Ohad's home, the M5 is the requester at Lior's home

### Links and C1 (relay only, 1.5B bf16, PP 2, the M5 and the Air), written 2026-12-19 09:55, before the link probe and before any run from Lior's home

Known when writing: from Lior's home the tracker answers, the M5 is the operator through the public address, and the Air answered a `status` and a `preflight` order. Six small HTTP requests to the tracker took 13 to 16 ms to connect (the first 59 ms). Nothing else was measured between the homes. The rehearsal on the home LAN this morning (`AW_lan_pp2_15b_relay_r1`, both links through the relay): 11.29 tokens per second, 82 ms per decode step, of which 71 ms compute (29 on the M5, 42 on the Air); the relay probe gave 8 ms round trip and 32 and 23 MB per second. The M5 is on battery now (79 percent). Lior's machine has not joined yet.

| number | prediction | why |
|---|---|---|
| round trip M5 to Air through the relay, median | 15 to 35 ms | the connect time is about 14 ms; the relay and the Wi-Fi of both homes add |
| rate out (M5 to Air), 8 MiB | 1 to 12 MB per second | the uplink of Lior's line, unknown |
| rate back (Air to M5), 8 MiB | 0.3 to 6 MB per second | the uplink of Ohad's line, unknown; home uplinks are the narrow side |
| path of both links | relay, taken before the first request | `--paths relay` |
| the relay is local to one end | yes, the Air's end | the tracker is on the Air |
| bytes shipped | 0 | the Air holds layers 14 to 28 of 1.5B since this morning |
| output | identical to the reference, 8 of 8 | a path changes no value |
| frames per decode step | 2, about 3.1 kB per step | same placement as the rehearsal |
| workload rate, each of three runs | 8.5 to 10.8 tokens per second | 71 ms compute per step plus one round trip of 15 to 35 ms in place of the 10 ms of the LAN |
| spread of the three runs | within 10 percent of their mean | an internet path at midday; no other load known |
| what would surprise | under 7 tokens per second, or a run that does not end | it would mean the relay path stalls or the round trip is far above the connect time |

### C2 (the full ladder: 1.5B bf16 PP 2, then 7B bf16 PP 2, the M5 and the Air), written 2026-12-19 09:59, after C1 and before any run of C2 and before Lior's router was asked anything

Known when writing: C1 gave 12.68, 11.97 and 13.03 tokens per second, above my range of 8.5 to 10.8. The round trip was 14 ms, at the low edge of my range, and the compute per step was 60 ms against the 71 ms of the rehearsal at home (the M5 22 to 29 ms, the Air 37.5 ms). The run probe gave 7 to 12 MB per second out and 20 to 23 MB per second back, the back rate far above my range. Whether Lior's router answers UPnP or NAT-PMP is not known; the M5's address here is in 10.100.102.0/24. Ohad's router answers neither, so the Air's port cannot be mapped. The split of 7B (M5 layers 0 to 20, the Air 20 to 28 with the output layer) was never run, at home or here.

| number | prediction | why |
|---|---|---|
| Lior's router maps a run port for the M5 | yes, 60 percent | home routers of this address range ship with UPnP on; not checked |
| path of both links if it maps | mapped, dialed by the Air to the M5's port on Lior's router | the M5's end can be mapped, the Air's cannot |
| path of both links if it does not | relay, after lan, mapped and reverse fail | no end can listen for the other |
| the cleanup verdict of each run with a mapping | clean | the mapper removes what it made; the table during the run is the control |
| 1.5B workload rate on the ladder | 11.5 to 13.5 tokens per second, within 5 percent of the mean of C1 on either path | the relay sits on the Air, so the relayed path is the same internet hop plus a loopback hop |
| seconds from the start of connect to the final path | under 15 s, and before the first request | the steps that fail time out in seconds |
| 7B: seconds before the first line | 60 to 210 s | the Air checks 4.8 GB of cached slices |
| 7B: bytes shipped | 0 | the Air holds layers 6 to 28 |
| 7B workload rate | 6.0 to 9.5 tokens per second | 20 layers on the M5 and 8 layers and the output layer on the Air, about 100 to 125 ms compute per step, plus 15 ms of round trip |
| 7B output | the criterion against the bf16 reference is met | a path and a split change no value beyond the dtype's own noise |
| what would surprise | a mapped path slower than the relay by over 10 percent; a mapping left in the router's table | |

### C2, a note written 10:04, before any run with a mapping

The three runs `AW_net_pp2_15b_ladder_r1` to `r3` (12.39, 12.26, 13.01 tokens per second) ran the ladder without UPnP on the M5's side: the engine Python of the M5 had no `miniupnpc` module, so Lior's router was asked by NAT-PMP only and did not answer. Both links stayed on the relay. I installed `miniupnpc` 2.3.5 (the version of the repo's `.venv`) into the engine Python at 10:03. Read by UPnP, Lior's router answers and its table is empty. The three runs are repeated as `AW_net_pp2_15b_ladder_upnp_r1` to `r3`. The predictions of the block above stand unchanged: mapped and dialed by the Air, 11.5 to 13.5 tokens per second, within 5 percent of C1, the cleanup verdict clean.

### C4 (one TP 2 run of 7B bf16, the M5 and the Air, shares 21 and 7 of 28, across the internet), written 2026-12-19 10:11, after C2 and before the run

Known when writing: C2 on 1.5B with a mapping gave 12.62, 12.61, 12.82 tokens per second (link `d0.1` mapped, link `c1` reverse; I predicted mapped for both). C2 on 7B gave 5.37, 5.40, 5.35, under my range of 6.0 to 9.5: the compute per step was 160 ms (the M5 92 to 95 ms for 20 layers, the Air 68 ms), not the 100 to 125 ms I assumed, and the setup took 12 to 20 s, not 60 to 210 s. The round trip stays at 12 to 14 ms in every probe but one (20.8 ms in the run that overlapped the join of Lior's machine). The router's table at Lior's is empty after every run. The same placement on the home Wi-Fi (session 14 part 2, V3 rung 3): 0.57, 0.67 and 0.67 tokens per second, 1425 to 1676 ms per step, 116 frames per step, of which about 360 ms compute on the M5 and 965 to 1154 ms waiting in the all-reduces; the probe there gave 8 ms on the control channel and 20 to 23 ms on the group channel. The M5 is on battery (77 percent).

| number | prediction | why |
|---|---|---|
| path of the links of the group | direct (mapped or reverse), none on the relay | as in C2 |
| frames per decode step | 116 | same placement |
| workload rate | 0.52 to 0.75 tokens per second | 58 exchanges per step at 16 to 24 ms each (a round trip of 14 ms plus the two Wi-Fi ends) and about 360 ms compute: 1290 to 1770 ms per step |
| against the home Wi-Fi | within 20 percent of 0.67, on either side | the round trip between the homes (14 ms) is inside the range of the home Wi-Fi's own exchange time (8 to 23 ms) |
| against PP 2 of the same model on the same pair and path | 7 to 10 times slower than the 5.4 of C2 | 116 frames per step against 2 |
| wall time of the 320 tokens | 430 to 620 s | |
| output | the criterion against the bf16 reference is met | |
| what would surprise | under 0.4 tokens per second, or a stall of a link in the middle | 6,000 exchanges per 100 tokens is a long time for one home line to stay even |

### C3 (three hosts, two homes: the M5 and Lior's machine in one home, the Air in the other; 7B bf16), written 2026-12-19 10:18, after C4 and before the planner, any probe with `lior` and any run

Known when writing: C4 gave 1.14 tokens per second, above my range of 0.52 to 0.75 and 1.7 times the home Wi-Fi. A step took 796 ms, of which 452 ms in the all-reduces: 7.8 ms per exchange, about half the round trip of 14 ms. So an exchange costs one way, not a round trip, and the path between the homes is better for the all-reduce than the Wi-Fi of one home (17 ms per exchange). One run. `lior` joined at about 10:07: an RTX 2000 Ada laptop GPU (8.6 GB), WSL2, torch 2.14.1 with CUDA, the three code hashes equal, on power since. It has no profile and no weights. The planner command is that of session 14 part 2 with `lior` in place of `gtx`: hosts `m5,air,lior`, budgets m5 7.0, lior 6.5, air 6.0 GB, K 3, with `--tracker`. The registry it reads is the M5's own. From reading the code: the planner places a host of `peers.yaml` in the tracker's home, which was true while the operator sat on the tracker host and is not true today.

| number | prediction | why |
|---|---|---|
| the planner ends with a layout | yes, 50 percent; else it stops on `lior` (no profile, and no order that measures one from here) or on a host that is not in its registry | never rehearsed in this layout |
| the homes in the plan table | wrong: the M5 with the Air, `lior` alone | the rule in `regplan.homes` |
| the layout, if it plans | a pipeline over the three hosts, the M5 first | the smallest group that holds the model under these budgets has three hosts |
| the Air's stage | inside layers 6 to 28, so nothing ships to the Air | by the same costs as on 2026-12-12 (10 to 18) |
| path m5 to lior in the run | lan | the run's ladder reads the address the tracker saw, the same for both |
| path m5 to air in the run | reverse or mapped | as in C2 and C4 |
| path air to lior in the run | relay on the Air's host, 60 percent; mapped by Lior's router through WSL2, 40 percent | the Air cannot be mapped; whether UPnP discovery leaves WSL2 is not known |
| the router's table at Lior's after each run | empty | |
| weights shipped to lior | 4.5 to 6.5 GB, over the LAN, in 2 to 10 minutes | 10 layers and the output layer of 7B bf16 over Wi-Fi |
| workload rate at K 3 | 9 to 14 tokens per second | at home with gtx: about 15 at K 3; here the slowest stage is the Air's 8 layers (about 60 to 68 ms per step) and two of the three hops cross the internet |
| workload rate at K 1, if that is what runs | 5.0 to 6.5 tokens per second | 47 ms on the M5, about 60 on the Air, 25 to 40 on lior, 17 ms of hops |
| output | the criterion against the bf16 reference is met | the first run with a CUDA stage and two Metal stages across two homes; bf16 on all |
| what would surprise | a path through the relay for m5 to lior (every byte would cross Ohad's line twice); a rate under 5 at K 3 | |

### C3, a note written 10:19, before any run of C3

The planner ran once (`away/plan_c3.out`, 6.2 s, exit code 3). It left `lior` out: the light probe through the agent did not end inside its limit of 3 s (it takes 4.1 s on that machine, measured right after). With two hosts and these budgets nothing fits. Its table names the pair m5 and air as a LAN link, which is the wrong home, as predicted. So the placement is by hand: the choice of 2026-12-12 with `lior` in place of `gtx` (`placements/AW_pp3_7b_m5_air_lior.yaml`), three runs at K 3, the K recommended on 2026-12-12. This is not a planner's choice of today. The predictions of the block above for the paths, the shipping and the rate at K 3 stand unchanged.

## Block T: the TP question at Lior's home (part 6, `06_TP_CLOSE.md`)

### S1 (T1: a wait between two pieces, on one device, no network), written 2026-12-19 11:25, before any series

Known when writing. `VERIFY.md` 24.4: per all-reduce against back to back, the M5 2.8 to 3.1 times with waits of 13 to 20 ms, 2.0 times at 3.8 ms, 1.3 times at 0.16 ms; gtx 2.8 to 4.1 times; one `nvidia-smi` reading of 683 of 1911 MHz during a TP run. `lior` idle today: state P4, 1455 MHz. **A smoke test of the tool already ran on the M5** (1.5B slice, 60 pieces, two gaps, two modes), so the M5 rows below are not blind: `block` at 5 ms (it waited 6.3 ms) gave a piece of 1.42 ms against 0.46 back to back (3.1 times; issue 0.57 against 0.09, sync 0.83 against 0.36), and `gpu_warm` at 5 ms gave 0.54 against 0.54. `cpu_spin` was not run anywhere. Nothing ran on `lior` or `lior2`.

A piece is the compute between two all-reduces: half a layer at share 0.5. The factor is the median piece time against gap 0 in the same mode.

| device | number | prediction | why |
|---|---|---|---|
| M5 (mps) | `block`, factor at 1, 5, 20 ms | 1.3 to 2.0, 2.5 to 3.5, 2.5 to 4.5 | the smoke test and 24.4 |
| M5 | `cpu_spin`, factor at 5 and 20 ms | 1.5 to 2.5: the issue part back to 1.0 to 1.3, the sync part still 1.5 to 2.5 | a host that polls stays on a fast core; the GPU still idles |
| M5 | `gpu_warm`, every gap | 1.2 or less | the smoke test |
| M5 | which side | both; the device part is the larger in milliseconds | sync rose by 0.47 ms and issue by 0.47 ms in the smoke test, so this row is close to a coin flip |
| lior (RTX 2000 Ada), lior2 (RTX 2050), cuda in WSL2 | `block`, factor at 1, 5, 20 ms | 1.0 to 1.5, 1.3 to 3, 1.5 to 4 | laptop GPUs step their clocks down when idle; gtx showed 2.8 to 4.1 inside runs |
| the same | `cpu_spin`, factor at 20 ms | 1.3 to 3.5, so not removed | the cause is the GPU clock |
| the same | `gpu_warm`, every gap | 1.3 or less | the device never idles |
| the same | `clocks.sm` in `block` at 5 ms and more against gap 0 | lower by 20 percent or more; in `gpu_warm` within 10 percent of gap 0 | the reading of part 2 |
| all three | the slowdown exists with no network at all | yes | the wait is all it needs |
| 7B slice against 1.5B slice | the same factors within 30 percent; the 7B piece is 2 to 4 times longer in milliseconds | the cause is the gap, not the size |
| what would surprise | a CUDA laptop with no slowdown in `block`; `gpu_warm` that does not remove it; `cpu_spin` that removes all of it on CUDA | |

### S2 (the all-reduce floor of every pair in this home), written 2026-12-19 11:47, before any `arfloor` run here

Known when writing. At Ohad's home (`VERIFY.md` 23.5): 4.7 to 4.8 ms per exchange between a Mac and gtx, 7.6 to 18 ms between the two Macs. Loopback on the M5: 0.052 ms. Today the link probe of the three C3 runs read a round trip of 5.1 to 5.3 ms between the M5 and `lior` on this LAN, and 26 MB/s. In C4 an all-reduce waited 7.9 ms at a round trip of 14 ms between the homes. All three machines here are Wi-Fi stations of one access point (M5: 802.11ac, channel 52, 650 Mbit/s; `lior`: 866.7 Mbit/s). `lior2` runs WSL2 in NAT mode, so it can dial out and cannot be dialed. No cable is connected. No `arfloor` ran here.

One exchange: both sides send one hidden state in bf16 and read the other's. 57 exchanges per round, 50 rounds, our transport, no gloo.

| pair | number | prediction | why |
|---|---|---|---|
| M5 and lior | per exchange, hidden 3584 | 3 to 5.5 ms; a round of 57: 170 to 310 ms | a bit under the round trip of 5.1 ms, as at home with gtx |
| M5 and lior2 | per exchange | 3.5 to 9 ms | the same air, one NAT hop more inside lior2 |
| lior and lior2 | per exchange | 3.5 to 9 ms | two stations of one access point, the NAT hop |
| every pair | hidden 1536 against 3584 | the same within 15 percent | 3 packets against 5, the time is the air, not the bytes |
| every pair | 90th percentile of a round against the median | 1.05 to 1.4 | home Wi-Fi was 1.02 to 1.30 inside one state |
| M5 and Air between the homes | | not measured: `arfloor` dials a plain TCP port on the far side, the Air is reached only through the tracker, and the agent's order list has no `arfloor` order. Adding one is a hashed change. C4 stands in: 7.9 ms per all-reduce | |
| what would surprise | a pair under 1.5 ms on Wi-Fi; two states minutes apart as on the Mac pair at home; lior2 not reachable in either direction | | |

### S3 (TP against one machine on the shortest link here), written 2026-12-19 11:57, before any run of S3

**The pair is the M5 and `lior`, not the two CUDA laptops.** Rung 4 (`lior` with `lior2`) cannot be run today without a hashed change or a step nobody tested. The coordinator is rank 0 of the first stage and must be on a host the operator reaches over a shell. `lior2` has no ssh and its WSL is in NAT mode. So the coordinator would be `lior` over ssh, with `lior2` behind its agent, and the control link from `lior` to `lior2` would need the `reverse` step (a router mapping) or the relay on the Air across the internet. One rank on `lior2` alone cannot run at all: an agent host cannot be the coordinator. The M5 and `lior` is the pair with the measured floor (below), it has a Mac GPU and a CUDA GPU, and both ways to keep a device awake can be tried on it.

**How the runs go.** As at home in part 2 (rungs 3 and 5): the M5 is the operator, `lior` is reached over ssh on this LAN, no tracker, no router mapping. `lior` runs from its old checkout brought to the pushed commit, with the same torch (2.14.1) and the same engine hash. The Air is not used.

Known when writing. S2 so far: the M5 and `lior`, 5.0 to 5.2 ms per exchange at hidden 3584 and 4.3 ms at hidden 1536, 90th percentile of a round 1.2 to 1.6 times the median (`lior2` not measured yet). S1: a piece after a wait of 5 ms costs 3.1 times on the M5 on the 7B slice and 4.5 times on the 1.5B slice; on `lior` 1.5 and 1.3 times. A tiny warmer inside the process removes it on the M5. Part 2: one rank of 7B on the M5 7.85 to 7.90 tokens per second (124.5 ms a step); rung 5 (M5 and gtx, 7B, shares 17 and 11, 4.7 ms per exchange) 497 to 505 ms a step, 1.77 to 1.83 tokens per second. Part 1: one rank of 1.5B on the M5 27.9 tokens per second. In C4 an all-reduce waited 7.9 ms at a round trip of 14 ms. Nothing of S3 ran. A separate warmer process was never tried. Whether `nvidia-smi -lgc` works on a laptop GPU is not known.

| run | number | prediction | why |
|---|---|---|---|
| 1.5B, one rank on the M5 | tokens per second | 26 to 29 | part 1, now on power |
| 1.5B, one rank on `lior` | tokens per second | 18 to 35 | its half layer takes 0.6 to 0.8 ms back to back against 0.47 on the M5; one rank has no wait |
| 1.5B, TP2, equal shares | decode step; tokens per second | 330 to 520 ms; 1.9 to 3.0 | 57 times (4.3 ms of link, the slower piece at about 2 ms, the sums) |
| the same | floor of the link in the step | 50 to 75 percent | 245 ms of 330 to 520 |
| the same | compute summed over both devices per token against one rank on the M5 | 3 to 6 times | the M5's pieces at 4.5 times, lior's at 1.3 times, two devices |
| the same | piece against back to back | M5 3 to 5 times, lior 1.2 to 2 times | S1 at a wait of about 5 ms |
| 1.5B, TP2, both devices kept awake | decode step against plain TP2 | shorter by 10 to 30 percent; still 8 times or more the step of one machine | the pieces go back to about 1 time, the link stays |
| the same | compute summed per token | 1.3 to 2.2 times one rank | two devices, the sums, no wait cost |
| the warmer process on the M5 alone | one rank on the M5 with it against without | slower by 0 to 5 percent | tiny kernels at a low duty |
| the warmer process beside `t1_gap` in `block` | factor at 5 and 20 ms | 1.3 or less | the GPU clock is one for the device, so another process holds it up |
| the clock lock on `lior` | works | 6 in 10 | a laptop driver may refuse it |
| 7B, one rank on the M5 | tokens per second | 7.6 to 8.0 | part 2 |
| 7B, TP2, shares 17 and 11 (memory forces them) | decode step; tokens per second | 450 to 560 ms; 1.8 to 2.2 | rung 5 with a link of 5.0 ms |
| 7B, TP2, kept awake | decode step | shorter by 15 to 30 percent | the M5's pieces are 3 times with the wait |
| every run | identical tokens to the reference | yes | |
| what would surprise | kept awake not faster at all; kept awake at half the step or less; the floor under 40 percent of the step | | |

### S3 between the homes (TP2 kept awake, the run that the Wi-Fi drop cost), written 2026-12-19 13:49, before any run of it

**This is not the run the prompt asked for, and it is said here before it runs.** The M5 is back at Ohad's home. Lior joined `lior` and `lior2` to the tracker again on Ohad's word. The link is the M5 to the Air on Ohad's Wi-Fi, the relay on the Air, the internet, Lior's Wi-Fi. The Air is the tracker and the relay, not a rank. Paths `lan,relay`: no router is asked. The clock of `lior` is still locked at 2100 MHz from the morning (Lior was asked to give the lock line again; it cannot be read through the tracker). Order: locked, locked with the warmer on the M5, then the reset by Lior, then plain, then the warmer alone. 1.5B, equal shares, W1, three runs each.

Known when writing. S3 on Lior's LAN at 4.2 ms per exchange: plain TP2 431 ms a step, compute per step m5 85 and lior 151 ms; with the lock, one run, 303 ms, lior 51 ms. S1: at waits of 10 to 20 ms a 1.5B piece costs 4.7 to 5.0 times on the M5 (0.47 ms back to back), 2.9 to 5.0 times on `lior`, and 2.4 to 2.7 times on `lior` with the lock (0.53 ms back to back). The warmer process with no pause held the M5's piece at 1.1 times at a wait of 5 ms; it was not checked at longer waits and never inside a run. Between the homes: round trip 14 ms, an all-reduce waited 7.9 ms in C4 on a direct path. The M5 to the Air at home: 7.6 or 16 to 18 ms per exchange (two states). A relayed link with neither end on the tracker's machine never ran. Both laptops said "battery" at 13:47; the runs wait for the charger. Nothing of this series ran.

| run | number | prediction | why |
|---|---|---|---|
| every run | the path of the pair m5 and lior | relay, data and control | lior's WSL gets no mapping, Ohad's router has none |
| every run | all-reduce wait per step, per all-reduce | 600 to 1400 ms, 10 to 25 ms | the home Wi-Fi hop to the Air and the internet, both ways |
| every run | decode step; tokens per second | 650 to 1500 ms; 0.65 to 1.5 | the link is nearly all of it |
| every run | identical tokens | yes | |
| locked | compute per step: m5; lior | 110 to 150 ms; 60 to 95 ms | S1 at these waits: the M5 at 4.7 to 5 times, lior locked at 2.4 to 2.7 times |
| locked, warmer on the M5 | compute per step: m5; lior | 28 to 50 ms; 60 to 95 ms | the warmer held 1.1 times at 5 ms; 27 ms is the work back to back |
| the same | compute summed over both devices per token | 90 to 145 ms, 2.5 to 4 times one machine | |
| plain (after the reset) | compute per step: m5; lior | 110 to 150 ms; 150 to 240 ms | lior's pieces were 2.6 ms at a wait of 4 ms and rise with the wait |
| the same | compute summed per token | 260 to 390 ms, 7 to 10.5 times one machine | |
| warmer alone (lior not locked) | compute per step: m5; lior | 28 to 50 ms; 150 to 240 ms | |
| kept awake against plain | the decode step | shorter by 5 to 20 percent | the slower piece falls by about 1.7 ms of a period of 15 to 25 ms |
| kept awake against plain | compute summed | lower by 55 to 75 percent | |
| the warmer | lowers the M5's compute in a real run | 7 in 10 | another process shares the GPU with the engine's process; never tried in a run |
| what would surprise | the warmer changing nothing on the M5; a relayed link that stalls; a step under 500 ms | | |

The CUDA pair behind one stage on the M5 (`T6N_15b_hyb_m5_tp_lior_lior2.yaml`: m5 layer 0, then TP2 of `lior` and `lior2` on layers 1 to 28), one try after the series, both laptops not locked:

| number | prediction | why |
|---|---|---|
| it connects and runs | 5 in 10 | `lior2` is in NAT mode and must dial `lior` on the LAN; that pair never ran; a relayed link between two far hosts never ran |
| the path of the pair lior and lior2 | lan if it connects; else relay across the internet twice | |
| if lan: all-reduce wait per all-reduce | 4 to 10 ms | two stations of one access point and the NAT hop |
| if lan: decode step; tokens per second | 450 to 900 ms; 1.1 to 2.2 | 57 all-reduces, pieces of 2 to 4 ms on lior2, one hop between the homes and back per token |
| if lan: compute per step: lior; lior2 | 130 to 240 ms; 100 to 250 ms | S1: lior2's 1.5B piece 0.72 ms back to back, 2 to 6 times at 5 to 10 ms |
