# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 11.0 GB, gtx 6.5 GB, air 6.0 GB.
Smallest group that holds the model: 2 hosts. K asked: 1, K used: 1. Objective: workload rate.
Choice: the smallest group that holds the model has 2 hosts with the requester m5; PP over m5, gtx has the highest predicted workload rate at K = 1.
Compute profiles from the file experiments/session12_planner/phase_a/profiles_qwen2.5-7b-bf16_median.json: session 12 part 2 phase A: median of [3] profiles per host (phase_a/profile_qwen2.5-7b-bf16_*).
Link profile from the file experiments/session12_planner/phase_a/links_median.json: session 12 part 2 phase A: median of three link profiles on 2026-12-03 18:35, port 50078 (phase_a/links_r1..3.json).

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 2 | m5 0-18 / gtx 18-28 | 1 | 120.8 | 283 | gtx 37, m5 76 | 8.27 | 13.18 | 13.18 | 13.18 | 2 | 7.91 | 7192 | 1 request in flight, 121 ms per token each | gtx 6.1/6.5, m5 10.0/11.0 |  |
| 2 |  | PP | 3 | m5 0-17 / air 17-18 / gtx 18-28 | 1 | 130.4 | 371 | air 6, gtx 37, m5 72 | 7.67 | 13.94 | 13.94 | 13.94 | 2 | 7.21 | 14384 | 1 request in flight, 130 ms per token each | air 1.3/6.0, gtx 6.1/6.5, m5 9.5/11.0 | not chosen: more hosts than needed |
| 3 |  | interleaved | 2 | m5 0-9 / gtx 9-14 / m5 14-23 / gtx 23-28 | 1 | 131.1 | 352 | gtx 38, m5 76 | 7.63 | 15.19 |  |  | 2 | 7.21 | 21576 | 1 request in flight, 131 ms per token each | gtx 6.4/6.5, m5 10.3/11.0 | not chosen: predicted no faster than the chosen layout |
| 4 |  | PP | 3 | m5 0-14 / gtx 14-27 / air 27-28 | 1 | 131.6 | 370 | air 18, gtx 39, m5 59 | 7.60 |  |  |  | 1 | 7.16 | 14384 | 1 request in flight, 132 ms per token each | air 1.9/6.0, gtx 6.4/6.5, m5 8.1/11.0 | not chosen: more hosts than needed |
| 5 |  | PP | 2 | m5 0-20 / air 20-28 | 1 | 153.0 | 319 | air 56, m5 84 | 6.54 |  |  |  | 1 | 6.30 | 7192 | 1 request in flight, 153 ms per token each | air 5.2/6.0, m5 10.9/11.0 | not chosen: predicted no faster than the chosen layout |
| 6 |  | hybrid | 3 | m5 0-20 / TP(air 10h + gtx 18h) 20-28 | 1 | 284.8 | 1453 | air 82, gtx 82, m5 84 | 3.51 |  |  |  | 1 | 3.08 | 244528 | 1 request in flight, 285 ms per token each | air 2.0/6.0, gtx 3.4/6.5, m5 10.9/11.0 | not chosen: more hosts than needed |
| 7 |  | hybrid | 3 | TP(m5 11h + gtx 17h) 0-19 / air 19-28 | 1 | 491.7 | 1964 | air 61, gtx 186, m5 183 | 2.03 |  |  |  | 1 | 1.84 | 568168 | 1 request in flight, 492 ms per token each | air 5.7/6.0, gtx 6.4/6.5, m5 4.3/11.0 | not chosen: more hosts than needed |
| 8 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 1 | 596.0 | 3237 | air 185, gtx 37, m5 187 | 1.68 | 1.84 | 1.84 | 1.84 | 1 | 1.46 | 539400 | 1 request in flight, 596 ms per token each | air 4.4/6.0, gtx 6.1/6.5, m5 5.8/11.0 | not chosen: more hosts than needed |
| 9 |  | TP | 2 | TP(m5 17h + gtx 11h) 0-28 | 1 | 638.8 | 2505 | gtx 256, m5 298 | 1.57 | 1.58 |  |  | 1 | 1.42 | 819888 | 1 request in flight, 639 ms per token each | gtx 6.3/6.5, m5 9.8/11.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 10 |  | TP | 2 | TP(m5 18h + air 10h) 0-28 | 1 | 866.7 | 4718 | air 279, m5 302 | 1.15 | 1.17 |  |  | 1 | 1.00 | 819888 | 1 request in flight, 867 ms per token each | air 5.9/6.0, m5 10.3/11.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 11 |  | TP | 3 | TP(m5 10h + air 7h + gtx 11h) 0-28 | 1 | 897.6 | 8592 | air 262, gtx 256, m5 266 | 1.11 | 1.13 |  |  | 1 | 0.86 | 2459664 | 1 request in flight, 898 ms per token each | air 4.2/6.0, gtx 6.3/6.5, m5 5.9/11.0 | not chosen: more hosts than needed |
| 12 |  | interleaved | 2 | m5 0-10 / air 10-14 / m5 14-24 / air 24-28 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host m5: its 2 rank processes (s0/0, s2/0) plan 11.230 GB together (10.810 GB of ranks plus 0.419 GB for the processes) > host budget 11.000 GB |
| 13 |  | interleaved | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: a host with one layer cannot hold two stages |
