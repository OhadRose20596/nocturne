# Planner table: qwen2.5-32b-q4km

Requester: m5. Hosts and budgets: m5 16.7 GB, gtx 7.2 GB, air 10.6 GB.
Smallest group that holds the model: 2 hosts. K asked: 1, K used: 1. Objective: workload rate.
Choice: the smallest group that holds the model has 2 hosts with the requester m5; PP over m5, gtx has the highest predicted workload rate at K = 1.
Compute profiles from the file experiments/session12_planner/phase_a/profiles_qwen2.5-32b-q4km_median.json: session 12 part 2 phase A: median of [3] profiles per host (phase_a/profile_qwen2.5-32b-q4km_*).
Link profile from the file experiments/session12_planner/phase_a/links_median.json: session 12 part 2 phase A: median of three link profiles on 2026-12-03 18:35, port 50078 (phase_a/links_r1..3.json).

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 2 | m5 0-46 / gtx 46-64 | 1 | 15383.9 | 16253 | gtx 2396, m5 12979 | 0.07 |  |  |  | 1 | 0.06 | 10264 | 1 request in flight, 15384 ms per token each | gtx 7.1/7.2, m5 15.4/16.7 |  |
| 2 |  | hybrid | 3 | TP(m5 24h + air 16h) 0-46 / gtx 46-64 | 1 | 11505.4 | 18943 | air 7669, gtx 2396, m5 8148 | 0.09 |  |  |  | 1 | 0.08 | 1919368 | 1 request in flight, 11505 ms per token each | air 6.6/10.6, gtx 7.1/7.2, m5 9.5/16.7 | not chosen: more hosts than needed |
| 3 |  | TP | 3 | TP(m5 18h + air 10h + gtx 12h) 0-64 | 1 | 10500.0 | 28995 | air 7116, gtx 2882, m5 8957 | 0.10 |  |  |  | 1 | 0.08 | 7944336 | 1 request in flight, 10500 ms per token each | air 6.1/10.6, gtx 7.0/7.2, m5 10.2/16.7 | not chosen: more hosts than needed |
| 4 |  | TP | 2 | TP(m5 24h + air 16h) 0-64 | 1 | 13102.4 | 22444 | air 11085, m5 11776 | 0.08 | 0.08 | 0.08 |  | 1 | 0.07 | 2648112 | 1 request in flight, 13102 ms per token each | air 9.2/10.6, m5 13.3/16.7 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | m5 0-39 / TP(air 10h + gtx 30h) 39-64 | 1 | 14328.6 | 18382 | air 2924, gtx 2625, m5 11038 | 0.07 |  |  |  | 1 | 0.07 | 1046928 | 1 request in flight, 14329 ms per token each | air 2.8/10.6, gtx 7.0/7.2, m5 13.2/16.7 | not chosen: more hosts than needed |
| 6 |  | TP | 2 | TP(m5 28h + gtx 12h) 0-64 | 1 | 14448.5 | 18982 | gtx 2882, m5 13656 | 0.07 |  |  |  | 1 | 0.07 | 2648112 | 1 request in flight, 14449 ms per token each | gtx 7.0/7.2, m5 15.5/16.7 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | PP | 3 | m5 0-45 / air 45-46 / gtx 46-64 | 1 | 15500.7 | 16461 | air 377, gtx 2396, m5 12711 | 0.06 |  |  |  | 1 | 0.06 | 20528 | 1 request in flight, 15501 ms per token each | air 1.3/10.6, gtx 7.1/7.2, m5 15.1/16.7 | not chosen: more hosts than needed |
| 8 |  | hybrid | 3 | TP(m5 28h + gtx 12h) 0-63 / air 63-64 | 1 | 15072.6 | 19636 | air 1269, gtx 2762, m5 13013 | 0.07 | 0.07 |  |  | 1 | 0.06 | 2617320 | 1 request in flight, 15073 ms per token each | air 1.7/10.6, gtx 6.7/7.2, m5 14.8/16.7 | not chosen: more hosts than needed |
| 9 |  | PP | 3 | m5 0-43 / gtx 43-63 / air 63-64 | 1 | 15811.6 | 16823 | air 1269, gtx 2384, m5 12143 | 0.06 |  |  |  | 1 | 0.06 | 20528 | 1 request in flight, 15812 ms per token each | air 1.7/10.6, gtx 7.0/7.2, m5 14.5/16.7 | not chosen: more hosts than needed |
| 10 |  | PP | 2 | m5 0-50 / air 50-64 | 1 | 20720.3 | 21153 | air 6591, m5 14116 | 0.05 |  |  |  | 1 | 0.05 | 10264 | 1 request in flight, 20720 ms per token each | air 5.9/10.6, m5 16.6/16.7 | not chosen: predicted no faster than the chosen layout |
| 11 |  | interleaved | 2 | m5 0-25 / air 25-32 / m5 32-57 / air 57-64 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host m5: its 2 rank processes (s0/0, s2/0) plan 17.381 GB together (16.962 GB of ranks plus 0.419 GB for the processes) > host budget 16.700 GB |
| 12 |  | interleaved | 2 | m5 0-23 / gtx 23-32 / m5 32-55 / gtx 55-64 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host gtx: its 2 rank processes (s1/0, s3/0) plan 7.785 GB together (7.470 GB of ranks plus 0.315 GB for the processes) > host budget 7.200 GB |
| 13 |  | interleaved | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: a host with one layer cannot hold two stages |
