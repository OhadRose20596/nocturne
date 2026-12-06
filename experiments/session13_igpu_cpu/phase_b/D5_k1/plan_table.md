# Planner table: qwen2.5-32b-q4km

Requester: m5. Hosts and budgets: m5 16.7 GB, gtx 7.2 GB, air 10.6 GB.
Smallest group that holds the model: 2 hosts. K asked: 1, K used: 1. Objective: workload rate.
Choice: the smallest group that holds the model has 2 hosts with the requester m5; PP over m5, gtx has the highest predicted workload rate at K = 1.
Compute profiles from the file experiments/session13_igpu_cpu/phase_a/profiles_qwen2.5-32b-q4km_median.json: session 13 part 2 phase A: median of 3 profiles per host (phase_a/profile_qwen2.5-32b-q4km_r*.json).
Link profile from the file experiments/session13_igpu_cpu/phase_a/links_median.json: session 13 part 2 phase A: median of 3 link profiles of 12 directions on 2026-12-06 23:02, 8 MiB each way, port 50078 (phase_a/links_r*.json).

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 2 | m5 0-46 / gtx 46-64 | 1 | 15196.5 | 15850 | gtx 2311, m5 12874 | 0.07 |  |  |  | 1 | 0.07 | 10264 | 1 request in flight, 15196 ms per token each | gtx 7.1/7.2, m5 15.4/16.7 |  |
| 2 |  | TP | 3 | TP(m5 18h + air 10h + gtx 12h) 0-64 | 1 | 9945.3 | 16562 | air 7079, gtx 2750, m5 8890 | 0.10 |  |  |  | 1 | 0.09 | 7944336 | 1 request in flight, 9945 ms per token each | air 6.1/10.6, gtx 7.0/7.2, m5 10.2/16.7 | not chosen: more hosts than needed |
| 3 |  | hybrid | 3 | TP(m5 24h + air 16h) 0-46 / gtx 46-64 | 1 | 11101.2 | 13660 | air 7632, gtx 2311, m5 8085 | 0.09 |  |  |  | 1 | 0.09 | 1919368 | 1 request in flight, 11101 ms per token each | air 6.6/10.6, gtx 7.1/7.2, m5 9.5/16.7 | not chosen: more hosts than needed |
| 4 |  | TP | 2 | TP(m5 24h + air 16h) 0-64 | 1 | 12652.6 | 15515 | air 11027, m5 11686 | 0.08 | 0.08 | 0.08 |  | 1 | 0.08 | 2648112 | 1 request in flight, 12653 ms per token each | air 9.2/10.6, m5 13.3/16.7 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | m5 0-39 / TP(air 10h + gtx 30h) 39-64 | 1 | 14151.5 | 15358 | air 2905, gtx 2515, m5 10949 | 0.07 |  |  |  | 1 | 0.07 | 1046928 | 1 request in flight, 14151 ms per token each | air 2.8/10.6, gtx 7.0/7.2, m5 13.2/16.7 | not chosen: more hosts than needed |
| 6 |  | TP | 2 | TP(m5 28h + gtx 12h) 0-64 | 1 | 14523.5 | 17936 | gtx 2750, m5 13551 | 0.07 |  |  |  | 1 | 0.07 | 2648112 | 1 request in flight, 14523 ms per token each | gtx 7.0/7.2, m5 15.5/16.7 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | PP | 3 | m5 0-45 / air 45-46 / gtx 46-64 | 1 | 15308.6 | 15985 | air 374, gtx 2311, m5 12609 | 0.07 |  |  |  | 1 | 0.06 | 20528 | 1 request in flight, 15309 ms per token each | air 1.3/10.6, gtx 7.1/7.2, m5 15.1/16.7 | not chosen: more hosts than needed |
| 8 |  | hybrid | 3 | TP(m5 28h + gtx 12h) 0-63 / air 63-64 | 1 | 15143.1 | 18544 | air 1264, gtx 2630, m5 12915 | 0.07 | 0.07 |  |  | 1 | 0.06 | 2617320 | 1 request in flight, 15143 ms per token each | air 1.7/10.6, gtx 6.7/7.2, m5 14.8/16.7 | not chosen: more hosts than needed |
| 9 |  | PP | 3 | m5 0-43 / gtx 43-63 / air 63-64 | 1 | 15597.8 | 16324 | air 1264, gtx 2274, m5 12045 | 0.06 |  |  |  | 1 | 0.06 | 20528 | 1 request in flight, 15598 ms per token each | air 1.7/10.6, gtx 7.0/7.2, m5 14.5/16.7 | not chosen: more hosts than needed |
| 10 |  | PP | 2 | m5 0-50 / air 50-64 | 1 | 20560.7 | 20935 | air 6548, m5 14002 | 0.05 |  |  |  | 1 | 0.05 | 10264 | 1 request in flight, 20561 ms per token each | air 5.9/10.6, m5 16.6/16.7 | not chosen: predicted no faster than the chosen layout |
| 11 |  | interleaved | 2 | m5 0-25 / air 25-32 / m5 32-57 / air 57-64 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host m5: its 2 rank processes (s0/0, s2/0) plan 17.381 GB together (16.962 GB of ranks plus 0.419 GB for the processes) > host budget 16.700 GB |
| 12 |  | interleaved | 2 | m5 0-23 / gtx 23-32 / m5 32-55 / gtx 55-64 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host gtx: its 2 rank processes (s1/0, s3/0) plan 7.785 GB together (7.470 GB of ranks plus 0.315 GB for the processes) > host budget 7.200 GB |
| 13 |  | interleaved | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: a host with one layer cannot hold two stages |
