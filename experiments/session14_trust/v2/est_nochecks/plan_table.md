# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, air 6.0 GB, gtx 6.5 GB.
Smallest group that holds the model: 3 hosts. K asked: 3, K used: 3. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, air, gtx has the highest predicted workload rate at K = 3.

Where the numbers come from (docs/PLANNER.md section 13):
- m5: profile from the registry, 21 minutes old
- air: estimated, low confidence, from the device summary and the host's profiles of 11 other shapes
- gtx: profile from the registry, 20 minutes old
- m5 - air: lan link from the registry, 31 minutes old
- m5 - gtx: lan link from the registry, 31 minutes old
- air - gtx: lan link from the registry, 31 minutes old

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-7 / air 7-18 / gtx 18-28 | 3 | 119.1 | 407 | air 36, gtx 38, m5 31 | 8.40 | 16.79 | 25.19 | 26.40 | 3 | 21.59 | 14384 | 3 requests in flight, 119 ms per token each | air 5.7/6.0, gtx 6.3/6.5, m5 4.9/7.0 |  |
| 2 |  | PP | 3 | m5 0-7 / gtx 7-19 / air 19-28 | 3 | 118.9 | 424 | air 36, gtx 37, m5 31 | 8.41 | 16.82 | 25.23 | 26.70 | 3 | 21.49 | 14384 | 3 requests in flight, 119 ms per token each | air 5.8/6.0, gtx 6.2/6.5, m5 4.9/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | m5 0-11 / TP(air 13h + gtx 15h) 11-28 | 3 | 417.3 | 2601 | air 160, gtx 164, m5 48 | 2.40 | 2.79 | 2.79 | 2.79 | 2 | 2.55 | 503440 | the TP group of air, gtx is held 359 ms per token | air 4.7/6.0, gtx 5.4/6.5, m5 6.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 4 |  | hybrid | 3 | TP(m5 13h + air 15h) 0-18 / gtx 18-28 | 3 | 507.1 | 3320 | air 175, gtx 38, m5 179 | 1.97 | 2.20 | 2.20 | 2.20 | 2 | 2.00 | 539400 | the TP group of m5, air is held 454 ms per token | air 5.7/6.0, gtx 6.3/6.5, m5 4.9/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 525.9 | 3936 | air 36, gtx 185, m5 186 | 1.90 | 2.11 | 2.11 | 2.11 | 1 | 1.88 | 568168 | the TP group of m5, gtx is held 475 ms per token | air 5.8/6.0, gtx 6.3/6.5, m5 4.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | TP | 3 | TP(m5 9h + air 9h + gtx 10h) 0-28 | 3 | 737.4 | 9200 | air 252, gtx 254, m5 263 | 1.36 | 1.37 | 1.37 | 1.37 | 1 | 1.14 | 2459664 | the TP group of m5, air, gtx is held 727 ms per token | air 5.5/6.0, gtx 6.0/6.5, m5 5.6/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | interleaved | 3 | m5 0-4 / air 4-10 / gtx 10-15 / m5 15-18 / air 18-23 / gtx 23-28 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host air: its 2 rank processes (s1/0, s4/0) plan 6.054 GB together (5.634 GB of ranks plus 0.419 GB for the processes) > host budget 6.000 GB; host gtx: its 2 rank processes (s2/0, s5/0) plan 6.548 GB together (6.234 GB of ranks plus 0.315 GB for the processes) > host budget 6.500 GB |
