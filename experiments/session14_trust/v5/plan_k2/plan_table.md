# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, air 6.0 GB, gtx 6.5 GB.
Smallest group that holds the model: 3 hosts. K asked: 2, K used: 2. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, air, gtx has the highest predicted workload rate at K = 2.

Where the numbers come from (docs/PLANNER.md section 13):
- m5: profile from the registry, 32 minutes old
- air: profile from the registry, 31 minutes old
- gtx: profile from the registry, 31 minutes old
- m5 - air: lan link from the registry, 41 minutes old
- m5 - gtx: lan link from the registry, 41 minutes old
- air - gtx: lan link from the registry, 41 minutes old

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-11 / air 11-18 / gtx 18-28 | 2 | 138.3 | 365 | air 38, gtx 38, m5 48 | 7.23 | 14.46 | 20.89 | 20.89 | 3 | 10.59 | 14384 | 2 requests in flight, 138 ms per token each | air 3.7/6.0, gtx 6.2/6.5, m5 6.7/7.0 |  |
| 2 |  | PP | 3 | m5 0-11 / gtx 11-23 / air 23-28 | 2 | 139.6 | 383 | air 39, gtx 37, m5 48 | 7.16 | 14.33 | 20.89 | 20.89 | 3 | 10.45 | 14384 | 2 requests in flight, 140 ms per token each | air 3.8/6.0, gtx 6.1/6.5, m5 6.7/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 2 | 423.4 | 2019 | air 169, gtx 170, m5 48 | 2.36 | 2.74 | 2.74 | 2.74 | 2 | 2.41 | 503440 | the TP group of air, gtx is held 365 ms per token | air 3.6/6.0, gtx 6.3/6.5, m5 6.7/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 4 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 2 | 515.4 | 2559 | air 185, gtx 38, m5 188 | 1.94 | 2.16 | 2.16 | 2.16 | 2 | 1.92 | 539400 | the TP group of m5, air is held 462 ms per token | air 4.5/6.0, gtx 6.2/6.5, m5 5.9/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 2 | 550.5 | 3073 | air 60, gtx 185, m5 186 | 1.82 | 2.11 | 2.11 | 2.11 | 2 | 1.81 | 568168 | the TP group of m5, gtx is held 475 ms per token | air 5.8/6.0, gtx 6.1/6.5, m5 4.7/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | TP | 3 | TP(m5 10h + air 7h + gtx 11h) 0-28 | 2 | 742.1 | 7357 | air 261, gtx 258, m5 267 | 1.35 | 1.37 |  |  | 1 | 1.13 | 2459664 | the TP group of m5, air, gtx is held 732 ms per token | air 4.3/6.0, gtx 6.4/6.5, m5 6.0/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | interleaved | 3 | m5 0-6 / air 6-10 / gtx 10-15 / m5 15-20 / air 20-23 / gtx 23-28 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host m5: its 2 rank processes (s0/0, s3/0) plan 7.051 GB together (6.632 GB of ranks plus 0.419 GB for the processes) > host budget 7.000 GB |
