# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, air 6.0 GB, gtx 6.5 GB.
Smallest group that holds the model: 3 hosts. K asked: 5, K used: 5. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, air, gtx has the highest predicted workload rate at K = 5.

Where the numbers come from (docs/PLANNER.md section 13):
- m5: profile from the registry, 32 minutes old
- air: profile from the registry, 31 minutes old
- gtx: profile from the registry, 31 minutes old
- m5 - air: lan link from the registry, 41 minutes old
- m5 - gtx: lan link from the registry, 41 minutes old
- air - gtx: lan link from the registry, 41 minutes old

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | R(5) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-10 / air 10-18 / gtx 18-28 | 5 | 139.3 | 501 | air 43, gtx 38, m5 44 | 7.18 | 14.36 | 21.54 | 22.94 | 22.94 | 3 | 20.12 | 14384 | m5 computes 44 ms per token | air 4.4/6.0, gtx 6.4/6.5, m5 6.5/7.0 |  |
| 2 |  | PP | 3 | m5 0-10 / gtx 10-22 / air 22-28 | 5 | 140.6 | 518 | air 45, gtx 37, m5 44 | 7.11 | 14.23 | 21.34 | 22.42 | 22.42 | 3 | 19.65 | 14384 | air computes 45 ms per token | air 4.5/6.0, gtx 6.4/6.5, m5 6.5/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | m5 0-10 / TP(air 12h + gtx 16h) 10-28 | 5 | 446.7 | 4261 | air 186, gtx 175, m5 44 | 2.24 | 2.55 | 2.55 | 2.55 | 2.55 | 2 | 2.34 | 532208 | the TP group of air, gtx is held 392 ms per token | air 4.7/6.0, gtx 6.2/6.5, m5 6.5/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 4 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 5 | 515.4 | 5463 | air 185, gtx 38, m5 188 | 1.94 | 2.16 | 2.16 | 2.16 | 2.16 | 2 | 1.98 | 539400 | the TP group of m5, air is held 462 ms per token | air 4.7/6.0, gtx 6.4/6.5, m5 6.3/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 13h + gtx 15h) 0-19 / air 19-28 | 5 | 553.4 | 6533 | air 60, gtx 183, m5 189 | 1.81 | 2.09 | 2.09 | 2.09 | 2.09 | 2 | 1.87 | 568168 | the TP group of m5, gtx is held 477 ms per token | air 6.0/6.0, gtx 6.2/6.5, m5 5.3/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | TP | 3 | TP(m5 10h + air 8h + gtx 10h) 0-28 | 5 | 742.1 | 15595 | air 267, gtx 254, m5 267 | 1.35 | 1.37 | 1.37 | 1.37 | 1.37 | 1 | 1.14 | 2459664 | the TP group of m5, air, gtx is held 732 ms per token | air 5.2/6.0, gtx 6.3/6.5, m5 6.3/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | interleaved | 3 | m5 0-5 / air 5-9 / gtx 9-14 / m5 14-19 / air 19-23 / gtx 23-28 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host gtx: its 2 rank processes (s2/0, s5/0) plan 6.716 GB together (6.402 GB of ranks plus 0.315 GB for the processes) > host budget 6.500 GB |
