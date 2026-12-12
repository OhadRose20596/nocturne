# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, air 6.0 GB, gtx 6.5 GB.
Smallest group that holds the model: 3 hosts. K asked: 6, K used: 6. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, gtx, air has the highest predicted workload rate at K = 6.

Where the numbers come from (docs/PLANNER.md section 13):
- m5: profile from the registry, 32 minutes old
- air: profile from the registry, 31 minutes old
- gtx: profile from the registry, 31 minutes old
- m5 - air: lan link from the registry, 41 minutes old
- m5 - gtx: lan link from the registry, 41 minutes old
- air - gtx: lan link from the registry, 41 minutes old

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | R(5) tok/s | R(6) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-10 / gtx 10-22 / air 22-28 | 6 | 140.6 | 601 | air 45, gtx 37, m5 44 | 7.11 | 14.23 | 21.34 | 22.42 | 22.42 | 22.42 | 3 | 19.95 | 14384 | air computes 45 ms per token | air 4.5/6.0, gtx 6.5/6.5, m5 6.6/7.0 |  |
| 2 |  | PP | 3 | m5 0-10 / air 10-19 / gtx 19-28 | 6 | 141.6 | 558 | air 48, gtx 35, m5 44 | 7.06 | 14.13 | 20.71 | 20.71 | 20.71 | 20.71 | 3 | 19.76 | 14384 | air computes 48 ms per token | air 5.0/6.0, gtx 6.0/6.5, m5 6.6/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | m5 0-10 / TP(air 12h + gtx 16h) 10-28 | 6 | 446.7 | 5091 | air 186, gtx 175, m5 44 | 2.24 | 2.55 | 2.55 | 2.55 | 2.55 | 2.55 | 2 | 2.34 | 532208 | the TP group of air, gtx is held 392 ms per token | air 4.8/6.0, gtx 6.3/6.5, m5 6.6/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 4 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-19 / gtx 19-28 | 6 | 537.4 | 7092 | air 195, gtx 35, m5 198 | 1.86 | 2.05 | 2.05 | 2.05 | 2.05 | 2.05 | 1 | 1.88 | 568168 | the TP group of m5, air is held 487 ms per token | air 5.0/6.0, gtx 6.0/6.5, m5 6.7/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 14h + gtx 14h) 0-20 / air 20-28 | 6 | 575.7 | 8488 | air 55, gtx 190, m5 202 | 1.74 | 1.98 | 1.98 | 1.98 | 1.98 | 1.98 | 2 | 1.78 | 596936 | the TP group of m5, gtx is held 505 ms per token | air 5.5/6.0, gtx 5.9/6.5, m5 6.0/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | TP | 3 | TP(m5 10h + air 8h + gtx 10h) 0-28 | 6 | 742.1 | 19615 | air 267, gtx 254, m5 267 | 1.35 | 1.37 | 1.37 | 1.37 | 1.37 | 1.37 | 1 | 1.14 | 2459664 | the TP group of m5, air, gtx is held 732 ms per token | air 5.3/6.0, gtx 6.4/6.5, m5 6.4/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | interleaved | 3 | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host gtx: its 2 rank processes (s1/0, s4/0) plan 6.742 GB together (6.427 GB of ranks plus 0.315 GB for the processes) > host budget 6.500 GB |
