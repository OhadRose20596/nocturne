# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, air 6.0 GB, gtx 6.5 GB.
Smallest group that holds the model: 3 hosts. K asked: 1, K used: 1. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, gtx, air has the highest predicted workload rate at K = 1.

Where the numbers come from (docs/PLANNER.md section 13):
- m5: profile from the registry, 32 minutes old
- air: profile from the registry, 31 minutes old
- gtx: profile from the registry, 31 minutes old
- m5 - air: lan link from the registry, 41 minutes old
- m5 - gtx: lan link from the registry, 41 minutes old
- air - gtx: lan link from the registry, 41 minutes old

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-11 / gtx 11-24 / air 24-28 | 1 | 137.3 | 358 | air 34, gtx 40, m5 48 | 7.28 |  |  |  | 1 | 6.90 | 14384 | 1 request in flight, 137 ms per token each | air 3.3/6.0, gtx 6.4/6.5, m5 6.6/7.0 |  |
| 2 |  | PP | 3 | m5 0-11 / air 11-18 / gtx 18-28 | 1 | 138.3 | 344 | air 38, gtx 38, m5 48 | 7.23 | 14.46 | 20.89 | 20.89 | 3 | 6.88 | 14384 | 1 request in flight, 138 ms per token each | air 3.6/6.0, gtx 6.1/6.5, m5 6.6/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 1 | 423.4 | 1455 | air 169, gtx 170, m5 48 | 2.36 | 2.74 | 2.74 | 2.74 | 2 | 2.18 | 503440 | 1 request in flight, 423 ms per token each | air 3.6/6.0, gtx 6.1/6.5, m5 6.6/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 4 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 1 | 515.4 | 1778 | air 185, gtx 38, m5 188 | 1.94 | 2.16 | 2.16 | 2.16 | 2 | 1.79 | 539400 | 1 request in flight, 515 ms per token each | air 4.4/6.0, gtx 6.1/6.5, m5 5.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 11h + gtx 17h) 0-19 / air 19-28 | 1 | 551.3 | 2135 | air 60, gtx 187, m5 183 | 1.81 |  |  |  | 1 | 1.65 | 568168 | 1 request in flight, 551 ms per token each | air 5.7/6.0, gtx 6.4/6.5, m5 4.3/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | TP | 3 | TP(m5 10h + air 7h + gtx 11h) 0-28 | 1 | 742.1 | 4908 | air 261, gtx 258, m5 267 | 1.35 | 1.37 |  |  | 1 | 1.13 | 2459664 | 1 request in flight, 742 ms per token each | air 4.2/6.0, gtx 6.3/6.5, m5 5.9/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | interleaved | 3 | m5 0-6 / gtx 6-13 / air 13-15 / m5 15-20 / gtx 20-26 / air 26-28 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host gtx: its 2 rank processes (s1/0, s4/0) plan 6.713 GB together (6.399 GB of ranks plus 0.315 GB for the processes) > host budget 6.500 GB |
