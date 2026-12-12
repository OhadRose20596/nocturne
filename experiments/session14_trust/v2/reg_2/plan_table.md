# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, air 6.0 GB, gtx 6.5 GB.
Smallest group that holds the model: 3 hosts. K asked: 3, K used: 3. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, air, gtx has the highest predicted workload rate at K = 3.

Where the numbers come from (docs/PLANNER.md section 13):
- m5: profile from the registry, 10 hours old
- air: profile from the registry, 4 hours old
- gtx: profile measured now (no record and no estimate: the host has no device summary and no profile of another shape)
- m5 - air: lan link from the registry, 3 hours old
- m5 - gtx: lan link from the registry, 3 hours old
- air - gtx: lan link from the registry, 3 hours old

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 137.1 | 407 | air 43, gtx 37, m5 43 | 7.29 | 14.59 | 21.88 | 23.18 | 3 | 19.15 | 14384 | 3 requests in flight, 137 ms per token each | air 4.3/6.0, gtx 6.3/6.5, m5 6.3/7.0 |  |
| 2 |  | PP | 3 | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 137.9 | 418 | air 45, gtx 36, m5 43 | 7.25 | 14.50 | 21.75 | 22.35 | 3 | 18.99 | 14384 | 3 requests in flight, 138 ms per token each | air 4.4/6.0, gtx 6.2/6.5, m5 6.3/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 3 | 424.8 | 2800 | air 169, gtx 168, m5 47 | 2.35 | 2.73 | 2.73 | 2.73 | 2 | 2.48 | 503440 | the TP group of air, gtx is held 366 ms per token | air 3.7/6.0, gtx 6.4/6.5, m5 6.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 4 |  | hybrid | 3 | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 485.8 | 3185 | air 61, gtx 184, m5 186 | 2.06 | 2.44 | 2.44 | 2.44 | 2 | 2.20 | 568168 | the TP group of m5, gtx is held 410 ms per token | air 5.8/6.0, gtx 6.3/6.5, m5 4.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 3 | 543.4 | 4116 | air 185, gtx 37, m5 187 | 1.84 | 2.03 | 2.03 | 2.03 | 1 | 1.81 | 539400 | the TP group of m5, air is held 493 ms per token | air 4.6/6.0, gtx 6.3/6.5, m5 6.0/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | TP | 3 | TP(m5 10h + air 8h + gtx 10h) 0-28 | 3 | 790.8 | 10335 | air 267, gtx 253, m5 267 | 1.26 | 1.28 | 1.28 | 1.28 | 1 | 1.05 | 2459664 | the TP group of m5, air, gtx is held 780 ms per token | air 5.0/6.0, gtx 6.0/6.5, m5 6.1/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | interleaved | 3 | m5 0-5 / air 5-9 / gtx 9-14 / m5 14-19 / air 19-23 / gtx 23-28 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host gtx: its 2 rank processes (s2/0, s5/0) plan 6.548 GB together (6.234 GB of ranks plus 0.315 GB for the processes) > host budget 6.500 GB |
