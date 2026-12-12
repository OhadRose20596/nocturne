# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, air 6.0 GB, gtx 6.5 GB.
Smallest group that holds the model: 3 hosts. K asked: 3, K used: 3. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, air, gtx has the highest predicted workload rate at K = 3.
Link profile from the file experiments/session14_trust/v2/links_2242.json: session 14 part 2, V2: the registry links after enroll --refresh-links at 22:42 on 2026-12-12, port 50078, 2 MiB.

Where the numbers come from (docs/PLANNER.md section 13):
- m5: profile measured now
- air: profile measured now
- gtx: profile measured now
- air - gtx: link from the file experiments/session14_trust/v2/links_2242.json, from before the paths; not verified: the path, the time it was measured
- air - m5: link from the file experiments/session14_trust/v2/links_2242.json, from before the paths; not verified: the path, the time it was measured
- gtx - m5: link from the file experiments/session14_trust/v2/links_2242.json, from before the paths; not verified: the path, the time it was measured

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 139.3 | 392 | air 43, gtx 38, m5 44 | 7.18 | 14.36 | 21.54 | 22.94 | 3 | 19.02 | 14384 | 3 requests in flight, 139 ms per token each | air 4.3/6.0, gtx 6.3/6.5, m5 6.3/7.0 |  |
| 2 |  | PP | 3 | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 140.6 | 415 | air 45, gtx 37, m5 44 | 7.11 | 14.23 | 21.34 | 22.42 | 3 | 18.72 | 14384 | 3 requests in flight, 141 ms per token each | air 4.4/6.0, gtx 6.2/6.5, m5 6.3/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 3 | 423.4 | 2643 | air 169, gtx 170, m5 48 | 2.36 | 2.74 | 2.74 | 2.74 | 2 | 2.51 | 503440 | the TP group of air, gtx is held 365 ms per token | air 3.7/6.0, gtx 6.4/6.5, m5 6.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 4 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 3 | 515.4 | 3309 | air 185, gtx 38, m5 188 | 1.94 | 2.16 | 2.16 | 2.16 | 2 | 1.97 | 539400 | the TP group of m5, air is held 462 ms per token | air 4.6/6.0, gtx 6.3/6.5, m5 6.0/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 550.5 | 3936 | air 60, gtx 185, m5 186 | 1.82 | 2.11 | 2.11 | 2.11 | 2 | 1.88 | 568168 | the TP group of m5, gtx is held 475 ms per token | air 5.8/6.0, gtx 6.3/6.5, m5 4.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | TP | 3 | TP(m5 10h + air 8h + gtx 10h) 0-28 | 3 | 742.1 | 9205 | air 267, gtx 254, m5 267 | 1.35 | 1.37 | 1.37 | 1.37 | 1 | 1.14 | 2459664 | the TP group of m5, air, gtx is held 732 ms per token | air 5.0/6.0, gtx 6.0/6.5, m5 6.1/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | interleaved | 3 | m5 0-5 / air 5-9 / gtx 9-14 / m5 14-19 / air 19-23 / gtx 23-28 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host gtx: its 2 rank processes (s2/0, s5/0) plan 6.548 GB together (6.234 GB of ranks plus 0.315 GB for the processes) > host budget 6.500 GB |
