# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, air 6.0 GB, gtx 6.5 GB.
Smallest group that holds the model: 3 hosts. K asked: 3, K used: 3. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, air, gtx has the highest predicted workload rate at K = 3.
Link profile from the file experiments/session14_trust/v2/links_2242.json: session 14 part 2, V2: the registry links after enroll --refresh-links at 22:42 on 2026-12-12, port 50078, 2 MiB.

Where the numbers come from (docs/PLANNER.md section 13):
- m5: profile from the cache file of this machine, 11 minutes old
- air: profile from the cache file of this machine, 9 minutes old
- gtx: profile from the cache file of this machine, 12 minutes old
- air - gtx: link from the file experiments/session14_trust/v2/links_2242.json, from before the paths; not verified: the path, the time it was measured
- air - m5: link from the file experiments/session14_trust/v2/links_2242.json, from before the paths; not verified: the path, the time it was measured
- gtx - m5: link from the file experiments/session14_trust/v2/links_2242.json, from before the paths; not verified: the path, the time it was measured

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 136.7 | 393 | air 43, gtx 37, m5 42 | 7.31 | 14.63 | 21.94 | 23.27 | 3 | 19.31 | 14384 | 3 requests in flight, 137 ms per token each | air 4.3/6.0, gtx 6.3/6.5, m5 6.3/7.0 |  |
| 2 |  | PP | 3 | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 137.8 | 417 | air 45, gtx 36, m5 42 | 7.25 | 14.51 | 21.76 | 22.46 | 3 | 19.01 | 14384 | 3 requests in flight, 138 ms per token each | air 4.4/6.0, gtx 6.2/6.5, m5 6.3/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 3 | 420.9 | 2643 | air 169, gtx 168, m5 47 | 2.38 | 2.75 | 2.75 | 2.75 | 2 | 2.51 | 503440 | the TP group of air, gtx is held 364 ms per token | air 3.7/6.0, gtx 6.4/6.5, m5 6.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 4 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 3 | 512.9 | 3308 | air 185, gtx 37, m5 187 | 1.95 | 2.17 | 2.17 | 2.17 | 2 | 1.98 | 539400 | the TP group of m5, air is held 461 ms per token | air 4.6/6.0, gtx 6.3/6.5, m5 6.0/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 549.5 | 3936 | air 60, gtx 184, m5 185 | 1.82 | 2.11 | 2.11 | 2.11 | 2 | 1.89 | 568168 | the TP group of m5, gtx is held 474 ms per token | air 5.8/6.0, gtx 6.3/6.5, m5 4.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | TP | 3 | TP(m5 10h + air 8h + gtx 10h) 0-28 | 3 | 741.9 | 9206 | air 267, gtx 253, m5 266 | 1.35 | 1.37 | 1.37 | 1.37 | 1 | 1.14 | 2459664 | the TP group of m5, air, gtx is held 732 ms per token | air 5.0/6.0, gtx 6.0/6.5, m5 6.1/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | interleaved | 3 | m5 0-5 / air 5-9 / gtx 9-14 / m5 14-19 / air 19-23 / gtx 23-28 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host gtx: its 2 rank processes (s2/0, s5/0) plan 6.548 GB together (6.234 GB of ranks plus 0.315 GB for the processes) > host budget 6.500 GB |
