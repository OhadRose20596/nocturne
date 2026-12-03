# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, gtx 6.5 GB, air 6.0 GB.
Smallest group that holds the model: 3 hosts. K asked: 3, K used: 3. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, gtx, air has the highest predicted workload rate at K = 3.
Compute profiles from the file experiments/session12_planner/phase_a/profiles_qwen2.5-7b-bf16_median.json: session 12 part 2 phase A: median of [3] profiles per host (phase_a/profile_qwen2.5-7b-bf16_*).
Link profile from the file experiments/session12_planner/phase_a/links_median.json: session 12 part 2 phase A: median of three link profiles on 2026-12-03 18:35, port 50078 (phase_a/links_r1..3.json).

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 138.6 | 443 | air 45, gtx 36, m5 43 | 7.22 | 14.43 | 21.65 | 22.30 | 3 | 18.76 | 14384 | 3 requests in flight, 139 ms per token each | air 4.4/6.0, gtx 6.2/6.5, m5 6.3/7.0 |  |
| 2 |  | PP | 3 | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 138.5 | 449 | air 43, gtx 37, m5 43 | 7.22 | 14.44 | 21.66 | 23.06 | 3 | 18.70 | 14384 | 3 requests in flight, 139 ms per token each | air 4.3/6.0, gtx 6.3/6.5, m5 6.3/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | interleaved | 3 | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 3 | 157.1 | 561 | air 40, gtx 34, m5 37 | 6.37 | 12.73 | 19.10 |  | 3 | 16.21 | 35960 | 3 requests in flight, 157 ms per token each | air 4.7/6.0, gtx 6.4/6.5, m5 6.7/7.0 | not chosen: predicted no faster than the chosen layout |
| 4 |  | hybrid | 3 | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 491.3 | 3486 | air 61, gtx 184, m5 185 | 2.04 | 2.42 | 2.42 | 2.42 | 2 | 2.16 | 568168 | the TP group of m5, gtx is held 413 ms per token | air 5.8/6.0, gtx 6.3/6.5, m5 4.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 3 | 452.2 | 4925 | air 169, gtx 169, m5 47 | 2.21 | 2.55 | 2.55 | 2.55 | 2 | 2.12 | 503440 | the TP group of air, gtx is held 392 ms per token | air 3.7/6.0, gtx 6.4/6.5, m5 6.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 3 | 596.0 | 5881 | air 185, gtx 37, m5 187 | 1.68 | 1.84 | 1.84 | 1.84 | 1 | 1.57 | 539400 | the TP group of m5, air is held 545 ms per token | air 4.6/6.0, gtx 6.3/6.5, m5 6.0/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | TP | 3 | TP(m5 10h + air 8h + gtx 10h) 0-28 | 3 | 898.8 | 15610 | air 267, gtx 253, m5 266 | 1.11 | 1.13 | 1.13 | 1.13 | 1 | 0.86 | 2459664 | the TP group of m5, air, gtx is held 886 ms per token | air 5.0/6.0, gtx 6.0/6.5, m5 6.1/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
