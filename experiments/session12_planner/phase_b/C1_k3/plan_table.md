# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, gtx 6.5 GB, air 6.0 GB.
Smallest group that holds the model: 3 hosts. K asked: 3, K used: 3. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, air, gtx has the highest predicted workload rate at K = 3.
Compute profiles from the file experiments/session12_planner/phase_a/profiles_qwen2.5-7b-bf16_calibrated.json: session 12 part 2 phase A: the median profile times a factor per host fitted on the pipeline calibration runs CAL_p3_off, CAL_p6_off (phase_a_scale.py): {"air": 1.241, "gtx": 1.076, "m5": 1.293}.
Link profile from the file experiments/session12_planner/phase_a/links_median.json: session 12 part 2 phase A: median of three link profiles on 2026-12-03 18:35, port 50078 (phase_a/links_r1..3.json).

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 164.2 | 496 | air 54, gtx 39, m5 55 | 6.09 | 12.18 | 18.20 | 18.20 | 3 | 15.87 | 14384 | m5 computes 55 ms per token | air 4.3/6.0, gtx 6.3/6.5, m5 6.3/7.0 |  |
| 2 |  | PP | 3 | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 164.6 | 488 | air 56, gtx 39, m5 55 | 6.08 | 12.15 | 17.96 | 17.96 | 3 | 15.78 | 14384 | air computes 56 ms per token | air 4.4/6.0, gtx 6.2/6.5, m5 6.3/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 516.1 | 3513 | air 76, gtx 186, m5 195 | 1.94 | 2.36 | 2.36 | 2.36 | 2 | 2.11 | 568168 | the TP group of m5, gtx is held 424 ms per token | air 5.8/6.0, gtx 6.3/6.5, m5 4.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 4 |  | hybrid | 3 | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 3 | 474.9 | 4955 | air 178, gtx 171, m5 60 | 2.11 | 2.49 | 2.49 | 2.49 | 2 | 2.08 | 503440 | the TP group of air, gtx is held 401 ms per token | air 3.7/6.0, gtx 6.4/6.5, m5 6.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 3 | 611.5 | 5932 | air 195, gtx 39, m5 199 | 1.64 | 1.79 | 1.79 | 1.79 | 1 | 1.54 | 539400 | the TP group of m5, air is held 558 ms per token | air 4.6/6.0, gtx 6.3/6.5, m5 6.0/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | TP | 3 | TP(m5 11h + air 7h + gtx 10h) 0-28 | 3 | 916.8 | 15646 | air 272, gtx 256, m5 285 | 1.09 | 1.11 | 1.11 | 1.11 | 1 | 0.85 | 2459664 | the TP group of m5, air, gtx is held 904 ms per token | air 4.5/6.0, gtx 6.0/6.5, m5 6.6/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | interleaved | 3 | m5 0-5 / air 5-9 / gtx 9-14 / m5 14-19 / air 19-23 / gtx 23-28 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host gtx: its 2 rank processes (s2/0, s5/0) plan 6.548 GB together (6.234 GB of ranks plus 0.315 GB for the processes) > host budget 6.500 GB |
