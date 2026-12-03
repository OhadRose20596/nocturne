# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, gtx 6.5 GB, air 6.0 GB.
Smallest group that holds the model: 3 hosts. K asked: 1, K used: 1. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, gtx, air has the highest predicted workload rate at K = 1.
Compute profiles from the file experiments/session12_planner/phase_a/profiles_qwen2.5-7b-bf16_calibrated.json: session 12 part 2 phase A: the median profile times a factor per host fitted on the pipeline calibration runs CAL_p3_off, CAL_p6_off (phase_a_scale.py): {"air": 1.241, "gtx": 1.076, "m5": 1.293}.
Link profile from the file experiments/session12_planner/phase_a/links_median.json: session 12 part 2 phase A: median of three link profiles on 2026-12-03 18:35, port 50078 (phase_a/links_r1..3.json).

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-11 / gtx 11-24 / air 24-28 | 1 | 159.9 | 427 | air 42, gtx 42, m5 60 | 6.25 |  |  |  | 1 | 5.91 | 14384 | 1 request in flight, 160 ms per token each | air 3.3/6.0, gtx 6.4/6.5, m5 6.6/7.0 |  |
| 2 |  | PP | 3 | m5 0-11 / air 11-18 / gtx 18-28 | 1 | 163.0 | 446 | air 47, gtx 39, m5 60 | 6.14 | 12.27 | 16.57 | 16.57 | 3 | 5.79 | 14384 | 1 request in flight, 163 ms per token each | air 3.6/6.0, gtx 6.1/6.5, m5 6.6/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 1 | 474.9 | 2846 | air 178, gtx 171, m5 60 | 2.11 | 2.49 | 2.49 | 2.49 | 2 | 1.80 | 503440 | 1 request in flight, 475 ms per token each | air 3.6/6.0, gtx 6.1/6.5, m5 6.6/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 4 |  | hybrid | 3 | TP(m5 11h + gtx 17h) 0-19 / air 19-28 | 1 | 512.4 | 2000 | air 76, gtx 188, m5 192 | 1.95 |  |  |  | 1 | 1.77 | 568168 | 1 request in flight, 512 ms per token each | air 5.7/6.0, gtx 6.4/6.5, m5 4.3/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 1 | 611.5 | 3266 | air 195, gtx 39, m5 199 | 1.64 | 1.79 | 1.79 | 1.79 | 1 | 1.42 | 539400 | 1 request in flight, 612 ms per token each | air 4.4/6.0, gtx 6.1/6.5, m5 5.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | TP | 3 | TP(m5 10h + air 7h + gtx 11h) 0-28 | 1 | 910.9 | 8602 | air 272, gtx 259, m5 280 | 1.10 | 1.11 |  |  | 1 | 0.85 | 2459664 | 1 request in flight, 911 ms per token each | air 4.2/6.0, gtx 6.3/6.5, m5 5.9/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | interleaved | 3 | m5 0-6 / gtx 6-13 / air 13-15 / m5 15-20 / gtx 20-26 / air 26-28 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host gtx: its 2 rank processes (s1/0, s4/0) plan 6.713 GB together (6.399 GB of ranks plus 0.315 GB for the processes) > host budget 6.500 GB |
