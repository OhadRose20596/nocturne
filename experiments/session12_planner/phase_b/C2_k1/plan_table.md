# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 11.0 GB, gtx 6.5 GB, air 6.0 GB.
Smallest group that holds the model: 2 hosts. K asked: 1, K used: 1. Objective: workload rate.
Choice: the smallest group that holds the model has 2 hosts with the requester m5; PP over m5, gtx has the highest predicted workload rate at K = 1.
Compute profiles from the file experiments/session12_planner/phase_a/profiles_qwen2.5-7b-bf16_calibrated.json: session 12 part 2 phase A: the median profile times a factor per host fitted on the pipeline calibration runs CAL_p3_off, CAL_p6_off (phase_a_scale.py): {"air": 1.241, "gtx": 1.076, "m5": 1.293}.
Link profile from the file experiments/session12_planner/phase_a/links_median.json: session 12 part 2 phase A: median of three link profiles on 2026-12-03 18:35, port 50078 (phase_a/links_r1..3.json).

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 2 | m5 0-18 / gtx 18-28 | 1 | 145.8 | 322 | gtx 39, m5 98 | 6.86 | 10.19 | 10.19 | 10.19 | 2 | 6.58 | 7192 | 1 request in flight, 146 ms per token each | gtx 6.1/6.5, m5 10.0/11.0 |  |
| 2 |  | interleaved | 2 | m5 0-9 / gtx 9-14 / m5 14-23 / gtx 23-28 | 1 | 156.3 | 392 | gtx 41, m5 99 | 6.40 | 11.75 |  |  | 2 | 6.08 | 21576 | 1 request in flight, 156 ms per token each | gtx 6.4/6.5, m5 10.3/11.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | PP | 3 | m5 0-17 / air 17-18 / gtx 18-28 | 1 | 155.7 | 412 | air 8, gtx 39, m5 93 | 6.42 | 10.79 | 10.79 | 10.79 | 2 | 6.08 | 14384 | 1 request in flight, 156 ms per token each | air 1.3/6.0, gtx 6.1/6.5, m5 9.5/11.0 | not chosen: more hosts than needed |
| 4 |  | PP | 3 | m5 0-14 / gtx 14-27 / air 27-28 | 1 | 156.3 | 410 | air 23, gtx 42, m5 77 | 6.40 |  |  |  | 1 | 6.06 | 14384 | 1 request in flight, 156 ms per token each | air 1.9/6.0, gtx 6.4/6.5, m5 8.1/11.0 | not chosen: more hosts than needed |
| 5 |  | PP | 2 | m5 0-20 / air 20-28 | 1 | 191.1 | 377 | air 69, m5 109 | 5.23 |  |  |  | 1 | 5.06 | 7192 | 1 request in flight, 191 ms per token each | air 5.2/6.0, m5 10.9/11.0 | not chosen: predicted no faster than the chosen layout |
| 6 |  | hybrid | 3 | m5 0-20 / TP(air 9h + gtx 19h) 20-28 | 1 | 312.1 | 1494 | air 85, gtx 85, m5 109 | 3.20 |  |  |  | 1 | 2.84 | 244528 | 1 request in flight, 312 ms per token each | air 1.8/6.0, gtx 3.6/6.5, m5 10.9/11.0 | not chosen: more hosts than needed |
| 7 |  | hybrid | 3 | TP(m5 11h + gtx 17h) 0-19 / air 19-28 | 1 | 512.4 | 2000 | air 76, gtx 188, m5 192 | 1.95 |  |  |  | 1 | 1.77 | 568168 | 1 request in flight, 512 ms per token each | air 5.7/6.0, gtx 6.4/6.5, m5 4.3/11.0 | not chosen: more hosts than needed |
| 8 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 1 | 611.5 | 3266 | air 195, gtx 39, m5 199 | 1.64 | 1.79 | 1.79 | 1.79 | 1 | 1.42 | 539400 | 1 request in flight, 612 ms per token each | air 4.4/6.0, gtx 6.1/6.5, m5 5.8/11.0 | not chosen: more hosts than needed |
| 9 |  | TP | 2 | TP(m5 17h + gtx 11h) 0-28 | 1 | 661.5 | 2520 | gtx 259, m5 321 | 1.51 | 1.53 |  |  | 1 | 1.38 | 819888 | 1 request in flight, 661 ms per token each | gtx 6.3/6.5, m5 9.8/11.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 10 |  | TP | 2 | TP(m5 18h + air 10h) 0-28 | 1 | 890.7 | 4748 | air 293, m5 326 | 1.12 | 1.14 |  |  | 1 | 0.98 | 819888 | 1 request in flight, 891 ms per token each | air 5.9/6.0, m5 10.3/11.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 11 |  | TP | 3 | TP(m5 10h + air 7h + gtx 11h) 0-28 | 1 | 910.9 | 8602 | air 272, gtx 259, m5 280 | 1.10 | 1.11 |  |  | 1 | 0.85 | 2459664 | 1 request in flight, 911 ms per token each | air 4.2/6.0, gtx 6.3/6.5, m5 5.9/11.0 | not chosen: more hosts than needed |
| 12 |  | interleaved | 2 | m5 0-10 / air 10-14 / m5 14-24 / air 24-28 |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: the memory check rejects it: over budget: host m5: its 2 rank processes (s0/0, s2/0) plan 11.230 GB together (10.810 GB of ranks plus 0.419 GB for the processes) > host budget 11.000 GB |
| 13 |  | interleaved | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: a host with one layer cannot hold two stages |
