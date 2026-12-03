# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, gtx 4.0 GB, air 6.0 GB.
Smallest group that holds the model: 3 hosts. K asked: 3, K used: 2. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; hybrid over m5, gtx, air has the highest predicted workload rate at K = 2; K was lowered from 3 to 2: the KV caches of 3 requests do not fit this group.
Compute profiles from the file experiments/session12_planner/phase_a/profiles_qwen2.5-7b-bf16_calibrated.json: session 12 part 2 phase A: the median profile times a factor per host fitted on the pipeline calibration runs CAL_p3_off, CAL_p6_off (phase_a_scale.py): {"air": 1.241, "gtx": 1.076, "m5": 1.293}.
Link profile from the file experiments/session12_planner/phase_a/links_median.json: session 12 part 2 phase A: median of three link profiles on 2026-12-03 18:35, port 50078 (phase_a/links_r1..3.json).

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | hybrid | 3 | TP(m5 18h + gtx 10h) 0-19 / air 19-28 | 2 | 538.2 | 2707 | air 76, gtx 173, m5 218 | 1.86 | 2.24 |  |  | 2 | 1.93 | 568168 | the TP group of m5, gtx is held 446 ms per token | air 5.8/6.0, gtx 3.9/4.0, m5 6.9/7.0 |  |
| 2 |  | hybrid | 3 | m5 0-11 / TP(air 17h + gtx 11h) 11-28 | 2 | 506.8 | 3914 | air 210, gtx 156, m5 60 | 1.97 | 2.31 |  |  | 2 | 1.88 | 503440 | the TP group of air, gtx is held 433 ms per token | air 6.0/6.0, gtx 3.9/4.0, m5 6.7/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | hybrid | 3 | TP(m5 15h + air 13h) 0-23 / gtx 23-28 | 2 | 746.8 | 5977 | air 254, gtx 24, m5 249 | 1.34 | 1.41 |  |  | 1 | 1.20 | 683240 | the TP group of m5, air is held 708 ms per token | air 6.0/6.0, gtx 3.8/4.0, m5 6.9/7.0 | not chosen: predicted no faster than the chosen layout |
| 4 |  | PP | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: no split of the 28 layers fits these budgets (17.0 GB together) with 2 KV slots |
| 5 |  | TP | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: no split of the 28 layers fits these budgets (17.0 GB together) with 2 KV slots |
| 6 |  | PP | 3 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: no split of the 28 layers fits these budgets (17.0 GB together) with 2 KV slots |
