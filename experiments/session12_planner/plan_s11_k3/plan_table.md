# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, gtx 6.5 GB, air 6.0 GB.
Smallest group that holds the model: 3 hosts. K asked: 3, K used: 3. Objective: workload rate.
Choice: the smallest group that holds the model has 3 hosts with the requester m5; PP over m5, gtx, air has the highest predicted workload rate at K = 3.
Compute profiles from the file experiments/session12_planner/hand_timing_7b.json: session 11 hand timing: placements/README.md (decode per layer, head), prefill per further token from TM_p3_7b_r2; contention 1.0 (not measured in session 11).
Link profile from the file experiments/session12_planner/links_s11.json: session 11 part 2: median over the link probes of the 7B result runs on three hosts (P3, P6, T3, H2).

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | PP | 3 | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 145.3 | 487 | air 47, gtx 36, m5 48 | 6.88 | 13.76 | 20.64 | 20.83 | 3 | 17.68 | 14384 | 3 requests in flight, 145 ms per token each | air 4.4/6.0, gtx 6.2/6.5, m5 6.3/7.0 |  |
| 2 |  | PP | 3 | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 148.6 | 466 | air 52, gtx 34, m5 48 | 6.73 | 13.46 | 19.23 | 19.23 | 3 | 16.84 | 14384 | air computes 52 ms per token | air 4.3/6.0, gtx 6.3/6.5, m5 6.3/7.0 | not chosen: predicted no faster than the chosen layout |
| 3 |  | interleaved | 3 | m5 0-5 / gtx 5-11 / air 11-14 / m5 14-19 / gtx 19-25 / air 25-28 | 3 | 159.9 | 532 | air 47, gtx 36, m5 48 | 6.25 | 12.50 | 18.76 |  | 3 | 15.90 | 35960 | 3 requests in flight, 160 ms per token each | air 4.7/6.0, gtx 6.4/6.5, m5 6.7/7.0 | not chosen: predicted no faster than the chosen layout |
| 4 |  | hybrid | 3 | m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 3 | 391.4 | 2281 | air 160, gtx 153, m5 53 | 2.56 | 3.05 | 3.05 | 3.05 | 2 | 2.81 | 503440 | the TP group of air, gtx is held 328 ms per token | air 3.7/6.0, gtx 6.4/6.5, m5 6.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 5 |  | hybrid | 3 | TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 453.6 | 2942 | air 66, gtx 168, m5 174 | 2.20 | 2.69 | 2.69 | 2.69 | 2 | 2.42 | 568168 | the TP group of m5, gtx is held 372 ms per token | air 5.8/6.0, gtx 6.3/6.5, m5 4.8/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 6 |  | hybrid | 3 | TP(m5 16h + air 12h) 0-18 / gtx 18-28 | 3 | 457.1 | 2342 | air 178, gtx 34, m5 177 | 2.19 | 2.45 | 2.45 | 2.45 | 2 | 2.29 | 539400 | the TP group of m5, air is held 409 ms per token | air 4.6/6.0, gtx 6.3/6.5, m5 6.0/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
| 7 |  | TP | 3 | TP(m5 11h + air 7h + gtx 10h) 0-28 | 3 | 652.0 | 6816 | air 245, gtx 229, m5 253 | 1.53 | 1.56 | 1.56 | 1.56 | 1 | 1.34 | 2459664 | the TP group of m5, air, gtx is held 641 ms per token | air 4.5/6.0, gtx 6.0/6.5, m5 6.6/7.0 | not chosen: a pipeline fits on these hosts, so no TP group is needed |
