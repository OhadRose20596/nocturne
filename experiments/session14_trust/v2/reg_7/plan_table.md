# Planner table: qwen2.5-7b-bf16

Requester: m5. Hosts and budgets: m5 7.0 GB, gtx 6.5 GB.
Smallest group that holds the model: None hosts. K asked: 3, K used: 1. Objective: workload rate.
Choice: no group of these hosts holds the model within the budgets.
Left out, no answer at request time: air (TimeoutExpired: <target>', '/Users/ohadrosentswaig/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp.hostprobe --light']' timed out after 4.0 seconds).

Where the numbers come from (docs/PLANNER.md section 13):
- m5: profile from the registry, 5 minutes old
- gtx: profile from the registry, 6 minutes old
- m5 - gtx: lan link from the registry, 51 s old

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 |  | single | 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: no split of the 28 layers fits these budgets (7.0 GB together) with 1 KV slot |
| 2 |  | PP | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: no split of the 28 layers fits these budgets (13.5 GB together) with 1 KV slot |
| 3 |  | TP | 2 |  |  |  |  |  |  |  |  |  |  |  |  |  |  | not feasible: no split of the 28 layers fits these budgets (13.5 GB together) with 1 KV slot |
