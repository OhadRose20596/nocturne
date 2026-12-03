# Planner table: qwen2.5-1.5b-bf16

Requester: m5. Hosts and budgets: m5 16.7 GB.
Smallest group that holds the model: 1 host. K asked: 2, K used: 2. Objective: workload rate.
Choice: the smallest group that holds the model has 1 host with the requester m5; single over m5 has the highest predicted workload rate at K = 2.

| rank | chosen | form | hosts | layout | K | tau1 ms | TTFT ms | U_h ms per token | R(1) tok/s | R(2) tok/s | R(3) tok/s | R(4) tok/s | recommended K | workload tok/s | bytes per token | what limits it at K | memory GB (planned/budget) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | single | 1 | m5 0-28 | 2 | 34.0 | 88 | m5 34 | 29.45 | 29.45 | 29.45 | 29.45 | 1 | 29.09 | 0 | m5 computes 34 ms per token | m5 3.6/16.7 |  |
