# Placements of session 11 part 2

Written 2026-12-02, before round 1. Model: Qwen2.5 7B Instruct bf16 (`qwen2.5-7b-bf16`, 15.23 GB of weights, 28 layers, 28 heads, 4 KV heads).
Every file here was checked with the planner:

```bash
~/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp plan --placement experiments/session11_measure/placements/<file>.yaml
```

## Model check (section 2 of `02_EXPERIMENTS.md`)

- Shipping supports the model: the timing run below shipped 9.48 GB of safetensors slices to gtx and the Air.
- One decode step on the M5 alone: 139 ms on the long prompts of `R0_qwen2.5-7b-bf16_mps_r3` (session 6). Under 300 ms. `S1_off` measures it again.

So the 7B model is used for E2 to E6. E1 uses the 1.5B model. The reason is in `VERIFY_part2.md` (a link with gtx that is idle for more than 300 s is dead afterwards, and a cold 7B run ships to gtx for longer than that).

## Budgets

`host_budget_gb: {m5: 7.0, gtx: 6.5, air: 6.0}`. The model plans at 15.58 GB on one rank.
No host holds it (largest budget 7.0). No pair holds it (m5 and gtx 13.5, m5 and air 13.0, gtx and air 12.5). The three together hold 19.5.
The gtx budget is also a real limit: the card has 8 GB, Windows uses 0.7 to 0.9 GB of it, and a rank process costs about 0.4 GB beside its tensors.
The M5 budget is 7.0 and not 6.5 so that P6 with three requests in flight passes the planner (two rank processes and three KV caches: 6.65 GB).

## Layer timing

Run `TM_p3_7b_r2` (`TM_p3_7b_bf16_timing.yaml`: m5 10 layers and the embedding, gtx 9 layers, air 9 layers and the output head; home Wi-Fi, 60 decode steps).
Compute time of one decode step per rank, from the compute spans of the time line:

| device | layers in the run | compute per decode step, median (p10 to p90) | per layer |
|---|---|---|---|
| m5 mps | 10, embedding | 47.6 ms (45.1 to 52.3) | 4.8 ms |
| gtx cuda | 9 | 26.8 ms (26.3 to 33.0) | 3.0 ms |
| air mps | 9, output head | 66.5 ms (64.8 to 71.7) | about 6.5 ms, with about 8 ms for the head |

The split of the Air's time into layers and head is an estimate. The head costs about 7 ms on the M5 (139 ms for 28 layers and the head, 4.8 ms per layer); 8 ms is assumed for the Air.
`TM_p3_7b_r1` is the same run with a cold cache. It hung after shipping and was ended by hand (`ABORTED.txt` in its folder).

## The choice

Equal stage times without a memory limit would be about 9, 14 and 5 layers (m5, gtx, air). gtx cannot hold 14 layers (6.5 GB of weights).
With gtx at 12 layers (5.59 GB), the largest count that leaves about 1.5 GB of the card free:

| host | layers | expected compute per decode step |
|---|---|---|
| m5 | 10 (0 to 9), embedding | 48 ms |
| gtx | 12 (10 to 21) | 36 ms |
| air | 6 (22 to 27), output head | 47 ms |

The stages are within 25 percent of each other. The next choices (11, 11, 6 and 10, 11, 7) have a slowest stage of 52 and 54 ms.

| id | file | layout |
|---|---|---|
| S1 | `S1_7b_bf16_single.yaml` | one rank on the M5, no budget |
| P3 | `P3_7b_bf16_pp3.yaml` | m5 layers 0 to 9 and the embedding, gtx 10 to 21, air 22 to 27 and the head |
| P6 | `P6_7b_bf16_pp6_interleaved.yaml` | the same number of layers per host, two stages each: m5 0 to 4, gtx 5 to 10, air 11 to 13, m5 14 to 18, gtx 19 to 24, air 25 to 27 and the head |
| T3 | `T3_7b_bf16_tp3.yaml` | one group over all layers. Shares 10, 11, 7 of 28 (m5, gtx, air). Planned bytes 5.48, 6.00 and 3.81 GB |
| H2 | `H2_7b_bf16_hybrid.yaml` | stage 0 on the m5 (layers 0 to 9, embedding), stage 1 a group of air and gtx (layers 10 to 27, head), shares 11 and 17 of 28 |

T3 shares. The speed ratio of the three devices (one over the time per layer) is 0.30, 0.48, 0.22. gtx cannot take 0.48 of the model (7.3 GB).
gtx is held at the largest share its budget allows (11 of 28, 6.00 GB planned). The rest is divided between the M5 and the Air by their ratio (10 and 7).
H2 shares. The ratio of gtx to the Air is 0.69 to 0.31. gtx is held at 17 of 28 (5.78 GB planned), the Air gets 11.

The other files are checks, not result rows: `A5_*` (phase A, 1.5B), `TM_*` (the timing run), `S11_q8_15b_tp3_p512.yaml` (part 1).
E1 uses `A5_p3_15b_bf16_wifi.yaml` (1.5B: m5 9 layers, gtx 10, air 9).
