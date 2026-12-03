# The partition planner: how it decides, and how close it is

For Chen. One page. 2026-12-03. Three machines on home Wi-Fi: M5 (requester), MacBook Air M3, a GTX 1070 PC. Model: Qwen2.5-7B bf16, 28 layers.

## How it decides

1. **It measures.** A short benchmark on each machine gives the time of one layer. A probe gives the round trip and the rate of every link. The model file gives the bytes of each layer.
2. **It builds every layout.** Pipelines in every machine order, with the layer counts searched. Hybrids with a TP group inside a stage. Interleaved pipelines. The engine's own memory check rejects what does not fit.
3. **It predicts.** A cost model gives the time of one token for each layout. A small event simulation of the real workload gives tokens per second with K requests in flight.
4. **It chooses by a fixed rule.** First the smallest group of machines whose memory holds the model, with the requester in it. Then the highest predicted rate. A TP group only when no pipeline fits (your rule of 2026-12-01).

## Its candidates for the three machines (memory budgets 7.0, 6.5, 6.0 GB, three requests in flight)

| rank | form | layout | predicted tok/s | measured tok/s, three runs | note |
|---|---|---|---|---|---|
| 1, chosen | pipeline | M5 0-10 / Air 10-18 / GTX 18-28 | 15.9 | 17.5 (15.2 to 18.8) | |
| 2 | pipeline | M5 0-10 / GTX 10-22 / Air 22-28 | 15.8 | 14.4 (12.5 to 17.8) | the placement we made by hand in session 11 |
| 3 | hybrid | TP(M5 + GTX) 0-19 / Air 19-28 | 2.1 | 2.8 (2.7 to 2.9) | not chosen: a pipeline fits |
| 4 | hybrid | M5 0-11 / TP(Air + GTX) 11-28 | 2.1 | not run at this K | not chosen: a pipeline fits |
| 5 | hybrid | TP(M5 + Air) 0-18 / GTX 18-28 | 1.5 | not run | not chosen: a pipeline fits |
| 6 | TP | TP(M5 + Air + GTX) 0-28 | 0.85 | not run with this workload (0.77 to 0.81 on a short one today) | not chosen: a pipeline fits |

The planner reaches the hand placement without a person. The two pipeline orders differ by less than the run to run spread.

## Predicted against measured, all cases

| case | what the planner chose | K | predicted | measured | error |
|---|---|---|---|---|---|
| three machines needed | pipeline of three | 1 | 5.9 | 5.7 | +3 % |
| three machines needed | pipeline of three | 3 | 15.9 | 17.5 | -9 % |
| the M5 has room for 18 layers | pipeline of two, M5 and GTX | 1 | 6.6 | 7.4 | -11 % |
| the same | pipeline of two, M5 and GTX | 3 | 10.0 | 12.9 | -23 % |
| the GTX has only 4 GB | hybrid, TP(M5 + GTX) then Air | 2 | 1.9 | 2.2 | -12 % |
| 32B Q4_K_M, default budgets | pipeline of two, M5 46 layers and GTX 18 | 1 | 0.065 | 0.060 | +8 % |

Median error over the 11 predicted configs: 11 percent. 33 runs of 7B, one of 32B.

## What the runs say

- **Two machines beat three when one request is in flight** (7.4 against 5.6 to 5.8). Each extra machine is one more Wi-Fi hop per token. **Three beat two when three requests are in flight** (17.5 against 12.9). The rule "smallest group first" is right at K = 1 and costs 35 percent at K = 3. The planner predicted both directions.
- **TP only when memory forces it.** With 4 GB on the GTX no pipeline fits, and the planner takes a TP group of two. It gives 2.2 tokens per second. The pipeline that the memory limit forbids gives 12.4.
- **The model is weakest on TP and on an idle GPU.** A Mac computes a step up to 30 percent slower when it waits long between steps than in the back to back benchmark. All-reduce among three machines waits about twice as long as among two.
- **32B.** One token takes 16.6 s, nearly all of it compute on the M5 (14.2 s for 46 quantized layers). The benchmark sees this cost within 10 percent.

Details: `PHASE_A.md`, `PHASE_B.md`, `PREDICTIONS.md` in this folder. `docs/PLANNER.md` for the model.
