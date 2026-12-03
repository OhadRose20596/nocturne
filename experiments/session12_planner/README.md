# Session 12: a partition planner that measures, predicts and chooses

Written 2026-12-03 by Claude (Cowork) with Ohad, after session 11.
Hosts for part 2: the M5, the Air, gtx. Home Wi-Fi. Part 1 runs on the M5 alone.

## Why

Until now a person chose every placement: which machines, in which order, how many layers each, where TP goes. Session 11 showed how much the choice matters on the same three machines: from 0.63 to 15.1 tokens per second for the same model.
Ohad's goal: the system decides. From the preflight it knows each machine's memory and compute speed and every link's speed. From the model it knows the sizes of the layers and of the data that crosses a cut. From these it builds a table of candidate partitions with predicted performance, and takes the best one: PP only, TP only, or a hybrid.

Decisions of 2026-12-03 (Ohad):
1. Group size first, then speed. The planner uses the smallest number of hosts whose memory holds the model, and the requester is always one of them, as a worker of the current job (it holds the first stage and the embedding). Extra hosts are never added for speed: every network hop slows a token, on Wi-Fi and more so over the internet (Ohad, 2026-12-03, following Chen's rule of 2026-12-01). Inside that group the objective is system tokens per second at a load of K requests in flight. K is a parameter.
2. Compute speed per machine: measured by a short benchmark at preflight, cached per host and model shape, refreshed when stale or on request.
3. Search space: PP with machine order and layer counts; TP inside a stage (hybrid); interleaved stages, with a penalty for two stages on one GPU (seen in session 11: P6 ranks computed three at once 42 percent of the time, devices only 7 percent); and the recommended K.
4. The comparison with llama.cpp is dropped.

## Order

| part | file | where |
|---|---|---|
| 1 | `01_BUILD_PLANNER.md` | Claude Code on the M5. Includes the backtest on the session 11 runs |
| 2 | `02_VALIDATE.md` | Claude Code on the M5 with the Air and gtx on |

## Before part 1 (Ohad, on the M5)

A stale git lock was left in the repository by a Cowork sandbox command on 2026-12-03 (`.git/index.lock`, 0 bytes). Remove it once:

```bash
rm -f .git/index.lock
```

The idle link fix of `../session11_measure/VERIFY_part2.md` section 9 is not committed. Part 2 starts by testing it between hosts. Part 1 may commit it together with its tests.

## Human steps for part 2

Same as `../session11_measure/README.md`: the Air on power with Remote Login, gtx with the Ubuntu terminal open, the M5 on power with the VPN client disconnected.
