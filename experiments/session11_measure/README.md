# Session 11: one measurement for every run, then PP against TP on three machines

Written 2026-12-02 by Claude (Cowork) with Ohad, after the meeting with Chen on 2026-12-01.
Hosts: the M5 (operator and coordinator), the Air, gtx. Home Wi-Fi only. Lior's pc is not used.
This session replaces session 10 parts 2 and 4 (CUDA pair) and the old session 11 line of `../session10_cuda_pair/ROADMAP.md`. The pair work waits until the pc is available.

## Why

Chen on 2026-12-01:
1. The overlap chart (gray against blue) looked like a bug. It was presented as "weights sent again for every prompt" against "weights sent once", but the bars were the overlap options off against on (`deck_2026-11-30/figs.py`: `OVc3_gtx_pp4_off_l3_r1` against `OVc3_gtx_pp4_s3_async_l3_r1`, `OVc_pair_*`). One run each, no repeats. Weight shipping and overlap are two separate questions and need two separate experiments and charts.
2. Charts: the same color means the same thing on every device. Stacked panels share one time scale. The title says PP or TP.
3. He wants the best TP run against the best PP run in the per device chart, with totals of compute, communication and idle time.
4. Decided: the smallest group of workers that suffices. PP first. TP only with the smallest split that makes a stage fit.

Ohad adds: every run must give the same set of outputs (per machine compute, bytes and time on the network, aligned clocks, the time line split into setup, prefill and decode), repeated runs must give a mean, and we must see whether interleaved PP stages, TP and the overlap options pay off on three real machines.

## Order

| part | file | where | machines |
|---|---|---|---|
| 1 | `01_BUILD_MEASURE.md` | Claude Code on the M5 | the M5 alone, short checks on the Air and gtx at the end |
| 1b | `01b_BEFORE_PART2.md` | Claude Code on the M5 | the M5 alone |
| 2 | `02_EXPERIMENTS.md` | Claude Code on the M5 | the M5, the Air, gtx |

Part 2 starts only after part 1 passed its gate and its review findings are closed.

## Human steps for part 2 (Ohad)

The Air:
1. Power cable in, lid open, same Wi-Fi as the M5.
2. Remote Login on (System Settings, General, Sharing).

gtx:
1. Power on, Windows signed in, same Wi-Fi.
2. Open the Ubuntu (WSL) terminal and leave it open. If ssh is not running:

```bash
sudo systemctl enable --now ssh
```

The M5:
1. Power cable in. Close heavy apps. VPN client disconnected.
2. Once, in Terminal (else `/usr/bin/git` stops and a run records no SHA):

```bash
sudo xcodebuild -license accept
```

3. Commit and push this README and `02_EXPERIMENTS.md` (edited by Cowork after part 1b), then start Claude Code in the `nocturne` repo and give it `experiments/session11_measure/02_EXPERIMENTS.md`.

Claude Code asks before any sudo step (clock set) and before deleting a cache folder.
