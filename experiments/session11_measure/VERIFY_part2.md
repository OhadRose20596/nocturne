# Session 11 part 2: verification record

Written 2026-12-02 by Claude Code on the M5, while doing `02_EXPERIMENTS.md`.
Hosts: the M5 (operator, coordinator and a rank), the Air, gtx. Home Wi-Fi. No engine file was changed in part 2.
The results are in `experiments/RESULTS.md`, section "Session 11: one measurement, three machines". This file holds the checks and the deviations.

## 1. Phase A

| step | result |
|---|---|
| A1 SHA and engine hash | The same commit on the M5 and gtx at every stage (`c4882ac`, then `b0d4240`, then `1a1dec4` for the result runs). The Air reads the repository through iCloud and showed the same commit. Engine hash `6c87d19856f07c15` on all three. The operator compares the engine hash on every host before every run |
| A1 torch | M5 2.14.1 (MPS). Air 2.15.0 (MPS). gtx 2.14.1+cu126 (CUDA, GTX 1070). Nothing installed or upgraded |
| A2 join check, gtx | Every check passes except `llama_cpp` (FAIL: `llama-server` is not built there) and the link check (SKIP). The torch engine does not use llama.cpp |
| A2 join check, Air | The checks before the repository step pass. The repository step ran `git status` on the iCloud folder and did not return in 7 minutes. I ended my own processes there and checked that no git lock file was left. The commit and the engine hash of the Air were read directly instead |
| A3 clocks | Offset to `time.apple.com`, measured only, nothing set: M5 +129.1 ms, Air +1.8 ms, gtx +14.2 ms. The M5 was expected near 3.6 ms. At the start of each round: `clocks/rounds.txt` |
| A4 unit tests | `test_session11_measure.py` and `test_session11_report.py`: 68 passed, 8 skipped on the Air (MPS) and on gtx (`NOCTURNE_TEST_DEVICE=cuda`) |
| A5 check runs | `A5_p3_15b_wifi_r1` and `A5_t3_15b_wifi_r1` on the 1.5B model with every new flag. Card renders, partition exact, every link matched, probe present on every link (11 to 31 MB/s per direction, round trip 5.5 to 9.5 ms). Clock bound of the run alignment: 2.9 ms (gtx), 3.9 ms (Air) |

The OS clock offsets above do not enter the run numbers. The engine aligns the three clocks inside each run with its own probe over the run's links, and reports the bound per run.
The offset of gtx moved during the evening (+14 ms, +63 ms, +84 ms). WSL2 takes its clock from the Windows host.

## 2. Deviations from the text of `02_EXPERIMENTS.md`

1. **A5 expected `tx_send` spans on gtx in the P3 check run. There are none.** A pipeline stage sends its HIDDEN frame inline, always. The helper thread exists only for the all-reduce frames of a TP group. So a second check run was added, a TP group over the three hosts (`A5_t3_15b_wifi_r1`). It shows 228 `tx_send` spans on gtx, the largest frame 239,640 bytes, above the Linux inline limit of 212,992 bytes.
2. **A5 expected the tokens to equal the M5 loopback run.** They are equal at the level of the criterion only: 8 of 8 eval prompts identical. The long prompts diverge, and the first step logits differ by up to 0.58. Three different devices compute the layers, where the loopback run has one. This is the "seven of eight" rule of session 10, not "every token".
3. **E1 runs on the 1.5B model, not on the P3 placement of the 7B model.** Reason: section 3. So `E1_warm` and `P3_off` are not the same setting here. E2 to E6 use the 7B model.
4. **The 7B placements were shipped into the slice caches before round 1** by one short run each (`preship.sh`, runs `PS_*`). The result runs of the 7B model ship 0 bytes. Reason: section 3.
5. **The M5 budget is 7.0 GB, not 6.5.** With 6.5 the planner refuses P6 with three requests in flight (6.65 GB). All four 7B placements use 7.0 so that they are comparable.

## 3. Finding: a link that is idle for more than about 300 s can be dead afterwards

Seen in the engine:

- `TM_p3_7b_r1` (7B, pipeline m5, gtx, air, cold caches). Shipping to gtx took 386 s (4.20 GB; the Air got 5.29 GB in 167 s). The pipeline link between gtx and the M5 carried nothing in that time. The first warm-up request never returned. After 14 minutes the link was `CLOSED` on the M5 (`lsof`) and `ESTABLISHED` on gtx (`ss`). The coordinator waited in `recv`. No error anywhere. The stall check did not fire. Ended by hand with SIGTERM to the coordinator; the operator then cleaned up all three hosts. The folder has `ABORTED.txt`.
- `TM_p3_7b_r2`, the same placement with warm caches: completed.
- `PS_h2_7b_r1` (hybrid, cold caches, 437 s of shipping): failed with `LinkLost: peer closed the connection`. `PS_h2_7b_r2` with warm caches: completed.
- `PS_t3_7b_r1` (one TP group, 460 s of shipping): completed. In a TP group both ends of a link send first.

Seen with plain sockets. One TCP connection per case, nothing sent during the idle time:

| who connected | who accepted | idle | who sent first after it | result |
|---|---|---|---|---|
| gtx | M5 | 30, 120, 240, 270, 300 s | M5 | fine |
| gtx | M5 | 300 s | gtx | fine |
| gtx | M5 | 330 s | M5 | M5: "Socket is not connected". gtx: connection reset |
| gtx | M5 | 390 s | M5 | M5: "Socket is not connected". gtx: nothing arrived |
| gtx | M5 | 390 s | gtx | M5 received it and answered. gtx: connection reset |
| M5 | gtx | 300 s | either | fine |
| M5 | gtx | 390 s | M5 | fine |
| M5 | gtx | 390 s | gtx | M5: "Socket is not connected". gtx: end of stream |
| Air | M5 | 390 s | M5 | M5: "Socket is not connected". Air: connection reset |
| Air | M5 | 390 s | Air | M5 received it and answered. Air: connection reset |
| Air | gtx | 390 s | either | fine |
| gtx | Air | 390 s | gtx | fine |
| gtx | Air | 390 s | Air | time out, nothing arrived at gtx |

What this shows: the limit is between 300 and 330 s on connections that end at the M5. No Windows machine is needed for it (Air to M5 fails). A second effect is on gtx: after 390 s a frame towards a connection that gtx opened does not arrive.
What it does not show: the cause. Nothing was changed on any host to look for it (no firewall, no system setting).

What part 2 did about it, without touching the engine: the two items 3 and 4 of section 2. In the result runs no link is idle for more than about two minutes.

**Engine bug to fix in a separate, approved step.** The engine has no keepalive on idle links and no time limit that turns a dead link into an error. A cold run of a large model can hang without a message, or fail at the first request. Until it is fixed, a cold 7B run over this Wi-Fi needs a pre-ship run.

## 4. Shipping numbers of the 7B model (not result rows)

From `TM_p3_7b_r1`, both ranks receiving at once from the M5: the Air 5.285 GB in 167 s (31.6 MB/s), gtx 4.195 GB in 386 s (10.9 MB/s). The E1 runs on the 1.5B model give the repeated numbers.

## 5. Phase B: the runs

- Three rounds on 2026-12-02: 19:57 to 20:45, 20:46 to 21:34, 21:35 to 22:25. 16 runs per round, 48 in all. 2 hours 28 minutes. Under the 6 hour limit, so no config was dropped.
- Order inside a round: `S1_off`, `E1_cold`, `E1_warm`, the four P3 configs, the four P6 configs, the three T3 configs, `H2_off`, `H2_best` (`round.sh`).
- After every run `check_run.py` checked: outcome completed, every correctness criterion met, frames per step as predicted, prefill frames as predicted, the device state partition exact, no unmatched link, every rank aligned, link probe present, run card written. All 48 passed. No retry was needed.
- Every record has commit `1a1dec4`, a clean tree and the engine hash `6c87d19856f07c15`. No file under `nocturne/engines` was touched between the first and the last run.
- `H2_best` used `--slots 3`. Round 1 picked it: the P3 config with the highest tokens per second in round 1 (`h2best.flags`).
- Clocks at the start of each round, measured only (`clocks/rounds.txt`): M5 +70, +99, +122 ms. Air +1.5, +0.3, -1.0 ms. gtx +63, +84, +105 ms. Not set: it needs sudo and Ohad.
- Link probe against round 1, per link and direction, 178 probes per round: 7 in round 2 and 4 in round 3 differ by more than a factor of two, the largest 5.4 (`probe_drift.py`). Written down and kept going, as the work prompt says.
- No engine process and no folder under `~/.nocturne/cache_cold` was left on any host after each round.

## 6. Phase C: the reports

- `reports.sh P3_s3 T3_pair_async` builds the six reports and the two extra figures (`figs_part2.py`). `tables_part2.py` prints the tables of `experiments/RESULTS.md` from `report.csv`, so no number there was typed by hand.
- Best PP and best TP by the rule fixed before the runs. PP: `P3_s3` has the highest mean (15.14). `P3_all` (14.04) overlaps it; `P3_s3` also has the lower device seconds per token. TP: the three configs overlap in tokens per second; `T3_pair_async` has the highest mean and the lowest device seconds per token.
- Thread time. The work prompt says to mark the compute numbers of the Macs in configs with `--async-send`. `docs/MEASUREMENT.md` section 3.1 says the same of CUDA, and gtx shows it (compute share 62 percent in `P3_s3`, 42 in `P3_all`; 20 in `T3_off`, 6 in `T3_pair_async`). So every device of those configs is marked.
- The chart for Chen has three panels: best PP, best TP, and TP with the options off. The third is there because the compute rows of best TP are thread time.
- In that chart all panels share one time scale. Five decode steps of one request take 0.9 s in best PP and 11.3 s in best TP, so the black line marks the five steps and the PP panel shows more of its run.

## 7. Things for Ohad

1. The engine fix for idle links (section 3) needs an approved step.
2. The Air has 22 GB of slices in `~/.nocturne/cache` (the 7B placements and the 1.5B model) and 14 GB of free disk. Delete the cache there only if the space is needed; the next 7B run then ships again.
3. The M5 and gtx clocks are 100 ms or more from the NTP server. The run numbers do not depend on it. `scripts/17_timesync.sh --set` needs sudo.
4. `llama-server` is not built on gtx. Only the llama.cpp cells need it.

## 8. X32, the 32B run added by Ohad after the matrix

- Asked through the parent session at about 22:45, after the records were pushed and after the keep-awake step had already been done. The Air and gtx still answered, so the runs were made; the operator started `caffeinate` again on both Macs.
- Plan: `X32_pp3_q4km_32b.yaml` passes the planner at the default limits. Disk before the run: gtx 831 GB free, the Air 15 GB.
- Deviation from the request: run 1 did not use `--cold-cache`. That option removes its folder when the run ends, so the warm run would have shipped again, and every run that ships this model hangs afterwards (section 3). Run 1 used the normal cache, which held nothing of this model.
- `X32_cold_r1`: shipping completed in 499.5 s. The warm-up request then hung. After 3 minutes the link gtx to M5 was `CLOSED` on the M5 and `ESTABLISHED` on gtx, GPU load on gtx 1 percent. Ended with SIGTERM to the coordinator. This is the third run lost to the idle link bug (`TM_p3_7b_r1`, `PS_h2_7b_r1`).
- `X32_warm_r1`: completed. `check_run.py` reports one failure, "no reference was compared". No 32B reference exists. Every other check passes.
- Stop rule of the request: no decode step over 60 s (19 s), no added swap on the M5, no lost link in the warm run.
- After the runs: no engine process on any host, no folder under `~/.nocturne/cache_cold`.

## 9. The idle link fix (2026-12-03, approved by Ohad, made after part 2)

State: the change is made and tested on the M5. It is **not yet shown to keep a link alive over the Wi-Fi**, because the Air and gtx were asleep. It is not committed.

- **Change.** `transport.keepalive`, called for every `Link`: `SO_KEEPALIVE`, first probe after 30 s without traffic, then every 10 s, 6 probes. A peer that stops answering fails the socket after 90 s, and a blocked receive ends with an error. No frame kind, no flag, no counter. Engine hash `6ed6510a12e28711` (was `6c87d19856f07c15`), so every host needs the new commit before the next run.
- **Tests.** `tests/bench/test_idle_links.py`, 5 tests: the values against the 300 s limit, both ends of a link, the links the engine opens and accepts, the bytes and counters of a frame unchanged, a socket that refuses the option. Whole suite in the engine Python: 546 passed, 12 skipped.
- **Mutations.** `mutations_round10.json`: 6 of 6 caught (name `idle links` in `mutate.py`).
- **The M5 alone does not show the bug.** `idle_link.py`, six connections at once, each idle for 390 s: M5 to its own Wi-Fi address without keepalive (either end sends first), with TCP keepalive (either end first), with a line sent every 30 s, and one over `127.0.0.1` without keepalive. All 12 ends: `ok`. So the dead link needs a second host. The cause is still not established.
- **Seen on the M5, not tested as a cause:** two network extensions are active (Microsoft Defender, GlobalProtect) and the application firewall is on. Every failing case of section 3 has the M5 at one end or gtx as the connecting side.

Not verified by a run:

1. That the probes keep a link between two hosts alive past 300 s. The test is ready: `bash experiments/session11_measure/idle_pair.sh <ssh target> <peer python> <peer address>`. It runs six connections at once for 390 s, with and without keepalive, in both connect directions. Expected if the fix works: the two cases without keepalive fail as in section 3, the four with it are `ok`.
2. That a peer which vanishes turns into an error after 90 s. No test here can make a peer vanish without sudo.
3. A cold 7B or 32B run that ships for more than 300 s and then computes.

If case 1 fails, the kernel probes do not count as traffic for whatever closes the link. Then the engine needs a frame of its own on idle links, which is a larger change (the receivers that wait with `select` must skip it).
