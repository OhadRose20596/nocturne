# Session 12, part 2, phase A: record

Work prompt: `02_VALIDATE.md`. Started 2026-12-03, 17:45, on the M5 (operator). Files: `phase_a/`.
State: A1, A2 and the compute profiles of A3 are done. The link profile, A4, A5 and phase B are not started. They wait for the VPN of the M5 to be disconnected: the timed runs of session 11 were made with it off (`../session11_measure/round.sh` stops when the default route is a VPN interface).

## A1. Same code on the three hosts

| host | commit | engine hash (first 16) |
|---|---|---|
| m5 | `4bd2178` | `9818fb551d0633ca` |
| air | `4bd2178` | `9818fb551d0633ca` |
| gtx | `4bd2178` (pulled over ssh from `23d95e1`) | `9818fb551d0633ca` |

The pc (Lior's P16v) is not at home and not reachable. It takes no part in part 2.

## A2. Idle links, 390 s without traffic

`../session11_measure/idle_pair.sh`, six cases per peer at once. GlobalProtect was connected on the M5 during both tests. LAN traffic leaves through `en0`.

| peer | who connects | keepalive | result |
|---|---|---|---|
| air | air to m5 | none | ok |
| air | air to m5 | tcp, two cases | ok, ok |
| air | m5 to air | none | ok |
| air | m5 to air | tcp, two cases | ok, ok |
| gtx | gtx to m5 | none | **dead**: the first send after the idle time ended with `Operation timed out` on the M5, and gtx received nothing |
| gtx | gtx to m5 | tcp, two cases | ok, ok |
| gtx | m5 to gtx | none | ok |
| gtx | m5 to gtx | tcp, two cases | ok, ok |

- All eight cases with keepalive pass. The fix of session 11 holds between two hosts. This is the first test of it between hosts.
- The fault of session 11 came back in one of the four cases without keepalive: the link that gtx opens to the M5. The two Air cases did not die this time. In session 11 a link from the Air to the M5 did die. So the fault is not fully reproduced, and its cause is still not established.
- Files: `idle_pair_air.txt`, `idle_pair_gtx.txt`.

Two faults of the test script, both mine, both fixed in `idle_pair.sh`:
1. The command sent to the peer kept `caffeinate -i` in one variable. The login shell of the Air is zsh, which does not split it, so the Air side never started. The first attempt shows only that (`idle_pair_air_attempt1_script_fault.txt`, not a result).
2. I edited the script while the Air test was running. bash reads a script as it goes, so the run ended with a syntax error after it had printed its twelve result lines. The results are complete. The lesson: never edit a script that is running.
The script now takes `PORT_BASE`. gtx used 50071 to 50076, because the Windows firewall rule of gtx covers 50070 to 50079.

## A3. Compute profiles, three per host (`phase_a_profile.py`, `--reprofile` each time)

Decode time per layer in ms, three profiles, and the largest spread (max minus min over the median). For the 32B shape the spread is the largest over its four kinds of layer.

| shape | host | profile 1 | 2 | 3 | spread | median used |
|---|---|---|---|---|---|---|
| 7B bf16 | m5 (MPS) | 4.34 | 3.99 | 4.17 | 8.4 percent | 4.17 |
| 7B bf16 | air (MPS) | 5.37 | 5.33 | 5.11 | 4.9 percent | 5.32 |
| 7B bf16 | gtx (CUDA) | 2.92 | 2.97 | 2.88 | 3.0 percent | 2.92 |
| 32B Q4_K_M, first kind of four | m5 | 295.8 | 299.9 | 303.6 | 2.6 percent | 299.9 |
| 32B Q4_K_M, first kind | air | 424.1 | 423.9 | 424.0 | 4.7 percent (in another kind) | 424.0 |
| 32B Q4_K_M, first kind | gtx | 117.0 | 139.1 | 104.8 | **29.3 percent** | 117.0 |

- 7B: every host is within 10 percent. The medians are in `phase_a/profiles_qwen2.5-7b-bf16_median.json`.
- 32B on gtx is over the 10 percent rule, so the median is used, as the work prompt says. Its contention measurement is not usable: 1.38, 2.54 and 4.5, where a value above 1 says two processes together were faster than one. The other hosts give 0.86 to 0.93.
- The profile sees the cost of the Q4_K_M weights: about 300 ms per layer on the M5, against 4.2 ms for a bf16 layer of the 7B model. Session 11 measured 19 s per decode step for 32B on three hosts.
- Against the hand timing of session 11 (from real runs): m5 4.17 against 4.8, air 5.32 against 6.5, gtx 2.92 against 3.0. The profile is 13 to 18 percent faster than a real run on the two Macs.
- Prefill per layer and further token on the M5 is 0.028 ms here. The part 1 profile of the M5 gave 0.094. Not explained.

Not yet measured: the link profile of the six directions. It is taken when the VPN is off.
