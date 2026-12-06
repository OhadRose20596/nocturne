# Session 13: a worker with no discrete GPU

Work prompts: `01_BUILD.md` (part 1, built and measured alone) and `02_PLACEMENTS.md` (part 2, the host inside real placements).
Part 1 record: `VERIFY.md`, `REVIEW.md`, `PREDICTIONS.md`. Part 2 record: `PHASE_A.md`, `PHASE_B.md`, `VERIFY_part2.md`, `FOR_CHEN.md`.

## The hosts of part 2 (2026-12-06, evening)

| name in peers.yaml | machine | device | torch | role |
|---|---|---|---|---|
| m5 | Mac M5, 24 GB | mps | 2.14.1 | operator, coordinator, rank |
| air | MacBook Air M3, 16 GB | mps | 2.15.0 | rank |
| gtx | GTX 1070, 8 GB, WSL2 | cuda | 2.14.1+cu126 | rank |
| surface | Surface, i5-8250U, 8 GB, WSL2 (cap 6 GB) | cpu | 2.15.0+cpu | rank, called nd in the work prompt |

All four on the home Wi-Fi. Git SHA `f8e349e` and engine hash `1605aa29d6e8dd7b` on all four at the start (A1).

## The Surface in the runs

- Device `cpu`. The UHD 620 is not on the XPU list of torch.
- Compute dtype bfloat16, the fastest decode mode of part 1 (M1). The 7B model is safetensors in bf16, so residency does not apply to it.
- 4 threads, the default of torch on this host and the pick of part 1 (M2).
- Memory budget 2.13 GB, as measured in part 1 (C3). The probe of this evening gives 2.24 GB (5.11 GiB free).
- On AC power. Windows power plan: Balanced. The work prompt asks for a performance plan. Windows settings are Ohad's, so the plan was recorded and not changed.
- Room and position: not stated by Ohad for this evening. The host is on `Ohad_5` (5 GHz) at 192.168.1.147, as in part 1.

## Keeping the hosts awake (Ohad's request for this session)

The M5 and the Air run `caffeinate -dimsu`. gtx and the Surface have Windows sleep on AC power set to never. At the end of the session the keep-awake processes are stopped and the hosts are sent to sleep.
