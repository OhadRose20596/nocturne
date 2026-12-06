# Session 13 part 1: predictions

Written before the runs they predict. Each block has the time it was written. Nothing here is edited after a run. Outcomes are in `VERIFY.md` and in `experiments/RESULTS.md`.

## A. Verify on the M5 (written 2026-12-04 06:48, before `after.sh` ended and before any cpu run of this session)

Known before: the two "before" runs (2.263 and 2.289 tokens per second, 61 frames per decode step). The session 6 reference `R0_qwen2.5-1.5b-bf16_cpu_r1` (same torch 2.14.1): 46.9 ms per decode step on the M5 cpu, planned 3.26 GB. The host probe on the M5: one product 8960 x 1536 for one token takes 0.26 ms in bf16 and 0.66 ms in fp32 on the cpu; for 64 tokens 9.9 ms in bf16 and 1.5 ms in fp32. Free RAM on the M5 now: about 7.4 GB of 24 GB.

| # | what | prediction |
|---|---|---|
| A1 | `B_hybrid_after_r1`, `r2` against `B_hybrid_before_r1` | every token equal on all 11 prompts, logit difference 0.0, 61 frames per decode step, tokens per second within 3 percent of the mean of the two before runs (2.276) |
| A2 | `C05_cpu_bf16_r1`, `C15_cpu_bf16_r1` against the session 6 cpu references (same device, dtype, torch) | every token equal, logit difference 0.0. The engine change does not touch the numbers of a cpu rank in the run's dtype |
| A3 | the same two runs against the mps references | 8 of 8 eval prompts equal. The long prompt may leave the reference late (after token 30) or not at all |
| A4 | `C05_cpu_fp32_r1` against both references | 8 of 8 eval prompts equal. First logit difference below 0.5. Faster prefill than bf16 on the cpu, slower decode |
| A5 | `C15_cpu_bf16_r1` and the RAM budget | planned 3.26 GB plus 0.2 GB process is 3.46 GB. The budget is free RAM x 0.8 minus 2.15 GB, about 3.8 GB at 7.4 GB free. It passes only while at least 7.0 GB are free. A rejection here is the budget working, not a fault |
| A6 | `C15_cpu_fp32_r1` | rejected by the planner: about 6.7 GB planned against a budget below 4 GB |
| A7 | `G15_q8_cpu_dense_r1` against `G15_q8_cpu_chunked_r1` | every token equal, logit difference 0.0. Dense holds 3.09 GB of weights, chunked about 1.6 GB. Dense decodes faster (no expansion per token) |
| A8 | `G15_q8_cpu_chunked_r1` against `G15_q8_mps_r1` | 8 of 8 eval prompts equal |
| A9 | the four `PP15_*` runs against the 1.5B references | 8 of 8 eval prompts equal in all four. Frames per decode step as predicted by the planner (3: token, hop, head) |
| A10 | hidden state at the hop after 14 layers of 1.5B, cpu fp32 (rounded to bf16) against cpu bf16 | relative L2 between 0.5 and 3 percent. Largest absolute difference below 5 percent of the largest value. bf16 keeps 8 bits of mantissa, so each operation adds about 0.2 percent |
| A11 | perplexity of 1.5B Q8_0, 252 scored tokens, cpu and mps, bf16 and fp32, chunked and dense | dense equals chunked to the last digit for each device and dtype. cpu against mps within 0.5 percent. fp32 against bf16 within 1 percent |
| A12 | decode on the M5 cpu, 1.5B, 4 threads | bf16 near the session 6 number (47 ms per step, 1.7 ms per layer). fp32 between 1.5 and 3 times slower per step (twice the bytes per layer) |

## B. The new host, measurements M1 to M4 (written 2026-12-04 07:55, before the join report and before any run on that host)

Not known when this was written: the CPU, the RAM, the GPU vendor and the OS of the new host. So each line is conditional on what the join report will say. When the report arrives, block C adds the numbers that follow from it, before M1 runs. Nothing in this block is edited.

Known: the numbers of the M5 CPU from block A and `VERIFY.md` (read bandwidth 82 GB/s with 4 threads; a decode step of 1.5B takes 1.3 times the bandwidth bound; dense is 9 times faster than chunked on Q8_0; float32 is 1.9 times slower than bfloat16 for one token on a CPU with native bfloat16). Planned bytes of the 7B shape: 466 MB per layer in bfloat16 or dense, 932 MB in float32, 248 MB as Q8_0 blocks, 140 MB as Q4_K_M blocks.

| # | what | prediction |
|---|---|---|
| B1 | backend from the first `--check` report | no NVIDIA adapter. `torch_xpu` is 0 or absent, whatever the GPU is, because the default wheel has no XPU. If the adapter is Intel Iris Xe or UHD, or AMD, the host stays `cpu` |
| B2 | memory bandwidth of the join report (torch threads) | read 10 to 35 GB/s, copy 8 to 25 GB/s. Under half of the M5 (82 and 60) |
| B3 | M1, decode, 7B shape, best mode | ms per layer between 1.0 and 2.0 times `466 MB / read bandwidth` in a 2 byte dtype, or `932 MB / read bandwidth` in float32. At 20 GB/s that is 23 to 47 ms per layer in bfloat16 |
| B4 | M1, dtype | on an x86 CPU without `avx512_bf16` and without `amx_bf16`: bfloat16 is at least 3 times slower than float32 for one token, and the pick is float32. With one of the flags: bfloat16 is within 1.5 times of float32 per byte and the pick is bfloat16 |
| B5 | M1, residency, Q8_0 | dense decodes at least 5 times faster than chunked |
| B6 | M1, prefill of 64 tokens | float32 is the fastest dtype on any CPU, by 2 times or more over bfloat16 |
| B7 | M1 on xpu, if the host gets it | decode per layer within 0.5 to 1.5 times the cpu time of the same host: the iGPU reads the same RAM, so the bandwidth bound is the same |
| B8 | M2, threads | the physical core count is the best of the three or within 10 percent of it. Half the cores is 1.0 to 1.6 times slower. Physical minus one is within 10 percent of physical |
| B9 | M3, largest model alone at the default budget | with 16 GB of RAM: 1.5B fits in every mode but float32 dense is tight; 7B Q4_K_M chunked (6.2 GB for the host) fits only with 10.4 GB free; no dense 7B. With 32 GB: 7B Q8_0 chunked (9.6 GB) fits; 7B dense (16.7 GB) fits only with 23.6 GB free |
| B10 | M4, link to the M5 over Wi-Fi | 100 to 600 Mbit/s each way, round trip 2 to 10 ms, as the Air and gtx links of session 12 |
| B11 | the exit of step 6 | at 23 ms per layer or more, the host is 5 times or more slower per layer than the M5 on mps (about 4.5 ms per layer of 7B). Under the rule "smallest group first" the planner gives it zero layers of every model that the M5, the Air and gtx hold without it. It gets layers only for a model the others cannot hold |

## C. The Surface, from its join report (written 2026-12-06 16:36, after the report, before any run on that host)

The report (`Ohad_20261206-162811.txt`, kept outside the repo): Intel Core i5-8250U, 4 physical cores and 8 logical, ISA flags avx2, fma, f16c (no AVX-512, no bf16 flag). Windows 11 with WSL2 Ubuntu, mirrored networking. Windows has 7.9 GB of RAM and 1.1 GB free. WSL sees 3.8 GiB and 3.2 GiB free (the default cap, half of the Windows memory). Intel UHD Graphics 620. torch 2.15.0+cpu, 4 torch threads. Memory read 18.6 GB/s, copy 6.7 GB/s. Wi-Fi, network name `Ohad_2.4`. AC power.

Outcomes of block B that the report already gives:

| # | outcome |
|---|---|
| B1 | held. No NVIDIA adapter, `torch_xpu=0`, UHD 620, the host is `cpu` |
| B2 | read held (18.6 GB/s, inside 10 to 35). Copy missed on the low side (6.7 GB/s, under 8 to 25) |

Predictions with the numbers of the report. The M5 cpu numbers are from `VERIFY.md`.

| # | what | prediction |
|---|---|---|
| C1 | M1, dtype | float32 is picked. bfloat16 is at least 3 times slower than float32 for one token |
| C2 | M1, decode, 1.5B shape, float32 | a layer is 187 MB. The bound is 187 MB / 18.6 GB/s = 10 ms. Measured: 10 to 20 ms per layer. That is 7 to 14 times the M5 cpu (1.45 ms per layer in bfloat16) |
| C3 | M1, decode, 7B shape, float32 | a layer is 932 MB, the bound is 50 ms. Measured: 50 to 100 ms per layer, if the profile of that shape fits in 3.2 GiB at all |
| C4 | M1, residency, Q8_0 | dense decodes at least 5 times faster than chunked (B5, unchanged) |
| C5 | M2, threads | 4 threads is the best or within 10 percent of it. 8 threads is not more than 10 percent faster than 4. 2 threads is 1.0 to 1.6 times slower than 4 |
| C6 | M3, largest model alone, default budget | nothing fits. 3.2 GiB free x 0.8 - 2 GiB = 0.56 GiB, and the smallest plan (0.5B bfloat16) needs 1.28 GB for the host. With the WSL cap raised to 6 GB and about 5.5 GiB free the budget is 2.4 GiB (2.58 GB): 0.5B fits in bfloat16 (1.28 GB) and narrowly in float32 (2.35 GB). 1.5B (3.47 GB) fits in no mode |
| C7 | M4, link to the M5 | 20 to 100 Mbit/s each way, round trip 2 to 15 ms. Under the range of B10. The network name suggests the 2.4 GHz band; that is a guess from the name |
| C8 | tokens of a cpu rank on this host against the M5 cpu reference | 8 of 8 evaluation prompts in bfloat16 and in float32. Not every token: another torch version (2.15.0 against 2.14.1) and another math library |
| C9 | 3 repeats of one run | the slowest repeat is 5 percent or more over the fastest. A 15 W laptop part lowers its frequency under a long load. The probe cannot see throttling through WSL2, so the validity mark will list it as unknown |
| C10 | the exit of step 6 | the first exit condition holds. At 10 ms per layer of 1.5B or more the host is at least 7 times slower per layer than the M5 cpu, and slower still against mps. The planner gives it zero layers of every model the M5, the Air and gtx hold without it. It cannot hold alone any model that they cannot. So part 1 ends with the numbers and a question to Ohad |

**Addendum to block C (2026-12-06 16:50, before any run on the host).** After block C was written, Ohad moved the Surface from `Ohad_2.4` to `Ohad_5`. Read over ssh: 5 GHz band, 802.11ac, channel 64, link rate 866.5 Mbit/s both ways, signal 91 percent, the same address. C7 was written for the 2.4 GHz band and stays as it is. For the link as it is now:

| # | what | prediction |
|---|---|---|
| C7b | M4, link to the M5 on `Ohad_5` | 150 to 500 Mbit/s each way, round trip 2 to 10 ms. Inside the range of B10 |

## Outcomes of blocks B and C (2026-12-06, after M1 to M4 on the Surface)

Numbers: `experiments/RESULTS.md`, the section of 2026-12-06.

| # | outcome |
|---|---|
| B3 | held. The best mode on the 7B shape is 25.4 ms per layer, 1.03 times the bound |
| B4, C1 | missed. This CPU has no bf16 flag, and bfloat16 is still the faster dtype for one token: 25.4 against 55.7 ms per layer of 7B. The pick is bfloat16. The matrix product of torch 2.15 on one token is limited by reading the weights, so the dtype with half the bytes wins |
| B5, C4 | held, by far more than predicted: dense is 27 times faster than chunked on 7B Q8_0 and 30 times on 1.5B |
| B6 | held. For a prompt of 64 tokens float32 is 3.8 times faster than bfloat16 on 7B and 5.4 times on 1.5B |
| B7 | not tested. The host has no XPU device |
| B8, C5 | partly. On the 7B shape 4 threads is the fastest, and 2 threads is 1.27 times slower. On the 1.5B shape 8 threads is 15 percent faster than 4 at the median, more than the 10 percent of the prediction, and inside the spread between repeats |
| B9 | not applicable. The host has 8 GB |
| C2 | missed on the low side. 5.8 ms per layer of 1.5B in bfloat16; the prediction of 10 to 20 ms assumed float32, which measures 11.8 ms |
| C3 | held for float32 (55.7 ms). The best mode, bfloat16, is 25.4 ms |
| C6 | held where it was tested. The default WSL cap was not run (its arithmetic gives 0.56 GiB). With the cap at 6 GB only 0.5B fits (1.28 GB against a budget of 2.13 GB). 1.5B Q4_K_M chunked was rejected (2.43 GB). Missed in one detail: 0.5B in float32 (2.35 GB) would not fit this budget |
| C7 | not tested. The host moved to 5 GHz before M4 |
| B10, C7b | held at the medians: 174 and 166 Mbit/s, round trip 8.1 ms. The first of three repeats was under the range (102 to 134 Mbit/s) |
| C8 | held for bfloat16: 8 of 8, the long prompt leaves at token 110. float32 was not run on the Surface |
| C9 | missed. The three repeats of M3 differ by 2.2 percent (9.22, 9.42, 9.33 tokens per second). The validity mark lists nothing as unknown |
| B11, C10 | held. The planner gives the Surface no layer of 7B. The best layout that uses it is 22 to 28 percent slower than the layout chosen without it. The first exit condition of step 6 holds |
