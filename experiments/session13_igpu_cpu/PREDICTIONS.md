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

## D. Part 2, the Surface inside placements (written 2026-12-06 23:20, after phase A and before any phase B run)

Work prompt: `02_PLACEMENTS.md`. nd of the prompt is the peer `surface`. The registration files are `phase_b/REGISTER.md` and `phase_b/configs.json` (commit `0450b28`). No phase B run exists at this point. The cache fill runs (`fill/`) are not result rows.

### D0. Inputs, fixed now

| input | value | from |
|---|---|---|
| compute profile, 7B bf16, decode ms per layer | m5 4.16, air 5.26, gtx 2.95, surface 24.4 in bfloat16 and 59.5 in float32 | median of three profiles of this evening (`phase_a/profiles_qwen2.5-7b-bf16_median.json`) |
| links | round trip 6.0 to 8.8 ms, 14.5 to 24.5 MB/s, twelve directions | median of three probes of 8 MiB (`phase_a/links_median.json`) |
| constants | alpha 0.804, hop 0.603 round trips plus 0.214 ms | `nocturne/placement/fit.json`, the fit of session 12. Not fitted again |
| factor for the strong hosts | m5 1.293, air 1.241, gtx 1.076 | session 12 phase A (`phase_a_scale.py` there), pipelines of three stages with one request in flight |
| the Surface in a run | 44.1 ms per layer, 35.3 ms per step, 10.8 ms per prompt token and layer in prefill | the A5 runs of this evening (`phase_a/a5_fit.json`) |

The gated prediction uses the last two rows (`profiles_*_gated.json`). The prediction with the profiles as measured is written next to it and is not gated.

What the A5 runs showed, and why the Surface has its own terms:

- Compute per decode step of the Surface rank: 67.4 ms with 1 layer of 7B and 155.7 ms with 3. That is 44.1 ms per layer and 23.3 ms per step. The profile says 24.4 ms per layer and 0.05 ms per step. On 1.5B: 13.0 ms per layer and 11.3 ms per step, against 5.8 and 0.2.
- The step outside all compute spans is 17 to 70 ms for two Wi-Fi hops. The hop model gives 12 to 13 ms. The median excess, 12.1 ms, is added to the fixed time of the Surface rank.
- Prefill on the Surface matches the profile: 10.2 to 12.5 ms per prompt token and layer against 13.8. So only the decode terms get a factor.
- The head on the Surface was not in an A5 run. The gated profile multiplies it by the layer factor (64 ms becomes 116 ms). That is an assumption.
- The M5 computed 1.09 to 1.19 times its profile in the same runs. The factor of session 12 (1.293) is kept for it, because phase B layouts look like the three stage pipelines it was fitted on.
- float32 on the Surface has no A5 run. Its gated profile uses the same layer factor and step time, and the prefill of its profile.

### D1. Deviations from the work prompt, decided before round 1

1. **Budgets of D1.** 3 GB on each strong host does not hold the model with the Surface: nothing fits below 5.0 GB each. At 5.0 GB only hybrids with a TP group fit. The rule used: the smallest equal budget, in steps of 0.25 GB, at which the planner's choice is a pipeline over four hosts. That is 5.25 GB each. Three hosts do not hold the model there (the smallest group is 4).
2. **The Surface holds 3 layers of 7B at most** (1.75 GB of its 2.13 GB), or 1 layer and the head. So the sweep goes in steps of 1 layer, from 0 to 3.
3. **D1 variants.** "2 layers more and 2 fewer" does not fit. The variants are the best pipelines with 1 and with 3 layers on the Surface. At K = 3 only the choice fits.
4. **Q5, the other dtype.** float32 doubles the bytes, so only 1 layer fits. The pair is `D2_s1_k1` (bfloat16) against `Q5_f32_k1` (the same layout in float32), under the D2 budgets.
5. **Q5, residency.** A safetensors model in bf16 has no residency mode. A pair on a GGUF model is run only if time allows: the M5, 4 layers of 1.5B Q4_K_M on the Surface chunked and dense, the M5 again, short workload.
6. **D4.** The slice cache of the Surface is emptied before each cold run. The warm repeats are the three runs of `D1_c_k1`.
7. **D5 and the 32B profiles.** The dense profile of the 32B shape on the Surface ran 19 minutes without ending and was stopped. The 32B profiles are taken at the end of the session, and the table of D5 then.
8. **Windows power plan of the Surface: Balanced**, not a performance plan. Recorded, not changed.
9. **VPN.** GlobalProtect was connected on the M5 during A2 and the 7B compute profiles. Ohad disconnected it at 22:41. The link profile, A5 and every run are with it off.

### D2. The planner's tables (gated inputs)

Budgets in GB. D1 and D3: m5 5.25, gtx 5.25, air 5.25, surface 2.13. D2: m5 7.0, gtx 6.5, air 6.0, surface 2.13.

| config | layout | K | layers on the Surface | predicted tok/s, gated | with the profiles as measured | tau1 ms | U_h ms per token | R(K) | expected bottleneck |
|---|---|---|---|---|---|---|---|---|---|
| `D1_c_k1` (choice) | m5 0-8 / air 8-18 / surface 18-20 / gtx 20-28 | 1 | 2 | 2.96 | 4.02 | 287 | m5 44, air 66, surface 124, gtx 33 | 3.48 | the requests: 287 ms per token |
| `D1_n1_k1` | m5 0-8 / air 8-17 / gtx 17-27 / surface 27-28 and the head | 1 | 1 | 2.62 | 3.92 | 352 | m5 44, air 60, gtx 33, surface 196 | 2.84 | the requests |
| `D1_n3_k1` | m5 0-8 / air 8-17 / surface 17-20 / gtx 20-28 | 1 | 3 | 2.52 | 3.39 | 325 | m5 44, air 60, surface 168, gtx 33 | 3.08 | the requests |
| `D1_c_k3` (choice) | m5 0-7 / gtx 7-17 / air 17-27 / surface 27-28 and the head | 3 | 1 | 4.56 | 8.33 | 354 | m5 39, gtx 33, air 66, surface 196 | 5.11 | the Surface: 196 ms per token |
| `D2_c_k3` (choice) | m5 0-10 / air 10-18 / gtx 18-28 | 3 | 0 | 16.36 | 19.50 | 162 | m5 55, air 53, gtx 40 | 18.30 | the M5: 55 ms per token |
| `D2_p3_k3` (P3 of session 11) | m5 0-10 / gtx 10-22 / air 22-28 | 3 | 0 | 16.18 | 19.21 | 164 | m5 55, gtx 39, air 55 | 18.16 | the Air: 55 ms per token |
| `D2_four_k3` | m5 0-11 / air 11-17 / surface 17-18 / gtx 18-28 | 3 | 1 | 9.35 | 11.83 | 240 | m5 60, air 40, surface 79, gtx 40 | 12.52 | the requests: 240 ms per token |
| `D2_s0_k1` (the choice at K = 1) | m5 0-11 / gtx 11-24 / air 24-28 | 1 | 0 | 6.00 | 7.08 | 159 | m5 60, gtx 42, air 42 | 6.28 | the requests |
| `D2_s1_k1` | m5 0-11 / surface 11-12 / gtx 12-25 / air 25-28 | 1 | 1 | 3.76 | 5.18 | 237 | m5 60, surface 79, gtx 42, air 35 | 4.22 | the requests |
| `D2_s2_k1` | m5 0-11 / surface 11-13 / gtx 13-26 / air 26-28 | 1 | 2 | 3.08 | 4.18 | 275 | m5 60, surface 124, gtx 42, air 29 | 3.64 | the requests |
| `D2_s3_k1` | m5 0-11 / surface 11-14 / gtx 14-27 / air 27-28 | 1 | 3 | 2.61 | 3.51 | 312 | m5 60, surface 168, gtx 42, air 22 | 3.20 | the requests |
| `Q5_f32_k1` | the layout of `D2_s1_k1`, the Surface in float32 | 1 | 1 | 3.18 | 4.82 | 300 | m5 60, surface 143, gtx 42, air 35 | 3.33 | the requests |
| `D3_c_k1` | surface 0-1 and the embedding / m5 1-11 / air 11-20 / gtx 20-28 | 1 | 1 | 3.63 | 5.02 | 246 | surface 80, m5 54, air 60, gtx 33 | 4.06 | the requests |

Predicted layers on the Surface: 2 in D1 at K = 1, 1 in D1 at K = 3, 0 in D2 (the rule leaves it out), 1 in D3.
The best pipeline with a given number of layers on the Surface is found by `p2_register.py`: every order with the requester first, every split, the predicted workload rate, then the engine planner's memory check.

### D3. Gates

The change rule is the one of session 12: two configs differ clearly when the ranges of their three repeats (lowest to highest) do not overlap.

- **G1.** The planner's number of layers on the Surface is within 2 of the measured optimum of the sweep, or the planner's config is not clearly slower than the best of the sweep. Checked twice: in D1 at K = 1 (the planner says 2; the sweep is 1, 2, 3) and in D2 at K = 1 (the planner says 0; the sweep is 0 to 3). The sweep is only 4 values wide, so the first half of G1 holds almost by construction. I therefore also report the stricter reading: the planner's config is the measured best, or not clearly slower than it.
- **G2.** The median absolute error of the gated predicted workload rate over all phase B configs with a prediction is under 25 percent. Reported also for the configs with and without the Surface, and with the profiles as measured.
- **G3.** In D2 at K = 3 the planner's choice without the Surface (`D2_c_k3`) is measured at least as fast as the four host pipeline (`D2_four_k3`), within the change rule.

A run with a throttle flag or on battery is kept, marked, and left out of the gates. If a gate fails, the report names the term. Nothing is fitted on a phase B run.

### D4. What I expect, written before the runs

1. Every config gives the same tokens as the single machine run `S1_p2_r1` within the criterion (seven of eight evaluation prompts identical).
2. D1 works: the model runs on four hosts where three cannot hold it, at about 3 tokens per second with one request in flight.
3. The Surface is the largest compute term in every config that has it, and at K = 3 it is the bottleneck of `D1_c_k3`.
4. At K = 3 the gated prediction is too low for the configs with the Surface. A busy host computes closer to its profile (finding B-1 of session 12), and the factor of 1.81 comes from runs where the Surface waited about 200 ms between steps. I expect the measured rate of `D1_c_k3` and `D2_four_k3` between the gated and the raw prediction.
5. At K = 1 the gated prediction is within 20 percent for the middle stage configs. `D1_n1_k1` and `D1_c_k3` have the head on the Surface, which no calibration run had, so their error may be larger in either direction.
6. G3 holds clearly: about 16 to 18 tokens per second without the Surface against 9 to 12 with it.
7. In the D2 sweep the best is 0 layers, and each layer on the Surface costs about 15 to 25 percent of the rate.
8. In D1 the order of 1, 2 and 3 layers is not safe to call: the predictions are 2.62, 2.96 and 2.52, and the head term is an assumption.
9. D3 works. The coordinator shares the 4 cores of the Surface with its rank, so I expect it 10 to 30 percent under the prediction of 3.63.
10. D4: shipping 0.93 GB to the Surface takes 50 to 70 s at the measured 16.6 MB/s. The rate of a cold run is inside the range of the warm runs.
11. `Q5_f32_k1` is slower than `D2_s1_k1`, by 10 to 20 percent. Its decode step is longer and its prefill is shorter.
12. Residency, if run: dense is at least 5 times faster than chunked for the whole workload.
13. D5 is skipped: with default budgets the M5 and gtx hold 32B (session 12, C4), the rule allows only groups of two hosts with the requester, and the Surface cannot hold what the M5 leaves.
14. D6, if run: the mixed group runs, the tokens meet the criterion, and the rate is under 1 token per second.
15. No run is throttled. The CPU of the Surface stays near its nominal frequency.
