# Session 13 part 1: verification

Date: 2026-12-04. Host: the M5 (24 GB, macOS 25.6, torch 2.14.1, 4 torch threads, AC power). Network: loopback. No run left the M5. The new host has not been measured; section 8 says what is open.

Commits under test: `5622cb1` (the build), `5a5abb0` (numerics of the dtype flag), `be57bf7` (memory of a cpu rank), `3177b6c` (two more tests), `0f4a6e5` (the fixes after the review). Engine hashes in the records: `9818fb55` before the session, `ae72c266` at `5622cb1`, `1b1fc7e2` at `5a5abb0`, `050d8dc9` from `be57bf7` to `3177b6c`, `1605aa29` at `0f4a6e5` (the final engine, section 9).

## 1. In short

| step of the prompt | result |
|---|---|
| 1. existing suite, and one recorded MPS run before and after | passed. Tokens equal, time within noise |
| 2. new unit tests | 51 tests in `tests/bench/test_session13_devices.py`, all pass |
| 3. `--device cpu` on 0.5B and 1.5B, and a GGUF model in both residency modes | tokens meet the criterion in every run. Two things were found and fixed (section 5) |
| 4. pipeline of mps and cpu on 1.5B, and the hop divergence | 8 of 8 in all four runs; divergence recorded |
| 5. mutations, review, Codex request | 44 of 44 mutations caught in the last round; review in `REVIEW.md`; request in `REVIEW_REQUEST_CODEX.md` |
| the final engine, after the review fixes | the recorded MPS run and six cpu checks once more: every token equal to the earlier runs (section 9) |

## 2. Step 1: nothing changed for mps and cuda

**The suite.** At `71e7da7` (before the session, in a git worktree): 667 passed, 13 skipped. On the tree after the build: 1 failed, 667 passed, 12 skipped. The failure was `test_session10_overlap.py::test_default_copy_mode_per_device_and_the_override`. It pins the whole `ASYNC_COPY` table, and the table has a new entry (`"xpu": "inline"`). The entries of mps, cuda and cpu are unchanged; the test now lists xpu too. This is the one existing test that was edited. Final count: section 7.

**The recorded run.** `experiments/session10_cuda_pair/placements/S10_q8_15b_hybrid.yaml` (1.5B Q8_0, a hybrid of TP and PP, mps ranks on the M5, 11 prompts, 320 tokens), twice before the change and twice after. Script: `before.sh`, `after.sh`.

| run | engine | tokens per second | against `B_hybrid_before_r1` |
|---|---|---|---|
| `B_hybrid_before_r1` | `9818fb55` | 2.263 | the reference |
| `B_hybrid_before_r2` | `9818fb55` | 2.289 | every token equal, logit difference 0.0 |
| `B_hybrid_after_r1` | `ae72c266` | 2.332 | every token equal, logit difference 0.0 |
| `B_hybrid_after_r2` | `ae72c266` | 2.296 | every token equal, logit difference 0.0 |

The two after runs are 2.5 and 0.9 percent above the mean of the two before runs (2.276). The two before runs differ by 1.2 percent from each other. The record of an after run has the same keys as a before run: no new key appears in a run without a cpu or xpu rank.

No cuda run was made (the rule of the session: no network runs). For cuda the evidence is the tests: the PLAN message of a rank without a mode has the keys of before, `devices.memory` returns the two keys of before for cuda, and `devices.synchronize` calls `torch.cuda.synchronize(device)` as the engine did.

## 3. Step 2: the unit tests

`tests/bench/test_session13_devices.py`. What they cover:

- the device helper for all four devices with a stand-in torch object: kind, synchronize, memory, place;
- the budget arithmetic, the machine budget of an xpu and a cpu peer;
- the dtype pick and the order of the modes;
- `plan.plan` with a cpu and an xpu rank: the bytes of before without a mode, twice the bytes in float32, the bytes of dense and chunked for a quantized model, the GGUF reader in the host sum;
- the mixed device check still blocks a TP group and allows a pipeline; a group with mixed compute dtypes is blocked too;
- a real pipeline over loopback on a tiny model with a float32 cpu rank, as the last stage and as the first: the frames have the bytes of before, the loaded bytes equal the planned bytes;
- a TP group whose ranks compute in float32 holds the same sum, rounded to the wire dtype;
- dense equals chunked on a tiny Q8_0 file, bit for bit;
- the run flags, the sampler rows, the timeline summary, the host probe parsers, validity, preflight and postflight with a stand-in operator, the profile of a mode, the mode search, the join inventory, the numerics of a run.

## 4. Steps 3 and 4: runs with a cpu rank on the M5

Prompt set: the default one of the references (8 evaluation prompts of 32 tokens, one long prompt of 256). Criterion, as in `experiments/engine_gguf`: against a run with the same numerics every token must be equal; against another device or dtype, 8 of 8 evaluation prompts, and the first divergence of the long prompt is listed. Scripts: `run_ref.sh`, `cpu_runs.sh`, `cpu_runs2.sh`, `cpu_runs3.sh`. Decode step time is the mean over 279 steps from the timeline.

**One cpu rank.**

| run | model, mode | reference | eval prompts | long prompt | logit difference | ms per decode step |
|---|---|---|---|---|---|---|
| `C05_cpu_bf16_r2` | 0.5B bf16 | cpu, session 6 | every token | equal | 0.0 | 17.1 |
| | | mps, session 6 | 8 of 8 | leaves at token 10 | 0.75 | |
| `C05_cpu_fp32_r2` | 0.5B, computes in float32 | cpu, session 6 | 8 of 8 | leaves at 56 | 0.87 | 29.7 |
| | | mps, session 6 | 8 of 8 | leaves at 10 | 0.61 | |
| `C15_cpu_bf16_r1` | 1.5B bf16 | cpu, session 6 | every token | equal | 0.0 | 46.4 |
| | | mps, session 6 | 8 of 8 | leaves at 54 | 0.44 | |
| `C15_cpu_fp32_r2` | 1.5B, computes in float32 | cpu, session 6 | 8 of 8 | leaves at 35 | 0.49 | 86.8 |
| | | mps, session 6 | 8 of 8 | leaves at 35 | 0.46 | |

**A GGUF file (1.5B Q8_0) in both residency modes.**

| run | device, residency | reference | eval prompts | long prompt | logit difference | ms per decode step |
|---|---|---|---|---|---|---|
| `G15_q8_mps_r1` | mps, chunked | `engine_gguf/runs/B1post_q8_1.5b_1rank_r1` (tokens only) | 8 of 8 | equal | not compared | 415 |
| `G15_q8_cpu_chunked_r1` | cpu, chunked | `G15_q8_mps_r1` | 8 of 8 | leaves at 87 | 0.63 | 411 |
| `G15_q8_cpu_dense_r1` | cpu, dense | `G15_q8_cpu_chunked_r1` | every token | equal | 0.0 | 45.4 |
| | | `G15_q8_mps_r1` | 8 of 8 | leaves at 87 | 0.63 | |

Both cpu runs also give 8 of 8 against the run of `engine_gguf` (`compare_tokens.py`).

A note on the logit difference of the two float32 runs above (`C05_cpu_fp32_r2`, `C15_cpu_fp32_r2`). The review found that the coordinator's own rank recorded its float32 logits without the rounding to the wire dtype that a remote rank applies (finding 9 of `REVIEW.md`). The tokens are not affected. The column for these two runs compares unrounded float32 logits. Section 9 repeats the 0.5B run on the fixed engine.

Perplexity over 4 chunks of 128 tokens of wikitext-2 test from character 200000, 252 scored tokens (`modes_check.py ppl`, `records/ppl_modes_15b_q8.json`):

| device | bfloat16 chunked | bfloat16 dense | float32 chunked | float32 dense |
|---|---|---|---|---|
| cpu | 12.8714 | 12.8714 | 12.8639 | 12.8639 |
| mps | 12.8505 | 12.8505 | 12.8648 | 12.8648 |

Dense equals chunked to the last printed digit on both devices and both dtypes. The spread over the four device and dtype pairs is 0.16 percent.

**A pipeline of two ranks on the M5, one mps and one cpu, 1.5B bf16, cut after layer 13.**

| run | stage 0, stage 1 | references (cpu and mps, session 6) | long prompt | frames and bytes per decode step | ms per decode step |
|---|---|---|---|---|---|
| `PP15_mps_cpu_bf16_r1` | mps, cpu | 8 of 8, 8 of 8 | leaves at 54, 97 | 2, 3112 (as predicted) | 42.1 |
| `PP15_mps_cpu_fp32_r2` | mps, cpu in float32 | 8 of 8, 8 of 8 | leaves at 35, 35 | 2, 3112 | 70.4 |
| `PP15_cpu_mps_bf16_r2` | cpu, mps | 8 of 8, 8 of 8 | leaves at 17, 17 | 2, 3112 | 41.3 |
| `PP15_cpu_mps_fp32_r2` | cpu in float32, mps | 8 of 8, 8 of 8 | leaves at 54, 97 | 2, 3112 | 57.7 |

The frame formula holds in all four, and the bytes per step are the same with a float32 rank on either side: the hop stays in the wire dtype.

**The hidden state at the hop** (`modes_check.py hop`, `records/hop_15b.json`): the 8 evaluation prompts through layers 0 to 13 of 1.5B.

| compared | largest absolute difference | relative to the largest value | relative L2 (worst prompt) |
|---|---|---|---|
| cpu float32, rounded to bf16 as the rank sends it, against cpu bfloat16 | 8.0 (0.375 at the last token) | 0.121 percent | 0.205 percent |
| cpu float32 before the rounding against after it | 7.2 (0.056 at the last token) | 0.109 percent | 0.103 percent |
| cpu bfloat16 against mps bfloat16 | 0.5 (0.25 at the last token) | 0.008 percent | 0.051 percent |
| cpu float32 against mps bfloat16 | 8.0 (0.375 at the last token) | 0.121 percent | 0.206 percent |

The large absolute numbers sit in a few very large components of early positions. The state of the last token, the one that decides the next token, differs by 0.375 at most.

## 5. What the runs found

**5.1 The measured budget rejected five runs.** One was predicted (`C15_cpu_fp32_r1`: 6.72 GB planned against 3.93 GB). Four were not: three pipelines and one more float32 run, because the free RAM of the M5 with apps open moved between 7.5 and 10.8 GB during the series. The rejected run folders are kept (`*_r1` with outcome `plan_rejected`). The reruns state a wider budget in their args, `--ram-fraction 1.0 --os-reserve-gib 0.5`, which is recorded. That setting is for a token check on a machine with apps open. It is not a recommendation.

**5.2 A session 6 reference that never completed.** `cpu_runs.sh` named `R0_qwen2.5-0.5b-bf16_mps_r1`, whose outcome is `error`. The operator refused it before anything ran (two folders `C05_*_r1` with an `operator.out` only). The mps reference of 0.5B is `..._mps_r2`; the reruns are `C05_*_r2`.

**5.3 The memory of a cpu rank did not match the plan.** Three causes, from the first series.

- A cpu rank that read local safetensors kept the weights as mapped file pages (load time 0.02 s, footprint 0.43 GB with 3.09 GB loaded). The loader now gives the rank its own copy, as it already did for a GGUF source.
- Opening a GGUF file costs the process 0.51 GB that the plan did not count (the reader parses the vocabulary; measured with a small script: resident memory 0.21 GB with torch, 0.72 GB after `open_gguf`). The plan now adds 512 MiB to the host sum for a cpu or xpu rank of a GGUF model. Plans of mps and cuda ranks are unchanged.
- Resident memory holds the mapped pages of the source file and, on macOS, misses compressed pages. On Linux the rank now reports the anonymous and the file part apart.

After the change (`be57bf7`), same tokens, and the plan against the footprint:

| run | against | tokens | plan (host total) | footprint at the end | RSS |
|---|---|---|---|---|---|
| `C05_cpu_bf16_r3` | the cpu reference and `C05_cpu_bf16_r2` | every token, 0.0 | 1.28 GB | 1.35 GB | 1.41 GB |
| `C15_cpu_bf16_r2` | the cpu reference and `C15_cpu_bf16_r1` | every token, 0.0 | 3.47 GB | 3.52 GB | 3.51 GB |
| `G15_q8_cpu_dense_r2` | `G15_q8_cpu_dense_r1` and the chunked run | every token, 0.0 | 4.41 GB | 4.30 GB (peak 4.61) | 5.91 GB |
| `PP15_cpu_mps_bf16_r3` | `PP15_cpu_mps_bf16_r2` | every token, 0.0 | cpu rank 2.10 GB | 2.15 GB | 1.69 GB |

Open: the peak of a dense load is 0.2 GB over the plan while the output head is expanded. The chunked cpu run was not repeated after the change; its footprint before it was 3.05 GB against a plan that is now 2.95 GB.

**5.4 The comparison rule missed the dtype flag.** `numerics_of` did not see a compute dtype given by `--compute-dtype`, so such a run would have been held to "every token" against a run with the same placement file. Fixed in `5a5abb0` with a test, before any run used the flag.

## 6. Predictions against outcomes

The predictions are block A of `PREDICTIONS.md`, written before the runs.

| # | outcome |
|---|---|
| A1 | held. Every token, logit difference 0.0, +2.5 and +0.9 percent |
| A2 | held, on 0.5B and 1.5B, before and after the memory change |
| A3 | held for 1.5B (8 of 8, long prompt leaves at 54). Missed for 0.5B: 8 of 8, and the long prompt leaves at token 10, earlier than "after token 30" |
| A4 | partly. 8 of 8 held. The logit difference is 0.87 and 0.61, over the predicted 0.5. Decode is slower in float32 (29.7 against 17.1 ms), as predicted |
| A5 | held: the run passed with 8.7 GB free |
| A6 | held: rejected, 6.72 GB against 3.93 GB |
| A7 | held: every token, 0.0; 3.09 against 1.64 GB; dense is 9 times faster |
| A8 | held: 8 of 8 |
| A9 | 8 of 8 in all four: held. The frame count was wrong in the prediction (3): the planner predicts 2 (hop and head) and 2 were measured |
| A10 | missed on the low side: relative L2 0.21 percent, under the predicted 0.5 to 3. The largest difference is 0.12 percent of the largest value, inside the predicted bound |
| A11 | held: dense equals chunked; cpu against mps 0.16 percent; float32 against bfloat16 0.06 percent |
| A12 | held: 46.4 ms in bfloat16 (session 6: 46.9); float32 is 1.87 times slower |

## 7. Step 5: mutations, review

**Mutations** (`mutate.py`, in a git worktree at the commit under test, never in the working tree; the unmutated selection passes first). 30 mutations: 4 on the sync helper, 5 on the memory of a cpu rank, 5 on the RAM budget, 7 on the dtype choice, 5 on the residency, 2 on battery validity, 1 on threads, 1 on the mixed device check.

- Round 1 (`records/mutations_round1.json`, at `be57bf7`): 28 caught, 2 missed. Missed: the measured budget overriding the one the placement names (`Operator.apply`), and a float32 first stage sending its hop in float32.
- Two tests were added (`3177b6c`).
- Round 2 (`records/mutations_round2.json`, at `3177b6c`): 30 caught, 0 missed.
- Round 3 (`records/mutations_round3.json`, at `0f4a6e5`, after the review fixes): 44 mutations, the 30 of before and 14 on the code of the fixes (the wire dtype of the head logits, the battery statuses and an unknown power state, the guard of the light probe and its time budget, the GGUF reader and the group size rule in the mode search, the budget of a host with a cuda rank, the two fallbacks of a failed probe, the residency flag in the numerics, the recorded arguments, the memory of a cuda rank on its own card, the keys of a default profile). 44 caught, 0 missed. The hop mutation is caught as a hang: the next rank waits for a frame of the size of the wire dtype and the test never returns. The harness stops it after 120 s. A run of the real engine with that fault would hang in the same way, not fail with a message.

**Review.** `REVIEW.md`: a fresh subagent that saw the diff and the prompt and none of these conclusions, and what was done with each finding. `REVIEW_REQUEST_CODEX.md`: the request for Codex.

**The suite on the final tree** (`0f4a6e5`): 719 passed, 12 skipped. Before the session: 667 passed, 13 skipped.

## 8. Not verified

- **`xpu` on a device.** Every xpu path is covered by a stand-in torch object only.
- **cuda after the change.** No cuda run; tests only (section 2).
- **`scripts/15_join.ps1`.** The Windows inventory was written and not run. The bash inventory ran on the M5 under bash 3.2. It did not run on Linux or in WSL2.
- **The host probe on Linux and through WSL2.** The parsers are tested on sample text. The probe itself ran on macOS only.
- **`--compute-dtype auto` and `--auto` with modes in a recorded run.** Both are unit tested. The recorded runs name the dtype in the placement.
- **The thread count of a rank** in a recorded run (the sweep is M2).
- **Battery.** The M5 was on AC in every run; the invalid mark is tested with stand-in probes.
- **M1 to M4 on the new host.** Done on 2026-12-06, section 10. Still not verified after it: `xpu` on a device, cuda after the change, `--compute-dtype auto` and `--auto` with modes in a recorded run, a run on battery.

## 9. The final engine, after the review fixes

Engine hash `1605aa29`, commit `0f4a6e5`, clean tree. Script: `cpu_runs4.sh`, output `cpu_runs4.out`. One run each, the M5 with apps open, loopback. All seven completed and every validity mark is valid.

| run | what | reference | tokens | logit difference | ms per decode step | plan (host total) and footprint |
|---|---|---|---|---|---|---|
| `B_hybrid_final_r1` | the recorded MPS run of section 2 | `B_hybrid_before_r1` (engine `9818fb55`) | every token | 0.0 | 424.6 (2.348 tokens per second) | 4.23 GB planned |
| `C05_cpu_bf16_r4` | 0.5B bf16 on cpu | cpu, session 6 | every token | 0.0 | 17.2 | 1.28, 1.35 GB |
| `C05_cpu_fp32_r3` | 0.5B, cpu computes in float32 | `C05_cpu_fp32_r2` | every token | 0.062 | 27.8 | 2.35, 2.39 GB |
| | | cpu, session 6 | 8 of 8, long prompt leaves at 56 | 0.875 | | |
| | | mps, session 6 | 8 of 8, leaves at 10 | 0.613 | | |
| `C15_cpu_bf16_r3` | 1.5B bf16 on cpu | cpu, session 6 | every token | 0.0 | 45.8 | 3.47, 3.51 GB |
| `G15_q8_cpu_dense_r3` | 1.5B Q8_0 on cpu, `--resident dense` | `G15_q8_cpu_dense_r2` | every token | 0.0 | 45.3 | 4.41, 4.30 GB (peak 4.60) |
| | | `G15_q8_cpu_chunked_r1` | every token | 0.0 | | |
| `PP15_mps_cpu_bf16_r2` | pipeline, mps then cpu, bf16 | `PP15_mps_cpu_bf16_r1` | every token | 0.0 | 45.0; 2 frames, 3112 bytes | 4.19 GB planned |
| `PP15_cpu_mps_fp32_r3` | pipeline, cpu in float32 then mps | `PP15_cpu_mps_fp32_r2` | every token | 0.0 | 56.7; 2 frames, 3112 bytes | 6.08 GB planned |

What this shows.

- The review fixes changed no token of any run, on mps or on cpu.
- The recorded MPS run is equal to the run of before the session on every token, and its time is within the spread of the four runs of section 2 (2.263 to 2.332 tokens per second; this one 2.348, 0.7 percent above the highest).
- `C05_cpu_fp32_r3` against `C05_cpu_fp32_r2`: the same tokens, and the logits differ by 0.062 at most. That is the fix of finding 9: the record of the fixed engine holds the float32 logits rounded to the wire dtype, as a remote rank sends them. Against the two session 6 references the difference is the same as before to two digits (0.87 and 0.61).
- The two pipeline runs ran with `--ram-fraction 1.0 --os-reserve-gib 0.5`, as their references did. The four runs with one cpu rank ran with the default budget and passed it (free RAM 9.3 to 10.7 GB at the time). The MPS run has no shared RAM rank, so no measured budget applies to it.
- One run each, so the step times are not a comparison with the earlier runs. `PP15_mps_cpu_bf16_r2` is 45.0 ms against 42.1 ms in `_r1`; the cpu stage took 27.7 ms of compute against 25.5.

## 10. The new host: M1 to M4 on the Surface (2026-12-06)

The host joined with `scripts/15_join.ps1 -Install -TorchIndex https://download.pytorch.org/whl/cpu` (the first full run of the Windows script on a host without NVIDIA, and of the wheel index parameter). Report facts: Intel Core i5-8250U, 4 cores and 8 threads, AVX2, no AVX-512; 7.9 GB of RAM; Windows 11, WSL2 Ubuntu, mirrored networking; Intel UHD Graphics 620, not on the XPU list of PyTorch, so the host is `cpu`; torch 2.15.0+cpu. The engine hash on the host equals the operator's (`1605aa29`). Ohad raised the WSL memory cap to 6 GB before the measurements and moved the host to the 5 GHz network before M4. Predictions were written first (`PREDICTIONS.md` blocks B and C, outcomes at its end).

**M1, the compute benchmark** (`m1_profile.py`, `records/m1_surface.jsonl`; 36 runs, no error; ms, median of 3 repeats).

| shape | compute dtype | residency | decode per layer, 3 repeats (median) | bound | median over bound | prefill per token and layer | output head |
|---|---|---|---|---|---|---|---|
| 7B bf16 | bfloat16 | dense (safetensors) | 27.0, 25.4, 25.0 (25.4) | 24.5 | 1.03 | 13.8 | 63 |
| 7B bf16 | float32 | dense | 55.2, 58.4, 55.7 (55.7) | 49.1 | 1.14 | 3.6 | 167 |
| 7B Q8_0 | bfloat16 | chunked | 691, 695, 770 (695) | 13.0 | 53 | 11.7 | 1688 |
| 7B Q8_0 | float32 | chunked | 737, 746, 883 (746) | 13.0 | 57 | 2.3 | 1729 |
| 7B Q8_0 | bfloat16 | dense | 25.3, 25.6, 26.5 (25.6) | 24.5 | 1.04 | 13.9 | 54 |
| 7B Q8_0 | float32 | dense | 56.4, 56.3, 55.6 (56.3) | 49.1 | 1.15 | 4.2 | 119 |
| 1.5B bf16 | bfloat16 | dense (safetensors) | 5.8, 4.9, 6.3 (5.8) | 4.9 | 1.18 | 3.5 | 24 |
| 1.5B bf16 | float32 | dense | 11.4, 11.8, 11.8 (11.8) | 9.9 | 1.20 | 0.65 | 53 |
| 1.5B Q8_0 | bfloat16 | chunked | 178, 181, 164 (178) | 2.6 | 68 | 1.6 | 712 |
| 1.5B Q8_0 | float32 | chunked | 149, 149, 168 (149) | 2.6 | 57 | 0.44 | 749 |
| 1.5B Q8_0 | bfloat16 | dense | 6.1, 5.6, 6.0 (6.0) | 4.9 | 1.21 | 3.8 | 24 |
| 1.5B Q8_0 | float32 | dense | 10.7, 12.5, 11.2 (11.2) | 9.9 | 1.14 | 0.73 | 61 |

- Decode in bfloat16 is at the memory bound: 1.03 to 1.2 times the time to read the weights of a layer once. More threads or another CPU math library cannot make it faster. Only fewer bytes per weight can.
- bfloat16 is the decode dtype on this CPU although it has no bf16 instructions. float32 reads twice the bytes and takes twice the time. For prefill float32 is 4 to 5 times faster, because a product over 64 tokens is limited by arithmetic and not by memory.
- Chunked Q8_0 is limited by the dequantization: 53 to 68 times the bound of its bytes. Dense removes it and costs the bytes of bfloat16.
- The CPU frequency read after each cell moved between 1.0 and 3.3 GHz with no drop from repeat 1 to repeat 3.
- A fault of the record, found here: `profile.bench` writes the keys `compute_dtype`, `resident` and `torch_threads` only for a dense mode or a mode with a thread count. A float32 chunked profile has the dtype in its shape key and not in these keys. Not fixed: an engine file would change the engine hash on every host.

**M2, threads** (`records/m2_surface.jsonl`).

| shape | threads | decode per layer | prefill per token and layer | output head | repeats |
|---|---|---|---|---|---|
| 1.5B bf16, bfloat16 | 2 | 6.7 | 4.5 | 30 | 3 |
| 1.5B bf16, bfloat16 | 3 | 5.7 | 3.1 | 25 | 3 |
| 1.5B bf16, bfloat16 | 4 | 6.3 | 3.2 | 23 | 3 |
| 1.5B bf16, bfloat16 | 8 | 5.4 | 2.9 | 21 | 3 |
| 7B bf16, bfloat16 | 2 | 30.1 | 20.6 | 66 | 1 |
| 7B bf16, bfloat16 | 3 | 34.3 | 17.0 | 69 | 1 |
| 7B bf16, bfloat16 | 4 | 23.7 | 16.4 | 57 | 1 |
| 7B bf16, bfloat16 | 8 | 27.5 | 12.9 | 67 | 1 |

The pick is 4 threads (the physical core count, the default). Decode hardly depends on the thread count, as expected at the memory bound. 8 threads helps prefill by 10 to 20 percent and is not adopted.

**M3, the Surface alone** (`m3_runs.sh`, `runs/S05_surface_cpu_bf16_r1` to `_r3`).

| run | model | compute dtype | residency | threads | ms per decode step | tokens per second (all prompts, prefill included) | plan for the host and anonymous RSS | correctness |
|---|---|---|---|---|---|---|---|---|
| `S05_surface_cpu_bf16_r1` | 0.5B bf16 | bfloat16 | dense | 4 | 70.5 | 9.22 | 1.28, 1.34 GB | 8 of 8 against the M5 cpu reference of session 6; the long prompt leaves at token 110; logit difference 1.06 |
| `S05_surface_cpu_bf16_r2` | 0.5B bf16 | bfloat16 | dense | 4 | 70.1 | 9.42 | 1.28, 1.34 GB | the same |
| `S05_surface_cpu_bf16_r3` | 0.5B bf16 | bfloat16 | dense | 4 | 70.3 | 9.33 | 1.28, 1.34 GB | the same |
| `S15_q4_surface_cpu_chunked_r1` | 1.5B Q4_K_M | bfloat16 | chunked | 4 | not run | not run | 2.43 GB against a budget of 2.13 GB | rejected by the plan |

- The profile predicts this step: 24 layers x 2.3 ms + 16.6 ms for the head = 72 ms. Measured: 70.3 ms.
- The plan for the host is 1.28 GB and the anonymous RSS at the end is 1.34 GB. Peak RSS is 2.23 GB; on Linux it counts the mapped pages of the source file during the load.
- The validity mark is valid in all three, with nothing listed as unknown.

**M4, the link** (`m4_link.py`, `records/m4_link_surface.json`).

| direction | MB/s, 6 probes sorted | median | round trip, median (smallest) |
|---|---|---|---|
| M5 to Surface | 13.6, 16.7, 20.0, 23.6, 23.6, 23.7 | 21.8 MB/s (174 Mbit/s) | 8.06 ms (5.81) |
| Surface to M5 | 12.8, 16.4, 18.5, 23.1, 23.1, 23.2 | 20.8 MB/s (166 Mbit/s) | 8.06 ms (5.81) |

**Step 6** (`step6_plan.py`, `records/step6_plan.json`; a planner search from measured profiles, no run).

| case | budgets (GB) | the planner chooses | best layout that uses the Surface |
|---|---|---|---|
| default budgets | m5 16.7, air 10.6, gtx 7.2, surface 2.13 | the M5 alone, 7.81 tokens per second | M5 0 to 15, a TP group of Air and Surface on layer 15, gtx 16 to 28: 6.28 (rank 7) |
| the same, larger groups allowed | the same | M5 0 to 16, gtx 16 to 28: 8.09 | the same layout: 6.28, 22 percent under the choice |
| budgets of session 12 | m5 7.0, air 6.0, gtx 6.5, surface 2.13 | M5 0 to 11, gtx 11 to 24, Air 24 to 28: 7.15 | M5 0 to 11, Surface layer 11, Air 12 to 18, gtx 18 to 28: 5.17, 28 percent under the choice (rank 3) |

The first exit condition of the prompt holds: the planner gives the Surface no layer of 7B, with any of these budgets. Per layer of 7B it is 6.1 times slower than the M5, 5.0 times slower than the Air and 8.8 times slower than gtx, and its budget holds 4 layers at most. Since decode is already at the memory bound, another torch backend on the same RAM (the iGPU through XPU, OpenVINO, DirectML) cannot change the time per layer by much while the weights stay 2 bytes each. Reading fewer bytes per weight could: a product computed on the quantized blocks (Q8_0 is half the bytes of bfloat16, Q4_K_M about 0.3 of them). That is an engine change with its own ADR and it was not started.

Not measured on the Surface: float32 and dense GGUF in a recorded run, `--compute-dtype auto` in a recorded run, a pipeline with another host, the links to the Air and to gtx.

Decision for step 6 (Ohad, 2026-12-06): keep the Surface as a slow cpu worker and go to part 2 with it. The planner leaving it out of 7B is recorded as a result, not as a fault. A compute path on the quantized blocks is future work; no ADR was opened.
