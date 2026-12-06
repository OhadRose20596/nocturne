# Backends of our torch engine: a host with no discrete GPU

Session 13, part 1 (2026-12-04). This page says which devices a rank of our engine (`nocturne/engines/torch_tp`) can run on, what each one needs, and what is different on a host whose only memory is the system RAM. llama.cpp is not part of this page; its backends are in `docs/BACKENDS.md`.

State in one line: `cpu` is verified on the M5 with recorded runs. `xpu` is written and unit tested with a stand-in, and has not run on a real Intel GPU. The new host has not been measured yet.

## 1. What a rank needs from a device

A rank does four things that depend on the device. All four are in one file, `devices.py`.

| need | helper | cpu | xpu | mps | cuda |
|---|---|---|---|---|---|
| put a tensor on the device | `devices.place` | the rank takes its own copy of a memory mapped slice | `.to("xpu")` | `.to("mps")` | `.to("cuda")` |
| wait for queued work | `devices.synchronize` | nothing to wait for | `torch.xpu.synchronize(device)` | `torch.mps.synchronize()` | `torch.cuda.synchronize(device)` |
| memory of the process on the device | `devices.memory` | resident memory of the process (psutil) | `torch.xpu.memory_allocated`, `memory_reserved` | MPS allocator | CUDA allocator |
| the dtype it computes in | `devices.compute_dtype_of` | the run's, or its own | the run's, or its own | the run's | the run's |

A device string may carry an index (`cuda:1`, `xpu:0`). `devices.kind` gives the part before the colon and refuses anything else.

## 2. The backends

| backend in `peers.yaml` | device | what the host needs | state |
|---|---|---|---|
| `metal` | `mps` | Apple silicon, a torch build with MPS | measured since session 5 |
| `cuda` | `cuda` | an NVIDIA GPU with its driver, a torch CUDA wheel. On Windows: inside WSL2 | measured since session 8 |
| `cpu` | `cpu` | nothing more than torch. The CPU wheel is the smallest: index `https://download.pytorch.org/whl/cpu` | the baseline. Verified on the M5 in this session (section 9) |
| `xpu` | `xpu` | an Intel GPU that PyTorch lists, the Intel GPU driver, the torch XPU wheel (index `https://download.pytorch.org/whl/xpu`), and `torch.xpu.is_available()` true | code and unit tests only. Not run on a device |

What PyTorch lists for XPU (its "Getting Started on Intel GPU" page, read on 2026-12-04; link in `docs/LEARNING_RESOURCES.md`): Intel Arc A and B series, and Core Ultra processors with Arc Graphics (Meteor Lake H, Arrow Lake H, Lunar Lake, Panther Lake). Older Iris Xe and UHD graphics are not on the list. Systems: Windows 11, Ubuntu 24.04 and 26.04, and WSL2 with those Ubuntu versions. The page marks the backend as a prototype. It supports float32, bfloat16 and float16.

What is not offered.

- **An AMD integrated GPU runs as `cpu`.** torch has no backend for it. DirectML is a separate package (`torch-directml`) tied to old torch versions; it is not used.
- **torch Vulkan is not an option.** It is a prototype for mobile builds and has no wheel for desktops.
- **A native Windows peer.** The decision of session 8 holds: a Windows machine joins through WSL2. XPU inside WSL2 is on the PyTorch list, so the decision does not block an Intel iGPU. Running the engine in native Windows would need an engine change (`hybrid.py` imports `resource`).

## 3. Which backend a new host gets

The join report decides. Nobody guesses the vendor.

1. Ohad runs `bash scripts/15_join.sh --check ...` on the host (`docs/JOIN.md`). The report now carries the host inventory: CPU model, physical and logical cores, ISA flags, RAM total and free, display adapters, power state, and, once torch imports, the torch threads, the memory bandwidth and every device torch sees.
2. `python scripts/16_join_apply.py apply ...` prints the inventory and one line that says what it means.
3. The rule: an NVIDIA GPU gives `cuda`. Else, `torch_xpu=1` in the report gives `xpu` (set `backend: xpu` in `peers.yaml` by hand; the tool writes `cpu`). Else `cpu`.
4. To get `torch_xpu=1` the host needs the XPU wheel. The join script takes the wheel index from `NOCTURNE_TORCH_INDEX` on a host without NVIDIA. On Windows it is the parameter `-TorchIndex` of `15_join.ps1`, which passes it into WSL. The install command is given to Ohad as a message; it is never run by an assistant.

The ISA flags say which dtype can be fast on the CPU: `avx512_bf16` or `amx_bf16` (x86) and `FEAT_BF16` (Arm) are native bfloat16; `avx512_fp16` is native float16. Without them a bfloat16 or float16 product is converted on the way and is slow. The flags are a hint. The dtype is chosen from a measurement (section 5).

## 4. The RAM budget of a cpu or xpu host

A cpu or xpu rank has no memory of its own. It shares the system RAM with the OS and with every other program. So the budget of such a host is measured when the run starts.

```
host_budget_gb = free RAM at preflight x fraction - OS reserve
```

- Free RAM: `psutil.virtual_memory().available` on the host, or `MemAvailable` of `/proc/meminfo` without psutil.
- `--ram-fraction`, default 0.8. `--os-reserve-gib`, default 2 GiB. Both are recorded in the args of the run when given.
- The result is rounded down to 10 MB. It becomes `host_budget_gb` of the host in the placement of this run, and the engine planner checks it as it checks every host budget. The planner stays the authority: a placement that does not fit is rejected before any process starts.
- The preflight prints the arithmetic:

```
[run] shared RAM budget of m5: 8.70 GB free x 0.8 - 2 GiB OS reserve (2.15 GB) = 4.81 GB (host_budget_gb of this run)
```

- A placement that names its own `host_budget_gb` for the host keeps it. The preflight prints both numbers, and says so when the placement asks for more than was measured.
- A probe that fails does not fail the run. The host then gets the budget of its `peers.yaml` entry (half of `mem_gb`) and the log says so. With no `mem_gb` there is no budget, and the log says in capitals that the sum is not checked.
- A host that also has a cuda rank gets no measured budget: the card has its own memory, and one host budget would count it against the RAM. The arithmetic is printed, and the log asks for `host_budget_gb` or a `budget_gb` per rank in the placement.
- The record holds `shared_ram_budget` (the numbers and the text per host) and `host_probe`.

What the planner counts against the budget of a host: the planned bytes of each rank (weights, KV cache, workspace), 200 MiB per rank process, and 512 MiB more for a cpu or xpu rank that reads a GGUF file. The last number is the memory the GGUF reader keeps after it parsed the vocabulary: 508 MB measured on the M5 with the 1.5B Q8_0 file. It is process memory, so it is in the host sum and not in the rank's own total. Plans of mps and cuda ranks are unchanged.

Limits.

- **Free RAM moves.** On the M5 with apps open it went from 7.5 to 10.8 GB within fifteen minutes, so the same placement was accepted in one run and rejected three minutes later. For a series, give `host_budget_gb` in the placement or close the apps.
- The budget covers all ranks of the host, an mps rank included when the host also has a cpu rank. On a Mac that is right: the memory is shared.
- The 512 MiB of the GGUF reader are counted for every cpu or xpu rank of a GGUF model. A remote rank that gets shipped weights reads a cache and never opens the file, so for it the plan is 512 MiB too high. The plan does not know whether weights are shipped.
- The 2 GiB reserve is a default, not a measurement of what the OS of the new host needs.

## 5. The compute dtype of a rank

The run has one dtype on the wire, bfloat16 by default. A rank may compute in another dtype. The wire does not change.

- Placement key per rank: `compute_dtype: bfloat16 | float32 | float16`. Run flag for cpu and xpu ranks that name none: `--compute-dtype auto | bfloat16 | float32 | float16`.
- `auto` takes what the host probe measured: the time of one matrix product of the model's shape per dtype. bfloat16 stays unless float32 is more than 10 percent faster. float16 is measured and never chosen by `auto` (its range ends at 65504).
- Where the casts are: a hidden state that arrives is cast to the compute dtype; a hidden state that leaves is rounded to the wire dtype; a partial sum of a TP group is sent in the wire dtype and the group sum is rounded to the wire dtype before every rank uses it; logits leave in the wire dtype. So frame sizes are the ones of before, and the frame formula holds.
- A float32 rank holds twice the bytes: weights, KV cache and workspace. The planner counts that. Quantized weights held as blocks (chunked) do not grow; only norms and biases do.
- A TP group with mixed compute dtypes is refused, like a group with mixed devices, unless `allow_mixed_devices: true`. Name the same dtype on every rank of the group, or on none: a rank that names the run's dtype next to a rank that names none also counts as mixed, because the planner does not know the dtype of the run.
- The comparison rule: a run whose compute dtype or residency came from a flag is not compared under "every token" against a run without it, even with the same placement file (`hybrid_run.numerics_of`).
- A probe that fails does not drop a dtype the flag names. `auto` needs the probe; without it the ranks compute in the dtype of the run and the log says so.

Measured on the M5 CPU, 4 threads, torch 2.14.1 (the M5 has native bfloat16, `FEAT_BF16`).

| what | bfloat16 | float32 |
|---|---|---|
| one product 8960 x 1536, one token (probe) | 0.27 ms | 0.68 ms |
| the same, 64 tokens (probe) | 9.9 ms | 1.5 ms |
| decode step, 0.5B, one rank | 17.1 ms | 29.7 ms |
| decode step, 1.5B, one rank | 46.4 ms | 86.8 ms |
| scoring 4 x 128 tokens, 1.5B Q8_0 | 11.3 s | 2.5 s |

So on this CPU bfloat16 wins for one token and float32 wins for a prompt. The probe picks by the one token time. `--auto` uses the whole profile (decode and prefill) through the cost model.

Divergence, 1.5B, hidden state after 14 layers, 8 prompts (`experiments/session13_igpu_cpu/records/hop_15b.json`).

| compared | largest absolute difference | relative to the largest value | relative L2 |
|---|---|---|---|
| cpu float32 (rounded to bf16) against cpu bfloat16 | 8.0 | 0.12 percent | 0.21 percent |
| cpu float32 before rounding against after | 7.2 | 0.11 percent | 0.10 percent |
| cpu bfloat16 against mps bfloat16 | 0.5 | 0.008 percent | 0.05 percent |

Perplexity of 1.5B Q8_0 over 252 tokens: cpu bfloat16 12.871, cpu float32 12.864, mps bfloat16 12.850, mps float32 12.865 (`records/ppl_modes_15b_q8.json`). Tokens: 8 of 8 evaluation prompts equal in every run; the long prompt leaves the bfloat16 reference at token 35 (1.5B) and 56 (0.5B).

## 6. Residency of quantized weights

A GGUF file holds quantized blocks. A rank can hold them in two ways.

- `chunked` (the default, as before): the blocks stay as they are; each use expands a chunk.
- `dense`: every matrix is expanded once at load into the compute dtype.

Placement key `resident` (per rank or for the whole placement), run flag `--resident chunked | dense`. Safetensors weights are dense in either mode. The planner counts the right bytes for each, and the loader checks the budget before it expands.

Measured on the M5 CPU, 1.5B Q8_0, one rank.

| mode | tensor bytes | decode step | tokens |
|---|---|---|---|
| chunked | 1.64 GB | 411 ms | the reference |
| dense | 3.09 GB | 45.4 ms | every token equal, logit difference 0.0 |

Dense is nine times faster and costs 1.45 GB more. On the M5 GPU the chunked step takes 415 ms, so the cost is the expansion, not the device. The planner profiles both modes of a cpu or xpu host and may choose (`docs/PLANNER.md` section 12).

## 7. Threads

torch picks its own thread count (4 on the M5: the performance cores). A cpu rank can be given one: `threads: N` on the rank, or `threads: N` on the peer in `peers.yaml`, which fills cpu ranks that name none. The rank calls `torch.set_num_threads` and reports `torch_threads`. The sweep (physical cores, half, physical minus one) is measurement M2 on the new host. It has not been run.

## 8. The memory of a cpu rank

- **The weights are the rank's own memory.** A slice read from a file is a view of a memory map. A cpu rank copies it (`devices.place`), for safetensors and for GGUF. Before this session a cpu rank kept safetensors weights as mapped file pages, which the OS may drop and read again under pressure.
- **`current_allocated_bytes` of a cpu rank is the resident memory of the process**, and `memory_source` says so. `driver_allocated_bytes` is None.
- Resident memory counts mapped file pages the process touched. After a GGUF load the pages of the file are still mapped, so RSS is higher than the plan by up to the file size until the OS reclaims them. On Linux the rank also reports `rss_anon_bytes` (its own memory) and `rss_file_bytes` (mapped files) from `/proc/self/status`. On macOS `phys_footprint_bytes` is the number to compare with the plan; RSS there also misses pages the OS compressed.

Plan against measurement on the M5, after the change (footprint at the end of the run; the plan is the host total).

| run | plan | footprint | RSS |
|---|---|---|---|
| 0.5B bf16, cpu | 1.28 GB | 1.35 GB | 1.41 GB |
| 1.5B bf16, cpu | 3.47 GB | 3.52 GB | 3.51 GB |
| 1.5B Q8_0 dense, cpu | 4.41 GB | 4.30 GB (peak 4.61) | 5.91 GB |
| 1.5B bf16, layers 0 to 13 on cpu (pipeline) | 2.10 GB | 2.15 GB | 1.69 GB |

The dense load peaks 0.2 GB over the plan while the output head is expanded. The OS reserve covers it.

## 9. Laptop effects and the validity of a run

`hostprobe.py` reads the state of a host: power (AC or battery), the power plan (Windows), the CPU frequency and its nominal maximum where the OS gives them, and a throttling flag.

- A run with a cpu or xpu rank probes those hosts at the start and at the end. `--host-probe` probes every host.
- A host on battery at either end makes the run **not valid as a measurement**. The run still completes. The log says so, `record.json` holds `validity: {valid, reasons, forced}`, and the run card shows a warning. `--allow-battery` moves the reason to `forced`. The report across runs (`report.py`) does not read the mark yet: leave such a run out by hand.
- A host whose power state was not read (a probe that failed, an OS that does not say) is listed in `validity.unknown` and in the log. The run stays valid, and that is not proven.
- `host_probe` in the record holds both probes per host, and `throttled_during_run`.
- What is measured and what is not is in `docs/MEASUREMENT.md` section 16.

The samplers of a cpu rank record the CPU use of the process and its resident memory every 20 ms, and the free RAM of the host. For an xpu rank nothing reads the GPU utilization without root, so it is `n/a`.

## 10. What was verified on the M5

All on the M5 (24 GB, torch 2.14.1, 4 torch threads, AC power), loopback. Details and the predictions: `experiments/session13_igpu_cpu/VERIFY.md`.

| check | result |
|---|---|
| the recorded MPS run before and after the change | every token equal, logit difference 0.0; 2.26 and 2.29 tokens per second before, 2.33 and 2.30 after |
| cpu, 0.5B and 1.5B bf16, against the cpu references of session 6 | every token equal, logit difference 0.0 |
| the same against the mps references | 8 of 8 evaluation prompts |
| cpu in float32, 0.5B and 1.5B | 8 of 8 against both references |
| 1.5B Q8_0 on cpu, chunked and dense | dense equals chunked on every token; 8 of 8 against mps and against the run of `experiments/engine_gguf` |
| pipeline of mps and cpu, both orders, bf16 and float32 on the cpu rank | 8 of 8 in all four; 2 frames and 3112 bytes per decode step, as predicted |
| the same checks once more on the final engine, after the review fixes | `VERIFY.md` section 9 |

## 11. Limits

- `xpu` has not run on a device. The memory numbers of `torch.xpu` and the async copy mode (`inline`) are untested there.
- `scripts/15_join.ps1` got the Windows side of the inventory. It has not been run (no PowerShell on the M5).
- The host probe on Windows through WSL2 (`powershell.exe` from inside WSL) is written from the documentation and not run. If Windows does not answer, the probe falls back to `/sys/class/power_supply`, and each part of the probe fails alone, so the free RAM is still reported.
- The dtype pick of the probe looks at one token. A host that is fast in float32 for prompts and in bfloat16 for single tokens gets bfloat16 from the flag `auto`.
- The planner chooses the mode of a cpu or xpu host before the search, with one more try in the smallest mode. It does not search modes and layouts together.
- Speed tuning (thread pinning, large pages, another BLAS) is out of scope of this session.

## 12. Measured on a host with no discrete GPU (2026-12-06)

The Surface: Intel Core i5-8250U (4 cores, AVX2, no AVX-512), 8 GB of RAM, Windows 11 with WSL2, torch 2.15.0+cpu, Intel UHD 620 (not on the XPU list, so `cpu`). Tables: `experiments/RESULTS.md`, the section of 2026-12-06. Details: `experiments/session13_igpu_cpu/VERIFY.md` section 10.

| what | number |
|---|---|
| memory bandwidth, 4 torch threads | read 19 GB/s, copy 7 GB/s (M5: 82 and 60) |
| decode per layer of 7B, bfloat16 | 25.4 ms, 1.03 times the bandwidth bound (M5 on mps: 4.2 ms) |
| decode per layer of 7B, float32 | 55.7 ms |
| decode per layer of 7B Q8_0, chunked and dense | 695 and 25.6 ms |
| decode per layer of 1.5B, bfloat16 | 5.8 ms (M5 cpu: 1.45 ms) |
| prefill per token and layer of 7B, bfloat16 and float32 | 13.8 and 3.6 ms |
| threads | 4, the physical cores. Decode hardly changes with 2 to 8 threads |
| largest model alone | 0.5B, 9.3 tokens per second, 70 ms per decode step. Budget 2.13 GB with the WSL cap at 6 GB |
| link to the M5, 5 GHz Wi-Fi | 166 to 174 Mbit/s, round trip 8 ms |

What this changes in the sections above.

- **Section 5, the compute dtype.** A CPU without bf16 instructions still decodes faster in bfloat16 here, by 2 times. One token is limited by reading the weights, and bfloat16 is half the bytes. The rule "pick by measurement" stays; the expectation that an x86 CPU without the flag picks float32 was wrong.
- **Section 6, residency.** Dense is 27 to 30 times faster than chunked on this host (9 times on the M5). A cpu host should hold quantized weights dense whenever the budget allows.
- **Section 4, the budget on WSL2.** WSL2 gets half of the Windows memory by default. On an 8 GB machine the budget is then 0.56 GiB and every plan is rejected. `memory=` under `[wsl2]` in `.wslconfig` raises the cap. The join report shows the cap (`wsl_memory_limit`).
- **The planner.** With these numbers the planner gives the host no layer of 7B. The host is 5 to 9 times slower per layer than the other three and holds 4 layers at most. Since decode is at the memory bound, a faster backend on the same weights would not change this. Fewer bytes per weight would.

Decision (Ohad, 2026-12-06): the host stays a slow cpu worker. Part 2 runs it inside pipelines and hybrid placements, where it gets layers only when a placement names it. A compute path on the quantized blocks is future work and would need its own ADR.
