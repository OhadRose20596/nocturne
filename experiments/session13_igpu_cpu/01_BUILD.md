# Session 13, part 1 of 2: a worker with no discrete GPU (iGPU or CPU only), on our own engine

Work prompt for Claude Code. Written 2026-12-04 by Claude (Cowork) with Ohad. Run it on the M5 inside the `nocturne` repo.
Part 1 builds, tests on the M5 and measures the new host in isolation. Part 2 (separate prompt, written after part 1 passes) runs the new host inside PP and hybrid placements with the planner.

## 0. Goal and boundary

Goal: a machine with an integrated GPU (Intel or AMD) or no usable GPU joins a Nocturne job as a worker, runs layers on our torch engine (`nocturne/engines/torch_tp`), is profiled, and is placed by the planner like any other host. llama.cpp is not used and not touched.

Why the torch engine and not a new one: the wire protocol, the placement planner, the recorder and the timeline all live in it. A second engine would redo that work. The exit is in step 6.

Out of scope: speed. A weak node is useful if the planner gives it few layers and the job is faster or fits. We measure and predict, we do not tune kernels.

## 1. Read first

`CLAUDE.md`. `docs/ENGINE_DESIGN.md`, `docs/MEASUREMENT.md`, `docs/PLANNER.md`, `docs/JOIN.md`. `nocturne/engines/torch_tp/`: `engine.py`, `hybrid.py`, `plan.py`, `operate.py` (`BACKEND_DEVICE`), `profile.py`, `recorder.py`, `quant.py`, `loader.py`, `autoplan.py`. `nocturne/dashboard/autoplace.py` and `peers.py`. `scripts/15_join.sh`, `15_join.ps1`, `16_join_apply.py`, `07_preflight.sh`. `experiments/session7_hetero/` (the mixed device rule) and `experiments/session6_hybrid/` (the weak node case).

Rules: English, short sentences, no em dash or en dash in Markdown. No Hebrew in code or command blocks. Never bind `0.0.0.0`. Every new flag is off by default and an existing run without it is unchanged. Do not install or upgrade torch on the M5, the Air or the gtx host. Never reverse an ADR silently. New tool means a line in `docs/LEARNING_RESOURCES.md` first.

## 2. What exists and what is unknown

The engine already names `cpu` as a device. `BACKEND_DEVICE` maps `cpu` to `cpu`, and `autoplan` uses it for placeholder ranks. No run ever used it. Everything below is untested, so test before assuming:

- `engine.py` and `hybrid.py` synchronize and read memory only for `mps` and `cuda`. A CPU rank has no sync, and `mem_metrics` returns None.
- `recorder.py` samples GPU state only for CUDA. CPU load and memory need a sampler for CPU ranks.
- `plan.py` budgets memory as VRAM or an MPS heap. An iGPU or CPU rank shares system RAM with the OS. The budget is free RAM minus a reserve, and it must be measured at preflight, not assumed.
- One compute dtype (bf16) is used for all ranks. On a CPU without native bf16 (AVX512_BF16 or AMX) a bf16 matmul is slow. fp32 doubles the weight memory.
- GGUF quantized weights are expanded in chunks before every matmul (`quant.py`). On a CPU that may cost more than the matmul. Keeping dense weights resident may be faster where RAM allows.
- Mixed device TP is blocked by default (`allow_mixed_devices`, session 7). PP across devices is not affected.

## 3. Build

C0. **Inventory of the target host.** Ohad runs `15_join` on it. Read the report. Extend `15_join` where it lacks: OS (native Windows, WSL2, Linux), CPU model, physical cores, ISA flags (avx2, avx512, avx512_bf16, amx), RAM total and free, memory bandwidth (a short numpy or torch copy test), iGPU vendor and model, drivers, which torch is installed and which devices it sees (`torch.cuda`, `torch.xpu`). Do not guess the vendor: write the branch from what the report says.

C1. **Backend choice per host, written as a table in `docs/BACKENDS_TORCH.md`.**
- Any CPU: device `cpu`. Always works. This is the baseline and the first deliverable.
- Intel iGPU (Iris Xe, Arc graphics in Core Ultra): device `xpu` through `torch.xpu`, only if the installed torch build has it. Native Windows or Linux. Not through WSL2 unless the C0 report shows `xpu` visible there.
- AMD iGPU: no supported torch path on Windows. ROCm on Linux does not officially support most iGPUs. Treat as `cpu` and say so. Do not install DirectML (frozen, old torch).
- Torch Vulkan is for mobile only. Not an option.
State what each choice needs from the host (torch build, driver). The install command for the new host goes to Ohad as a message, never run by you.

C2. **Device plumbing.** Add `xpu` next to `mps` and `cuda` wherever a device is switched on: `BACKEND_DEVICE`, `autoplace.DEVICE`, `runconfig` device spelling, `engine.py` sync and `mem_metrics`, `hybrid.py` sync, `plan.py` device checks and `mps_floor` logic, `recorder` and the dashboard peer check. For `cpu` and `xpu` write the real implementation of sync and memory (RSS for CPU, `torch.xpu.memory_allocated` for XPU). A single helper for "synchronize device" and "device memory" is better than a fourth `if` chain. Behavior for `mps` and `cuda` must not change: the existing tests and one recorded run on the M5 prove it.

C3. **Memory budget for shared RAM.** `host_budget_gb` for a `cpu` or `xpu` host: measured free RAM at preflight times a fraction, minus a fixed OS reserve (default 2 GiB, flag to change, recorded in the run). The planner stays the authority. Show the arithmetic in the preflight output.

C4. **Compute dtype per host.** Preflight times a matmul of the model's shape in fp32, bf16 and fp16 on the device and records the result. A rank may compute in a different dtype from the wire dtype. The wire dtype stays what it is today. Add `compute_dtype` per rank (default: today's behavior). Document the numeric consequence: stages with different compute dtypes give slightly different logits. Measure the divergence in C6 and write it down. Do not hide it.

C5. **Weight residency on CPU.** Two modes for quantized models: chunk expansion per matmul (today) and dense resident (expand once at load). Flag `--resident dense|chunked`, default `chunked`. The profile (P2 of the planner) benchmarks both on the host and the planner may pick. Dense resident costs more RAM: the budget check in C3 must use the right bytes for the mode.

C6. **Samplers for the timeline.** CPU utilization and memory for CPU ranks. For an iGPU: only what is available without root (Intel: none cross platform, then mark `n/a`). The timeline must show a CPU rank's compute phases from the engine's own timestamps, which are device independent. Say in `docs/MEASUREMENT.md` which device states are measured and which are inferred for each backend.

C7. **Laptop effects.** Record power state (plugged in, power plan), CPU frequency at start and end, and a thermal throttling flag if the OS exposes one. A run on battery is marked invalid unless forced. Add the fields to `record.json`.

## 4. Verify, no new network runs yet

1. The existing test suite passes. A recorded run on the M5 (MPS) before and after gives equal tokens and a time within the usual noise.
2. New unit tests: device helpers for all four devices (skip what the machine lacks, but the code path for the others is exercised with a fake device object); budget arithmetic; dtype selection; `plan.plan` with a `cpu` rank and a `xpu` rank; the mixed device check still blocks TP and still allows PP.
3. Run the engine with `--device cpu` on the M5 itself (CPU of the M5, no MPS) on the 0.5B and 1.5B models. Tokens equal the reference per the criterion of `experiments/engine_gguf/` (`compare_tokens.py`, `ppl_engine.py`). Same for a GGUF quantized model in both residency modes.
4. A two rank PP on the M5 with one rank on `mps` and one on `cpu`, loopback, 1.5B. Tokens equal the reference. Record the divergence of the hidden state at the hop (max abs and relative) for bf16 against fp32 compute on the CPU rank.
5. Mutations as in earlier sessions: break the CPU sync helper, the RAM budget, the dtype choice and the residency flag, and show a test fails each time. A fresh subagent review and a review request file for Codex (`REVIEW_REQUEST_CODEX.md`).

## 5. Measure on the new host (needs Ohad and the machine)

Only after step 4 passes. Wi-Fi is the baseline. Plugged in. 3 repeats.

M1. Profile with the planner's P2 benchmark: decode and prefill time per layer for the 7B shape in each dtype and both residency modes, device `cpu`, and `xpu` if C1 allows it. Report ms per layer next to the bound `bytes per layer / measured memory bandwidth`. If the measurement is far above the bound, say what limits it (dequant, threads, dtype conversion).
M2. Threads: `torch.set_num_threads` at the physical core count, half, and one less than physical. Pick by measurement and record it.
M3. One host alone: the largest model that fits in its budget, tokens per second, local only. This is the single node baseline for the later comparison.
M4. Link: the planner's link probe between the new host and the M5, both directions.

Write the numbers to `experiments/RESULTS.md` (append only) with host, date, torch version, engine hash, device, dtype, residency, threads. Write predictions first in `PREDICTIONS.md`: expected ms per layer from bandwidth, expected single node tokens per second, and which backend wins. Part 2 starts from these.

## 6. Exit: when torch is not enough

Stop and ask Ohad, with the numbers, if either holds: the best CPU or XPU decode time per layer is so slow that the planner gives the host zero layers on every model we use, or an iGPU path is needed that torch does not offer (for example an AMD iGPU on Windows). Candidates then are ONNX Runtime (OpenVINO for Intel, DirectML for any Windows GPU) or a second small engine. That is a design change with its own ADR. Do not start it in this session.

## 7. Records

`experiments/session13_igpu_cpu/`: `PREDICTIONS.md` (before M1 to M4), `VERIFY.md` (tests, mutations, the divergence numbers), `REVIEW.md`, `REVIEW_REQUEST_CODEX.md`, `runs/` (raw, never edited). Update `docs/BACKENDS_TORCH.md`, `docs/MEASUREMENT.md`, `docs/PLANNER.md` (the cost model needs nothing new if the profile is per host and per mode, say so or say what changed) and `docs/CURRENT_CONTEXT.md`. Commit in small steps. Do not run `git status` from a sandbox shell.

End with a short summary for Ohad: what works on which backend, the measured ms per layer, what blocked, and the decision for step 6.
