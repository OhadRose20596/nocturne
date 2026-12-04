# Review request for Codex: session 13, part 1 (a worker with no discrete GPU on our engine)

You did not write this code. Please look for errors, not for style. Rate each finding high, medium or low, and say how to check it.
Put your answer in `experiments/session13_igpu_cpu/REVIEW_CODEX.md` (Ohad pastes it). Short sentences. No em dash, no en dash.

## What changed

A rank of our torch engine can run on a host with no discrete GPU: on the CPU, or on an Intel GPU through `torch.xpu`. Such a host is probed, gets a memory budget from its free RAM, may compute in its own dtype and hold quantized weights dense, and is planned like any other host. llama.cpp is not touched.
Start SHA: `71e7da7`. The diff is `git diff 71e7da7 -- nocturne tests scripts docs experiments/session13_igpu_cpu`.

1. **The device helper.** `nocturne/engines/torch_tp/devices.py`: device kinds, `synchronize`, `memory`, `place`, the compute dtype pick, the modes of a host and their order, mode tokens. Callers: `engine.py`, `hybrid.py`, `loader.py`, `plan.py`, `operate.py`, `recorder.py`.
2. **The engine.** `hybrid.py`: `RankRuntime` (wire dtype against compute dtype, residency, threads, the casts in `_finish`, `_unit` and the head), `GroupComm` with a wire dtype, `xpu_metrics`, the metrics of a cpu rank. `loader.py`: dense residency, a cpu rank owns its weights.
3. **The engine planner.** `plan.py`: `RankIn`, `Placement` and `RankSpec` get `compute_dtype`, `resident`, `threads`; the bytes of a mode; the GGUF reader in the host sum; a group with mixed compute dtypes is refused.
4. **The RAM budget and the probe.** `nocturne/placement/budget.py` (`shared_ram_budget`), `hostprobe.py`, `hybrid_run.py` (`host_preflight`, `host_postflight`, the flags, `numerics_of`), `operate.py` (`Operator.apply`, `shared_ram_hosts`, `fill_devices`).
5. **Samplers and the timeline.** `recorder.py` (rows of a cpu or xpu rank), `timeline.py` (RSS per rank, free RAM per host).
6. **The planner.** `profile.py` (a benchmark in a mode), `autoplan.py` (`host_modes`, `expand_modes`, `search_modes`, `measured_budget`), `autoargs.py` (`--no-modes`).
7. **Join.** `scripts/15_join.sh`, `scripts/15_join.ps1`, `scripts/16_join_apply.py`: the host inventory.

Read `docs/BACKENDS_TORCH.md` first. The task text is `01_BUILD.md`. The predictions are in `PREDICTIONS.md`. My own record is `VERIFY.md`.

## Rules the code must follow

1. Every new flag is off by default. A run without one is unchanged: the same PLAN message, the same frames, the same record keys.
2. Behaviour for `mps` and `cuda` does not change. Planned bytes of an mps or cuda rank are the ones of before.
3. The engine planner is the authority on memory. The measured budget only sets `host_budget_gb` of a host whose placement names none.
4. The wire dtype does not change when a rank computes in another dtype. Frame sizes and the frame formula hold.
5. The pure files (`nocturne/placement/*.py`, the pure parts of `devices.py`) import no torch at module level and do no I/O.
6. Never bind `0.0.0.0`. Security is deferred by ADR-009. Old run folders are never changed. No new dependency. torch is not installed or upgraded on the M5, the Air or gtx.
7. Scripts run on macOS bash 3.2 and Linux bash 4 and later.

## Questions I would most like checked

1. **Unchanged for mps and cuda.** Is there any path where a run that uses none of the new flags and has no cpu or xpu rank gets another PLAN message, another frame, another record key or another planned byte count? The evidence is section 2 of `VERIFY.md`: one mps run before and after, and tests. No cuda run was made.
2. **The casts.** `RankRuntime._finish`, `_unit`, the head, and `GroupComm`: with a float32 rank in a pipeline and in a TP group, is every tensor that leaves the rank in the wire dtype, and every tensor that enters cast once? Is the group sum the same on every rank of a group whose ranks compute in float32? A group with mixed dtypes is refused; is that the right line?
3. **The hang.** A mutation that sends a hop in float32 is caught only because the test never returns (`VERIFY.md` section 7). Should the receiver check the dtype of a frame and fail with a message? Is there a real path that can produce this?
4. **The budget arithmetic.** `shared_ram_budget` and `host_preflight`: free RAM x fraction minus the reserve, rounded down, applied only when the placement names no budget for the host. The budget covers every rank of the host, an mps rank included; a host that also has a cuda rank gets none. On a Linux host `MemAvailable` counts page cache as free; with the weight file mapped by a rank that just ended, is the next run's budget too generous?
5. **A probe that fails.** It fails nothing. The host then takes the budget of its `peers.yaml` entry (half of `mem_gb`), or none when the entry has no `mem_gb`, with a line in the log. Is that the right default, or should a cpu host without a probe refuse to run?
6. **The 512 MiB of the GGUF reader.** Measured once, on one file (1.5B Q8_0, 508 MB). It is added for cpu and xpu ranks only. Does it scale with the vocabulary or the tensor count? Should the reader be dropped after the load instead?
7. **A cpu rank owns its weights.** `devices.place` clones a tensor that `.to("cpu")` returned unchanged. The safetensors path now does this too. During the load the mapped pages and the copy exist together. Is the budget check in the loader placed before the copy in every path?
8. **Dense residency.** `load_from_source`: the dense bytes are computed before the expansion and checked against the budget. Are they right for every quant type and for a row or column slice of a TP rank? The plan and the loader must agree: `test_dense_residency_loads_dense_tensors_and_computes_what_chunked_computes` checks one Q8_0 file only.
9. **Planned bytes of a mode.** `plan.py`, the branch `if cd is not None or res is not None`: float32 doubles weights, KV and workspace; chunked blocks do not grow, only norms and biases. Is the workspace of a dense rank of a quantized model too large now (it still holds the dequantization chunk)?
10. **The dtype pick.** `pick_compute_dtype` looks at the time of one token. On the M5 bfloat16 wins for one token and loses by 6 times for 64 tokens. `--auto` uses the full profile, the flag `--compute-dtype auto` does not. Is the flag misleading as it is?
11. **The mode search.** `autoplan.search_modes` tries two mode choices and takes the one that needs fewer hosts, then the better objective. Mode tokens (`cpu+float32+dense`) pass through `nocturne/placement/search.py` as device strings. Is there a place in the search, the cost model or the dashboard that parses a device string and breaks on a token?
12. **The comparison rule.** `numerics_of` adds the compute dtype and the residency given by a flag. `threads` is left out. A dtype or residency named in the placement file changes the file hash, which is already part of the numerics. Is anything missing?
13. **Validity.** A run on battery is recorded and marked not valid; throttling is reported and does not change `valid`. The run card shows a warning; `report.py` does not read `validity` yet. Should a report refuse or mark such a run?
14. **The host probe.** `hostprobe.py`: the parsers for `pmset`, `/proc/meminfo`, `/proc/cpuinfo`, `cpufreq`, and the Windows query through `powershell.exe` from WSL2. None of the Linux and Windows parts ran on a real host. `run_remote` builds an ssh command: quoting, a timeout, what happens when the remote python is missing.
15. **The join scripts.** `15_join.sh`: the inventory block under bash 3.2 and under `set -u`; `lscpu` and `lspci` missing; a host in WSL2 without the Windows facts file. `15_join.ps1`: never run. `NOCTURNE_TORCH_INDEX` on a host without NVIDIA.
16. **The sampler.** `recorder.py`: rows of a cpu rank carry `rss` and the host's free RAM. Does sampling the RSS every 20 ms cost enough CPU to disturb a cpu rank that uses every core?

## Already found by a first review and fixed

A subagent reviewed the range `71e7da7..3177b6c` before you. `REVIEW.md` has its 15 findings, the tests it named, four suspicions, and what was done with each. In short, so you need not find them again, and so you can check the fixes (commit `0f4a6e5`):

- Host probe: a low or critical Windows battery is battery; an unknown power state is listed in `validity.unknown`; on WSL2 no throttling flag is derived from the performance counter; the PowerShell query keeps its other lines when the counter fails; each part of the light probe fails alone; the matrix timing stops after 20 s per dtype.
- Preflight: a failed probe keeps a dtype the flag names and falls back to the budget of the peer entry; a host with a cuda rank gets no measured budget; bad budget flags are refused at the argument check.
- Planner: the search counts the 512 MiB of the GGUF reader as the engine planner does; the mode search compares the group size before the rate; `--no-modes` profiles a cpu host with its thread count; a profile of the default mode has the keys of before.
- Engine: the coordinator's own rank rounds its logits to the wire dtype as a remote rank does; a cuda rank reads the memory of its own card.
- Comparison rule: the residency flag is part of the numerics.
- Tests: the thread count is restored after every test; the dtype label of every hidden, head and all-reduce frame is asserted; the chunk loop is exercised against dense weights.
- Kept as stated limits: a rank that names the run's dtype next to a rank that names none counts as a mixed group; the GGUF reader is counted for ranks that get shipped weights and never open the file; the bf16 reduce branch and `--async-send` with a cast have no test; `auto_plan` is not driven through the mode branch with the real search.

## How to run the checks

```bash
~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_session13_devices.py -q
~/dev/nocturne-torch/bin/python -m pytest tests -q
~/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp.hostprobe --light
~/dev/nocturne-torch/bin/python -m nocturne.engines.torch_tp.hostprobe --device cpu
bash -n scripts/15_join.sh
bash experiments/session13_igpu_cpu/run_ref.sh X_cpu_check experiments/session6_hybrid/placements/R0_0.5b_cpu.yaml --reference R0_qwen2.5-0.5b-bf16_cpu_r1
```

The last line makes one recorded run of 0.5B on the cpu of this machine and compares it with the session 6 reference (about 20 s on the M5). It needs `PATH="/opt/homebrew/bin:$PATH"` on a Mac. The mutation check is `mutate.py`; it needs a git worktree and never runs in the working tree.
