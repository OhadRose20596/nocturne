# Session 13 part 1: the review by a fresh subagent

Date: 2026-12-04. The reviewer was a new agent. It got the work prompt (`01_BUILD.md`), the commit range `71e7da7..3177b6c` and a list of what to look for. It did not get `VERIFY.md` or any conclusion. It read the code and ran no tests. It ran small snippets on pure functions and compared the keys of two recorded runs.

Its verdict: no defect that changes wire bytes, PLAN keys, planned bytes or numerics of an mps or cuda run without the new flags. The defects are in the host probe (battery and validity), in the planner's mode search, and in some tests.

## 1. Findings and what was done

Severity is the reviewer's. "Fixed" means code and a test in the commit that follows this file.

| # | severity | finding | done |
|---|---|---|---|
| 1 | medium | A Windows laptop on a low battery is read as AC: only `BatteryStatus` 1 counted, 4 (low) and 5 (critical) also mean discharging | fixed in `hostprobe.py` and `scripts/15_join.ps1` |
| 2 | medium | An unknown power state counts as valid with no mark | fixed: `validity` has a list `unknown`, and the log names each host whose power was not read. The run stays valid; the record says it is not proven |
| 3 | medium | The planner's search did not count the 512 MiB of the GGUF reader that the engine planner adds, so it filled a cpu host to its budget and the verifier then rejected the layout | fixed: `autoplan.process_bytes_of`, used by the search and the mode search. A test holds the search and `plan.host_totals` equal |
| 4 | medium | `search_modes` compared its two tries by rate only. A fast mode that needs three hosts could win over a small mode that needs two, against the rule "smallest group first" | fixed: fewer hosts first, then the rate |
| 5 | medium to low | A probe that failed dropped a dtype the flag named, and left the host with no budget at all | fixed: a named dtype is applied without the probe; `auto` says that it needs the probe; the host falls back to the budget of its `peers.yaml` entry (half of `mem_gb`), and the log says in capitals when there is none |
| 6 | low to medium | The measured RAM budget was applied to every rank of the host, a cuda rank included, whose memory is not RAM | fixed: on a host with a cuda rank the measured budget is printed and not applied, and the log asks for a budget in the placement. On a Mac (mps and cpu share the RAM) it is applied as before |
| 7 | low | An `--auto` run wrote three new keys into the profile of every host, and the record of a rejected `--auto` run held the new arguments at their defaults | fixed: the profile names its mode only when it has one; both records use `record_args` |
| 8 | low | `devices.memory` for cuda read the current card, not the rank's own (`cuda:1`) | fixed |
| 9 | low | The coordinator's own rank did not round its logits to the wire dtype, a remote rank did. `first_logits.npz` of a float32 rank depended on where the rank sat | fixed: `RankRuntime.wire_logits` for both. The four recorded float32 runs of this session are affected only in the logit difference column of the single rank runs (`C05_cpu_fp32_r2`, `C15_cpu_fp32_r2`): those compared unrounded float32 logits. Their tokens are not affected |
| 10 | low | A rank that names `compute_dtype: bfloat16` next to a rank that names none counts as a mixed group | kept. The engine planner does not know the dtype of the run (it is a run argument). The message now says: name the same dtype on every rank of the group, or on none |
| 11 | low | `--no-modes` profiled a cpu host without the thread count its runs use | fixed |
| 12 | low | The GGUF reader is counted for ranks that never open the file (a remote rank with shipped weights reads a cache, not the GGUF) | kept as a stated limit. It is a conservative over count of 512 MiB per such rank. The plan does not know whether weights are shipped. `docs/BACKENDS_TORCH.md` section 4 |
| 13 | low | A bad `--ram-fraction` or `--os-reserve-gib` ended in a traceback with no record | fixed: refused at the argument check |
| 14 | low | On WSL2 `throttled` meant "the Windows performance counter is under 100 now", which is true of an idle CPU, so nearly every run would be flagged | fixed: on WSL2 `throttled` stays unknown and `perf_percent` is reported |
| 15 | low | A join on battery now ends with exit 1 on macOS and Linux | kept, on purpose: the Windows join already failed on battery. `power` does not block `16_join_apply.py` |

Tests the reviewer named.

| test | problem | done |
|---|---|---|
| float32 pipeline | restored the thread count with a call that restores nothing, so later tests ran on one thread | fixed: a fixture puts the count back after every test of the file |
| float32 pipeline | a dtype assertion that could never fail; the wire dtype of the head frame with the logits was not asserted | fixed: a fixture records the dtype label of every hidden, head and all-reduce frame, and the test asks for bfloat16 on all of them, with the float32 rank last, first, and as the coordinator's own rank |
| flags off | checked a constant and the presence of strings | fixed: `record_args` is tested on a namespace without and with the flags. The parser itself is still built inside `main` and is not tested |
| dense equals chunked | every matrix of the tiny model was under the chunk size, so the chunk loop never ran | fixed: a second test lowers the chunk size and counts the products. Equality there is checked to 1e-4, not bit for bit |
| Windows parser | status 1, 2 and empty only | fixed: 1 to 6 |
| group test | the bf16 reduce branch and `--async-send` with a cast are not covered | open |
| mode search | `auto_plan` is not driven through the mode branch with the real search | open. `search_modes` is tested with a stand-in search, now also for the group size |

Suspicions the reviewer could not verify (no Windows or x86 host).

| # | suspicion | done |
|---|---|---|
| S1 | The WSL2 power query is fragile: stdout dropped on a failed last line, a localized plan name breaks the decoder and kills the whole probe, no Windows PATH over ssh | fixed as far as it can be without the host: the counter is in a try, stdout is kept and decoded with replacement, `powershell.exe` is also looked for at its fixed path, `/sys/class/power_supply` is the fallback (with USB-C chargers and battery status), and each part of the light probe fails alone, so the free RAM is always reported. Not run on Windows |
| S2 | The full probe may pass its 300 s timeout on an x86 CPU without bfloat16 or float16 kernels | fixed: each dtype and token count stops after 20 s and is listed in `matmul.cut_short` |
| S3 | `--resident` was not part of the numerics; dense and chunked are equal in the recorded cpu runs, which is not proof for 7B layers on a GPU | fixed: the flag is part of `numerics_of`. A dense run is no longer held to "every token" against a chunked reference |
| S4 | `docs/BACKENDS_TORCH.md` was named in docstrings and not committed | it is in the commit that follows this file |

## 2. What the reviewer checked and found correct

Default mps and cuda runs (PLAN keys, planned bytes, metrics keys, the preflight returns before any probe, record keys equal between `B_hybrid_before_r1` and `B_hybrid_after_r1`). `GroupComm` with and without a wire dtype. The casts of `RankRuntime`. The loader's dense byte count and its budget check before the expansion. Planned bytes against the loader for the four modes. `devices.synchronize`, the mode tokens, `rank_modes`, `pick_compute_dtype`. The budget arithmetic and `Operator.apply`. Mode tokens never reach `plan.validate`. The profile cache key. The parsers for `/proc/meminfo`, cpuinfo, `pmset`, `lscpu`; remote quoting; a timeout on every subprocess. `15_join.sh` under bash 3.2 and `set -u`. No new listener and no `0.0.0.0`.

## 3. After the fixes

State of the tree at `0f4a6e5` (engine hash `1605aa29`):

- The suite: 719 passed, 12 skipped (before the session: 667 passed, 13 skipped). `tests/bench/test_session13_devices.py` holds 51 tests.
- Mutations, round 3 (`records/mutations_round3.json`): 44 of 44 caught. 14 of them are on the code of the fixes above.
- Runs on the fixed engine (`cpu_runs4.sh`, `VERIFY.md` section 9): the recorded MPS run and six cpu checks, every token equal to the runs of before the fixes. The float32 run of 0.5B now records rounded logits; they differ from the earlier record by 0.062 at most, with the same tokens.
- Still open, as listed above: findings 10, 12 and 15 are kept as stated limits, and two test gaps remain (the bf16 reduce branch with `--async-send` and a cast; `auto_plan` through the mode branch with the real search).
