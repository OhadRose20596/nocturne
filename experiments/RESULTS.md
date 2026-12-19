# Experiments Log

Append-only. Every row: who, when, which llama.cpp commit, which model, which device/split. If a run fails, log it too (notes column).

## Build log

| date (UTC) | host | backend | llama.cpp commit | notes |
|---|---|---|---|---|

## Model hashes

| file | sha256 | size |
|---|---|---|
| Qwen2.5-32B-Instruct-Q4_K_M.gguf (bartowski) | 2e5f6daea180dbc59f65a40641e94d3973b5dbaa32b3c0acf54647fa874e519e | 19851336576 |
| Qwen2.5-32B-Instruct-Q5_K_M.gguf (bartowski) | 371c9d50b4c2db96c7b6695b81a23c03c10a0ee780a8c3fe9193aac148febdaf | 23262157696 |
| Qwen2.5-32B-Instruct-Q6_K.gguf (bartowski) | 3393e05b12396e0e6c786f5fb99837eb77ef9eb0b30d940e30d94c2f5506054a | 26886155136 |
| Qwen2.5-32B-Instruct-Q8_0.gguf (bartowski) | fc5103335689b33d576ebe8bf50b35a5e04ca6f7cf0753c2f2df1079dabbb78f | 34820885376 |

Rows added 2026-11-07 (session 5). Each hash was computed on both Macs and matched; the Air copy of Q8_0 was deleted after the check (disk), RPC workers do not read the file.

## Table A — PoC-0: single machine, chosen device (`scripts/05_bench.sh`)

Paste the markdown table llama-bench prints, preceded by the `host= backend= commit= date=` line. Raw rows are also in `bench.csv`.

## Table B — PoC-1: requester + remote worker(s), manual split (`scripts/05_bench.sh rpc <ip>`)

Same format as A; the `label` in bench.csv encodes the split (`rpc_<ip>_split_0,1`). Record which machine was requester and which worker.

## Table C — network baseline (`scripts/06_net_baseline.sh <peer>`)

| date (UTC) | from | to | RTT avg ms | iperf3 | link (eth/wifi/tailscale) | notes |
|---|---|---|---|---|---|---|

## Observations

- **2026-10-10 — Two tooling errors found while reading the first real R0 runs (Claude). Both fixed in `08_r0.sh` / `09_r0_report.py`; affected runs moved to `experiments/r0/runs_superseded_ts_syntax/`.**
  1. **Device order is remote-first.** `src/llama.cpp:275` ("add RPC servers at the front of the list to minimize network transfers"). Verified from `llama-cli --verbose` on the Air (requester) with the M5 as worker: `-ts 0,1` → all 29 layers `assigned to device MTL0` (4168 MiB local, RPC buffer 0); `-ts 1,0` → all 29 on `RPC0` (4168 MiB remote); `-ts 1,1` → layers 0–14 on `RPC0` (1996 MiB), 15–28 on `MTL0` (2172 MiB). ARCHITECTURE.md, `04_run_two_machines.sh`, R0_PROTOCOL, the runbook and the report's verification logic had it backwards; corrected.
  2. **`llama-bench -ts` syntax.** `llama-bench` uses `/` between devices and `,` between *sweep configurations*. `-ts 0,1` therefore ran two configs — `[0]` (all-zero → default memory-proportional split) and `[1]` (all on device 0 = the RPC worker) — and `-ts 1,1` ran `[1]` twice. Each `bench.json` holds four entries. The historical `05_bench.sh` had the same bug, so any Table-B row ever produced by it carried a wrong label.
  **What the superseded runs still show** (Air M3 requester, M5 worker, Wi-Fi, ping avg ≈ 12 ms / max 50–78 ms, same SHA and model hash on both): M5 local (Table A) pp256 = 683 ± 30, tg64 = **26.3 ± 0.3** t/s. All layers on the M5 *remote* (`[1]` config, 3 runs): pp256 = 309–331 (one run 488), tg64 = **6.6 / 7.4 / 9.9 / 10.3** t/s. Default split ≈ 60 % remote / 40 % local (`[0]` config, 2 runs): pp256 = 203–218, tg64 = 8.2 / 9.7 t/s. So decode on the *same* M5 GPU went from 38 ms/token local to ~100–150 ms/token when driven over one Wi-Fi hop — **an added ~60–110 ms per token on a link whose ping RTT is ~12 ms**, i.e. several round-trips' worth per token, not one. Candidate explanations to separate in R0 on Ethernet and in R1: Wi-Fi jitter (p95 was 4–6× the mean), the number of RPC messages per token (`set_tensor` of inputs, serialized `graph_compute`, `get_tensor` of logits), and per-command serialization cost. Not a result yet — the runs were mislabeled and the link was noisy — but a strong pointer that H1's "boundaries × transfer cost" must count *messages per token*, not RTTs.
  **Reading under team decision T1 (same day):** this is **not** a latency problem to solve — the slow link is the premise. It is an **efficiency property of the substrate**: if llama.cpp RPC spends k serial messages per token, `E(2)` drops because of the protocol, not the network, which argues for our own transport on efficiency grounds. **Corrections from I010 (same day), accepted:** (1) the 100–150 ms/token figures should be read from `avg_ns/64` of each record (136 / 104 / 103 / 152 ms), not from the inverse of mean tok/s; (2) the gap is *remote configuration* vs *local*, not an isolated network cost — it bundles requester, staging, protocol and network, and an Ethernet point changes RTT, jitter and bandwidth together, so it will not by itself separate "network" from "protocol"; (3) three RPC commands are not three RTTs — `SET_TENSOR`/`GRAPH_COMPUTE` are sent without waiting, and a repeated graph is sent as a 4-byte `GRAPH_RECOMPUTE` (`ggml-rpc.cpp:1015–1034`), so `k` must come from a trace, not from counting command names; (4) in the all-remote split the **output layer is remote too** (log: 28 blocks + output on RPC0), so every token returns `n_vocab × 4 B` ≈ 608 KB of float32 logits — ~17–21 ms at 230–285 Mbit/s before anything else — i.e. **bandwidth cannot be excluded as a decode factor**, and the planner should keep the output layer on the requester (llama.cpp's RPC-first default ordering does exactly that; our `1,0` overrode it). Next experiments, in order: corrected Table B; the capacity test — the same 32B model *first locally on each Mac* under a declared memory policy (the 12.1/18.2 GB figures are Metal's soft working-set recommendations; the machines have 16/24 GB), then split; and split-vs-independent-replicas at 1/4/8 requests on a model that fits on each machine.

- **2026-10-10 — First RPC command trace (R3c), worker M5 with `GGML_RPC_DEBUG=1`, requester Air, two `08_r0.sh placement` runs of 8 tokens each (`experiments/r0/worker_logs/20261010-171240_MMF4FWRG4R_worker_MTL0.log`, parsed by `12_rpc_trace.py`).** Two compute sessions in one log: session 1 = `1,0` (full graph, n_nodes 957, output layer remote), session 2 = `1,1` (n_nodes 510, 15 layers remote, output local).
  **Per steady-state decode step (median of the 3 tail steps):**

  | split | commands/step | of which waits for a reply | bytes in (`set_tensor`) | bytes out (`get_tensor`) | recompute share (tail) |
  |---|---|---|---|---|---|
  | `1,0` output remote | 8 = 6 set_tensor + 1 graph_recompute + 1 get_tensor | **1** (get_tensor) | ~14.9 KB | **608,256 B** (= 152,064 × 4, full fp32 logits) | 0.67 (prefill + warm-up were full `graph_compute`) |
  | `1,1` output local | 7 = 5 set_tensor + 1 graph_recompute + 1 get_tensor | **1** | ~14.9 KB | **14,336 B** (= 3,584 × 4, one hidden state) | 0.67 |

  Load phase: weights arrived mostly via `set_tensor_hash` (130 cache hits — the worker's `-c` cache from earlier runs worked), only ~470 MB (`1,0`) / ~252 MB (`1,1`) raw. **Reading (I010 §4 answered by measurement, not by counting names):** per token the substrate issues one blocking round trip (`get_tensor`), the rest is fire-and-forget on the same TCP stream, and the graph is re-sent only when its shape changes (`GRAPH_RECOMPUTE` otherwise). So `k_waits ≈ 1`, not 3+. What differs between the two splits by **42×** is bytes out: 608 KB vs 14 KB per token — at the measured 230–285 Mbit/s that is ~17–21 ms vs ~0.5 ms per token of pure transfer. **This is the first measured planner rule: keep the output stage on the requester** (llama.cpp's RPC-first ordering does it by default; `1,0` overrides it). Pre-registered expectation for the corrected Table B on this Wi-Fi: `1,1` decode ≈ 0.5×38 + 0.5×50 + ~13 ms (one RTT + 14 KB) ≈ 57 ms/token ≈ 17 t/s before jitter; `1,0` ≈ 38 + 12 + 20 ≈ 70 ms/token ≈ 14 t/s before jitter — the September-style 100–150 ms would then be mostly Wi-Fi tail latency, which the per-request spread will show. Limits: 8-token runs (tail of 3 steps), requester-side waiting not traced, debug logging itself not costed.

- **2026-10-10/11 — R3a capacity series (14 runs, `experiments/r3/capacity/`) and corrected Table B.** Qwen2.5-32B-Instruct Q4_K_M (19.85 GB): **Air M3 local P1** — 16 allocation failures, 0 t/s (fails); **P2** — timeout 900 s with 36/65 layers offloaded (swap). **M5 local P1** — model loads 65/65 but the first compute fails with `kIOGPUCommandBufferCallbackErrorOutOfMemory` (GPU OOM; Metal's 18.2 GB working-set is a practical limit for weights + compute buffers on this 24 GB machine); **P2** — runs with 58/65 layers at **0.31 t/s** (3.26 s/token). **Split across both, P1** — 65/65 layers, **Air requester 4.1 / 4.4 t/s** (auto / `3,2`), **M5 requester 4.4 / 3.9 t/s**, prefill 26–32 t/s; load 79–444 s depending on cache state. 14B Q4 fits on each alone (9.6 / 13.5 t/s). **Corrected Table B** (REPORT.md): M5→Air `0,1` 26.1 (= A, RPC path overhead ≈ 0), `1,1` 7.7 ± 1.6, `1,0` 5.1 ± 0.6; Air→M5 `1,1` 5.3 ± 0.9, `1,0` 5.0 ± 0.3, `0,1` 9.4 ± 3.3 (suspect: concurrent 32B download; repeat). **The I012 pre-registered prediction (`1,1` ≈ 17 t/s) failed by 2–3×**: one Wi-Fi hop costs 90–150 ms/token, not explained by bytes (14 KB in `1,1`), by waits (1), or by Nagle (`TCP_NODELAY` set, `transport.cpp:634`). Open until an Ethernet point is measured. Summary for the meeting: `docs/he/STATUS_2026-10-11.md`.

Free-form. Date each entry. Surprises, failures, flag changes, anything that would take an hour to rediscover.

- **2026-09-15 — Failed device selection on `ohads-MacBook-Air-2`.** The supplied log `logs/20260915-130632_ohads-MacBook-Air-2_smoke_Metal0.log` reports `invalid device: Metal0` during argument parsing, before model loading. The configured model is `Qwen2.5-7B-Instruct-Q4_K_M.gguf`; the log does not record the binary revision or model hash. Source checkout inspected during diagnosis: `1e7bcf3da4b2741868d152fa47976fb2501c85e3`; its Metal backend constructs device names as `MTL` plus an index (`MTL0`). Updated examples to use `MTL0` and require checking the runtime device list. Successful inference on the original machine remains unverified.

- **2026-10-10 — Local CLI preflight failed before inference (Codex, I005).** From the current workspace, both `third_party/llama.cpp/build/bin/llama-cli --version` and `--help` exited via SIGABRT (subprocess return code -6). `dyld` reported `Library not loaded: @rpath/libllama-cli-impl.dylib` and searched the old `/Users/ohadrosentswaig/Documents/` checkout path. This is a deployment/build-loader failure, not a TP or RPC result. No model was loaded, no worker was contacted, and the runtime revision could not be verified. Repair the build/deployment and repeat version/help/device preflight before Track A; source-level presence of `tensor` alone is insufficient.

- **2026-10-10 — E13 diagnosis from the build artefacts (Claude, I006).** `build/bin/` does contain `libllama-cli-impl.dylib` and all `libggml-*` / `libllama*` libraries. `CMakeCache.txt` records `CMAKE_HOME_DIRECTORY=/Users/ohadrosentswaig/Documents/אוניברסיטה/פרוייקט גמר/nocturne/third_party/llama.cpp`, and the only absolute path embedded in `llama-cli` is `/Users/ohadrosentswaig/Documents/` — i.e. the binary's `LC_RPATH` is the **absolute original build directory**, not `@executable_path`. On this Mac `~/Documents` is the iCloud-synced folder (same content as `~/Library/Mobile Documents/com~apple~CloudDocs/Documents`), which is consistent with the September logs where `llama-cli` ran. The failure is therefore expected wherever `~/Documents` is not visible (a sandboxed process, another user, a moved repo) and may not reproduce from Ohad's own terminal. **Unverified until run on the Mac itself.** `scripts/07_preflight.sh` now checks `--version` for every binary, prints the `LC_RPATH`, and gives the three repair options (rebuild outside iCloud with `-DCMAKE_BUILD_RPATH='@executable_path'`; `install_name_tool -add_rpath @executable_path`; or run from the recorded path). Unchanged conclusion: this is deployment, not evidence about TP or RPC.
  **Update, same day — the sandbox hypothesis was wrong.** `experiments/inventory/MMF4FWRG4R_20261010-073823.md` (preflight run on the Mac itself) shows host `MMF4FWRG4R`, Apple **M5**, user **`orosentswaig`**, `llama-cli --version` rc=134, `LC_RPATH=/Users/ohadrosentswaig/Documents/…/build/bin` — i.e. the build was made on the M3 MacBook Air under user `ohadrosentswaig` and travelled via iCloud to a different Mac and user, where that absolute path does not exist (`recorded_user_home_exists=False` in the loader diagnostic). The failure is real on the current Mac. Fix before anything else: `install_name_tool -add_rpath @executable_path` on the four binaries (fast), or rebuild outside iCloud with `-DCMAKE_BUILD_RPATH='@executable_path'` (recommended; also the right move for a second machine with a different chip). Then re-run `scripts/07_preflight.sh`.

- **2026-10-10 — Local preflight on MMF4FWRG4R (Codex, I007).** Apple M5 / 24 GB, user `orosentswaig`; this differs from the September M3 host. Complete inventory: [MMF4FWRG4R_20261010-073823.md](inventory/MMF4FWRG4R_20261010-073823.md). Sibling dylibs exist, but the CLI LC_RPATH points to the absent `/Users/ohadrosentswaig/` tree. A process-local `DYLD_LIBRARY_PATH` diagnostic revealed a further missing `libssl.3.dylib` dependency for CLI; RPC help passed and bench help timed out at 20 s: [raw diagnostic](inventory/loader_diagnostic_20261010-073731.log). No binaries were patched and no inference ran. The configured model file is absent; system Python 3.9.6 lacks torch/transformers; no peer/network benchmark was attempted. The earlier 073631 inventory is partial and superseded by 073823. The corrected preflight script passed bash syntax validation and completed the full inventory with a NOT-ready verdict.

## 2026-10-11 — Codex audit of I012–I013 (existing data only; no new run)

See I014 in `docs/he/SHARED_RESEARCH_AND_DECISIONS.md` and the corrected meeting note `docs/he/STATUS_2026-10-11.md` for exact run IDs and evidence.

- R0 Air-requester runs `20261010-151032`, `151341`, `151645` still used comma-separated bench splits and produced four JSON rows each. Their report labels/green CLI-derived placement checks do not validate the benchmark configuration. M5-requester runs `152957`, `153153`, `153306` used slash syntax and measured-run placement; mean decode times from avg_ns/64 are 196.35, 133.20, 38.29 ms/token respectively.
- 32B capacity: local full-offload attempts recorded GPU memory errors on both Macs; four split runs completed at 4.06, 4.44, 4.38, 3.94 decode tok/s. This supports feasibility under the tested full-offload policy, not inability to execute locally under any policy or an exact hard Metal memory limit. Model SHA256 is absent from the capacity manifests; file name/size alone do not establish content identity.
- Air 32B P2 run `20261010-160720`: the wrapper manifest says timeout at 900 s, but the child log reaches 17:47 and reports completed generation at approximately 0.04 tok/s. The fallback watchdog targets one PID (the time wrapper), not reliably the entire inference process tree. Preserve both pieces of evidence; do not classify this as OOM or a successful run within the timeout budget.
- R3b already has six recorded load runs. Recalculation from requests.jsonl matches Q: split 8.16/18.47/21.11 vs independent 18.40/36.91/28.90 tok/s at concurrency 1/4/8. All requests completed. These are single pilot rounds with fixed ordering and round-robin routing, not replicated final comparisons.
- RPC trace supports returned payloads of 608256 vs 14336 bytes and graph reuse. Server command counts do not measure total client waits. Source inspection shows server graph_compute/recompute uses ggml_backend_graph_compute, which synchronizes the backend; computation, synchronization, copies and network time remain unseparated.

No raw runs, manifests or earlier results were edited. No engine decision was made.

## Bench matrix (nocturne/bench, from 2026-10-26)

One row per successful run. Full record: nocturne/bench/results/<id>.json.

| date | id | requester | workers | llama.cpp | model | network | rtt ms | bw Mbps | decode t/s | S msgs/tok | B bytes/tok | peak GB | acc | base acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-10-26T09:24:53+02:00 | BASELINE_local_qwen2.5-7b-q4km_r2 | MMF4FWRG4R | - | 1e7bcf3da | qwen2.5-7b-q4km | local | null | null | 29.2 | null | null | null | 1.00 | 1.00 |
| 2026-10-26T09:25:26+02:00 | BASELINE_local_qwen2.5-7b-q4km_r3 | MMF4FWRG4R | - | 1e7bcf3da | qwen2.5-7b-q4km | local | null | null | 27.0 | null | null | null | 1.00 | 1.00 |
| 2026-10-26T09:26:01+02:00 | BASELINE_local_qwen2.5-7b-q4km_r4 | MMF4FWRG4R | - | 1e7bcf3da | qwen2.5-7b-q4km | local | null | null | 28.8 | null | null | null | 1.00 | 1.00 |
| 2026-10-26T09:32:54+02:00 | BASELINE_local_qwen2.5-7b-q4km_m5_r1 | MMF4FWRG4R | - | 1e7bcf3da | qwen2.5-7b-q4km | local | null | null | 29.4 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T09:32:52+02:00 | BASELINE_local_qwen2.5-7b-q4km_r5 | ohads-MacBook-Air-2 | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 19.3 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T09:51:06+02:00 | A1_hotspot_qwen2.5-7b-q4km_m5_r2 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 6.7 | 360 | 17.1 | 6.0 | 43364 | 3.4 | 1.00 | 1.00 |
| 2026-10-26T09:52:48+02:00 | A1_hotspot_qwen2.5-7b-q4km_m5_r3 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 6.4 | 297 | 16.6 | 6.0 | 43243 | 3.4 | 1.00 | 1.00 |
| 2026-10-26T09:54:25+02:00 | A1_hotspot_qwen2.5-7b-q4km_m5_r4 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 6.8 | 266 | 16.6 | 6.0 | 44214 | 3.4 | 1.00 | 1.00 |
| 2026-10-26T10:04:25+02:00 | A2_hotspot_qwen2.5-7b-q4km_m5_r1 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 6.6 | 319 | 16.8 | 6.0 | 43122 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T10:06:12+02:00 | A2_hotspot_qwen2.5-7b-q4km_m5_r2 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 6.6 | 333 | 16.9 | 6.0 | 43243 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T10:07:57+02:00 | A2_hotspot_qwen2.5-7b-q4km_m5_r3 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 6.2 | 309 | 16.0 | 6.0 | 43243 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T10:10:55+02:00 | A4_hotspot_qwen2.5-7b-q4km_m5_r1 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 6.6 | 301 | 9.7 | 6.0 | 91827 | 3.7 | 1.00 | 1.00 |
| 2026-10-26T10:11:43+02:00 | A4_hotspot_qwen2.5-7b-q4km_m5_r2 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 7.7 | 350 | 8.5 | 6.0 | 92099 | 3.7 | 1.00 | 1.00 |
| 2026-10-26T10:12:31+02:00 | A4_hotspot_qwen2.5-7b-q4km_m5_r3 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 6.3 | 283 | 7.9 | 6.0 | 91323 | 3.7 | 1.00 | 1.00 |
| 2026-10-26T10:19:18+02:00 | A2_hotspot_qwen2.5-7b-q4km_m5_r5 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 6.9 | 327 | 16.1 | 6.0 | 87998 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T10:21:12+02:00 | A2_hotspot_qwen2.5-7b-q4km_m5_r6 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 7.6 | 377 | 16.6 | 6.0 | 87998 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T10:23:03+02:00 | A2_hotspot_qwen2.5-7b-q4km_m5_r7 | MMF4FWRG4R | Mac | 1e7bcf3da | qwen2.5-7b-q4km | hotspot | 7.2 | 236 | 15.7 | 6.0 | 87998 | 4.2 | 1.00 | 1.00 |

**Correction, 2026-10-26 (Claude), to the S and B columns above.** Three measurement bugs in `nocturne/bench` were fixed and the `comm` block of the affected records was recomputed from the saved worker logs and per prompt token counts (`nocturne/bench/recompute_comm.py`); nothing else in the records changed. (1) S was RPC commands per *compute step* without the graph message. It is now messages per *token*: (set_tensor + get_tensor + graph message) per step, times steps, divided by tokens generated. A1 goes from 6.0 to 7.0, matching the 1,1 row of the trace table above. A2 r5 to r7 go from 6.0 to 2.2 (one step verifies about 3.1 tokens). A4 goes from 6.0 to 2.4 (three slots per step). (2) A4's B counted the same bytes once per concurrent request. Rescaled by median tokens over total tokens: 91 K becomes about 30.6 K bytes per token; approximate, since the raw packets were not saved then. New runs save `capture.tsv` and use the union of the decode windows. (3) The two Macs record different short hash lengths (`1e7bcf3da` and `1e7bcf3`) and the Air's label in the M5's peers file differs from its hostname. Baseline matching now compares the 7-character prefix and the real `hostname -s`, which new records carry.
| 2026-10-26T14:57:14+02:00 | BASELINE_local_qwen2.5-7b-q4km_m5_r3 | MMF4FWRG4R | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 27.4 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T14:57:48+02:00 | BASELINE_local_qwen2.5-7b-q4km_m5_r4 | MMF4FWRG4R | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 28.9 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T14:58:20+02:00 | BASELINE_local_qwen2.5-7b-q4km_m5_r5 | MMF4FWRG4R | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 29.1 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T14:59:51+02:00 | BASELINE_local_qwen2.5-7b-q4km_air_r1 | Mac | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 21.6 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T15:01:03+02:00 | BASELINE_local_qwen2.5-7b-q4km_air_r2 | Mac | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 19.6 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T15:01:53+02:00 | BASELINE_local_qwen2.5-7b-q4km_air_r3 | Mac | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 19.7 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T15:02:44+02:00 | A1_wifi_qwen2.5-7b-q4km_m5_r2 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.5 | 311 | 9.7 | 7.0 | 37639 | 3.4 | 1.00 | 1.00 |
| 2026-10-26T15:05:21+02:00 | A1_wifi_qwen2.5-7b-q4km_m5_r3 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.1 | 302 | 9.7 | 7.0 | 37810 | 3.4 | 1.00 | 1.00 |
| 2026-10-26T15:07:56+02:00 | A1_wifi_qwen2.5-7b-q4km_m5_r4 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.9 | 311 | 8.9 | 7.0 | 38008 | 3.4 | 1.00 | 1.00 |
| 2026-10-26T15:10:59+02:00 | A2_wifi_qwen2.5-7b-q4km_m5_r1 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 9.9 | 258 | 13.6 | 2.2 | 80644 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T15:13:11+02:00 | A2_wifi_qwen2.5-7b-q4km_m5_r2 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.8 | 311 | 14.7 | 2.2 | 80509 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T15:15:26+02:00 | A2_wifi_qwen2.5-7b-q4km_m5_r3 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.3 | 317 | 14.6 | 2.2 | 80441 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T15:18:43+02:00 | A4_wifi_qwen2.5-7b-q4km_m5_r1 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 23.3 | 226 | 5.8 | 2.5 | 31506 | 3.7 | 1.00 | 1.00 |
| 2026-10-26T15:19:46+02:00 | A4_wifi_qwen2.5-7b-q4km_m5_r2 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 9.5 | 240 | 5.8 | 2.5 | 31461 | 3.7 | 1.00 | 1.00 |
| 2026-10-26T15:20:46+02:00 | A4_wifi_qwen2.5-7b-q4km_m5_r3 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 9.4 | 284 | 5.5 | 2.5 | 31447 | 3.7 | 1.00 | 1.00 |
| 2026-10-26T16:31:54+02:00 | BASELINE_local_qwen2.5-7b-q4km_m5_r7 | MMF4FWRG4R | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 28.4 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T16:32:34+02:00 | BASELINE_local_qwen2.5-7b-q4km_m5_r8 | MMF4FWRG4R | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 28.7 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T16:33:09+02:00 | BASELINE_local_qwen2.5-7b-q4km_m5_r9 | MMF4FWRG4R | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 27.4 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T16:33:56+02:00 | BASELINE_local_qwen2.5-7b-q4km_air_r7 | Mac | - | 1e7bcf3 | qwen2.5-7b-q4km | local | null | null | 21.1 | null | null | 4.6 | 1.00 | 1.00 |
| 2026-10-26T16:36:56+02:00 | A1_wifi_qwen2.5-7b-q4km_m5_r6 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 9.2 | 319 | 12.0 | 7.0 | 38197 | 3.4 | 1.00 | 1.00 |
| 2026-10-26T16:41:18+02:00 | A1_wifi_qwen2.5-7b-q4km_m5_r7 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.1 | 328 | 11.5 | 7.0 | 37908 | 3.4 | 1.00 | 1.00 |
| 2026-10-26T16:43:40+02:00 | A1_wifi_qwen2.5-7b-q4km_m5_r8 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 7.6 | 326 | 11.7 | 7.0 | 38111 | 3.4 | 1.00 | 1.00 |
| 2026-10-26T16:46:02+02:00 | A1_wifi_qwen2.5-7b-q4km_m5_r9 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 7.3 | 333 | 10.9 | 7.0 | 38104 | 3.4 | 1.00 | 1.00 |
| 2026-10-26T16:49:24+02:00 | A2_wifi_qwen2.5-7b-q4km_m5_r4 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.9 | 310 | 15.1 | 2.2 | 80560 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T16:51:37+02:00 | A2_wifi_qwen2.5-7b-q4km_m5_r5 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.8 | 333 | 13.9 | 2.2 | 80560 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T16:53:54+02:00 | A2_wifi_qwen2.5-7b-q4km_m5_r6 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.9 | 325 | 14.0 | 2.2 | 80520 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T16:57:15+02:00 | A2b_wifi_qwen2.5-7b-q4km_m5_r1 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.4 | 250 | 15.1 | 3.1 | 78708 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T16:59:19+02:00 | A2b_wifi_qwen2.5-7b-q4km_m5_r2 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.5 | 319 | 13.8 | 3.1 | 78691 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T17:01:24+02:00 | A2b_wifi_qwen2.5-7b-q4km_m5_r3 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.5 | 319 | 16.1 | 3.1 | 78692 | 4.2 | 1.00 | 1.00 |
| 2026-10-26T17:03:34+02:00 | A4_wifi_qwen2.5-7b-q4km_m5_r4 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 20.4 | 279 | 6.0 | 2.4 | 31455 | 3.7 | 1.00 | 1.00 |
| 2026-10-26T17:04:33+02:00 | A4_wifi_qwen2.5-7b-q4km_m5_r5 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.9 | 329 | 5.8 | 2.5 | 31461 | 3.7 | 1.00 | 1.00 |
| 2026-10-26T17:05:31+02:00 | A4_wifi_qwen2.5-7b-q4km_m5_r6 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 9.0 | 352 | 5.9 | 2.4 | 31474 | 3.7 | 1.00 | 1.00 |

**Q7 mechanism check, 2026-10-27 (Claude), one machine, not a matrix row.** `llama-server --split-mode tensor -fit off --rpc 127.0.0.1:50052` on the M5 (MMF4FWRG4R, llama.cpp `1e7bcf3`, Qwen2.5-7B-Instruct Q4_K_M, Metal) with `ggml-rpc-server -d MTL0` on the same Mac over loopback. Records `nocturne/bench/results/B1_wifi_qwen2.5-7b-q4km_m5_loopback_r2.json` (valid) and `_loopback_r1.json` (same run, mislabelled by a parser bug, kept). Outcome (a): the build creates a "Meta device for tensor parallelism from 2 devices" (MTL0 and RPC0), `load_tensors` reports `Meta() model buffer size = 2084.43 MiB`, which is half of the 4168 MiB layer-mode buffer and is held once per device; the worker received 2.31 GB of `set_tensor` payload cold (1.02 GB warm with the rpc cache). Flash attention was forced on ("enabling flash_attn since it is required for SPLIT_MODE_TENSOR"). Decode worked: 15.5 tok/s median on 5 arithmetic prompts, output identical to the M5 BASELINE (exact match 1.0), load 19 s warm. Communication is heavy: 2373 RPC graph computes for 5 prompts and 19 generated tokens; in the last second of decode the worker saw about 63 `graph_compute`, 35 `set_tensor` and 32 `get_tensor` per token, graphs of 1, 7 or 27 nodes, the common payload 14336 B (one f32 hidden state of width 3584). Derived `rpc_commands_per_token` 187 and 13.4 MB per token include the prefill steps and overstate decode. Over Wi-Fi at 8 ms RTT this would be roughly 60 or more serial round trips per token, so about 1 tok/s is the expectation for the two-Mac run, still to be measured when the Air is back. `--split-mode row` with the same flags fails at load: `llama_model_load: error loading model: device RPC0 does not support split buffers` (record `_loopback_row_r1.json`), which confirms issue 13083 for this build. This says nothing about engine B (ADR-007 symmetric rule).
| 2026-10-29T14:47:16+02:00 | BASELINE_local_qwen2.5-1.5b-bf16_m5_r1 | MMF4FWRG4R | - | torch_tp fb5b48e | qwen2.5-1.5b-bf16 | local | null | null | 34.9 | null | null | 3.3 | 0.99 | 0.99 |

**B1t loopback check, 2026-10-29 (Claude), one machine, not a matrix row.** Own PyTorch tensor parallel engine (`nocturne/engines/torch_tp`, repo `fb5b48e` plus uncommitted session 3 work, torch 2.14.1, MPS), Qwen2.5-1.5B-Instruct bf16 safetensors, on the M5 (MMF4FWRG4R). Stage 1, one rank: greedy output identical to transformers `generate` on 20 prompts, median 33 tok/s. Stage 2a, two ranks on the M5 over loopback (`compare --world 2`): identical on the same 20 prompts, 56 all-reduce frames per token (14840 frames over 265 steps, 28 layers times 2), rank 0 loaded 1.78 GB (its slice plus embedding and lm_head), rank 1 loaded 1.31 GB (its slice only), median 18.5 tok/s. Through the bench: `BASELINE_local_qwen2.5-1.5b-bf16_m5_r1` (world 1, 34.9 tok/s, accuracy 0.99, 3.3 GB driver allocated; its row is in the table above with `torch_tp fb5b48e` in the llama.cpp column) and `B1t_wifi_qwen2.5-1.5b-bf16_m5_loopback_r1` (world 2 on loopback, 18.9 tok/s, 56 all-reduce frames per step and per token from the engine counters, 339 KB per token on the wire by tcpdump on lo0, which equals 56 all-reduces times two directions of a 1536 wide bf16 hidden state, 2.24 GB driver allocated per rank, accuracy 0.974, quality_pass). Exact match with the one-rank BASELINE is 30 of 33: the three long prompts diverge after the first words (first divergence median 3 words on those), which is the expected bf16 round-off of two partial sums added instead of one fp32 accumulation; short prompts are bit identical. `memory_peak_gb` by `ps rss` is 0.4 GB per rank and undercounts Metal, so the record's `memory_buffers_gb` from the engine's `/metrics` is the number to use. Stage 2b (rank 1 on the Air over Wi-Fi) and stage 3 (7B over Wi-Fi) wait for the Air.
| 2026-10-31T07:39:27+02:00 | BASELINE_local_qwen2.5-7b-bf16_m5_r1 | MMF4FWRG4R | - | torch_tp fb5b48e | qwen2.5-7b-bf16 | local | null | null | 8.1 | null | null | 16.2 | 1.00 | 1.00 |

**B1t 7B on one machine, 2026-10-31 (Claude), not a matrix row.** Qwen2.5-7B-Instruct bf16 safetensors on the M5. `BASELINE_local_qwen2.5-7b-bf16_m5_r1` (world 1, row in the table above): 8.1 tok/s decode, 243 tok/s prefill, accuracy 1.00 on 33 prompts, 16.2 GB driver allocated, load 14 s. `B1t_wifi_qwen2.5-7b-bf16_m5_loopback_r1` (world 2, rank 1 at 127.0.0.1, `--subset 10`): rank 0 loaded 8.71 GB (its half plus the 1.09 GB embedding and the 1.09 GB lm_head), rank 1 loaded 6.53 GB; driver allocated 9.75 GB and 7.53 GB, so the rank 1 half fits the Air's 16 GB as planned. Output identical to the one-rank BASELINE on the 10 prompts, 8.7 tok/s on loopback, 56 all-reduce frames per token, 677 KB per token on the wire (bf16 hidden state of width 3584, two directions, 56 times). Over Wi-Fi at 8 ms RTT the 56 blocking round trips put the expectation near 1 to 2 tok/s; that run waits for the Air.
| 2026-10-31T11:38:13+02:00 | B1_wifi_qwen2.5-7b-q4km_m5_r2 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.2 | null | 0.7 | 187.3 | 13401873 | 2.4 | 1.00 | 1.00 |
| 2026-10-31T11:41:18+02:00 | B1_wifi_qwen2.5-7b-q4km_m5_r3 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 7.9 | null | 0.7 | 170.0 | 17341613 | 2.4 | 1.00 | 1.00 |
| 2026-10-31T12:30:54+02:00 | B1_wifi_qwen2.5-7b-q4km_m5_r4 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 7.8 | 296 | 0.8 | 170.0 | 17340766 | 2.4 | 1.00 | 1.00 |
| 2026-10-31T13:18:09+02:00 | B1_wifi_qwen2.5-7b-q4km_m5_r5 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi | 8.0 | 316 | 0.8 | 170.0 | 17340005 | 2.4 | 1.00 | 1.00 |

**B1 two-Mac result, 2026-10-31 (Claude), matrix rows `B1_wifi_qwen2.5-7b-q4km_m5_r3` to `_r5`.** `llama-server --split-mode tensor -fit off --rpc 192.168.1.219:50052` on the M5 (MMF4FWRG4R, requester) with `ggml-rpc-server -d MTL0` on the Air (hostname `Mac`, worker), home Wi-Fi, RTT 7.8 to 8.0 ms, iperf3 296 and 316 Mbps on the two runs where the Air server was up. Qwen2.5-7B-Instruct Q4_K_M, llama.cpp `1e7bcf3`, 33 prompts per run, three runs. Outcome (a) in every run: each Mac holds a `Meta() model buffer` of 2084.43 MiB (2.43 GB total device buffers on the M5, 2.14 GB on the Air), 2.3 GB sent to the worker per load, warm load 37 to 41 s of which 31 to 34 s is the transfer. Decode 0.74, 0.76 and 0.77 tok/s median; prefill 10.6, 11.1 and 11.6 tok/s; client TTFT about 60 s on the long prompts. Output identical to the M5 BASELINE on all 33 prompts in every run (exact match 1.0, task accuracy 1.0). Communication: 80908 graph computes for 714 generated tokens per run, 170 RPC commands and 17.3 MB per token as derived (prefill included, see the Q7 note), 12600 packets per token on en0. GPU busy by powermetrics: M5 0.09 to 0.30, Air 0.11 to 0.14, so both GPUs mostly wait on the network. For comparison, layer mode on the same pair and network (A2 rows above) gives about 14 tok/s with 2.2 commands and 80 KB per token, so tensor mode over RPC in this build is about 19 times slower at 8 ms RTT. `--split-mode row` with the same flags between the two Macs fails at load with `llama_model_load: error loading model: device RPC0 does not support split buffers` (record `B1_wifi_qwen2.5-7b-q4km_m5_row_r1.json`, excluded), the same line as on loopback. Caveats: `peak GB` is `ps rss` and undercounts Metal; the Air appears as `Mac` in the rows because the record uses `hostname -s`. This is engine A evidence only (ADR-007 symmetric rule).

**B1t stage 2b, 2026-10-31 (Claude), two Macs, compare tool, not a matrix row.** Own PyTorch TP engine, Qwen2.5-1.5B-Instruct bf16, rank 0 on the M5 (MMF4FWRG4R), rank 1 on the Air (hostname `Mac`, worker bound to 192.168.1.219:50053, started by hand), home Wi-Fi at 8 ms RTT, torch 2.14.1, MPS on both. `compare --world 2 --peer 192.168.1.219:50053 --n 20`: 20 of 20 greedy outputs identical to transformers `generate`, median 1.9 tok/s (1.3 to 2.4), 56 all-reduce frames per step (14840 over 265 steps, 28 layers times 2), 265 STEP frames from rank 0 to rank 1 and no token ids on the wire. Rank 0 loaded 1.78 GB (5.5 GB driver allocated with the transformers reference model loaded beside it), rank 1 loaded 1.31 GB (2.24 GB driver allocated). Wire: 253 MB sent and 249 MB received by rank 0 over the run, about 0.95 MB per generated token with prefill included. Loopback on the M5 gave 18.5 tok/s on the same prompts, so the Wi-Fi run is about 10 times slower: 56 blocking all-reduces per token at 8 ms RTT is 0.45 s of round trips alone, which is most of the 0.53 s per token observed. No MPS op fallback was reported. Log in the session scratchpad only. Engine B evidence for ADR-007; stage 3 (7B, three bench runs) follows.
| 2026-10-31T14:43:33+02:00 | B1t_wifi_qwen2.5-7b-bf16_m5_r4 | MMF4FWRG4R | Mac | torch_tp fb5b48e | qwen2.5-7b-bf16 | wifi | 8.2 | 283 | 1.5 | 56.0 | 781543 | 9.8 | 1.00 | 1.00 |
| 2026-10-31T14:55:10+02:00 | B1t_wifi_qwen2.5-7b-bf16_m5_r5 | MMF4FWRG4R | Mac | torch_tp fb5b48e | qwen2.5-7b-bf16 | wifi | 56.0 | 243 | 1.4 | 56.0 | 781490 | 9.7 | 1.00 | 1.00 |
| 2026-10-31T15:06:47+02:00 | B1t_wifi_qwen2.5-7b-bf16_m5_r6 | MMF4FWRG4R | Mac | torch_tp fb5b48e | qwen2.5-7b-bf16 | wifi | 8.5 | 302 | 1.3 | 56.0 | 781571 | 9.7 | 1.00 | 1.00 |

**B1t two-Mac result, 2026-10-31 (Claude), matrix rows `B1t_wifi_qwen2.5-7b-bf16_m5_r4` to `_r6`.** Own PyTorch TP engine (`nocturne/engines/torch_tp`, `torch_tp fb5b48e` in the engine column, torch 2.14.1, MPS), Qwen2.5-7B-Instruct bf16 safetensors, rank 0 on the M5 (MMF4FWRG4R, requester), rank 1 on the Air (hostname `Mac`, worker started by the bench over ssh, bound to 192.168.1.219:50053), home Wi-Fi, iperf3 243 to 302 Mbps, RTT 8.2 and 8.5 ms on two runs and a 56 ms median on the `_r5` probe (a Wi-Fi hiccup during the probe; the decode numbers of that run are in line with the other two). 33 prompts per run, three runs. Each rank reads its own slice from local safetensors, so no weights cross the network: rank 0 holds 8.7 GB (its half plus embedding and lm_head, 9.75 GB driver allocated), rank 1 holds 6.5 GB (7.5 GB allocated), load 18 to 22 s. Decode 1.47, 1.44 and 1.32 tok/s median; prefill 27, 25 and 23 tok/s; TTFT 2.2 to 2.5 s. Task accuracy 1.0 in every run, quality_pass; exact match with the one-rank BASELINE 31 of 33 (0.939): the same two long prompts diverge after the first words in all three runs, the bf16 round-off of two partial sums that stage 2a showed on 1.5B. Communication: 56 all-reduce frames per token (28 layers times 2) from the engine counters, 782 KB per token on en0 by tcpdump (56 times two directions of a 3584 wide bf16 hidden state is 803 KB), 543 packets per token; `engine_bytes_per_token` 2.99 MB includes prefill. GPU busy by powermetrics: M5 0.37 to 0.41, Air 0.23 to 0.24. Against engine A on the same pair and network (B1 rows above): torch TP 1.3 to 1.5 tok/s with 56 round trips and 0.78 MB per token, llama.cpp tensor mode 0.74 to 0.77 tok/s with 170 commands and 17 MB per token; layer mode (A2) 14 tok/s with 2 commands and 80 KB per token. Both TP engines are bound by blocking round trips at 8 ms RTT. Caveats: `peak GB` is `ps rss` and undercounts Metal, use `memory_buffers_gb`; the two engines run different weight formats (bf16 vs Q4_K_M) and each is compared to its own BASELINE (README, row B comparability). Engine B evidence for ADR-007.

**Correction, 2026-11-02 (Claude, session 4 Part 0), to the row A and row B decode numbers above.** A three-reviewer re-analysis of the row B records found three measurement problems. They were checked against the records, the logs and the llama.cpp source at `1e7bcf3`, and the corrected values are in `nocturne/bench/results/derived_v3.json` (`python -m nocturne.bench.derive_v3`; no record and no row above was changed). (1) Metric. `decode t/s` in every row above is the per prompt median of `predicted_n / predicted_ms`. `predicted_ms` starts after the first token, which comes from prefill, so it covers `predicted_n - 1` steps. llama-server itself divides by `n - 1` (`server-common.h`, `n_gen_steps`); the bench recomputed the ratio from `predicted_n`, and the torch_tp engine did the same. The bias is largest on short prompts: 16 of the 33 prompts produce 6 tokens or fewer. From schema v3 the number to cite is the pooled `sum(predicted_ms) / sum(predicted_n - 1)`. Corrected, M5 requester and Air worker over Wi-Fi, 7B, 33 prompts, 681 decode steps per run: BASELINE Q4_K_M on the M5 37.9 to 41.2 ms per step (24.3 to 26.4 tok/s pooled; old column 27.4 to 29.1). A1 106 to 126 ms per step (7.9 to 9.4 tok/s; old 8.9 to 12.0). A2 89 to 101 ms (9.9 to 11.2 tok/s; old 13.6 to 15.1). B1 1472 to 1606 ms (0.62 to 0.68 tok/s; old 0.74 to 0.77). BASELINE bf16 torch_tp on the M5 141.5 ms (7.1 tok/s; old 8.1). B1t 830 to 865 ms (1.16 to 1.21 tok/s; old 1.32 to 1.47). (2) Control. The sentence "tensor mode over RPC in this build is about 19 times slower" in the B1 note divides by A2. A1 is the plain PP control; A2 is speculative. Against the A1 median of 110 ms per step: B1t is 7.5 to 7.8 times slower, B1 is 13.3 to 14.5 times slower. (3) Communication. In B1 the bench reported 170 commands per token: the median of 1 to 3 commands per graph over the tail of the log, times graphs per token. Counted directly inside the decode windows of `B1_wifi_qwen2.5-7b-q4km_m5_r3`, one decode step is 113 `graph_compute`, 62 `set_tensor` and 57 `get_tensor`, 232 commands, of which only the 57 gets block the requester; `graph_recompute` never appears, because the client cache is one graph uid per device and tensor mode submits four different graphs per layer. `n_tensors` in the graph descriptors climbs from 26 to 935 inside one token (`serialize_graph` walks every ancestor), so the graph metadata is 16.6 MB per step at 304 B per descriptor against 1.9 MB of activations; the 17.3 MB per token in the B1 rows is this metadata. B1t sends 57 frames per step (56 all-reduces plus STEP) and 0.82 MB. Per blocking wait, after subtracting half the one-machine compute: B1t about 13.3 ms per all-reduce, B1 about 26 ms per get, against a one-way time of about 4 ms on this link. Also found while checking: in both TP engines about 22 percent of decode time sits in silences of 30 to 80 ms whose start times are phase locked to a 524.3 ms period (512 TU of 802.11), to be tested with AWDL off in session 4; `capture.tsv` carried no packet direction until today; the pre-run ping is labelled `probe` and is not a decode covariate (B1t `_r5` probed 56 ms with unchanged ms per step). From today records are schema v3 and new RESULTS.md rows carry the pooled tok/s with the word `pooled`, plus the AWDL state, added delay and fixed token count in the network column.
| 2026-11-02T08:15:36+02:00 | BASELINE_local_qwen2.5-7b-bf16_m5_r2 | MMF4FWRG4R | - | torch_tp fb5b48e | qwen2.5-7b-bf16 | local; awdl up; fixed 256; eval_long | null | null | 8.0 pooled | null | null | 16.2 | null | null |
| 2026-11-02T08:21:45+02:00 | BASELINE_local_qwen2.5-7b-q4km_m5_r10 | MMF4FWRG4R | - | 1e7bcf3 | qwen2.5-7b-q4km | local; awdl up; fixed 256; eval_long | null | null | 26.4 pooled | null | null | 4.6 | null | null |
| 2026-11-02T08:33:17+02:00 | A1_wifi_qwen2.5-7b-q4km_m5_r10 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi; awdl up; fixed 256; eval_long | 9.1 | 274 | 13.6 pooled | 7.0 | 32682 | 3.4 | null | null |
| 2026-11-02T08:37:12+02:00 | A1_wifi_qwen2.5-7b-q4km_m5_r11 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi; awdl up; fixed 256; eval_long | 8.1 | null | 13.5 pooled | 7.0 | 32746 | 3.4 | null | null |
| 2026-11-02T08:46:38+02:00 | A1_wifi_qwen2.5-7b-q4km_m5_r13 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-7b-q4km | wifi; awdl up; fixed 256; eval_long | 9.5 | null | 13.0 pooled | 7.0 | 32699 | 3.4 | null | null |
| 2026-11-02T08:52:47+02:00 | B1t_wifi_qwen2.5-7b-bf16_m5_r7 | MMF4FWRG4R | Mac | torch_tp fb5b48e | qwen2.5-7b-bf16 | wifi; awdl up; fixed 256; eval_long | 8.3 | 187 | 1.3 pooled | 56.0 | 814582 | 9.7 | null | null |
| 2026-11-02T12:43:32+02:00 | B1t_hotspot_qwen2.5-7b-bf16_m5_r2 | MMF4FWRG4R | ohads-MacBook-Air-2 | torch_tp fb5b48e | qwen2.5-7b-bf16 | hotspot; awdl up; fixed 256; eval_long | 8.8 | 313 | 1.4 pooled | 56.0 | 809631 | 9.7 | null | null |
| 2026-11-02T13:15:58+02:00 | A1_hotspot_qwen2.5-7b-q4km_m5_r5 | MMF4FWRG4R | ohads-MacBook-Air-2 | 1e7bcf3 | qwen2.5-7b-q4km | hotspot; awdl up; fixed 256; eval_long | 7.3 | 320 | 15.4 pooled | 7.0 | 32397 | 3.4 | null | null |
| 2026-11-02T13:19:29+02:00 | A1_hotspot_qwen2.5-7b-q4km_m5_r6 | MMF4FWRG4R | ohads-MacBook-Air-2 | 1e7bcf3 | qwen2.5-7b-q4km | hotspot; awdl up; fixed 256; eval_long | 7.5 | 375 | 15.3 pooled | 7.0 | 32386 | 3.4 | null | null |
| 2026-11-02T13:22:58+02:00 | A1_hotspot_qwen2.5-7b-q4km_m5_r7 | MMF4FWRG4R | ohads-MacBook-Air-2 | 1e7bcf3 | qwen2.5-7b-q4km | hotspot; awdl up; fixed 256; eval_long | 7.5 | 387 | 15.4 pooled | 7.0 | 32403 | 3.4 | null | null |
| 2026-11-02T13:28:50+02:00 | A1_hotspot_qwen2.5-7b-q4km_m5_r8 | MMF4FWRG4R | ohads-MacBook-Air-2 | 1e7bcf3 | qwen2.5-7b-q4km | hotspot; awdl down; fixed 256; eval_long | 7.1 | 430 | 15.6 pooled | 7.0 | 32412 | 3.4 | null | null |
| 2026-11-02T13:32:16+02:00 | A1_hotspot_qwen2.5-7b-q4km_m5_r9 | MMF4FWRG4R | ohads-MacBook-Air-2 | 1e7bcf3 | qwen2.5-7b-q4km | hotspot; awdl down; fixed 256; eval_long | 7.0 | 371 | 14.9 pooled | 7.0 | 32350 | 3.4 | null | null |
| 2026-11-02T13:35:50+02:00 | A1_hotspot_qwen2.5-7b-q4km_m5_r10 | MMF4FWRG4R | ohads-MacBook-Air-2 | 1e7bcf3 | qwen2.5-7b-q4km | hotspot; awdl up; fixed 256; eval_long | 8.4 | 399 | 15.1 pooled | 7.0 | 32404 | 3.4 | null | null |
| 2026-11-07T07:58:12+02:00 | B1_wifi_qwen2.5-1.5b-q4km_m5_r1 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-1.5b-q4km | wifi; awdl up; fixed 64; eval_long | 8.5 | 286 | 0.7 pooled | 172.1 | 16981289 | 0.6 | null | null |
| 2026-11-07T08:30:20+02:00 | B1_wifi_qwen2.5-0.5b-q4km_m5_r1 | MMF4FWRG4R | Mac | 1e7bcf3 | qwen2.5-0.5b-q4km | wifi; awdl up; fixed 64; eval_long | 8.1 | 269 | 0.8 pooled | 110.7 | 13985007 | 0.3 | null | null |
| 2026-11-07T08:57:28+02:00 | B1t_wifi_qwen2.5-7b-bf16_m5_r8 | MMF4FWRG4R | Mac | torch_tp fb5b48e | qwen2.5-7b-bf16 | wifi; awdl down; fixed 256; eval_long | 7.7 | 295 | 1.7 pooled | 56.0 | 809881 | 9.7 | null | null |
| 2026-11-07T09:24:31+02:00 | B1t_wifi_qwen2.5-7b-bf16_m5_r9 | MMF4FWRG4R | Mac | torch_tp fb5b48e | qwen2.5-7b-bf16 | wifi; awdl down; fixed 256; eval_long | 8.2 | 345 | 1.7 pooled | 56.0 | 809877 | 9.7 | null | null |
| 2026-11-07T09:50:44+02:00 | B1t_wifi_qwen2.5-7b-bf16_m5_r10 | MMF4FWRG4R | Mac | torch_tp fb5b48e | qwen2.5-7b-bf16 | wifi; awdl down; fixed 256; eval_long | 8.4 | 337 | 1.6 pooled | 56.0 | 810062 | 9.7 | null | null |
| 2026-11-07T15:14:13+02:00 | B1t_wifi_qwen2.5-1.5b-bf16_m5_loopback_r2 | MMF4FWRG4R | MMF4FWRG4R | torch_tp fb5b48e | qwen2.5-1.5b-bf16 | wifi; awdl down; fixed 64; eval_long | null | null | 15.0 pooled | 56.0 | 344382 | 2.2 | null | null |
| 2026-11-07T15:15:31+02:00 | B1t_wifi_qwen2.5-1.5b-bf16_m5_loopback_r3 | MMF4FWRG4R | MMF4FWRG4R | torch_tp fb5b48e | qwen2.5-1.5b-bf16 | wifi; awdl down; fixed 64; eval_long | null | null | 15.2 pooled | 56.0 | 344382 | 2.2 | null | null |
| 2026-11-07T15:16:46+02:00 | B1t_wifi_qwen2.5-1.5b-bf16_m5_loopback_r4 | MMF4FWRG4R | MMF4FWRG4R | torch_tp fb5b48e | qwen2.5-1.5b-bf16 | wifi; awdl down; fixed 64; eval_long | null | null | 15.0 pooled | 56.0 | 344382 | 2.2 | null | null |
| 2026-11-07T15:19:42+02:00 | B1t_wifi_qwen2.5-1.5b-bf16_m5_loopback_r5 | MMF4FWRG4R | MMF4FWRG4R | torch_tp fb5b48e | qwen2.5-1.5b-bf16 | wifi; awdl down; fixed 64; eval_long | null | null | 15.6 pooled | 56.0 | 344382 | 2.2 | null | null |
| 2026-11-07T15:20:55+02:00 | B1t_wifi_qwen2.5-1.5b-bf16_m5_loopback_r6 | MMF4FWRG4R | MMF4FWRG4R | torch_tp fb5b48e | qwen2.5-1.5b-bf16 | wifi; awdl down; fixed 64; eval_long | null | null | 16.2 pooled | 56.0 | 344382 | 2.2 | null | null |
| 2026-11-07T15:22:06+02:00 | B1t_wifi_qwen2.5-1.5b-bf16_m5_loopback_r7 | MMF4FWRG4R | MMF4FWRG4R | torch_tp fb5b48e | qwen2.5-1.5b-bf16 | wifi; awdl down; fixed 64; eval_long | null | null | 16.2 pooled | 56.0 | 344382 | 2.2 | null | null |
| 2026-11-07T15:23:43+02:00 | B1t_wifi_qwen2.5-1.5b-bf16_m5_loopback_r8 | MMF4FWRG4R | MMF4FWRG4R | torch_tp fb5b48e | qwen2.5-1.5b-bf16 | wifi; awdl down; fixed 64; eval_long | null | null | 16.1 pooled | 56.0 | 344382 | 2.2 | null | null |
| 2026-11-07T15:54:35+02:00 | B1t_wifi_qwen2.5-7b-bf16_m5_r11 | MMF4FWRG4R | Mac | torch_tp fb5b48e | qwen2.5-7b-bf16 | wifi; awdl up; fixed 256; eval_long | 8.9 | null | 1.1 pooled | 56.0 | 816568 | 9.7 | null | null |
| 2026-11-07T16:32:55+02:00 | B1t_wifi_qwen2.5-7b-bf16_m5_r12 | MMF4FWRG4R | Mac | torch_tp fb5b48e | qwen2.5-7b-bf16 | wifi; awdl up; fixed 256; eval_long | 31.8 | 243 | 1.3 pooled | 56.0 | 814018 | 9.7 | null | null |
| 2026-11-07T17:06:04+02:00 | B1t_wifi_qwen2.5-7b-bf16_m5_r13 | MMF4FWRG4R | Mac | torch_tp fb5b48e | qwen2.5-7b-bf16 | wifi; awdl up; fixed 256; eval_long | 8.2 | 284 | 1.3 pooled | 56.0 | 813979 | 9.7 | null | null |

## Session 5, memory edge, 2026-11

Runs 2026-11-07 to 2026-11-14. Requester M5 MMF4FWRG4R (Metal line 18186 MiB), worker Air "Mac" (Metal line 12124 MiB), home Wi-Fi, VPN off. llama.cpp `1e7bcf3` (Metal, RPC). torch_tp for the bf16 rows.
Models: Qwen2.5 Instruct GGUF from bartowski (hashes in the Model hashes table above), torch_tp from HF bf16.
Partitions: PP is `--split-mode layer`, TP is `--split-mode tensor`; ratios are M5:Air. GiB per node are the engine's GPU buffers (weights, KV, compute); TP per node values derive from the `Meta()` line and the `-ts` ratio.
Analysis: experiments/session5_memory_edge/REPORT.md. Generated table and excluded runs: experiments/session5_memory_edge/EDGE_TABLE.md. Log excerpts: experiments/session5_memory_edge/evidence/.
Q-C answer: no (model, context) needs TP on this pair. The deciding row is 32B Q6_K ctx 16384: PP 3:2 fails with the default mmap load and completes with `--load-mode none`.

| model | ctx | partition | prompts | fits | runs ok | failure class | M5 GiB | M5 headroom | Air GiB | Air headroom | run ids |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b-bf16 | 4096 | TP torch | eval_set | yes | 1/1 | - | - | - | - | - | B1t_wifi_qwen2.5-1.5b-bf16_m5_c4096_r1 |
| qwen2.5-14b-q4km | 4096 | local M5 | eval_set | yes | 1/1 | - | 8.81 | 8.95 | - | - | BASELINE_local_qwen2.5-14b-q4km_m5_c4096_r1 |
| qwen2.5-14b-q4km | 4096 | local Air | eval_set | yes | 1/1 | - | - | - | 8.81 | 3.01 | BASELINE_local_qwen2.5-14b-q4km_air_c4096_r1 |
| qwen2.5-14b-q4km | 4096 | PP default | eval_set | yes | 1/1 | - | 5.431 | 12.33 | 3.483 | 8.36 | A1_wifi_qwen2.5-14b-q4km_m5_c4096_r1 |
| qwen2.5-14b-q4km | 4096 | TP | eval_set | yes | 1/1 | - | 4.458 | 13.3 | 4.458 | 7.38 | B1_wifi_qwen2.5-14b-q4km_m5_c4096_r1 |
| qwen2.5-14b-q4km | 32768 | local M5 | eval_set | yes | 1/1 | - | 14.164 | 3.6 | - | - | BASELINE_local_qwen2.5-14b-q4km_m5_c32768_r1 |
| qwen2.5-14b-q4km | 32768 | local Air | eval_set | no | 0/1 | oom_requester_compute | - | - | 14.164 | -2.35 | BASELINE_local_qwen2.5-14b-q4km_air_c32768_r1 |
| qwen2.5-14b-q4km | 32768 | PP default | eval_set | yes | 1/1 | - | 8.597 | 9.16 | 5.795 | 6.04 | A1_wifi_qwen2.5-14b-q4km_m5_c32768_r1 |
| qwen2.5-14b-q4km | 32768 | TP | eval_set | yes | 1/1 | - | 7.207 | 10.55 | 7.207 | 4.63 | B1_wifi_qwen2.5-14b-q4km_m5_c32768_r1 |
| qwen2.5-32b-q4km | 512 | local M5 | eval_set | no | 0/2 | engine_abort;oom_requester_compute | 18.378 | -0.62 | - | - | BASELINE_local_qwen2.5-32b-q4km_m5_c512_r1 BASELINE_local_qwen2.5-32b-q4km_m5_c512_r2 |
| qwen2.5-32b-q4km | 512 | PP default | eval_set | yes | 3/3 | - | 10.933 | 6.83 | 7.623 | 4.22 | A1_wifi_qwen2.5-32b-q4km_m5_c512_r1 A1_wifi_qwen2.5-32b-q4km_m5_c512_r2 A1_wifi_qwen2.5-32b-q4km_m5_c512_r3 |
| qwen2.5-32b-q4km | 512 | PP balanced | eval_set | yes | 3/3 | - | 9.318 | 8.44 | 9.237 | 2.6 | A1_wifi_qwen2.5-32b-q4km_m5_c512bal_r1 A1_wifi_qwen2.5-32b-q4km_m5_c512bal_r2 A1_wifi_qwen2.5-32b-q4km_m5_c512bal_r3 |
| qwen2.5-32b-q4km | 512 | TP | eval_set | yes | 1/1 | - | 9.279 | 8.48 | 9.279 | 2.56 | B1_wifi_qwen2.5-32b-q4km_m5_c512_r1 |
| qwen2.5-32b-q4km | 4096 | local M5 | eval_set | no | 0/1 | oom_requester_compute | 19.257 | -1.5 | - | - | BASELINE_local_qwen2.5-32b-q4km_m5_c4096_r1 |
| qwen2.5-32b-q4km | 4096 | PP default | eval_set | yes | 3/3 | - | 11.443 | 6.32 | 7.996 | 3.84 | A1_wifi_qwen2.5-32b-q4km_m5_c4096_r1 A1_wifi_qwen2.5-32b-q4km_m5_c4096_r2 A1_wifi_qwen2.5-32b-q4km_m5_c4096_r3 |
| qwen2.5-32b-q4km | 4096 | PP balanced | eval_set | yes | 3/3 | - | 9.745 | 8.01 | 9.693 | 2.15 | A1_wifi_qwen2.5-32b-q4km_m5_c4096bal_r1 A1_wifi_qwen2.5-32b-q4km_m5_c4096bal_r2 A1_wifi_qwen2.5-32b-q4km_m5_c4096bal_r3 |
| qwen2.5-32b-q4km | 4096 | TP | eval_set | yes | 2/2 | - | 9.721 | 8.04 | 9.721 | 2.12 | B1_wifi_qwen2.5-32b-q4km_m5_c4096_r1 B1_wifi_qwen2.5-32b-q4km_m5_c4096_r2 |
| qwen2.5-32b-q4km | 16384 | local M5 | eval_set | no | 0/1 | oom_requester_compute | 22.268 | -4.51 | - | - | BASELINE_local_qwen2.5-32b-q4km_m5_c16384_r1 |
| qwen2.5-32b-q4km | 16384 | PP default | eval_set | yes | 3/3 | - | 13.188 | 4.57 | 9.273 | 2.57 | A1_wifi_qwen2.5-32b-q4km_m5_c16384_r1 A1_wifi_qwen2.5-32b-q4km_m5_c16384_r2 A1_wifi_qwen2.5-32b-q4km_m5_c16384_r3 |
| qwen2.5-32b-q4km | 16384 | PP balanced | eval_set | yes | 3/3 | - | 11.21 | 6.55 | 11.25 | 0.59 | A1_wifi_qwen2.5-32b-q4km_m5_c16384bal_r1 A1_wifi_qwen2.5-32b-q4km_m5_c16384bal_r2 A1_wifi_qwen2.5-32b-q4km_m5_c16384bal_r3 |
| qwen2.5-32b-q4km | 16384 | TP | eval_set | yes | 1/1 | - | 11.232 | 6.53 | 11.232 | 0.61 | B1_wifi_qwen2.5-32b-q4km_m5_c16384_r1 |
| qwen2.5-32b-q4km | 32768 | local M5 | eval_set | no | 0/1 | oom_requester_compute | 26.284 | -8.52 | - | - | BASELINE_local_qwen2.5-32b-q4km_m5_c32768_r1 |
| qwen2.5-32b-q4km | 32768 | PP default | eval_set | yes | 3/3 | - | 15.517 | 2.24 | 10.994 | 0.85 | A1_wifi_qwen2.5-32b-q4km_m5_c32768_r1 A1_wifi_qwen2.5-32b-q4km_m5_c32768_r2 A1_wifi_qwen2.5-32b-q4km_m5_c32768_r3 |
| qwen2.5-32b-q4km | 32768 | PP 3:2 | eval_set | yes | 1/1 | - | 15.897 | 1.86 | 10.613 | 1.23 | A1_wifi_qwen2.5-32b-q4km_m5_c32768prop_r1 |
| qwen2.5-32b-q4km | 32768 | PP balanced | eval_set | no | 0/3 | oom_worker_load | 13.163 | 4.6 | 13.347 | -1.51 | A1_wifi_qwen2.5-32b-q4km_m5_c32768bal_r1 A1_wifi_qwen2.5-32b-q4km_m5_c32768bal_r2 A1_wifi_qwen2.5-32b-q4km_m5_c32768bal_r3 |
| qwen2.5-32b-q4km | 32768 | TP | eval_set | no | 0/1 | oom_worker_load | 13.266 | 4.49 | 13.266 | -1.43 | B1_wifi_qwen2.5-32b-q4km_m5_c32768_r1 |
| qwen2.5-32b-q4km | 32768 | TP 3:2 | eval_set | yes | 2/2 | - | 16.084 | 1.68 | 10.465 | 1.37 | B1_wifi_qwen2.5-32b-q4km_m5_c32768prop_r1 B1_wifi_qwen2.5-32b-q4km_m5_c32768prop_r2 |
| qwen2.5-32b-q5km | 4096 | PP default | eval_set | yes | 1/1 | - | 13.235 | 4.52 | 9.289 | 2.55 | A1_wifi_qwen2.5-32b-q5km_m5_c4096_r2 |
| qwen2.5-32b-q5km | 4096 | PP 3:2 | eval_set | yes | 1/1 | - | 13.564 | 4.2 | 8.961 | 2.88 | A1_wifi_qwen2.5-32b-q5km_m5_c4096prop_r1 |
| qwen2.5-32b-q5km | 4096 | PP balanced | eval_set | yes | 1/1 | - | 11.231 | 6.53 | 11.293 | 0.55 | A1_wifi_qwen2.5-32b-q5km_m5_c4096bal_r2 |
| qwen2.5-32b-q5km | 4096 | TP | eval_set | yes | 1/1 | - | 11.263 | 6.5 | 11.263 | 0.58 | B1_wifi_qwen2.5-32b-q5km_m5_c4096_r2 |
| qwen2.5-32b-q5km | 4096 | TP 3:2 | eval_set | yes | 1/1 | - | 13.519 | 4.24 | 9.032 | 2.81 | B1_wifi_qwen2.5-32b-q5km_m5_c4096prop_r2 |
| qwen2.5-32b-q6k | 512 | PP default | eval_set | yes | 1/1 | - | 14.63 | 3.13 | 10.29 | 1.55 | A1_wifi_qwen2.5-32b-q6k_m5_c512_r1 |
| qwen2.5-32b-q6k | 512 | PP 3:2 | eval_set | yes | 1/1 | - | 15.004 | 2.76 | 9.916 | 1.92 | A1_wifi_qwen2.5-32b-q6k_m5_c512prop_r1 |
| qwen2.5-32b-q6k | 512 | PP balanced | eval_set | no | 0/1 | oom_worker_load | 12.383 | 5.38 | 12.537 | -0.7 | A1_wifi_qwen2.5-32b-q6k_m5_c512bal_r1 |
| qwen2.5-32b-q6k | 512 | TP 3:2 | eval_set | yes | 1/1 | - | 14.94 | 2.82 | 10.014 | 1.83 | B1_wifi_qwen2.5-32b-q6k_m5_c512prop_r1 |
| qwen2.5-32b-q6k | 4096 | PP default | eval_set | yes | 1/1 | - | 15.14 | 2.62 | 10.663 | 1.18 | A1_wifi_qwen2.5-32b-q6k_m5_c4096_r2 |
| qwen2.5-32b-q6k | 4096 | PP default | eval_kv4k | yes | 1/1 | - | 15.14 | 2.62 | 10.663 | 1.18 | A1_wifi_qwen2.5-32b-q6k_m5_c4096kv4k_r1 |
| qwen2.5-32b-q6k | 4096 | PP default | eval_long | yes | 1/1 | - | 15.14 | 2.62 | 10.663 | 1.18 | A1_wifi_qwen2.5-32b-q6k_m5_c4096long_r1 |
| qwen2.5-32b-q6k | 4096 | PP 3:2 | eval_set | yes | 1/1 | - | 15.528 | 2.23 | 10.275 | 1.56 | A1_wifi_qwen2.5-32b-q6k_m5_c4096prop_r1 |
| qwen2.5-32b-q6k | 4096 | PP 3:2 | eval_kv4k | yes | 1/1 | - | 15.528 | 2.23 | 10.275 | 1.56 | A1_wifi_qwen2.5-32b-q6k_m5_c4096propkv4k_r1 |
| qwen2.5-32b-q6k | 4096 | PP 3:2 | eval_long | yes | 1/1 | - | 15.528 | 2.23 | 10.275 | 1.56 | A1_wifi_qwen2.5-32b-q6k_m5_c4096proplong_r1 |
| qwen2.5-32b-q6k | 4096 | PP balanced | eval_set | no | 0/1 | oom_worker_load | 12.81 | 4.95 | 12.993 | -1.15 | A1_wifi_qwen2.5-32b-q6k_m5_c4096bal_r2 |
| qwen2.5-32b-q6k | 4096 | TP | eval_set | no | 0/1 | oom_worker_load | 12.903 | 4.86 | 12.903 | -1.06 | B1_wifi_qwen2.5-32b-q6k_m5_c4096_r2 |
| qwen2.5-32b-q6k | 4096 | TP 3:2 | eval_set | yes | 1/1 | - | 15.491 | 2.27 | 10.346 | 1.49 | B1_wifi_qwen2.5-32b-q6k_m5_c4096prop_r2 |
| qwen2.5-32b-q6k | 16384 | PP default | eval_set | no | 0/2 | oom_worker_load | 16.885 | 0.87 | 11.94 | -0.1 | A1_wifi_qwen2.5-32b-q6k_m5_c16384_r1 A1_wifi_qwen2.5-32b-q6k_m5_c16384_r2 |
| qwen2.5-32b-q6k | 16384 | PP 3:2 | eval_set | no | 0/3 | oom_requester_compute | 17.32 | 0.44 | 11.505 | 0.33 | A1_wifi_qwen2.5-32b-q6k_m5_c16384prop_r1 A1_wifi_qwen2.5-32b-q6k_m5_c16384prop_r2 A1_wifi_qwen2.5-32b-q6k_m5_c16384prop_r3 |
| qwen2.5-32b-q6k | 16384 | PP 3:2 no-mmap | eval_set | yes | 2/2 | - | 17.32 | 0.44 | 11.505 | 0.33 | A1_wifi_qwen2.5-32b-q6k_m5_c16384propnommap_r1 A1_wifi_qwen2.5-32b-q6k_m5_c16384propnommap_r2 |
| qwen2.5-32b-q6k | 16384 | TP 3:2 | eval_set | yes | 3/3 | - | 17.377 | 0.38 | 11.482 | 0.36 | B1_wifi_qwen2.5-32b-q6k_m5_c16384prop_r1 B1_wifi_qwen2.5-32b-q6k_m5_c16384prop_r2 B1_wifi_qwen2.5-32b-q6k_m5_c16384prop_r3 |
| qwen2.5-32b-q6k | 16384 | TP 3:2 | eval_kv4k | yes | 1/1 | - | 17.377 | 0.38 | 11.482 | 0.36 | B1_wifi_qwen2.5-32b-q6k_m5_c16384propkv4k_r1 |
| qwen2.5-32b-q6k | 16384 | TP 3:2 | eval_long | yes | 1/1 | - | 17.377 | 0.38 | 11.482 | 0.36 | B1_wifi_qwen2.5-32b-q6k_m5_c16384proplong_r1 |
| qwen2.5-32b-q6k | 32768 | TP 3:2 | eval_set | no | 0/1 | oom_worker_compute | 19.911 | -2.15 | 13.016 | -1.18 | B1_wifi_qwen2.5-32b-q6k_m5_c32768prop_r1 |
| qwen2.5-32b-q8 | 512 | PP default | eval_set | no | 0/1 | oom_worker_load | 18.875 | -1.12 | 13.26 | -1.42 | A1_wifi_qwen2.5-32b-q8_m5_c512_r1 |
| qwen2.5-32b-q8 | 512 | PP 3:2 | eval_set | no | 0/1 | oom_worker_load | 19.359 | -1.6 | 12.775 | -0.94 | A1_wifi_qwen2.5-32b-q8_m5_c512prop_r1 |
| qwen2.5-32b-q8 | 512 | TP 3:2 | eval_set | no | 0/1 | oom_requester_compute | 19.079 | -1.32 | 12.787 | -0.95 | B1_wifi_qwen2.5-32b-q8_m5_c512prop_r1 |
| qwen2.5-32b-q8 | 4096 | PP default | eval_set | no | 0/1 | oom_worker_load | 19.385 | -1.63 | 13.633 | -1.79 | A1_wifi_qwen2.5-32b-q8_m5_c4096_r2 |
| qwen2.5-32b-q8 | 4096 | PP 3:2 | eval_set | no | 0/1 | oom_worker_load | 19.883 | -2.12 | 13.134 | -1.29 | A1_wifi_qwen2.5-32b-q8_m5_c4096prop_r1 |
| qwen2.5-32b-q8 | 4096 | PP balanced | eval_set | no | 0/1 | oom_worker_load | 16.395 | 1.36 | 16.622 | -4.78 | A1_wifi_qwen2.5-32b-q8_m5_c4096bal_r2 |
| qwen2.5-32b-q8 | 4096 | TP | eval_set | no | 0/1 | oom_worker_load | 16.51 | 1.25 | 16.51 | -4.67 | B1_wifi_qwen2.5-32b-q8_m5_c4096_r2 |
| qwen2.5-32b-q8 | 4096 | TP 3:2 | eval_set | no | 0/1 | oom_requester_compute | 19.575 | -1.82 | 13.174 | -1.33 | B1_wifi_qwen2.5-32b-q8_m5_c4096prop_r2 |
| qwen2.5-7b-bf16 | 4096 | TP torch | eval_set | yes | 1/1 | - | - | - | - | - | B1t_wifi_qwen2.5-7b-bf16_m5_c4096_r1 |
| qwen2.5-7b-q4km | 4096 | local M5 | eval_set | yes | 1/1 | - | 4.415 | 13.34 | - | - | BASELINE_local_qwen2.5-7b-q4km_m5_c4096_r1 |
| qwen2.5-7b-q4km | 4096 | local Air | eval_set | yes | 1/1 | - | - | - | 4.415 | 7.4 | BASELINE_local_qwen2.5-7b-q4km_air_c4096_r2 |
| qwen2.5-7b-q4km | 4096 | PP default | eval_set | yes | 1/1 | - | 3.262 | 14.5 | 1.77 | 10.07 | A1_wifi_qwen2.5-7b-q4km_m5_c4096_r1 |
| qwen2.5-7b-q4km | 4096 | TP | eval_set | yes | 1/1 | - | 2.271 | 15.49 | 2.271 | 9.57 | B1_wifi_qwen2.5-7b-q4km_m5_c4096_r1 |
| qwen2.5-7b-q4km | 32768 | local M5 | eval_set | yes | 1/1 | - | 5.973 | 11.79 | - | - | BASELINE_local_qwen2.5-7b-q4km_m5_c32768_r1 |
| qwen2.5-7b-q4km | 32768 | local Air | eval_set | yes | 1/1 | - | - | - | 5.973 | 5.84 | BASELINE_local_qwen2.5-7b-q4km_air_c32768_r1 |
| qwen2.5-7b-q4km | 32768 | PP default | eval_set | yes | 1/1 | - | 4.164 | 13.6 | 2.453 | 9.39 | A1_wifi_qwen2.5-7b-q4km_m5_c32768_r1 |
| qwen2.5-7b-q4km | 32768 | TP | eval_set | yes | 1/1 | - | 3.064 | 14.7 | 3.064 | 8.78 | B1_wifi_qwen2.5-7b-q4km_m5_c32768_r1 |

End of the Session 5 block. Bench rows after this line go to a new "Bench matrix, continued" table.


## Session 6, hybrid placement, 2026-11

Runs 2026-11-15. Engine B spike `nocturne/engines/torch_tp` with session 6 hybrid placement (commits `ce7363d` to `8083a9d`; each record holds the git SHA and a sha256 of the engine files, equal on both Macs). Coordinator on the M5 MMF4FWRG4R (torch 2.14.1, MPS); second host the Air "Mac" (torch 2.15.0, MPS). Home Wi-Fi, VPN off, AWDL up, caffeinate on both Macs.
Models: Qwen2.5 Instruct bf16 safetensors from Hugging Face, 0.5B, 1.5B, 7B; same sha256 on both Macs (`experiments/session6_hybrid/model_hashes.json`).
Analysis: experiments/session6_hybrid/REPORT.md. Generated table: experiments/session6_hybrid/HYBRID_TABLE.md. Predictions with outcomes: experiments/session6_hybrid/PREDICTIONS.md. Records and logs: experiments/session6_hybrid/runs/<run id>/.
Criterion: greedy tokens identical to the one rank reference on at least 7 of the first 8 `eval_set` prompts (up to 32 tokens or EOS) and the same graded accuracy. References: `R0_qwen2.5-0.5b-bf16_mps_r2`, `R0_qwen2.5-1.5b-bf16_mps_r1`, `R0_qwen2.5-7b-bf16_mps_r3` (each 8/8 identical to transformers `generate`); P9 also against `R0_qwen2.5-7b-bf16_cpu_r1`.
Answers: Q-D yes (TP groups of 2, 3, 5, unequal, larger than the number of KV heads). Q-E yes (stages of groups, 8 stages of TP pairs with 16 processes). Q-F yes on tensor bytes (0.40 GB budget, below one layer and below the head); on MPS each weak rank's real footprint is about 1.3 GB (1 GiB Metal heaps). Q-G: loaded bytes equal planned bytes on every rank (167 rank instances); measured frames per decode step equal the pre-registered formula on all 24 completed placement runs.
Columns: stages and ranks of the placement; logit diff is the largest absolute first step logit difference against the reference; long div is the first differing token of the 256 token `eval_long` prompt (256 = none). Time per step is background only (T1) and is in HYBRID_TABLE.md, not here.

| cell | model | stages | ranks | hosts | reduce | runs ok | outcome | identical | accuracy | logit diff | long div | frames formula | frames measured | run ids |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1_loopback | qwen2.5-7b-bf16 | 1 | 2 | m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.5 | 49 | 116 | 116.0 | P1_loopback_qwen2.5-7b-bf16_r1 |
| P1_loopback_bf16ctl | qwen2.5-7b-bf16 | 1 | 2 | m5 | bfloat16 | 1/1 | completed | 8/8 | 1.0 | 0.5 | 49 | 116 | 116.0 | P1_loopback_bf16ctl_qwen2.5-7b-bf16_r1 |
| P1_2mac | qwen2.5-7b-bf16 | 1 | 2 | air+m5 | float32 | 3/3 | completed | 8/8 | 1.0 | 0.375 | 105 | 116 | 116.0 | P1_2mac_qwen2.5-7b-bf16_r1 P1_2mac_qwen2.5-7b-bf16_r2 P1_2mac_qwen2.5-7b-bf16_r3 |
| P2_loopback | qwen2.5-7b-bf16 | 1 | 3 | m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.375 | 72 | 346 | 346.0 | P2_loopback_qwen2.5-7b-bf16_r1 |
| P2_2mac | qwen2.5-7b-bf16 | 1 | 3 | air+m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.5 | 49 | 346 | 346.0 | P2_2mac_qwen2.5-7b-bf16_r1 |
| P3_loopback | qwen2.5-1.5b-bf16 | 1 | 3 | m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.562 | 97 | 346 | 346.0 | P3_loopback_qwen2.5-1.5b-bf16_r1 |
| P3_2mac | qwen2.5-1.5b-bf16 | 1 | 3 | air+m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.586 | 97 | 346 | 346.0 | P3_2mac_qwen2.5-1.5b-bf16_r1 |
| P4_loopback | qwen2.5-7b-bf16 | 1 | 5 | m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.5 | 127 | 1148 | 1148.0 | P4_loopback_qwen2.5-7b-bf16_r1 |
| P5_loopback | qwen2.5-7b-bf16 | 2 | 2 | m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.0 | 256 | 2 | 2.0 | P5_loopback_qwen2.5-7b-bf16_r1 |
| P5_2mac | qwen2.5-7b-bf16 | 2 | 2 | air+m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.375 | 72 | 2 | 2.0 | P5_2mac_qwen2.5-7b-bf16_r1 |
| P6_loopback | qwen2.5-7b-bf16 | 3 | 5 | m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.375 | 49 | 29 | 29.0 | P6_loopback_qwen2.5-7b-bf16_r1 |
| P6_2mac | qwen2.5-7b-bf16 | 3 | 5 | air+m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.375 | 49 | 29 | 29.0 | P6_2mac_qwen2.5-7b-bf16_r1 |
| P7_loopback | qwen2.5-7b-bf16 | 4 | 8 | m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.375 | 49 | 34 | 34.0 | P7_loopback_qwen2.5-7b-bf16_r1 |
| P7_2mac | qwen2.5-7b-bf16 | 4 | 8 | air+m5 | float32 | 3/3 | completed | 8/8 | 1.0 | 0.375 | 49 | 34 | 34.0 | P7_2mac_qwen2.5-7b-bf16_r1 P7_2mac_qwen2.5-7b-bf16_r2 P7_2mac_qwen2.5-7b-bf16_r3 |
| P7_2mac_mpscap | qwen2.5-7b-bf16 | 4 | 8 | air+m5 | float32 | 0/1 | rank_failed | - | - | - | - | 34 | - | P7_2mac_mpscap_qwen2.5-7b-bf16_r1 |
| P7ctl_2mac | qwen2.5-7b-bf16 | - | - | m5+air | - | 0/1 | plan_rejected | - | - | - | - | - | - | P7ctl_2mac_qwen2.5-7b-bf16_r1 |
| P7ctl_2mac_forced | qwen2.5-7b-bf16 | 5 | 5 | air+m5 | float32 | 0/1 | rank_failed | - | - | - | - | 5 | - | P7ctl_2mac_forced_qwen2.5-7b-bf16_r1 |
| P8_loopback | qwen2.5-0.5b-bf16 | 8 | 16 | m5 | float32 | 1/1 | completed | 8/8 | 0.875 | 0.891 | 60 | 115 | 115.0 | P8_loopback_qwen2.5-0.5b-bf16_r1 |
| P8_wifi | qwen2.5-0.5b-bf16 | 8 | 16 | air+m5 | float32 | 3/3 | completed | 8/8 | 0.875 | 0.93 | 10 | 115 | 115.0 | P8_wifi_qwen2.5-0.5b-bf16_r1 P8_wifi_qwen2.5-0.5b-bf16_r2 P8_wifi_qwen2.5-0.5b-bf16_r3 |
| P8_local | qwen2.5-0.5b-bf16 | 8 | 16 | air+m5 | float32 | 1/1 | completed | 8/8 | 0.875 | 0.744 | 10 | 115 | 115.0 | P8_local_qwen2.5-0.5b-bf16_r1 |
| P9_2mac | qwen2.5-7b-bf16 | 4 | 8 | air+m5 | float32 | 1/1 | completed | 8/8 | 1.0 | 0.312 | 49 | 34 | 34.0 | P9_2mac_qwen2.5-7b-bf16_r1 |

Failures above are on purpose: `P7_2mac_mpscap` sets torch's MPS memory fraction to the 0.40 GB budget and every weak rank fails at load (1 GiB heap against 381 MiB); `P7ctl_2mac` is the same nodes under pure PP, rejected by the planner; `P7ctl_2mac_forced` skips the planner and fails at load on the three ranks the planner named. Harness incidents kept with notes, no data used: `R0_qwen2.5-0.5b-bf16_mps_r1`, `R0_qwen2.5-7b-bf16_mps_r1`, `R0_qwen2.5-7b-bf16_mps_r2`.

End of the Session 6 block.

## Session 7a: mixed device group (2026-11-16)

Host m5 (Mac M5, torch 2.14.1), repo SHA 73ad964, model qwen2.5-0.5b-bf16, reduce dtype float32, loopback. Run by Ohad.

| run | placement | identical vs MPS ref | identical vs CPU ref | accuracy (refs) | first step logit diff (MPS, CPU) | frames per step (measured, predicted) | folder |
|---|---|---|---|---|---|---|---|
| L1_tp_mixed_0.5b_loopback_r1 | one TP group, rank 0 MPS and rank 1 CPU, `allow_mixed_devices: true` | 8/8 | 8/8 | 0.875 (0.875, 0.875) | 0.986, 0.729 | 100, 100 | experiments/session7_hetero/runs/L1_tp_mixed_0.5b_loopback_r1 |

Long prompt first divergence: token 10 against MPS, token 110 against CPU. Time is background only (T1). Predictions and outcomes: experiments/session7_hetero/PREDICTIONS.md.

CUDA reference, host pc (ThinkPad P16v, WSL2 Ubuntu 24.04, RTX 2000 Ada Laptop 8 GB, driver 596.58), torch 2.14.1+cu130, repo SHA 73ad964, qwen2.5-0.5b-bf16 (sha256 equal to the M5), coordinator on the PC, 2026-11-16.

| run | placement | identical vs MPS ref | identical vs CPU ref | accuracy (refs) | first step logit diff (MPS, CPU) | VRAM total, free at ready, peak allocated (GB) | folder |
|---|---|---|---|---|---|---|---|
| R0_qwen2.5-0.5b-bf16_cuda_r1 | one rank, cuda | 8/8 | 8/8 | 0.875 (0.875, 0.875) | 1.039, 0.877 | 8.59, 6.30, 1.058 | experiments/session7_hetero/runs/R0_qwen2.5-0.5b-bf16_cuda_r1 |

Long prompt first divergence: token 60 against MPS, token 10 against CPU. The comparison with the Mac references was made afterwards on the M5 with `hybrid_run.compare` on the copied `reference.json` and `first_logits.npz`; the run's own record has no comparison (no earlier CUDA reference). Preflight on Linux: caffeinate, AWDL and VPN "n/a", nvidia-smi recorded. Files copied from the PC unchanged (sha256 checked).

| run | placement | identical vs MPS ref | identical vs CPU ref | accuracy (refs) | first step logit diff (MPS, CPU) | VRAM total, free at ready, peak allocated (GB) | folder |
|---|---|---|---|---|---|---|---|
| R0_qwen2.5-1.5b-bf16_cuda_r1 | one rank, cuda | 8/8 | 8/8 | 1.0 (1.0, 1.0) | 0.469, 0.500 | 8.59, 4.02, 3.221 | experiments/session7_hetero/runs/R0_qwen2.5-1.5b-bf16_cuda_r1 |

Same host, torch, SHA and method as the 0.5B CUDA reference above; qwen2.5-1.5b-bf16 sha256 equal to the M5. References `R0_qwen2.5-1.5b-bf16_mps_r1` and `R0_qwen2.5-1.5b-bf16_cpu_r1` (session 6). Long prompt first divergence: token 97 against MPS, token 54 against CPU. nvidia-smi showed 1955 MiB in use before the run (Windows), so about 6.2 GB of the 8 GB is usable.

First Mac plus CUDA run. Coordinator on the M5 (Mac M5, MPS, torch 2.14.1), second stage on the PC (RTX 2000 Ada Laptop, CUDA, torch 2.14.1+cu130), phone hotspot, 2026-11-16. Repo SHA e12a7e0 on the M5 and 73ad964 on the PC (they differ only in data commits; engine sha256 equal). qwen2.5-1.5b-bf16, sha256 equal on both hosts.

| run | placement | identical vs MPS ref | identical vs CUDA ref | accuracy (refs) | first step logit diff (MPS, CUDA) | frames per step (measured, predicted) | memory | folder |
|---|---|---|---|---|---|---|---|---|
| H1_pp_1.5b_r1 | PP: s0 layers 0-14 and embedding on m5 mps; s1 layers 14-28 and head on pc cuda | 8/8 | 8/8 | 1.0 (1.0, 1.0) | 0.438, 0.453 | 2, 2 | m5 loaded 1.777 GB; pc loaded 1.777 GB, peak allocated 1.852 GB, VRAM free at ready 5.47 of 8.59 GB | experiments/session7_hetero/runs/H1_pp_1.5b_r1 |

Long prompt first divergence: token 146 against MPS, token 97 against CUDA. About 3.1 KB per decode step on the link. AWDL was up on the M5 (time is background only, T1).

| run | placement | identical vs MPS ref | identical vs CUDA ref | accuracy (refs) | first step logit diff (MPS, CUDA) | frames per step (measured, predicted) | memory | folder |
|---|---|---|---|---|---|---|---|---|
| H2_tp_1.5b_r1 | TP: one group, layers 0-28, 6 heads each; rank 0 m5 mps, rank 1 pc cuda; `allow_mixed_devices: true` | 8/8 | 8/8 | 1.0 (1.0, 1.0) | 0.560, 0.500 | 116, 116 | m5 loaded 1.544 GB; pc loaded 1.544 GB, peak allocated 1.677 GB, VRAM free at ready 5.72 of 8.59 GB | experiments/session7_hetero/runs/H2_tp_1.5b_r1 |

Same hosts, torch versions, model sha256 and hotspot as H1. Repo SHA e1bd085 on the M5, 73ad964 on the PC (data commits only; engine sha256 equal). 16416 all-reduces per rank, no disconnect, about 353 KB per decode step on the link. Long prompt first divergence: token 76 against both references. AWDL was up on the M5 (time is background only, T1).

## Session 8: home Wi-Fi, three machines (2026-11-20)

The CUDA peer of this session is `gtx` (GTX 1070), not the session 7 machine `pc` (RTX 2000 Ada), which was away. Run by Claude Code on the M5, with Ohad at the human steps.
Phase A record: experiments/session8_three_machines/connectivity.md (`PHASE_A_VERDICT: pass`). Predictions and outcomes: experiments/session7_hetero/PREDICTIONS.md, "Session 8". Planner tables: experiments/session7_hetero/PLANS.md.

Hosts, the same for every run below (values from each run's `record.json`, preflight and ranks):

- m5: Mac M5 24 GB, MPS, torch 2.14.1, repo SHA 47222fe, coordinator. Home Wi-Fi (en0, 802.11ax, channel 64, 5 GHz). AWDL down (hold-down loop). VPN disconnected (GlobalProtect was up before Phase A and was disconnected by hand). caffeinate on.
- air: MacBook Air M3 16 GB, MPS, torch 2.15.0, repo SHA 47222fe (the repo folder is shared with the M5 through iCloud). Home Wi-Fi, same access point and channel. AWDL down. VPN disconnected. caffeinate on.
- gtx: Windows 11 Home build 26300, WSL2 Ubuntu 26.04.1, Python 3.14.4, GTX 1070 8192 MiB, driver 582.78, CUDA, torch 2.14.1+cu126, repo SHA 47222fe. Home Wi-Fi (Windows adapter "Wi-Fi", mirrored networking). AWDL and VPN "n/a" in the record; no VPN adapter was up on Windows.
- Engine sha256 equal on the three hosts (c9143ba7 in every preflight). qwen2.5-1.5b-bf16 sha256 equal on the three hosts (model.safetensors dd924a11). Reduce dtype float32.
- torch differs on the Air (2.15.0) and Python differs on gtx (3.14.4 against 3.12 on the Macs). Nothing was installed or upgraded on the Macs.

CUDA reference on gtx, coordinator on gtx, no network:

| run | placement | identical vs MPS ref | identical vs CUDA ref (Ada) | accuracy (refs) | first step logit diff (MPS, Ada) | VRAM total, free at ready, peak allocated (GB) | folder |
|---|---|---|---|---|---|---|---|
| R0_qwen2.5-1.5b-bf16_cuda_gtx_r1 | one rank, cuda (`R0_1.5b_cuda_gtx.yaml`) | 8/8 | 8/8 | 1.0 (1.0, 1.0) | 0.500, 0.531 | 8.59, 4.14, 3.223 | experiments/session7_hetero/runs/R0_qwen2.5-1.5b-bf16_cuda_gtx_r1 |

References: `R0_qwen2.5-1.5b-bf16_mps_r1` (session 6) and `R0_qwen2.5-1.5b-bf16_cuda_r1` (session 7, RTX 2000 Ada). Long prompt first divergence: token 21 against both. transformers generate on the same card: 8 of 8 short prompts identical, the long prompt differs at token 5. The session 7 Ada reference has no transformers comparison in its record, so the two cards cannot be compared on that item. nvidia-smi showed 1206 MiB in use before the run. The run folder was copied from gtx with `scp`.

Ladder, coordinator on the M5, home Wi-Fi. "CUDA refs" are the Ada reference and the gtx reference, in that order:

| run | placement | identical vs MPS ref | identical vs CUDA refs (Ada, gtx) | accuracy (refs) | first step logit diff (MPS, Ada, gtx) | frames per step (measured, predicted) | memory | folder |
|---|---|---|---|---|---|---|---|---|
| H1_pp_qwen2.5-1.5b-bf16_homewifi_gtx_r1 | PP: s0 layers 0-14 and embedding on m5 mps; s1 layers 14-28 and head on gtx cuda | 8/8 | 8/8, 8/8 | 1.0 (1.0, 1.0, 1.0) | 0.375, 0.500, 0.508 | 2, 2 | m5 loaded 1.777 GB; gtx loaded 1.777 GB, peak allocated 1.854 GB, VRAM free at ready 5.59 of 8.59 GB | experiments/session7_hetero/runs/H1_pp_qwen2.5-1.5b-bf16_homewifi_gtx_r1 |
| H4_pp3_qwen2.5-1.5b-bf16_homewifi_gtx_r1 | PP over three machines: s0 layers 0-10 and embedding on m5 mps; s1 layers 10-19 on air mps; s2 layers 19-28 and head on gtx cuda | 8/8 | 8/8, 8/8 | 1.0 (1.0, 1.0, 1.0) | 0.516, 0.465, 0.594 | 3, 3 | m5 loaded 1.403 GB; air loaded 0.842 GB; gtx loaded 1.309 GB, peak allocated 1.366 GB, VRAM free at ready 6.10 of 8.59 GB | experiments/session7_hetero/runs/H4_pp3_qwen2.5-1.5b-bf16_homewifi_gtx_r1 |
| H5_tp3_qwen2.5-1.5b-bf16_homewifi_gtx_r1 | TP over three machines: one group, layers 0-28, 4 heads each; rank 0 m5 mps, rank 1 air mps, rank 2 gtx cuda; `allow_mixed_devices: true` | 8/8 | 8/8, 8/8 | 1.0 (1.0, 1.0, 1.0) | 0.469, 0.418, 0.511 | 346, 346 | m5 loaded 1.026 GB; air loaded 1.048 GB; gtx loaded 1.058 GB, peak allocated 1.151 GB, VRAM free at ready 6.36 of 8.59 GB | experiments/session7_hetero/runs/H5_tp3_qwen2.5-1.5b-bf16_homewifi_gtx_r1 |

All three rungs passed: the run finished, the frame formula held, and the criterion was met against every reference. No retry was needed. 279 decode steps in each run.
Long prompt first divergence (token, MPS / Ada / gtx): H1 none in 256 / 97 / 21; H4 97 / 105 / 21; H5 none in 256 / 97 / 21.
Bytes per decode step on the links: H1 3112, H4 6208, H5 1058920. H5: 16416 all-reduces per rank, 0 reconnects on every link.
This is the first three machine run of the engine, the first run with the Air and a CUDA card in one TP group, and the first run on a Pascal card.

Link measured just before each rung, from the M5 (TCP connect time, 20 samples 0.3 s apart; ICMP only works toward the Air, the M5 and Windows drop it):

| before | gtx TCP :2222 min, median, max (ms) | air TCP :22 min, median, max (ms) | air ping -c 20 -i 0.3 loss, min/avg/max (ms) |
|---|---|---|---|
| H1 | 4.9, 7.7, 45.1 | not used by H1 | not measured |
| H4 | 5.3, 11.7, 140.7 | 7.8, 104.9, 112.2 | 0%, 6.5/23.9/109.6 |
| H5 | 5.1, 6.5, 157.1 | 9.1, 100.0, 110.3 | 0%, 6.9/78.5/193.1 |

The Air link is slow when idle and fast when busy (Phase A: median 8.4 ms at 0.2 s spacing). AWDL was down on both Macs, so the idle delay has another cause, probably Wi-Fi power save. Not proven. Time is background only (T1).

## Session 8b: 7B on three machines, home Wi-Fi (2026-11-20)

Same three hosts, link and method as "Session 8" above (m5 MPS torch 2.14.1 coordinator, air MPS torch 2.15.0, gtx GTX 1070 CUDA torch 2.14.1+cu126). Repo SHA 28accc4 on the three hosts, engine sha256 equal. qwen2.5-7b-bf16, sha256 equal on the three hosts (copied to gtx with `scp`, hash over all files 8afc5b73 on both ends). Reduce dtype float32. AWDL down and VPN disconnected on both Macs, caffeinate on.
References: `R0_qwen2.5-7b-bf16_mps_r3` and `R0_qwen2.5-7b-bf16_cpu_r1` (session 6). There is no CUDA reference for 7B, the model does not fit the 8 GB card. Predictions and outcomes: experiments/session7_hetero/PREDICTIONS.md, "Session 8b".

| run | placement | identical vs MPS ref | identical vs CPU ref | accuracy (refs) | first step logit diff (MPS, CPU) | frames per step (measured, predicted) | memory | folder |
|---|---|---|---|---|---|---|---|---|
| H3_pp_qwen2.5-7b-bf16_homewifi_gtx_r1 | PP: s0 layers 0-18 and embedding on m5 mps; s1 layers 18-28 on gtx cuda (budget 5.5 GB); head on m5 mps | 8/8 | 8/8 | 1.0 (1.0, 1.0) | 0.312, 0.375 | 3, 3 | m5 loaded 9.480 + 1.090 GB; gtx loaded 4.661 GB, peak allocated 4.789 GB, VRAM free at ready 2.68 of 8.59 GB | experiments/session7_hetero/runs/H3_pp_qwen2.5-7b-bf16_homewifi_gtx_r1 |
| H4_pp3_qwen2.5-7b-bf16_homewifi_gtx_r1 | PP over three machines: s0 layers 0-10 and embedding on m5 mps; s1 layers 10-19 on air mps; s2 layers 19-28 and head on gtx cuda (budget 6.0 GB) | 8/8 | 8/8 | 1.0 (1.0, 1.0) | 0.406, 0.500 | 3, 3 | m5 loaded 5.751 GB; air loaded 4.195 GB; gtx loaded 5.285 GB, peak allocated 5.404 GB, VRAM free at ready 1.41 of 8.59 GB | experiments/session7_hetero/runs/H4_pp3_qwen2.5-7b-bf16_homewifi_gtx_r1 |
| H5_tp3_qwen2.5-7b-bf16_homewifi_gtx_r1 | TP over three machines: one group, layers 0-28, heads 14 (m5 mps), 7 (air mps), 7 (gtx cuda, budget 5.5 GB), KV aligned; `allow_mixed_devices: true` | 8/8 | 8/8 | 1.0 (1.0, 1.0) | 0.438, 0.406 | 346, 346 | m5 loaded 7.616 GB; air loaded 3.808 GB; gtx loaded 3.808 GB, peak allocated 3.882 GB, VRAM free at ready 3.45 of 8.59 GB | experiments/session7_hetero/runs/H5_tp3_qwen2.5-7b-bf16_homewifi_gtx_r1 |

All three rungs passed on the first attempt: the run finished, the frame formula held, the criterion was met against both references. 279 decode steps each, 0 reconnects on every link.
Long prompt first divergence (token, MPS / CPU): H3 72 / 109; H4 173 / 72; H5 72 / 109.
Bytes per decode step: H3 14400, H4 14400, H5 2459752. H5: 16416 all-reduces per rank.
7B (15.2 GB in bf16) does not fit gtx alone (8 GB card) and was run with gtx holding 3.8 to 5.3 GB of it. H4 left 1.41 GB of VRAM free on gtx, the tightest rank of the session.
First 7B run of the engine on three machines, and the first with uneven TP shares across MPS and CUDA.

Link measured just before each rung, from the M5 (TCP connect time, 20 samples 0.3 s apart):

| before | gtx TCP :2222 min, median, max (ms) | air TCP :22 min, median, max (ms) |
|---|---|---|
| H3 | 5.0, 7.9, 37.4 | 7.2, 101.8, 111.3 (the Air is not in H3) |
| H4 | 4.9, 11.4, 81.8 | 7.7, 100.5, 108.2 |
| H5 | 5.4, 10.6, 28.7 | 8.1, 104.9, 116.0 |

The Air figures are idle-link figures (see Session 8). Time is background only (T1).

## Session 8c: 32B Q8_0 with llama.cpp on three machines (2026-11-20)

First run of Qwen2.5-32B Q8_0 (34.8 GB file, sha256 fc510333) that loads and completes. In session 5 every split on the two Macs failed with an OOM class (rows `A1_wifi_qwen2.5-32b-q8_m5_c512_r1` to `B1_wifi_qwen2.5-32b-q8_m5_c4096prop_r2` above).
The only change is a third machine. Same bench cell (A1, PP layer split over RPC), same memory policy: `-ngl 99`, macOS default GPU limit on both Macs (`iogpu.wired_limit_mb` 0).
Hosts: requester m5 (Mac M5 24 GB, Metal), workers air (MacBook Air M3 16 GB, Metal) and gtx (GTX 1070 8 GB, CUDA 12.4 build, WSL2 Ubuntu 26.04). llama.cpp 1e7bcf3 on the three hosts. Home Wi-Fi, RTT median 7.8 ms to the Air, AWDL down, VPN disconnected. Repo SHA 9d678e3. Prediction registered before the run: experiments/session8_three_machines/PREDICTIONS_32B.md.
Workers on port 50071 (the Windows firewall rule of gtx covers 50070 to 50079). The worker never reads the model file: 17.11 GB of tensors were sent at load (cold cache).

| model | ctx | partition | prompts | success | failure class | m5 buffers GiB (budget, headroom) | air buffers GiB (budget, headroom) | gtx buffers GiB (free VRAM, headroom) | id |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-32b-q8 | 512 | PP `-ts 21,11,32` (air, gtx, m5) | eval_set, 8 prompts | 1/1 | - | 16.759 (17.76, 1.00) | 10.837 (11.84, 1.00) | 5.518 (7.06, 1.54) | A1_wifi_qwen2.5-32b-q8_m5_c512ts3m_r1 |

Buffers from the llama.cpp load log, in GiB as in the session 5 table. Model buffers: MTL0 16106.92 MiB, RPC air 10870.84 MiB, RPC gtx 5435.42 MiB, CPU 788.91 MiB (token embedding, not counted in the m5 device figure of 15.729 + KV 0.061 + compute 0.178; the record's 16.759 includes the 0.791 on the CPU).
One layer is 517.7 MiB. 65 of 65 layers offloaded. KV 62, 44 and 22 MiB; compute 182.5, 182.5 and 192.5 MiB.
gtx: 8191 MiB VRAM, 965 MiB in use before the run, 6553 MiB in use at the peak (nvidia-smi).
All 8 requests finished with `stop`. Task accuracy 1.0 on the 8 prompts. There is no BASELINE for this model (it fits no single machine here), so `quality_pass` is null.
Background only (T1): load 521.7 s, of which 498.6 s is tensor transfer over Wi-Fi; decode 3.79 tok/s median; 7 RPC commands per step.
The bench marked the record as a flag-override data point (`-ts`), so it is not a row of the bench matrix table. Record: nocturne/bench/results/A1_wifi_qwen2.5-32b-q8_m5_c512ts3m_r1.json. Logs: nocturne/bench/results/logs/A1_wifi_qwen2.5-32b-q8_m5_c512ts3m_r1/ (gitignored).

TP on the same model and hosts (llama.cpp tensor mode, cell B1, `--split-mode tensor -fit off`), 2026-11-20, repo SHA 6fa0f1e. In session 5 `B1_wifi_qwen2.5-32b-q8_m5_c512prop_r1` loaded on the two Macs and failed with `oom_requester_compute`.
Memory policy note: the prediction was registered for the default policy, but Ohad raised the M5 GPU limit (`iogpu.wired_limit_mb` 0 to 20480) seconds before the server started. The server log says `MTL0 : Apple M5 (20480 MiB)`. So this row ran with the M5 limit at 20.0 GiB, Air and gtx unchanged. The M5 device buffers (16.45 GiB) are below the default limit (17.76 GiB) too; that it would also load under the default is an inference, not a measurement.

| model | ctx | partition | prompts | success | failure class | m5 GPU buffers GiB (limit, headroom) | air buffers GiB (budget, headroom) | gtx buffers GiB (free VRAM, headroom) | id |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-32b-q8 | 512 | TP `-ts 31,20,10` (m5, air, gtx) | eval_set, 8 prompts | 1/1 | - | 16.450 (20.00 raised, 3.55; default 17.76 would leave 1.31) | 10.670 (11.84, 1.17) | 5.424 (7.06, 1.64) | B1_wifi_qwen2.5-32b-q8_m5_c512ts3m_r1 |

llama.cpp created a Meta device for tensor parallelism from 3 devices (MTL0, RPC0 air, RPC1 gtx). First tensor mode run here with three devices, and the first with a CUDA device behind RPC. Outcome (a): every device holds its share.
Model shares: m5 16.204 GiB (the log line `Meta() model buffer size = 16592.90 MiB` is the largest share), air 10.454, gtx 5.227, plus 0.791 GiB on the M5 CPU (the record's m5 total 17.241 includes it). KV 69.25 MiB and compute 182.51 MiB on the Meta device.
Measured peaks: air rpc-server RSS 10.365 GB, gtx VRAM in use 6509 MiB (967 MiB before the run).
All 8 requests finished with `stop`. Task accuracy 1.0 on the 8 prompts. No BASELINE exists for this model, `quality_pass` null.
Background only (T1): load 584.9 s (520.6 s tensor transfer, 18.05 GB sent, cold), decode 0.198 tok/s median (PP on the same hosts: 3.79), time to first token 15.2 s, about 100.9 MB on the wire per token.
Record: nocturne/bench/results/B1_wifi_qwen2.5-32b-q8_m5_c512ts3m_r1.json. Not a bench matrix row (flag override `-ts`).

Run 2, a different memory policy: the M5 GPU limit raised to 20 GiB (`sudo sysctl iogpu.wired_limit_mb=20480`, set by Ohad, resets at reboot; the server log says `MTL0 : Apple M5 (20480 MiB)`). Air and gtx unchanged. Same hosts and cell A1, context 4096, 2026-11-20, repo SHA ffc2754. In session 5 every Q8 split at context 4096 on the two Macs failed.

| model | ctx | partition | prompts | success | failure class | m5 GPU buffers GiB (limit, headroom) | air buffers GiB (budget, headroom) | gtx buffers GiB (free VRAM, headroom) | id |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-32b-q8 | 4096 | PP `-ts 18,10,36` (air, gtx, m5), M5 limit 20 GiB | eval_set, 8 prompts | 1/1 | - | 18.389 (20.00, 1.61) | 9.647 (11.84, 2.19) | 5.173 (7.04, 1.87) | A1_wifi_qwen2.5-32b-q8_m5_c4096ts3mwl20_r1 |

Model buffers: MTL0 18083.44 MiB, RPC air 9388.45 MiB, RPC gtx 4941.29 MiB, CPU 788.91 MiB. KV 560, 304 and 160 MiB. Compute 186.0, 186.0 and 196.0 MiB. The record's m5 figure 19.183 includes 0.794 GiB on the CPU.
The M5 held 18.39 GiB on the GPU, 0.63 GiB above the default limit of 17.76 GiB. So this placement needs the raised limit.
All 8 requests finished with `stop`. Task accuracy 1.0. gtx VRAM in use at the peak 6236 MiB (986 MiB before the run). Air rpc-server RSS peak 9.68 GB.
Background only (T1): load 114.6 s with a warm worker cache (1.86 GB sent), decode 3.71 tok/s median.
After the three Q8 runs the M5 had 6.0 GB of swap in use with other applications open. Not investigated.
Record: nocturne/bench/results/A1_wifi_qwen2.5-32b-q8_m5_c4096ts3mwl20_r1.json. Not a bench matrix row (flag override `-ts`).

Limits of the three Q8 rows: one run each, 8 short prompts (32 generated tokens per run), no long context prompt, no repeat, no BASELINE to grade exact match against.



## Engine GGUF, part 1 (M5 only) (2026-11-21)

Engine B (`nocturne/engines/torch_tp`) now reads GGUF (kept quantized on the device) and qwen2, llama and qwen3. All runs on the M5 alone (MPS, torch 2.14.1), loopback placements, repo SHA 5f3f255 plus the commits listed in `experiments/engine_gguf/VERIFY.md`, llama.cpp 1e7bcf3da (pinned). Predictions: `experiments/engine_gguf/PREDICTIONS.md` (committed before the runs). Run folders: `experiments/engine_gguf/runs/`. Time per token is background (T1): the quantized path expands every matrix at every step (7B Q8_0 about 1.9 s per token, 1.5B Q8_0 about 0.41 s).

| run | placement | quant | file sha256 | tokens (eval prompts, 8; long prompt) | frames per step measured / predicted | loaded bytes vs planned weights | process footprint / planned footprint per rank |
|---|---|---|---|---|---|---|---|
| A1_P3_loopback_qwen2.5-1.5b-bf16_r1 | 1.5B TP3 loopback | bf16 safetensors | - | 8/8 vs recorded P3_loopback r1; long: identical | 346.0 / 346 | equal | 1.38, 1.21, 1.23 |
| A2_P1_loopback_qwen2.5-7b-bf16_r1 | 7B TP2 3:2 loopback | bf16 safetensors | - | 8/8 vs recorded P1_loopback r1; long: identical | 116.0 / 116 | equal | 1.09, 1.07 |
| B1_q8_1.5b_1rank_r1 | 1.5B, one rank | Q8_0 | 5926a692 | 8/8 vs bf16 R0; long: diverges at 54 | 0.0 / 0 | equal | 1.76 |
| B2_q8_7b_1rank_r1 | 7B, one rank | Q8_0 | 86257497 | 8/8 vs bf16 R0; long: diverges at 49 | 0.0 / 0 | equal | 1.17 |
| B4_q4km_7b_1rank_r1 | 7B, one rank | Q4_K_M | 65b8fcd9 (full 65b8fcd92af6b4fe...) | 8/8 vs bf16 R0; long: diverges at 5 | 0.0 / 0 | equal | 1.30 |
| C1_q8_7b_pp3_r1 | 7B PP 3 stages | Q8_0 | 86257497 | 8/8 vs one rank run B2; long: identical | 3.0 / 3 | equal | 1.28, 1.21, 1.27 |
| C2_q8_7b_tp3_r1 | 7B TP 3 ranks | Q8_0 | 86257497 | 8/8 vs one rank run B2; long: diverges at 162 | 346.0 / 346 | equal | 1.53, 1.49, 1.52 |
| C3_q8_7b_hybrid_r1 | 7B hybrid TP2 + 1 | Q8_0 | 86257497 | 8/8 vs one rank run B2; long: diverges at 49 | 61.0 / 61 | equal | 1.55, 1.51, 1.15 |

Engine against llama.cpp on the same file, eval prompts identical (long prompt first divergence): 1.5B Q8_0 8/8 (54), 7B Q8_0 8/8 (49), 7B Q4_K_M 8/8 (5).
Perplexity, 252 tokens of wikitext-2 test, engine against llama-perplexity: 7B Q8_0 10.869 against 10.939, 7B Q4_K_M 11.383 against 11.505.
Architectures against transformers `generate`: Llama 3.2 1B safetensors 8/8, Llama 3.2 1B Q8_0 8/8, Qwen3 0.6B safetensors 7/8, Qwen3 0.6B Q8_0 6/8.
Unit tests, mutation check (17 of 17 caught after two rounds), and the independent review: `experiments/engine_gguf/VERIFY.md`, `REVIEW.md`.


## Engine GGUF, part 2 (three machines) (2026-11-22)

Same three hosts as session 8: m5 (MPS, torch 2.14.1, coordinator), air (MPS, torch 2.15.0, `gguf` 0.19.0 added with uv), gtx (GTX 1070, CUDA, torch 2.14.1+cu126, WSL2). Home Wi-Fi. Repo SHA bbbfd94 plus the run commits (the Air's repo is the iCloud copy of the M5 folder). Engine B reading GGUF, one process per rank, loopback excluded: every rank on its own machine. llama.cpp 1e7bcf3da for the llama.cpp token comparison (references from part 1, run on the M5). Predictions and outcomes: `experiments/engine_gguf/PREDICTIONS.md`, "Part 2". Connectivity and the join reports: `experiments/engine_gguf/connectivity.md`. File sha256: Qwen2.5-7B Q8_0 862574978752413e, Q4_K_M 65b8fcd92af6b4fe, equal on the three hosts.
Criterion of every row: at least 7 of 8 eval prompts identical against the one rank run of the same file (part 1: B2 for Q8_0, B4 for Q4_K_M). Time per token is background (T1).

| run | placement | quant | identical vs one rank run (long prompt) | identical vs llama.cpp (long prompt) | frames per step (measured / predicted) | TP heads | loaded GB per rank (equal to plan) and memory | link before the run (TCP connect median, air / gtx) |
|---|---|---|---|---|---|---|---|---|
| R1_gguf_pp3_q8_7b_r1 | PP: m5 layers 0-10 and embedding, air 10-19, gtx 19-28 and head (gtx budget 6.0 GB) | Q8_0 | 8/8 (first divergence 103) | 8/8 (49) | 3 / 3 | - | m5 3.06 (footprint 4.17), air 2.23 (3.52), gtx 2.81 (peak allocated 3.12, VRAM free 4.25) | 9.6 ms, 7.4 ms |
| R2_gguf_tp3_q8_7b_r1 | TP: heads 14 (m5), 7 (air), 7 (gtx, budget 5.5 GB), mixed devices | Q8_0 | 8/8 (49) | 8/8 (72) | 346 / 346 | 14, 7, 7 | m5 4.05 (5.89), air 2.02 (3.64), gtx 2.02 (peak 2.37, free 5.07) | 9.8 ms, 7.8 ms |
| R3_gguf_hybrid_q8_7b_r1 | hybrid: TP pair m5 and air for layers 0-13 with the embedding, gtx stage for layers 14-27 and head (budget 6.0 GB) | Q8_0 | 8/8 (49) | 8/8 (72) | 61 / 61 | pair 14, 14 | m5 2.02 (3.62), air 2.02 (3.59), gtx 4.05 (peak 4.40, free 2.94) | 8.8 ms, 7.7 ms |
| R4b_gguf_tp3_q4km_override_r1 | TP with heads 14, 7, 7 | Q4_K_M | plan_rejected: "a head boundary at head 21 is column 2688 of o_proj, not a multiple of its block of 256 columns" | - | - | 14, 7, 7 | not loaded | - |
| R4a_gguf_pp3_q4km_7b_r1 | PP as R1 | Q4_K_M | 8/8 (5) | 8/8 (103) | 3 / 3 | - | m5 1.71 (3.58), air 1.23 (2.47), gtx 1.73 (peak 2.11, free 5.23) | 8.8 ms, 8.0 ms |
| R4c_gguf_tp3_q4km_7b_r1 | TP, planner chosen heads (shares 2, 1, 1) | Q4_K_M | 8/8 (44) | 8/8 (5) | 346 / 346 | 14, 8, 6 | m5 2.34 (3.64), air 1.18 (2.73), gtx 1.18 (peak 1.50, free 5.92) | 8.2 ms, 8.5 ms |

Loaded bytes equal planned weight bytes on every rank (ratio 1.0000). 0 reconnects. The Air link numbers are TCP connect medians (min about 7 ms, max about 105 ms, the idle link as in session 8).
R5 (32B Q8_0 over three machines) and R6 were not run: see below.

### Engine GGUF, part 2: 32B rungs R5 and R6 (2026-11-22 and 23)

Qwen2.5-32B-Instruct Q8_0 (34.8 GB, sha256 fc5103335689b33d), equal on the three hosts. Context 512. Same hosts and SHA as above. Reference: the llama.cpp row `A1_wifi_qwen2.5-32b-q8_m5_c512ts3m_r1` of session 8c (task accuracy 1.0). No one rank token reference exists for 32B. Memory policy per row: M5 `iogpu.wired_limit_mb` 0 is the macOS default (about 17.76 GiB of Metal working set); 20480 is the raised limit set with sudo for R5b and R6 (a separate policy, as in session 8c).

| run | placement | M5 GPU limit | outcome | task accuracy, answer text vs llama.cpp | frames per step (measured / predicted) | loaded GB per rank (equal to plan) | memory measured: MPS footprint peak / CUDA peak allocated | link (air / gtx) | time per token (background) |
|---|---|---|---|---|---|---|---|---|---|
| R5_gguf_pp3_q8_32b_c512_r1 | PP: m5 0-31 and embedding, air 31-53, gtx 53-64 and head | default | failed in the first prefill: Air `MPS command buffer execution failed: Insufficient Memory`, LinkLost | - | - | m5 16.89, air 11.40, gtx 6.53 | Air needed about 13.2 GB against about 12.1 GB of Metal working set (plan 11.94 GB plus the MPS gap) | 101.8 ms, 8.3 ms | - |
| R5b_gguf_pp3_q8_32b_c512_m5raised_r1 | PP: m5 0-34 and embedding, air 34-53, gtx 53-64 and head | 20480 MB | completed, 0 reconnects | 1.0, 8 of 8 identical text | 3 / 3 over 279 steps | m5 18.44, air 9.84, gtx 6.53 | m5 20.67 (plan 19.01), air 11.46 (plan 10.38), gtx 6.79 (plan 7.04, VRAM free 0.36) | 12.6 ms, 8.9 ms | about 45 s; M5 swap 9 to 10 GB |
| R6_gguf_hybrid_q8_32b_c512_m5raised_r1 | hybrid: TP pair m5 (heads 0-26, MLP rows 0-18176) and air (heads 26-40, rows 18176-27648) for layers 0-53 with the embedding, gtx 53-64 and head | 20480 MB | failed in the long prompt: gtx left the network at 00:06 (ssh "Operation timed out", no ping after), coordinator LinkLost at 00:36 | 8 eval prompts finished with the same token counts as R5b; their text is not in the record (the record keeps prompts only on success) | not recorded (predicted 217) | m5 18.63, air 9.73, gtx 6.53 | not recorded | 9.2 ms, 7.5 ms | about 50 s; M5 swap 8 GB |

R6 is not a result about the hybrid split: the 8 eval prompts ran (22:18 to 22:45) and the long prompt ran 80 minutes before gtx dropped. No retry tonight: gtx stays unreachable.

## Session 11, part 1: correction to the chart shown on 2026-12-01, and the new measurement (2026-12-02)

No experiment row in this part. It builds the measurement that part 2 uses (`docs/MEASUREMENT.md` sections 9 to 15). The loopback runs under `experiments/session11_measure/runs/` are function checks of the new flags on the M5. They are described in `experiments/session11_measure/VERIFY.md` and are not results about a split.

**Correction.** The chart `experiments/session10_cuda_pair/deck_2026-11-30/ov_efficiency.png` was shown to the supervisor on 2026-12-01. No row above is changed; this note says how to read that chart.

- What it was said to show: "the weights are sent again for every prompt" against "the weights are sent once".
- What it shows: the overlap options of session 10 part 3, off against on. The run ids are in `figs.py` of that folder, lines 46 to 48. One run on each side.

| panel row | options off | options on | what "on" was |
|---|---|---|---|
| PP, 4 pipeline processes on one GTX 1070 | `OVc3_gtx_pp4_off_l3_r1`, 12.33 tokens/s | `OVc3_gtx_pp4_s3_async_l3_r1`, 18.61 | 3 requests in flight, background sends |
| PP, 4 interleaved stages on the pair, Wi-Fi | `OVc_pair_il_off_r1`, 9.78 | `OVc_pair_il_s2_c16_async_r1`, 9.72 | 2 requests in flight, prefill in chunks of 16, background sends |
| TP of two on the pair, Wi-Fi | `OVc_pair_tp2_off_r1`, 1.84 | `OVc_pair_tp2_pair_async_r1`, 1.91 | 2 requests interleaved in the group, background sends |

- The weights are never sent per prompt. Every run ships them once, before the first request, and a rank that has the slices in its cache receives nothing. Tokens per second is taken over the requests, so shipping time is in neither bar.
- Shipping differed between the two sides by accident and is not in the chart: `OVc_pair_il_off_r1` and `OVc_pair_tp2_off_r1` hashed and sent slices (32 s and 69 s of shipping), the other four runs found everything cached (under 0.1 s).
- Each bar is a single run. By the change rule of `docs/MEASUREMENT.md` section 14, a difference needs two or more runs on each side with ranges that do not overlap. The two pair rows differ by under 5 percent in single runs on Wi-Fi: no claim either way. The one card row (12.33 against 18.61) agrees with the repeated rows of session 10 part 3, which stay as recorded.
- Part 2 (`experiments/session11_measure/02_EXPERIMENTS.md`) measures the two things apart, with repeats: shipping (cold cache against warm cache) and overlap (options off against on).

## Session 11: one measurement, three machines (part 2, 2026-12-02)

Work prompt: `experiments/session11_measure/02_EXPERIMENTS.md`. Checks and deviations: `experiments/session11_measure/VERIFY_part2.md`. Predictions with outcomes: `experiments/session11_measure/PREDICTIONS.md`. Reports: `experiments/session11_measure/reports/E1_shipping` to `E6_pp_vs_tp` (`compare.html`, `report.csv`).

- Hosts: the M5 (MPS, torch 2.14.1; operator, coordinator and a rank), the Air (MPS, torch 2.15.0), gtx (GTX 1070, CUDA, WSL2, torch 2.14.1+cu126). Home Wi-Fi.
- Engine: our torch engine at commit `1a1dec4`, engine hash `6c87d19856f07c15` on all three hosts, clean tree in every record. llama.cpp is not used in this session.
- Model: Qwen2.5 7B Instruct bf16 (15.23 GB of weights) for E2 to E6. Qwen2.5 1.5B Instruct bf16 for E1 (reason: `VERIFY_part2.md` section 3).
- Budgets: m5 7.0 GB, gtx 6.5 GB, air 6.0 GB. No host and no pair of hosts holds the 7B model. Placements: `experiments/session11_measure/placements/README.md`.
- Every run: `--timeline --link-probe --warmup 1 --workload experiments/session11_measure/workload_w1.json --ship-weights`. The workload is 8 eval prompts (up to 32 tokens) and 3 long prompts (96 tokens each), 320 counted tokens.
- Three repeats per config, run in three rounds (19:57 to 22:25, 48 runs, none failed, none left out). Run ids: `<config>_r1` to `_r3` under `experiments/session11_measure/runs/`.
- Tokens per second: the counted tokens over the wall time of all counted prompts, prefill included. With several requests in flight it is the system rate.
- A cell is the mean of three runs with the minimum and the maximum. "higher" and "lower" follow the change rule of `docs/MEASUREMENT.md` section 14: the ranges of the two configs do not overlap.
- Shares are percent of the inference window per device. "transfer + wait" is the transfer share and the sum of the two wait shares. The idle share is under 1 percent in every row.
- "thread time": the config sends in the background (`--async-send`). Its compute spans are the time of the compute thread, not device time (`docs/MEASUREMENT.md` section 3.1). The work prompt names the Macs; the same holds on CUDA. Those compute shares are not comparable with the other rows.
- Clock alignment inside a run: bound 3.6 to 4.0 ms in every run (the probe of the run's own links). The two kinds of wait are separable only where the report says so (`split_reliable` in `report.csv`).

### E1. Weight shipping, cold cache against warm cache (1.5B, pipeline m5 9 layers, gtx 10, air 9)

| metric | cold cache | warm cache | cold against warm |
|---|---|---|---|
| GB sent to gtx | 0.936 (0.936 to 0.936) | 0.000 (0.000 to 0.000) | higher |
| GB sent to the Air | 1.309 (1.309 to 1.309) | 0.000 (0.000 to 0.000) | higher |
| seconds to send to gtx | 91.2 (76.7 to 100.8) | 0.0 (0.0 to 0.0) | higher, +324961% |
| seconds to send to the Air | 45.1 (36.8 to 53.2) | 0.0 (0.0 to 0.0) | higher, +164995% |
| setup seconds (bring up, ship, load) | 99.6 (84.4 to 109.0) | 10.0 (9.5 to 10.4) | higher, +893% |
| tokens per second | 11.04 (10.09 to 12.13) | 10.48 (9.92 to 10.82) | no clear change |
| ms per decode step | 86.9 (78.3 to 95.4) | 91.6 (88.5 to 97.5) | no clear change |
| prefill ms per prompt token | 3.58 (3.42 to 3.79) | 3.55 (3.34 to 3.85) | no clear change |
| device seconds per token | 0.273 (0.247 to 0.297) | 0.287 (0.277 to 0.302) | no clear change |

- Was the model sent again? No. A warm run sends 0 bytes to both ranks. A cold run sends 2.245 GB once, before the first request (0.936 GB to gtx, 1.309 GB to the Air).
- No inference number changes between cold and warm under the change rule.
- Rates of the cold runs: the Air 24.6, 29.0 and 35.6 MB/s; gtx 9.7, 9.3 and 12.2 MB/s (both ranks receive at once from the M5).
- The link probe of the same runs (8 MiB, M5 to the rank): the Air 29.7, 22.8, 28.7 MB/s; gtx 19.0, 16.3, 20.1 MB/s. The Air received faster than its probe in two of three runs.
- Every cold run used its own folder under `~/.nocturne/cache_cold/` and removed it at the end.

### E2. Pipeline of three stages (P3: m5 layers 0 to 9, gtx 10 to 21, air 22 to 27), overlap options

Baseline `P3_off`. `P3_s2`: 2 requests in flight. `P3_s3`: 3 requests in flight. `P3_all`: 3 in flight, prefill in chunks of 16, background sends.

| config | runs | tokens per second | against the baseline | ms per decode step | compute share of the window, percent | transfer + wait, percent | device seconds per token |
|---|---|---|---|---|---|---|---|
| `P3_off` | 3 | 5.76 (5.36 to 6.01) | baseline | 162 (154 to 175) | m5 28, gtx 25, air 32 | m5 0 + 72, gtx 1 + 74, air 1 + 67 | 0.522 (0.500 to 0.560) |
| `P3_s2` | 3 | 8.90 (8.30 to 9.39) | higher, +55% | 164 (155 to 178) | m5 42, gtx 38, air 46 | m5 1 + 57, gtx 1 + 61, air 1 + 53 | 0.338 (0.320 to 0.362) |
| `P3_s3` | 3 | 15.14 (12.08 to 18.26) | higher, +163% | 182 (148 to 217) | m5 68, gtx 62, air 73 | m5 1 + 32, gtx 2 + 36, air 1 + 26 | 0.204 (0.164 to 0.248) |
| `P3_all` | 3 | 14.04 (13.32 to 14.46) | higher, +144% | 170 (161 to 184) | m5 69, gtx 42, air 6 (thread time) | m5 0 + 31, gtx 36 + 21, air 7 + 86 | 0.214 (0.207 to 0.225) |

- Three requests in flight give 2.6 times the tokens per second of the options off run. The compute share rises from 28, 25, 32 to 68, 62, 73 percent.
- Chunked prefill and background sends on top of that add nothing: `P3_all` against `P3_s3` is no clear change (ranges overlap), and its prefill costs 22.3 ms per prompt token against 11.4.
- `P3_s3` has the widest spread of the table (12.08 to 18.26). The round 2 run is the low one.

### E3. Pipeline of six interleaved stages (P6: the same layers per host, two stages each) against P3

Baseline `P3_off`.

| config | runs | tokens per second | against the baseline | ms per decode step | compute share of the window, percent | transfer + wait, percent | device seconds per token | bytes per decode step |
|---|---|---|---|---|---|---|---|---|
| `P3_off` | 3 | 5.76 (5.36 to 6.01) | baseline | 162 (154 to 175) | m5 28, gtx 25, air 32 | m5 0 + 72, gtx 1 + 74, air 1 + 67 | 0.522 (0.500 to 0.560) | 14,400 |
| `P3_s2` | 3 | 8.90 (8.30 to 9.39) | higher, +55% | 164 (155 to 178) | m5 42, gtx 38, air 46 | m5 1 + 57, gtx 1 + 61, air 1 + 53 | 0.338 (0.320 to 0.362) | 14,400 |
| `P3_s3` | 3 | 15.14 (12.08 to 18.26) | higher, +163% | 182 (148 to 217) | m5 68, gtx 62, air 73 | m5 1 + 32, gtx 2 + 36, air 1 + 26 | 0.204 (0.164 to 0.248) | 14,400 |
| `P3_all` | 3 | 14.04 (13.32 to 14.46) | higher, +144% | 170 (161 to 184) | m5 69, gtx 42, air 6 (thread time) | m5 0 + 31, gtx 36 + 21, air 7 + 86 | 0.214 (0.207 to 0.225) | 14,400 |
| `P6_off` | 3 | 4.46 (3.86 to 5.13) | lower, -23% | 212 (181 to 244) | m5 23, gtx 22, air 25 | m5 1 + 76, gtx 1 + 76, air 2 + 73 | 0.682 (0.585 to 0.778) | 35,976 |
| `P6_s2` | 3 | 6.63 (5.88 to 7.96) | no clear change | 234 (186 to 264) | m5 32, gtx 34, air 35 | m5 1 + 66, gtx 1 + 65, air 2 + 63 | 0.461 (0.377 to 0.510) | 35,976 |
| `P6_s3` | 3 | 10.37 (9.65 to 11.66) | higher, +80% | 272 (237 to 290) | m5 47, gtx 50, air 51 | m5 1 + 51, gtx 2 + 48, air 2 + 47 | 0.291 (0.257 to 0.311) | 35,976 |
| `P6_all` | 3 | 9.08 (8.36 to 10.01) | higher, +58% | 282 (246 to 307) | m5 48, gtx 27, air 30 (thread time) | m5 1 + 52, gtx 38 + 35, air 4 + 66 | 0.332 (0.300 to 0.359) | 35,976 |

- At every option set P6 is slower than P3, with ranges that do not overlap: off 4.46 against 5.76, 2 in flight 6.63 against 8.90, 3 in flight 10.37 against 15.14, all options 9.08 against 14.04.
- P6 sends 35,976 bytes per decode step over 5 hops, P3 14,400 over 2.
- Inside P6 the options help in the same order as inside P3.

### E4. One TP group over the three hosts (T3: shares 10, 11, 7 of 28 for m5, gtx, air)

Baseline `T3_off`. `T3_pair`: 2 requests in flight, interleaved in the group. `T3_pair_async`: the same with background sends.

| config | runs | tokens per second | against the baseline | ms per decode step | compute share of the window, percent | transfer + wait, percent | device seconds per token | bytes per decode step |
|---|---|---|---|---|---|---|---|---|
| `T3_off` | 3 | 0.63 (0.51 to 0.72) | baseline | 1,424 (1,244 to 1,773) | m5 15, gtx 20, air 12 | m5 7 + 78, gtx 6 + 74, air 7 + 80 | 4.859 (4.191 to 5.883) | 2,459,750 |
| `T3_pair` | 3 | 0.64 (0.58 to 0.72) | no clear change | 2,338 (2,154 to 2,555) | m5 15, gtx 19, air 11 | m5 7 + 78, gtx 7 + 74, air 7 + 82 | 4.692 (4.183 to 5.196) | 2,459,750 |
| `T3_pair_async` | 3 | 0.69 (0.68 to 0.70) | no clear change | 2,170 (2,108 to 2,213) | m5 5, gtx 6, air 3 (thread time) | m5 5 + 91, gtx 23 + 71, air 5 + 92 | 4.333 (4.259 to 4.424) | 2,459,750 |

- No option changes the tokens per second under the change rule. Two requests in lockstep make a step about 1.6 times longer and carry two tokens.
- A decode step moves 2.46 MB between the hosts, 171 times the bytes of P3.
- With the options off each device computes for 12 to 20 percent of the window. The rest is transfer and wait. The two waits are not separable on any device in `T3_off`.

### E5. Hybrid (H2: stage 0 on the m5, layers 0 to 9; stage 1 a TP group of air and gtx, layers 10 to 27)

Baseline `P3_off`. `H2_best` uses the option set of the fastest P3 config of round 1 (`--slots 3`).

| config | runs | tokens per second | against the baseline | ms per decode step | compute share of the window, percent | transfer + wait, percent | device seconds per token | bytes per decode step |
|---|---|---|---|---|---|---|---|---|
| `P3_off` | 3 | 5.76 (5.36 to 6.01) | baseline | 162 (154 to 175) | m5 28, gtx 25, air 32 | m5 0 + 72, gtx 1 + 74, air 1 + 67 | 0.522 (0.500 to 0.560) | 14,400 |
| `H2_off` | 3 | 2.36 (2.26 to 2.51) | lower, -59% | 381 (360 to 402) | m5 12, gtx 21, air 28 | m5 0 + 88, gtx 8 + 70, air 13 + 59 | 1.275 (1.197 to 1.330) | 532,240 |
| `H2_best` | 3 | 2.74 (2.70 to 2.76) | lower, -52% | 1,008 (986 to 1,038) | m5 14, gtx 27, air 33 | m5 0 + 86, gtx 10 + 63, air 15 + 53 | 1.094 (1.085 to 1.111) | 532,240 |
| `T3_off` | 3 | 0.63 (0.51 to 0.72) | lower, -89% | 1,424 (1,244 to 1,773) | m5 15, gtx 20, air 12 | m5 7 + 78, gtx 6 + 74, air 7 + 80 | 4.859 (4.191 to 5.883) | 2,459,750 |

- H2 is between P3 and T3 in tokens per second, step time, bytes per step and device seconds per token.
- The exception is the compute share of the M5: 12 percent, below both P3 (28) and T3 (15). It holds 10 layers and waits for the group.
- Three requests in flight raise H2 from 2.36 to 2.74 tokens per second (ranges do not overlap).

### E6. Best PP against best TP, and one machine

Best PP: `P3_s3` (highest mean tokens per second of the P3 and P6 configs; `P3_all` overlaps it, and `P3_s3` has the lower device seconds per token).
Best TP: `T3_pair_async` (the three T3 configs overlap in tokens per second; it has the lowest device seconds per token).
Baseline `S1_off`: the whole model on the M5, one request at a time, no budget.

| config | runs | tokens per second | against the baseline | ms per decode step | compute share of the window, percent | transfer + wait, percent | device seconds per token | compute seconds per token, all devices | efficiency against one machine |
|---|---|---|---|---|---|---|---|---|---|
| `S1_off` | 3 | 8.01 (7.98 to 8.04) | baseline | 122 (122 to 123) | m5 100 | m5 0 + 0 | 0.125 (0.124 to 0.125) | 0.125 (0.124 to 0.125) | 1.000 (0.996 to 1.004) |
| `P3_s3` | 3 | 15.14 (12.08 to 18.26) | higher, +89% | 182 (148 to 217) | m5 68, gtx 62, air 73 | m5 1 + 32, gtx 2 + 36, air 1 + 26 | 0.204 (0.164 to 0.248) | 0.135 (0.130 to 0.138) | 0.630 (0.503 to 0.760) |
| `T3_pair_async` | 3 | 0.69 (0.68 to 0.70) | lower, -91% | 2,170 (2,108 to 2,213) | m5 5, gtx 6, air 3 (thread time) | m5 5 + 91, gtx 23 + 71, air 5 + 92 | 4.333 (4.259 to 4.424) | 0.207 (0.195 to 0.220) | 0.029 (0.028 to 0.029) |
| `P3_off` | 3 | 5.76 (5.36 to 6.01) | lower, -28% | 162 (154 to 175) | m5 28, gtx 25, air 32 | m5 0 + 72, gtx 1 + 74, air 1 + 67 | 0.522 (0.500 to 0.560) | 0.147 (0.146 to 0.147) | 0.240 (0.223 to 0.250) |
| `T3_off` | 3 | 0.63 (0.51 to 0.72) | lower, -92% | 1,424 (1,244 to 1,773) | m5 15, gtx 20, air 12 | m5 7 + 78, gtx 6 + 74, air 7 + 80 | 4.859 (4.191 to 5.883) | 0.757 (0.689 to 0.894) | 0.026 (0.021 to 0.030) |

- Best PP gives 22 times the tokens per second of best TP, and 21 times fewer device seconds per token.
- Best PP is above the single machine in tokens per second (15.14 against 8.01). `S1_off` serves one request at a time; no single machine run with three requests in flight was in the table, so this is not a like for like comparison of the option.
- With the options off the pipeline is below the single machine (5.76 against 8.01), and it needs 4.2 times the device seconds per token.
- Efficiency against one machine (its compute seconds per token over this config's device seconds per token): 0.63 for best PP, 0.03 for best TP.
- Chart: `experiments/session11_measure/reports/E6_pp_vs_tp/E6_best_pp_best_tp.png`. It adds `T3_off` as a third panel, because its compute rows are device time.

### Correctness

Rules of session 10 part 3. "every token": the reference has the same numerics. Otherwise 7 of 8 eval prompts must be identical and the first divergence of the long prompts is reported.

| config | against the single machine run `S1_off_r1` | against a run of the same placement (options off, or round 1 of the same config) |
|---|---|---|
| `S1_off` | 8 of 8 eval prompts, long prompts differ from token 96 (`R0_qwen2.5-7b-bf16_mps_r3`) | every token, 8 of 8 prompts (`S1_off_r1`) |
| `E1_cold` | none | every token, 8 of 8 prompts (`A5_p3_15b_wifi_r1`) |
| `E1_warm` | none | every token, 8 of 8 prompts (`A5_p3_15b_wifi_r1`) |
| `P3_off` | 8 of 8 eval prompts, long prompts differ from token 38 (`S1_off_r1`) | every token, 8 of 8 prompts (`P3_off_r1`) |
| `P3_s2` | 8 of 8 eval prompts, long prompts differ from token 38 (`S1_off_r1`) | every token, 8 of 8 prompts (`P3_off_r1`) |
| `P3_s3` | 8 of 8 eval prompts, long prompts differ from token 38 (`S1_off_r1`) | every token, 8 of 8 prompts (`P3_off_r1`) |
| `P3_all` | 8 of 8 eval prompts, long prompts differ from token 29 (`S1_off_r1`) | 8 of 8 eval prompts, long prompts differ from token 29 (`P3_off_r1`) |
| `P6_off` | 8 of 8 eval prompts, long prompts differ from token 27 (`S1_off_r1`) | every token, 8 of 8 prompts (`P6_off_r1`) |
| `P6_s2` | 8 of 8 eval prompts, long prompts differ from token 27 (`S1_off_r1`) | every token, 8 of 8 prompts (`P6_off_r1`) |
| `P6_s3` | 8 of 8 eval prompts, long prompts differ from token 27 (`S1_off_r1`) | every token, 8 of 8 prompts (`P6_off_r1`) |
| `P6_all` | 8 of 8 eval prompts, long prompts differ from token 29 (`S1_off_r1`) | 8 of 8 eval prompts, long prompts differ from token 27 (`P6_off_r1`) |
| `T3_off` | 8 of 8 eval prompts, long prompts differ from token 2 (`S1_off_r1`) | every token, 8 of 8 prompts (`T3_off_r1`) |
| `T3_pair` | 8 of 8 eval prompts, long prompts differ from token 2 (`S1_off_r1`) | every token, 8 of 8 prompts (`T3_off_r1`) |
| `T3_pair_async` | 8 of 8 eval prompts, long prompts differ from token 2 (`S1_off_r1`) | every token, 8 of 8 prompts (`T3_off_r1`) |
| `H2_off` | 8 of 8 eval prompts, long prompts differ from token 2 (`S1_off_r1`) | every token, 8 of 8 prompts (`H2_off_r1`) |
| `H2_best` | 8 of 8 eval prompts, long prompts differ from token 2 (`S1_off_r1`) | every token, 8 of 8 prompts (`H2_off_r1`) |

- `S1_off_r1` was compared with the single machine run of session 6 (`R0_qwen2.5-7b-bf16_mps_r3`): 8 of 8 eval prompts identical.
- Every repeat of a config gives the tokens of its round 1 run. The largest first step logit difference against the single machine run is 0.5 (T3).

### Predictions against outcomes

| # | prediction (short) | outcome |
|---|---|---|
| 1 | E1: warm ships 0 bytes; the link probe bounds the ship rate from above; no clear change in inference | 0 bytes: holds. No clear change: holds. The bound: holds for gtx in 3 of 3 runs, fails for the Air in 2 of 3 (it received at 29.0 and 35.6 MB/s with a probe of 22.8 and 28.7). The whole rate against the best probe: 23.4 against 29.7, 22.3 against 22.8, 29.3 against 28.7 MB/s (fails in round 3 by 2 percent) |
| 2 | E2: `P3_off` compute share about a third; `P3_s3` raises it 2 to 3 times; tokens per second by about the same | Holds. 28, 25, 32 percent. Raised 2.3 to 2.5 times. Tokens per second 2.6 times |
| 3 | E3: P6 against P3, no clear change or a loss | Holds as a loss, at all four option sets |
| 4 | E4: `T3_off` compute under 20 percent; waits not separable; bytes about 100 times P3; interleave under 2 times; async helps gtx more | Compute 15, 20, 12 percent (gtx 19.6 mean, 20.4 in one run). Not separable: holds. Bytes: 171 times. Interleave: no rise at all. The async part cannot be decided: tokens per second show no clear change, and the compute shares of that config are thread time |
| 5 | E5: H2 between P3 and T3 on every number | Holds, except the compute share of the M5 (12 percent, below both) |
| 6 | E6: best PP above best TP in compute share and tokens per second; S1 above both | First two hold. The third fails for best PP: 15.14 against 8.01 for S1 (three requests in flight against one). It holds for the pipeline with the options off (5.76) |
| 7 | Best PP has fewer device seconds per token and a higher efficiency than best TP; both under 1 | Holds. 0.204 against 4.333 s. 0.63 against 0.03 |

The numbers added before round 1: `P3_off` 4 to 6 tokens per second (5.76, holds), `T3_off` 0.7 to 1.0 (0.63, below), `S1_off` 6 to 8 (8.01, at the edge), 2.46 MB per TP decode step (holds).

### Not result rows of this session

`A5_*` (phase A check runs, 1.5B), `TM_p3_7b_r1` (hung, ended by hand) and `TM_p3_7b_r2` (layer timing), `PS_*` (cache fill runs; `PS_h2_7b_r1` failed with a lost link). All are described in `VERIFY_part2.md`.
Link probe drift between rounds, as the work prompt asks: of 178 probes per round, 7 in round 2 and 4 in round 3 differ from round 1 by more than a factor of two (largest 5.4). `experiments/session11_measure/probe_drift.py` prints them.

## Session 11, X32: one 32B run on three machines, shipping time and compute time (2026-12-02)

Asked by Ohad after the matrix. Not part of E1 to E6. One run of each kind, so no mean and no change rule.

- Model: Qwen2.5-32B-Instruct Q4_K_M (19.85 GB, sha256 2e5f6daea180dbc5). The file is on the M5 only, so the two workers get their slices over the Wi-Fi.
- Placement `experiments/session11_measure/placements/X32_pp3_q4km_32b.yaml`: PP, m5 layers 0 to 25 and the embedding, gtx 26 to 43, air 44 to 63 and the head. Context 512.
- Memory policy: the default on every host (M5 `iogpu.wired_limit_mb` 0, no sudo). Planner: m5 8.65 GB, gtx 5.70 GB of a 6.5 GB budget, air 7.12 GB.
- Engine commit `8683de5`, engine hash `6c87d19856f07c15` on all three hosts. Coordinator on the M5.
- Workload `experiments/session11_measure/workload_x32.json`: 2 prompts of 8 fixed tokens each, one warm-up prompt of 2 tokens. Flags: `--timeline --link-probe --warmup 1 --network wifi --ship-weights`.

### Shipping (run `X32_cold_r1`)

Both worker caches held 0 bytes of this model before the run (`cache_bytes` 0 in the record). Both ranks receive at once from the M5.

| rank | bytes sent | seconds | MB/s | link probe of the same run, M5 to the rank (8 MiB) |
|---|---|---|---|---|
| gtx | 5.165 GB (1,356 chunks) | 499.5 | 10.3 | 19.8 MB/s |
| air | 6.580 GB (1,714 chunks) | 243.5 | 27.0 | 29.9 MB/s |
| both | 11.745 GB | 499.5 (the whole ship time) | 23.5 | |

- Before sending, the M5 hashed the 458 slices of the two ranks in 17.3 s.
- gtx received at about half its probe rate. It stayed near 10 MB/s also after the Air had finished. The cause was not measured.
- The run then hung in its warm-up request and was ended by hand (`ABORTED.txt` in its folder). The link between gtx and the M5 had been idle for the 500 s of shipping and was dead: the finding of `VERIFY_part2.md` section 3. No token was produced, so this run has no compute numbers.

### Compute (run `X32_warm_r1`, the same placement and workload, caches filled by the run above)

| what | value |
|---|---|
| bytes sent | 0 to both ranks (0.09 s) |
| setup, start to first counted request | 60.9 s: bring up and load 15.0 s (load per rank: m5 2.8 s, gtx 9.7 s, air 3.6 s), link probe 4.3 s, warm-up request 41.5 s |
| prefill, first token of a prompt | 20.2 s for 46 prompt tokens and 20.0 s for 41 (462 ms per prompt token) |
| decode step | 18.98 s (18.95 and 19.02 s in the two prompts, 14 steps) |
| compute per decode step | m5 7.62 s (26 layers), gtx 2.04 s (18 layers), air 9.25 s (20 layers and the head) |
| compute seconds per token, per device, over the window | m5 7.64, gtx 2.12, air 9.28; sum 19.04 |
| device seconds per token | 57.4 |
| tokens per second, prefill included | 0.052 (16 tokens in 305.9 s) |
| partition of the inference window, percent | m5: compute 39.9, wait for a peer 59.9. gtx: compute 11.1, wait for a peer 85.8, idle 3.1. air: compute 48.6, wait for a peer 51.2. Transfer and wait for data in flight: under 0.3 on every device |
| bytes per decode step | 20,544 |
| memory | m5 footprint 10.76 GB (plan 8.65). air footprint 8.48 GB (plan 7.12). gtx peak allocated 5.50 GB, VRAM free 1.73 GB. M5 swap in use 6.6 GB before the run and 6.5 GB after it |
| answers | "936" and "Paris", then filler up to 8 tokens |
| checks | frames per step 3 of 3, prefill frames 6 of 6, partition exact, every link matched, clock bound 3.96 ms |

What this says.

- Shipping the two shards of a 20 GB model took 8 minutes 20 seconds over this Wi-Fi, once. The second run sent nothing.
- A decode step takes 19 s, and nearly all of it is compute on the three devices in turn. The network is under 0.3 percent of the time.
- A decode step of one token costs about as much as the prefill of 41 to 46 tokens. So the step time hardly depends on the number of tokens.
- Per layer and step: m5 0.29 s, gtx 0.11 s, air 0.46 s. On the 7B bf16 model the same devices need 4.8, 3.0 and 6.5 ms per layer (`placements/README.md`). A 32B layer has about twice the parameters.
- The engine keeps the Q4_K_M blocks in memory and expands a tensor each time it is used (`nocturne/engines/torch_tp/quant.py`). How much of the 19 s that is was not measured.
- Against the earlier 32B row (`R5b_gguf_pp3_q8_32b_c512_m5raised_r1`, Q8_0, raised M5 limit, about 45 s per token with 9 to 10 GB of swap): this run needs no raised limit and adds no swap.

Not measured.

- A cold run that also computes. The cold run hung before its first token, so "first decode step of the cold run" does not exist.
- `--cold-cache` was not used. That option removes its folder at the end of the run, and the warm run would then ship again. Run 1 used the normal cache, which was empty for this model.
- Token correctness against a reference. No single machine run of 32B exists. Only the two answers above were read.
- Repeats. One run of each kind.
- Any overlap option, TP, or a second placement on 32B.

The 32B slices are still in the worker caches: 4.9 GB on gtx, 6.6 GB on the Air (12 GB free there). They are removed only when Ohad says so.

## Session 12, part 1: the partition planner, built and backtested (2026-12-03)

Host: the M5 (operator, MPS, torch 2.14.1). The Air and gtx were off, and the M5 was not on the home network. Our torch engine, repository at `1905edd` plus the session 12 work. No llama.cpp binary was used.
Full record: `experiments/session12_planner/BACKTEST.md`, `PREDICTIONS.md`, `VERIFY.md`. The model: `docs/PLANNER.md`.

### The backtest (no new runs of the 16 configs: predictions of the session 11 part 2 runs)

| what | result |
|---|---|
| gate, registered before the first prediction | rank order right for every pair with ranges that do not overlap, and median absolute error under 25 percent |
| outcome, the model as registered | **failed**: median error 32.2 percent, 2 of 108 pairs in the wrong order |
| error per family | one rank -14 percent. Pipeline of three stages +11 to +25. Six interleaved stages +32 to +77. Hybrid +33 to +42. TP group of three +42 to +204 |
| after the gate, with a fixed time per all-reduce in a TP rank (3.46 ms, fitted on session 10 only, post hoc) | median 19.2 percent, the same 2 pairs wrong. Hybrid -5 percent, TP +22 to +121 |
| the planner for the session 11 setup (7B bf16, budgets 7.0, 6.5, 6.0 GB, K = 3) | the pipeline m5 0-10, gtx 10-22, air 22-28. This is the hand made P3 (10, 12, 6 layers). Predicted 17.75 tokens per second, measured in session 11: 15.14 (12.08 to 18.26) |

### Measured today on the M5

| what | model, device | result |
|---|---|---|
| compute profile (`profile.py`, random weights, KV 256) | 7B bf16 shape, MPS | decode 4.18 ms per layer, fixed 0.40 ms per step, prefill 0.094 ms per layer and further token (64 tokens), head 10.6 ms, embedding 0.40 ms, contention 0.87 |
| compute profile, two runs 20 minutes apart | 1.5B bf16 shape, MPS | decode 1.02 and 0.87 ms per layer, fixed 0.63 and 0.80 ms per step, head 4.4 and 4.3 ms, contention 0.63 and 0.69 |
| run `AUTO_m5_15b_k2_r1` (`hybrid_run --auto`, one rank chosen, K = 2, workload W1, 11 requests, 320 tokens) | 1.5B bf16, MPS | 29.66 tokens per second, prefill included (predicted 29.09). Pooled decode step 56.6 ms (57.8). Mean time to the first token 92.7 ms (88.0). Compute per token 32.93 ms (33.96) |
| run `D_auto_Qwen2.5-1.5B-Instruct_single_1m_k2_20261203-083734` (from the dashboard page, one prompt, 15 tokens) | 1.5B bf16, MPS | a function check of the page, not an experiment row. Compute per token 33.2 ms (predicted 29.9 with the second profile) |

What this says.

- The planner reproduces the hand made placement of session 11 from the hand timing and the links.
- The cost model ranks the layout families of the 7B model in the measured order. Its absolute numbers are within about 25 percent only for pipelines of three stages and one rank.
- The compute profile of the M5 is closer to the measured one rank step than the hand timing (128.4 ms against 141.4, measured 122.2).

Not measured.

- Profiles of the Air and gtx, and any link profile between hosts. The link probe ran on loopback only.
- A run on more than one host that the planner planned. Part 2 (`experiments/session12_planner/02_VALIDATE.md`) does that.
- Repeats. One `--auto` run. The two 1.5B profiles differ by 15 percent per layer, with other apps open on the M5.

### After the Codex review (2026-12-03, same day, no new runs)

The rows above are the record at commit `6a11d2b` and are not changed. The review fixes (`experiments/session12_planner/VERIFY.md` section 9) changed the simulation, so the same backtest was made again at commit `1660a1b`. Nothing was fitted again.

| what | before | after |
|---|---|---|
| median error, the model as registered | 32.2 percent | 32.0 percent, gate still failed |
| median error with the fixed time per all-reduce (post hoc) | 19.2 percent | 19.0 percent |
| pairs in the wrong order | 2 of 108 | the same 2 of 108 |
| the planner for the session 11 setup | P3 (10, 12, 6 layers), 17.75 tokens per second predicted | the same choice, 17.68 predicted |

Files: `experiments/session12_planner/backtest_gate_review_table.md`, `backtest_review_table.md`, `plan_s11_k3/`.

## Session 12, part 2: the planner on three machines (2026-12-03, evening)

Work prompt: `experiments/session12_planner/02_VALIDATE.md`. Records: `experiments/session12_planner/PHASE_A.md`, `PHASE_B.md`, `PREDICTIONS.md` (gate and predictions registered at commit `3903aeb`, before round 1).
Hosts: M5 24 GB (MPS; operator, coordinator, requester), MacBook Air M3 16 GB (MPS), gtx (GTX 1070 8 GB, CUDA, WSL2). Home Wi-Fi, VPN off for the runs. Our torch engine, engine hash `9818fb551d0633ca` on the three hosts (engine files of commit `4bd2178`).
Models: Qwen2.5-7B-Instruct bf16, Qwen2.5-32B-Instruct Q4_K_M. Flags: `--timeline --link-probe --warmup 1 --network wifi`. Workload W1 (11 requests, 320 tokens) for 7B, `workload_x32.json` (2 prompts, 16 tokens) for 32B.
Run folders: `experiments/session12_planner/runs/`. Rates are system tokens per second of the whole workload, prefill included.

### Phase A: profiles, links, the idle link test, calibration

| what | host or link | value |
|---|---|---|
| compute profile, 7B bf16 shape, decode ms per layer, three profiles | m5, air, gtx | 4.34, 3.99, 4.17 / 5.37, 5.33, 5.11 / 2.92, 2.97, 2.88 |
| compute profile, 32B Q4_K_M shape, first kind of layer, ms per layer | m5, air, gtx | 295.8, 299.9, 303.6 / 424.1, 423.9, 424.0 / 117.0, 139.1, 104.8 (gtx spreads 29 percent, median used) |
| link profile, median of three, port 50078 (round trip ms, MB/s) | m5 to gtx, gtx to m5, m5 to air, air to m5, gtx to air, air to gtx | 6.0, 12.8 / 6.0, 14.7 / 10.0, 9.6 / 10.0, 6.1 / 6.2, 17.0 / 6.2, 6.3 |
| idle link test, 390 s idle (`idle_pair.sh`) | m5 with air, m5 with gtx | with keepalive all eight cases live. Without it one of four died: the link gtx opens to the M5 |
| cold run `A4_cold_c1`, the planner's choice for 7B at K = 3 | m5 0-10 / air 10-18 / gtx 18-28 | shipping 405 s, then computed, check passed, 10.15 tokens per second on its short workload |

Calibration runs (7B bf16, options off, four prompts of W1, one run each; the only runs the part 2 fit reads besides session 10 part 3):

| run | split | tokens per s | ms per decode step |
|---|---|---|---|
| `CAL_p3_off` | PP, m5 0-10 / gtx 10-22 / air 22-28 | 6.14 | 155.3 |
| `CAL_p6_off` | the same layers as six interleaved stages | 5.14 | 185.3 |
| `CAL_h2_off` | m5 stage, then TP(air + gtx) | 1.94 | 477.3 |
| `CAL_t3_off` | TP of three hosts | 0.765 | 1174.8 |
| `CAL_t3_s2` | the same, two slots, no pairs | 0.783 | 1119.0 |
| `CAL_t3_pair` | the same, two slots, `--tp-interleave 2` | 0.811 | 1236.1 |

### Phase B: the planner's layouts, three runs each

| config | split | K | predicted | measured mean (min to max) | error % |
|---|---|---|---|---|---|
| `C1_r1_k1`, the choice (budgets m5 7.0, gtx 6.5, air 6.0 GB) | PP, m5 0-11 / gtx 11-24 / air 24-28 | 1 | 5.91 | 5.73 (5.12 to 6.20) | +3 |
| `C1_r2_k1` | PP, m5 0-11 / air 11-18 / gtx 18-28 | 1 | 5.79 | 5.82 (5.45 to 6.13) | -1 |
| `C1_r3_k1` | hybrid, m5 0-11 / TP(air 10h + gtx 18h) 11-28 | 1 | 1.80 | 2.43 (2.39 to 2.46) | -26 |
| `C1_p3_k1`, the hand placement of session 11 | PP, m5 0-10 / gtx 10-22 / air 22-28 | 1 | none | 5.59 (5.39 to 5.88) | |
| `C1_r1_k3`, the choice | PP, m5 0-10 / air 10-18 / gtx 18-28 | 3 | 15.87 | 17.52 (15.18 to 18.75) | -9 |
| `C1_r2_k3`, the layers of the hand placement | PP, m5 0-10 / gtx 10-22 / air 22-28 | 3 | 15.78 | 14.42 (12.48 to 17.78) | +9 |
| `C1_r3_k3` | hybrid, TP(m5 12h + gtx 16h) 0-19 / air 19-28 | 3 | 2.11 | 2.79 (2.65 to 2.90) | -24 |
| `C2_a_k1`, the choice (budgets m5 11.0, gtx 6.5, air 6.0 GB) | PP, m5 0-18 / gtx 18-28 | 1 | 6.58 | 7.42 (7.36 to 7.46) | -11 |
| `C2_a_k3`, the choice | PP, m5 0-18 / gtx 18-28 | 3 | 10.00 | 12.94 (12.80 to 13.06) | -23 |
| `C3_a_k2`, the choice (budgets m5 7.0, gtx 4.0, air 6.0 GB; K asked 3, used 2) | hybrid, TP(m5 18h + gtx 10h) 0-19 / air 19-28 | 2 | 1.93 | 2.20 (2.01 to 2.38) | -12 |
| `C3_pp_k3`, comparison, needs 11.0 GB on the M5 | PP, m5 0-19 / air 19-28 | 3 | 9.41 | 12.37 (12.12 to 12.62) | -24 |
| `C4_a_k1`, the choice for 32B Q4_K_M, default budgets, one run | PP, m5 0-46 / gtx 46-64 | 1 | 0.065 | 0.060 | +8 |

32B run `C4_a_k1_r1`: shipping 6.03 GB to gtx took 342 s. Decode step 16.58 s (predicted 15.38 s). Compute per step: M5 14.25 s for 46 layers (planned 12.98 s), gtx 2.29 s for 18 layers (planned 2.40 s).

What this says.

- The registered gate failed on B1 and passed on B2. B1 fails only for C2 at K = 3: the rule "smallest group first" chooses two hosts (12.94) where three hosts give 17.52, a clear change. The planner predicted this itself. At K = 1 the two hosts are clearly faster (7.42 against 5.59 to 5.82).
- The planner's choice for the session 11 setup reaches the hand placement at K = 1 and K = 3. No clear change in either direction.
- Median error of the predicted rate: 11.3 percent over 11 configs. Three stage pipelines are within 9 percent. Two stage pipelines at K = 3 and hybrids are predicted 12 to 26 percent too slow.
- A TP stage is chosen only when memory forces it, with a group of two. It costs a factor of 5.6 against the pipeline that the memory limit forbids (2.20 against 12.37).

Not measured.

- The pc. It was not at home. No profile and no run of it.
- Repeats of the 32B run, and any 32B run with K above 1.
- A run made to test the idle gap reading of finding B-1 (`PHASE_B.md` section 3).
- The planner with its own link probe on these hosts. The probe port is outside the gtx firewall rule, so the links were measured separately and passed as a file.

## Session 13 part 1 (2026-12-04): a cpu rank on our torch engine, verified on the M5

Host: M5 (Apple M5, 10 cores of which 4 performance, 24 GB, macOS 25.6), AC power. torch 2.14.1, 4 torch threads (the default). Network: loopback, one machine. Prompt set: 8 evaluation prompts of 32 tokens and one long prompt of 256 (the set of the session 6 references), except the first table. Decode step: mean over 279 steps from the timeline. These are verification runs, one run each, on a machine with apps open: read the times as sizes, not as a benchmark. Records: `experiments/session13_igpu_cpu/runs/`, `VERIFY.md`. The new host (no discrete GPU) is not measured yet.

### The recorded MPS run before and after the change (1.5B Q8_0, hybrid of TP and PP, mps, 320 tokens)

| run | engine hash | tokens per second | against `B_hybrid_before_r1` |
|---|---|---|---|
| `B_hybrid_before_r1` | `9818fb55` | 2.263 | reference |
| `B_hybrid_before_r2` | `9818fb55` | 2.289 | every token, logit difference 0.0 |
| `B_hybrid_after_r1` | `ae72c266` | 2.332 | every token, logit difference 0.0 |
| `B_hybrid_after_r2` | `ae72c266` | 2.296 | every token, logit difference 0.0 |

### One rank on the cpu

| run | engine hash | model | device | compute dtype | residency | threads | ms per decode step | tokens per second (all prompts, prefill included) | tensor bytes | correctness |
|---|---|---|---|---|---|---|---|---|---|---|
| `C05_cpu_bf16_r2` | `1b1fc7e2` | 0.5B bf16 | cpu | bfloat16 | dense (safetensors) | 4 | 17.1 | 40.3 | 0.99 GB | every token against the cpu reference of session 6 |
| `C05_cpu_fp32_r2` | `1b1fc7e2` | 0.5B bf16 | cpu | float32 | dense | 4 | 29.7 | 31.6 | 1.98 GB | 8 of 8 |
| `C15_cpu_bf16_r1` | `1b1fc7e2` | 1.5B bf16 | cpu | bfloat16 | dense | 4 | 46.4 | 13.5 | 3.09 GB | every token against the cpu reference of session 6 |
| `C15_cpu_fp32_r2` | `1b1fc7e2` | 1.5B bf16 | cpu | float32 | dense | 4 | 86.8 | 10.7 | 6.17 GB | 8 of 8 |
| `G15_q8_mps_r1` | `1b1fc7e2` | 1.5B Q8_0 | mps | bfloat16 | chunked | n/a | 415 | 2.40 | 1.64 GB | 8 of 8 and the long prompt against the run of `engine_gguf` |
| `G15_q8_cpu_chunked_r1` | `1b1fc7e2` | 1.5B Q8_0 | cpu | bfloat16 | chunked | 4 | 411 | 2.26 | 1.64 GB | 8 of 8 against mps |
| `G15_q8_cpu_dense_r1` | `1b1fc7e2` | 1.5B Q8_0 | cpu | bfloat16 | dense | 4 | 45.4 | 13.5 | 3.09 GB | every token against the chunked run |
| `C15_cpu_bf16_r2` | `050d8dc9` | 1.5B bf16 | cpu | bfloat16 | dense | 4 | 46.8 | 12.4 | 3.09 GB | every token against the cpu reference and `C15_cpu_bf16_r1` |
| `C05_cpu_bf16_r3` | `050d8dc9` | 0.5B bf16 | cpu | bfloat16 | dense | 4 | 17.1 | 39.3 | 0.99 GB | every token against the cpu reference and `C05_cpu_bf16_r2` |
| `G15_q8_cpu_dense_r2` | `050d8dc9` | 1.5B Q8_0 | cpu | bfloat16 | dense | 4 | 45.2 | 13.2 | 3.09 GB | every token against `G15_q8_cpu_dense_r1` |

Per layer on the M5 cpu, 1.5B, decode: the layer bytes are 93.6 MB in bfloat16, the read bandwidth 82 GB/s (4 threads), so one pass over a layer takes at least 1.14 ms. The step of 46.4 ms holds 28 layers and the output head (467 MB, at least 5.7 ms). That leaves about 1.45 ms per layer, 1.3 times the bound.

### A pipeline of two ranks on the M5, 1.5B bf16, layers 0 to 13 and 14 to 27

| run | engine hash | stage 0 | stage 1 | ms per decode step | compute per step, stage 0 and stage 1 | frames and bytes per step | correctness |
|---|---|---|---|---|---|---|---|
| `PP15_mps_cpu_bf16_r1` | `1b1fc7e2` | mps | cpu bfloat16 | 42.1 | 15.9, 25.5 ms | 2, 3112 | 8 of 8 against the cpu and the mps reference |
| `PP15_mps_cpu_fp32_r2` | `1b1fc7e2` | mps | cpu float32 | 70.4 | 17.1, 52.5 ms | 2, 3112 | 8 of 8 |
| `PP15_cpu_mps_bf16_r2` | `1b1fc7e2` | cpu bfloat16 | mps | 41.3 | 21.0, 19.5 ms | 2, 3112 | 8 of 8 |
| `PP15_cpu_mps_fp32_r2` | `1b1fc7e2` | cpu float32 | mps | 57.7 | 37.2, 19.7 ms | 2, 3112 | 8 of 8 |
| `PP15_cpu_mps_bf16_r3` | `050d8dc9` | cpu bfloat16 | mps | 40.9 | not listed | 2, 3112 | every token against `PP15_cpu_mps_bf16_r2` |

The three `_r2` pipeline runs and `C15_cpu_fp32_r2` ran with `--ram-fraction 1.0 --os-reserve-gib 0.5` (recorded in their args), because the measured budget at the defaults rejected them on a machine with apps open. Rejected attempts are kept as `*_r1` with outcome `plan_rejected`.

### Divergence of a float32 rank (1.5B, hidden state after 14 layers, 8 prompts)

| compared | largest absolute difference | relative to the largest value | relative L2 |
|---|---|---|---|
| cpu float32 rounded to bf16 against cpu bfloat16 | 8.0 | 0.121 percent | 0.205 percent |
| cpu bfloat16 against mps bfloat16 | 0.5 | 0.008 percent | 0.051 percent |

Perplexity of 1.5B Q8_0 over 252 tokens: cpu bfloat16 12.871, cpu float32 12.864, mps bfloat16 12.850, mps float32 12.865; dense equals chunked in each.

### The final engine of session 13 part 1 (2026-12-04, after the review fixes)

Host, torch, threads, network and prompt sets as in the tables above. llama.cpp is not used by these runs. Engine hash `1605aa29`, commit `0f4a6e5`. One run each. Details: `experiments/session13_igpu_cpu/VERIFY.md` section 9.

| run | engine hash | model | placement | compute dtype of the cpu rank | residency | ms per decode step | tokens per second (all prompts, prefill included) | correctness |
|---|---|---|---|---|---|---|---|---|
| `B_hybrid_final_r1` | `1605aa29` | 1.5B Q8_0 | hybrid of TP and PP, 3 mps ranks (320 tokens) | n/a | chunked | 424.6 | 2.348 | every token against `B_hybrid_before_r1`, logit difference 0.0 |
| `C05_cpu_bf16_r4` | `1605aa29` | 0.5B bf16 | one cpu rank, 4 threads | bfloat16 | dense | 17.2 | 37.4 | every token against the cpu reference of session 6 |
| `C05_cpu_fp32_r3` | `1605aa29` | 0.5B bf16 | one cpu rank, 4 threads | float32 | dense | 27.8 | 34.3 | every token against `C05_cpu_fp32_r2` (logit difference 0.062, see VERIFY.md section 9); 8 of 8 against the cpu and the mps reference |
| `C15_cpu_bf16_r3` | `1605aa29` | 1.5B bf16 | one cpu rank, 4 threads | bfloat16 | dense | 45.8 | 13.1 | every token against the cpu reference of session 6 |
| `G15_q8_cpu_dense_r3` | `1605aa29` | 1.5B Q8_0 | one cpu rank, 4 threads | bfloat16 | dense (`--resident dense`) | 45.3 | 13.2 | every token against `G15_q8_cpu_dense_r2` and against the chunked run |
| `PP15_mps_cpu_bf16_r2` | `1605aa29` | 1.5B bf16 | pipeline, mps (layers 0 to 13) then cpu (14 to 27) | bfloat16 | dense | 45.0 (compute 16.6 and 27.7) | 16.5 | every token against `PP15_mps_cpu_bf16_r1`; 2 frames, 3112 bytes per step |
| `PP15_cpu_mps_fp32_r3` | `1605aa29` | 1.5B bf16 | pipeline, cpu (layers 0 to 13) then mps (14 to 27) | float32 | dense | 56.7 (compute 36.5 and 19.4) | 16.2 | every token against `PP15_cpu_mps_fp32_r2`; 2 frames, 3112 bytes per step |

The two pipeline runs ran with `--ram-fraction 1.0 --os-reserve-gib 0.5` (recorded in their args), as their references did.

## Session 13 part 1 (2026-12-06): the Surface, a host with no discrete GPU, measured alone (M1 to M4)

Host: `surface` (Microsoft Surface, Intel Core i5-8250U, 4 cores and 8 threads, AVX2 and FMA, no AVX-512; 7.9 GB of RAM in Windows 11; WSL2 Ubuntu with a 6 GB cap, 5.3 GiB free; Intel UHD Graphics 620, not used). AC power, Windows plan Balanced. torch 2.15.0+cpu, Python 3.14.4. Device `cpu`. Engine hash `1605aa29` (the Surface at commit `27c48e0`, the operator M5 at `48dba4c`; the engine files are equal). llama.cpp is not used. Memory bandwidth with 4 torch threads: read 18.6 to 19.3 GB/s, copy 6.7 to 6.9 GB/s. Wi-Fi `Ohad_5`, 5 GHz, 802.11ac. Predictions: `experiments/session13_igpu_cpu/PREDICTIONS.md` blocks B and C. Details: `experiments/session13_igpu_cpu/VERIFY.md` section 10.

### M1. The planner's compute benchmark per dtype and residency (`profile.bench`, 4 threads, one layer with a KV of 256 tokens; ms)

The bound is the bytes of one layer divided by the read bandwidth (19 GB/s). A 7B layer is 466 MB in bfloat16, 932 MB in float32 and 248 MB as Q8_0 blocks; a 1.5B layer is 93.6 MB, 187 MB and 49.7 MB. Raw: `records/m1_surface.jsonl` (36 rows), script `m1_profile.py`.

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

### M2. Threads (`torch.set_num_threads`, bfloat16; medians, ms). Raw: `records/m2_surface.jsonl`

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

The pick is 4 threads, the physical core count and the default of torch. On the 7B shape it is the fastest. On the 1.5B shape 3, 4 and 8 threads are inside the spread between repeats (4 threads gave 6.2 to 7.7 ms). One repeat with 8 threads gave 1.32 ms, under the bandwidth bound; it is kept in the raw file and is not a layer time.

### M3. The Surface alone: coordinator and one cpu rank on it, the M5 is only the operator over ssh

Prompt set of the session 6 references (8 evaluation prompts of 32 tokens, one long prompt of 256; 289 tokens generated). Budget measured at preflight: 5.35 GB free x 0.8 - 2 GiB = 2.13 GB. Every validity mark is valid. Script `m3_runs.sh`.

| run | model | compute dtype | residency | threads | ms per decode step | tokens per second (all prompts, prefill included) | plan for the host and anonymous RSS | correctness |
|---|---|---|---|---|---|---|---|---|
| `S05_surface_cpu_bf16_r1` | 0.5B bf16 | bfloat16 | dense | 4 | 70.5 | 9.22 | 1.28, 1.34 GB | 8 of 8 against the M5 cpu reference of session 6; the long prompt leaves at token 110; logit difference 1.06 |
| `S05_surface_cpu_bf16_r2` | 0.5B bf16 | bfloat16 | dense | 4 | 70.1 | 9.42 | 1.28, 1.34 GB | the same |
| `S05_surface_cpu_bf16_r3` | 0.5B bf16 | bfloat16 | dense | 4 | 70.3 | 9.33 | 1.28, 1.34 GB | the same |
| `S15_q4_surface_cpu_chunked_r1` | 1.5B Q4_K_M | bfloat16 | chunked | 4 | not run | not run | 2.43 GB against a budget of 2.13 GB | rejected by the plan |

0.5B is the largest model the host holds alone. The M5 cpu takes 17.1 ms per decode step on the same model, so the Surface is 4.1 times slower.

### M4. The link between the Surface and the M5 (`linkprofile.measure_pair`, 8 MiB each way, port 50078, the listener on each side in turn, 3 repeats)

| direction | MB/s, 6 probes sorted | median | round trip, median (smallest) |
|---|---|---|---|
| M5 to Surface | 13.6, 16.7, 20.0, 23.6, 23.6, 23.7 | 21.8 MB/s (174 Mbit/s) | 8.06 ms (5.81) |
| Surface to M5 | 12.8, 16.4, 18.5, 23.1, 23.1, 23.2 | 20.8 MB/s (166 Mbit/s) | 8.06 ms (5.81) |

The first repeat was the slowest in both directions. Raw: `records/m4_link_surface.json`.

### Step 6. What the planner does with the Surface (no run; 7B bf16, K = 1, workload W1)

Profiles: the cached ones of the M5, the Air and gtx (session 12, engine `9818fb55`): 4.17, 5.11 and 2.88 ms per layer of 7B. The Surface: 25.4 ms. Links of the Surface to the Air and to gtx are not measured and are taken as equal to its link to the M5. Script `step6_plan.py`, output `records/step6_plan.json`.

| case | budgets (GB) | the planner chooses | best layout that uses the Surface |
|---|---|---|---|
| default budgets | m5 16.7, air 10.6, gtx 7.2, surface 2.13 | the M5 alone, 7.81 tokens per second | M5 0 to 15, a TP group of Air and Surface on layer 15, gtx 16 to 28: 6.28 (rank 7) |
| the same, larger groups allowed | the same | M5 0 to 16, gtx 16 to 28: 8.09 | the same layout: 6.28, 22 percent under the choice |
| budgets of session 12 | m5 7.0, air 6.0, gtx 6.5, surface 2.13 | M5 0 to 11, gtx 11 to 24, Air 24 to 28: 7.15 | M5 0 to 11, Surface layer 11, Air 12 to 18, gtx 18 to 28: 5.17, 28 percent under the choice (rank 3) |


Decision for step 6 (Ohad, 2026-12-06): the Surface stays a slow cpu worker for part 2. A path with fewer bytes per weight is future work, with no ADR opened.

## 2026-12-09: session 14 part 0, function checks of the relay and the worker agent on loopback (not result rows)

Folder `experiments/session14_trust/runs/`, placements `experiments/session14_trust/placements/I0_*.yaml`. Host: the M5 alone (MMF4FWRG4R, mps), torch 2.14.1. Repo: between commits f225de7 and the commit of this block; every record names its git sha and is marked dirty, because the runs were made while the part was being built. Model Qwen2.5-1.5B-Instruct bf16 (safetensors), PP 2, layers 0 to 14 and 14 to 28, both ranks on the M5. Workload: `--subset 4 --tokens 32 --long 1 --fixed 128`, no warm-up, no timeline. Every link is a loopback link, so these numbers say what the relay's extra hop costs in the process, and nothing about a home network. The tracker ran on the same machine (`python -m nocturne.tracker --bind 127.0.0.1 --port 50181`).

| run | links | path of c1 and d0.1 | ms per decode step, 5 prompts | mean | tokens equal to I0_direct_r1 | bytes per step |
|---|---|---|---|---|---|---|
| I0_direct_r1 | no tracker (the engine of before) | | 34.72, 32.38, 32.85, 32.87, 33.75 | 33.3 | yes | 3112 |
| I0_direct_r2 | no tracker | | 35.16, 33.55, 32.62, 34.66, 34.12 | 34.0 | yes | 3112 |
| I0_ladder_r1 | `--tracker --paths lan,relay` | lan, lan | 35.38, 37.47, 37.19, 36.66, 35.07 | 36.4 | yes | 3112 |
| I0_ladder_r2 | `--tracker --paths lan,relay` | lan, lan | 33.81, 33.30, 33.59, 33.44, 35.40 | 33.9 | yes | 3112 |
| I0_relay_r1 | `--tracker --paths relay` | relay, relay | 38.79, 36.40, 34.12, 34.68, 35.18 | 35.8 | yes | 3112 |
| I0_relay_r2 | `--tracker --paths relay` | relay, relay | 38.52, 37.96, 35.14, 35.36, 40.06 | 37.4 | yes | 3112 |

Reading: the relayed runs are 2.9 ms per step above the direct runs in the mean of two runs each (36.6 against 33.7). Two runs of one configuration differ by up to 2.4 ms, so the size of the effect is not established. The link probe below predicts about 0.5 ms per step for two frames. The relay counted 2,809,428 bytes in each relayed run.

Link probe on loopback, 64 MiB each way, three probes each: direct (`linkprofile`) round trip 0.19 to 0.29 ms median, 754 to 783 MB/s out, 1122 to 1147 MB/s back. Through the relay (`netlinks --paths relay`): 0.43 to 0.54 ms, 486 to 504 MB/s out, 572 to 621 MB/s back. The relay is one Python process that copies bytes: on loopback it is the ceiling. On a home upload of a few MB/s it is not.

| run | what it checks | outcome |
|---|---|---|
| I0_guest_cold_r1 | The second rank on a host known only to the tracker (a worker agent on the M5 under the name `guest`), cold cache, `--timeline`. The rank was started by an order. 1.777 GB of weights went through the relay in 3.07 s. The run files came back through the tracker. The `lan` step failed after 3.01 s (macOS application firewall), then the relay | completed, tokens as expected, run card with the Paths section |
| I0_joined_r1 | The same with an agent installed by the one line join in a scratch home folder (torch 2.15.0 there, 2.14.1 on the coordinator). Join took 19 s. Shipping 3.65 s | completed, tokens equal to I0_guest_cold_r1. `--leave` then removed everything |

The old gate (a run without the new options on the engine of commit 580f79d and on the working tree): runs `G0_gate_580f79d_r1`, `G0_gate_newcode_r1`, `G0_gate_new_r1`, `--subset 4 --tokens 16 --long 1 --fixed 64`. Tokens equal, 2.0 frames and 3112 bytes per decode step in all three, 38 of 40 link counters equal. The two that differ (2 bytes) are JSON text of measured values in READY and METRICS_REPLY. Details: `experiments/session14_trust/VERIFY_INTERNET.md` section 3.

Function checks after Ohad's answers before section 3 (2026-12-09, M5, loopback, torch engine, working tree on commit `fecc502`, engine hash `e839b2e4d382`; qwen2.5-1.5b-bf16, PP 2, both ranks on mps; `--subset 4 --tokens 32 --long 1 --fixed 128 --timeline`). Not result rows: the test suite ran on the machine at the same time, so the times per step are not measurements. What they check is the moment each link took its final path and the line of the run card (`experiments/session14_trust/VERIFY_INTERNET.md` section 8.1).

| run | options | link paths | s on the relay before the move (c1, d0.1) | last link final before the first request, s | bytes through the relay (c1, d0.1) | tokens equal to the reference | frames, bytes per decode step |
|---|---|---|---|---|---|---|---|
| I0_final_r1 | `--tracker --paths lan,relay` | lan, lan | 0.0014, 0.0012 | 5.23 | 472, 471 | yes, 4 of 4 | 2.0, 3112 |
| I0_final_relay_r1 | `--tracker --paths relay` | relay, relay | stayed, stayed | 3.59 | 1,582,988, 1,226,742 | yes, 4 of 4 | 2.0, 3112 |

Function checks after the fixes for the Codex review of `a17024d` (2026-12-09, M5, loopback, torch engine, working tree on commit `a17024d`, engine hash `5759dbf49612`; qwen2.5-1.5b-bf16, PP 2, both ranks on mps). Not result rows. No router was asked. Record: `experiments/session14_trust/VERIFY_INTERNET.md` section 9.

| run | options | what it checks | outcome |
|---|---|---|---|
| G0_gate_review_r1 | no tracker, `--subset 4 --tokens 16 --long 1 --fixed 64` | The old gate against `G0_gate_new_r1` | completed; tokens equal (79), 2.0 frames and 3112 bytes per decode step, 36 of 40 link counters equal; the four that differ are the control link (the run id is 3 characters longer; READY and METRICS_REPLY text differ by 2 bytes) |
| I0_review_guest_r1 | `--tracker 127.0.0.1:50181 --paths lan,relay --cold-cache --timeline --subset 2 --tokens 16 --fixed 256` | The second rank on a host known only to the tracker, with the worker key and the code hash check | completed; 264 tokens, identical to the R0 reference; both links on the relay, final 5.68 s before the first request; 1.777 GB shipped through the relay; a poll for the guest's orders without its key got 403 |

## 2026-12-09: session 14 part 1, the cost of the recorder on the M5 loopback (a note, not result rows)

Asked by `experiments/session14_trust/01_BUILD.md` item B4, because the question will come: what does `--timeline` cost. Host: the M5 alone (MMF4FWRG4R, mps, 24 GB), loopback, torch 2.14.1, our torch engine, commit `ad69f78`, engine hash `93d6600e7a37`. Models: qwen2.5-1.5b-bf16 and qwen2.5-7b-bf16. Placements `experiments/session14_trust/placements/B4_*.yaml`: one rank; TP 2 (both ranks on mps); PP 2 (14 and 14 layers, both on mps). Workload `experiments/session11_measure/workload_w1.json` (11 prompts, 320 tokens), one warm-up prompt. Three runs without `--timeline` and three with it per cell, in turns. Runs `experiments/session14_trust/runs/B4_*` (36, all completed, tokens equal with the recorder on and off). Medians of three, tokens per second over all prompts with prefill.

| model | placement | without `--timeline` | with `--timeline` | difference | ms per decode token |
|---|---|---|---|---|---|
| 1.5B bf16 | one rank | 29.03 | 29.22 | +0.7% | -0.23 |
| 1.5B bf16 | TP 2 | 16.65 | 14.12 | -15.2% | +10.91 |
| 1.5B bf16 | PP 2 | 28.90 | 28.49 | -1.4% | +0.37 |
| 7B bf16 | one rank | 7.80 | 7.81 | +0.1% | -0.25 |
| 7B bf16 | TP 2 | 6.40 | 6.02 | -5.9% | +9.93 |
| 7B bf16 | PP 2 | 7.69 | 7.69 | 0.0% | -0.01 |

Reading. One rank and a pipeline: no cost that three runs can show (the spread inside a cell is 0.3 to 1.4 percent), except about 1 percent on the 1.5B pipeline. A TP group pays about 10 ms per decode token on both models, 0.17 to 0.19 ms per all-reduce: the wait for the device at the end of every compute span, the clock readings and the records. On loopback an all-reduce takes 1.1 to 1.75 ms, so the share is 6 to 15 percent. Between hosts it should be 1 to 2 percent; that half is not measured yet.

Not result rows: both ranks share one GPU, and the 7B runs swapped (swap in use 6.0 to 9.9 GB, applications open). The rates were steady all the same. One run (`B4_15b_single_tl_r1`) was stopped by the operator after ten seconds and made again. Details and every run: `experiments/session14_trust/VERIFY.md` section 12.

Also on loopback, the same day (`VERIFY.md` sections 15 and 18): the floor of the all-reduces of one token of 7B with no model, `arfloor --hidden 3584 --count 56 --repeats 50`: 2.91 ms over our transport (52 µs per exchange), 27.93 ms over `torch.distributed` with gloo. The old gate: `G1_gate_endcode_r1` against `G0_gate_580f79d_r1`, tokens equal (79), 2.0 frames and 3112 bytes per decode step, 58 of 60 link counters equal (2 bytes of text on the control link).

## 2026-12-12: session 14 part 1, notes after the Codex review of `8ff99de` (corrections and one function check, not result rows)

No row above is edited. These notes correct how two numbers of the block of 2026-12-09 (part 1) are to be read, and record the gate run after the review fixes. Host: the M5 alone (MMF4FWRG4R, mps, 24 GB), loopback, torch 2.14.1, our torch engine, the code of the review fixes on top of commit `8ff99de`, engine hash `1ef69edc03ea`. Record: `experiments/session14_trust/VERIFY.md` section 21 and the answers in `experiments/session14_trust/REVIEW_CODEX.md`.

1. The cost of the recorder (review finding M12). The 10.91 and 9.93 ms per decode token of a TP group of two are aggregate differences between runs with `--timeline` and runs without. Spread over the 57 all-reduces of a token they are about 0.19 and 0.17 ms per all-reduce for the whole change. The recorder changes the wait for the device, the clock readings and the span records together, and both ranks share one GPU. The runs give no cost of the device sync alone and do not show that the cost per all-reduce is a constant. No new run was made for this note.
2. The floor (review finding M10). A recorded decode step of qwen2.5-7b-bf16 in a group of two has 57 all-reduces (`B4_7b_tp2_tl_r1`), not the 56 the tool was run with. The number to carry is per exchange: 52 µs over our transport, so 2.96 ms for the 57 of a token. The recorded file `arfloor_m5_loopback.json` keeps its 56. The gloo row (27.93 ms for 56) is an all-reduce with its own add and algorithm, so it is not the same work. It shows only that a library collective is not faster than our exchange on this link. No new run was made for this note.
3. The old gate after the review fixes (a function check). Run `G2_gate_rvwcode_r1`: qwen2.5-1.5b-bf16, PP 2, both ranks on mps, `--subset 4 --tokens 16 --long 1 --fixed 64`, none of the new options. Against `G1_gate_endcode_r1`: tokens equal (79), 0 of 30 frame values differ, 74 decode steps, 2.0 frames and 3112 bytes per decode step, 0 of 60 link counters differ.

## Session 14 part 2 (2026-12-12, evening): profiles, the TP ladder, the planner from the registry, the hybrid, requests in flight

Protocol `experiments/session14_trust/02_VALIDATE.md`, steps V1 to V5. Predictions were committed before each step (`experiments/session14_trust/PREDICTIONS.md`). The full record, with every miss, is `experiments/session14_trust/VERIFY.md` sections 23 to 28.

Hosts: the M5 (MMF4FWRG4R, Apple M5, mps, 24 GB, torch 2.14.1), the Air (Apple M3, mps, 16 GB, torch 2.15.0), gtx (GTX 1070 8 GB, cuda, WSL2, torch 2.14.1+cu126), the Surface (i5-8250U, cpu, WSL2, torch 2.15.0+cpu, V1 only). One home LAN over Wi-Fi. Our torch engine, commit `07dcb00`, engine hash `1ef69edc03ea`, compute hash `dad1580611c2`, the same on the four hosts. Model qwen2.5-7b-bf16 (28 layers, 15.58 GB planned). Workload W1 (`experiments/session11_measure/workload_w1.json`: 11 requests, 636 prompt tokens, 320 generated tokens). Flags of every run: `--timeline --link-probe --warmup 1 --network wifi`, reference `experiments/session11_measure/runs/S1_off_r1`. Runs: `experiments/session14_trust/runs/`. Clocks against `time.apple.com` at the start: M5 +102 ms, Air +8 ms, gtx +124 ms, Surface +304 ms, none stepped. AWDL was up on both Macs the whole evening. Tokens per second are for the whole workload, prefill included.

### V1: profiles and floors

| host | 7B bf16 decode, ms per layer, tonight | session 12 | a slice of a layer at share 1, 0.5, 0.33, ms per layer (B6) |
|---|---|---|---|
| M5 | 4.243 | 4.173 | not measured tonight |
| Air | 5.298 | 5.325 | 6.68, 4.72, 3.30 (two repeats: 6.73, 4.13, 3.16 and 6.60, 4.26, 3.46) |
| gtx | 2.925 (median of four: 2.813 to 2.998) | 2.917 | 7.26, 2.73, 1.70 (three repeats at share 1: 3.83 to 4.24; noisy) |
| Surface | not in the series | | 28.70, 15.45, 12.99 |

A slice of half a layer costs 1.2 to 1.4 times half the layer on the Air and 1.1 times on the Surface. On gtx bf16 is not emulated slowly: decode per layer is 2.81 to 3.00 ms in bf16, 3.89 in float16, 4.75 in float32.

The floor of one all-reduce exchange of 7B with no model (`arfloor`, hidden 3584, 57 exchanges per token, our transport), ms per exchange: M5 to Air 7.5 to 18.6 (twelve measurements; two were 7.5 and 7.6, ten were 16.1 to 18.6), M5 to gtx 4.4 to 4.8 (7.6 once), Air to gtx 4.6 to 4.7 (7.9 once). Loopback on the M5: 0.052. The same exchange over `torch.distributed` with gloo was not obtained between hosts (it hangs between the two Macs; the tool takes one interface name for both sides, so a Mac to WSL pair cannot be tried).

### V3: the TP ladder

Three runs with the recorder per rung, in run order, and one without. All 20 runs completed and pass the token check (8 of 8 short prompts identical to the one rank reference).

| rung | config | tokens per second | without the recorder | decode step, ms | all-reduces per decode token | bytes per decode step | compute, sum over devices, s | compute on the critical path, s | one all-reduce, mean ms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | one rank on the M5 | 7.85, 7.90, 7.89 | 7.87 | 125, 124, 124 | 0 | 0 | 40.8, 40.5, 40.6 | 40.8, 40.5, 40.6 | |
| 1 | TP2 on the M5, loopback (two ranks share one GPU) | 6.03, 6.04, 6.02 | 6.44 | 162, 162, 162 | 57 | 819,932 | 83.7, 83.8, 84.0 | 42.7, 42.8, 42.9 | 2.7 |
| 3 | TP2 M5 and Air, shares 21 and 7 | 0.571, 0.673, 0.672 | 0.666 | 1676, 1426, 1436 | 57 | 819,932 | 201.3, 178.6, 180.2 | 148.5, 127.0, 128.2 | 24.4 to 28.7 |
| 5 | TP2 M5 and gtx, shares 17 and 11 | 1.773, 1.832, 1.071 | 1.137 | 505, 497, 847 | 57 | 819,932 | 113.4, 110.0, 159.9 | 76.4, 75.2, 99.7 | 8.5, 8.6, 14.4 |
| 6 | TP3 M5, gtx, Air, shares 10, 11, 7 | 0.533, 0.644, 0.586 | 0.628 | 1628, 1308, 1441 | 57 | 2,459,752 | 265.3, 218.4, 238.5 | 152.7, 116.9, 131.2 | 22.3 to 27.9 |

Not run: rung 2 (no cable), rung 4 (the pc was not there), one rank on gtx (7B bf16 does not fit in 8 GB), rung 3 with equal shares (the Air refused the slice: 5.6 GB of free disk, 7.6 GB needed; it ran with the shares of its cached slice). In rung 5 gtx slowed for about 12 minutes from 21:21 (the third run and the run without the recorder); the cause is not established.

Q1, is our TP right: the token check passes and the counts are the Megatron counts (57 all-reduces per token, two per layer and one for the output). Rung 1 over rung 0 is 0.77 with the recorder and 0.82 without. The comparison with gloo on a real link was not obtained. Q2, does mixing CUDA and MPS cost: no cost is seen; rung 5 has 8.5 ms per all-reduce against 24 to 29 in rung 3, and the link separates them (4.7 against 16 to 18 ms per exchange). Rung 4 is missing, so the comparison is with rung 3 only. Q3, why TP shows more compute than the pipeline: in rung 6 the sum over devices is 101.5 to 112.6 s above the critical path; a slice against its share is about 12.4 s, the recorder at most 3.2 s, bf16 on gtx 0, and what is left, 73.9 to 110.5 s, is compute that runs slower per layer on a device that waits between all-reduces. Q4, is TP network bound here: the floor of the link is 52 to 79 percent of the decode step in the undisturbed Wi-Fi runs. The simple model (compute on the path per step plus 57 times the floor of one exchange) is within 5 percent of the measured step in six of nine Wi-Fi runs and within 11 percent in eight.

### V2: the planner from the registry

Command of session 12: hosts `m5,air,gtx`, K 3, budgets m5 7.0, gtx 6.5, air 6.0 GB. Every plan that planned chose the same placement: PP `m5 0-10, air 10-18, gtx 18-28`, predicted 19.15 to 19.31 tokens per second.

| | result |
|---|---|
| plan from the registry, wall time | 6 to 13 s; 30 s once, when it measured gtx (which had only joined) |
| `--fresh` | failed twice (after 70 and 178 s): the link probe uses port 50068 and gtx opens 50070 to 50079 only. With the links from a file it takes 5 to 9 s and measures nothing; with `--reprofile` too, 66 s |
| registry requests refused | 5 of 11 ended with "no group holds the model": the light probe of a host at request time has a limit of 4.0 s; on gtx it takes 3.5 to 4.2 s (WSL), on the Air it failed twice |
| `hybrid_run --auto`, five runs of the choice | 15.51, 13.91, 13.97, 18.60, 17.94 tokens per second against 19.31 (19.02 after `--reprofile`); error +24.5, +38.8, +38.2, +3.8, +6.0 percent |
| request to "ranks ready" | 25 to 28 s, or 101 to 110 s when the Air's first preflight answer came 55 s late (cause not established); 83 s with `--reprofile` |
| the estimate path (the Air's profile removed from a copy of the registry) | the Air's decode is estimated 39.4 percent low (3.19 against 5.27 ms per layer), marked low confidence; the cuts move to `m5 0-7, air 7-18, gtx 18-28` |

### V4: the hybrid with the TP group on the best link

`m5 0-11, TP(air 10 heads + gtx 18 heads) 11-28`, the planner's best hybrid. 34 all-reduces and 503,472 bytes per decode step. All six runs pass the token check.

| K | tokens per second | planner `R(K)` for this row | the pipeline of three at the same K (V5) |
|---|---|---|---|
| 1 | 2.30, 1.94, 2.05 | 2.36 to 2.38 | 5.85, 5.90 |
| 2 | 2.61, 2.74, 2.74 | 2.74 to 2.75 | 8.99, 7.03 |

The floor of 34 exchanges between the Air and gtx is 157 to 161 ms, 34 to 42 percent of the step at K 1. The planner lists the hybrid third and does not choose it ("a pipeline fits on these hosts, so no TP group is needed"). No fast domain exists in this setting: the best link costs about 90 times loopback per exchange.

### V5: requests in flight on the chosen pipeline

PP `m5 0-10, air 10-18, gtx 18-28`, the same layout at every K. All 13 completed runs pass the token check. Chart: `experiments/session14_trust/v5/k_curve.png`.

| K | tokens per second | planner `R(K)` | planner, simulated workload rate |
|---|---|---|---|
| 1 | 5.85, 5.90 | 7.18 | 6.83 |
| 2 | 8.99, 7.03 | 14.36 | 10.52 |
| 3 | 14.63, 15.19, 14.59 (and the five V2 runs above) | 21.54 | 19.02 |
| 4 | 19.65, 17.28 | 22.95 | 19.97 |
| 5 | 18.97, 15.99 | 22.95 | 20.12 |
| 6 | 16.69, 15.25, with the budget of gtx at 6.6 GB; at 6.5 GB the run is refused (6.528 GB planned) | 22.95 | 20.41 |

The rate rises to K 3 or 4 and not after. The model says the same: from K 4 the compute of the M5 (44 ms per token) is the limit. The step from K 3 to K 4 is inside the spread between runs at K 3 (13.9 to 18.6 over eight runs). The planner is 8 to 31 percent above the median of the runs at every K.

## 2026-12-19: session 14 part 5, part A, a function check of the away layout on the home LAN (not a result row)

Folder `experiments/session14_trust/runs/`, placement `experiments/session14_trust/placements/AW_pp2_15b_m5_air.yaml`. Hosts: the M5 (MMF4FWRG4R, mps, torch 2.14.1; operator and coordinator) and the Air (mps, torch 2.14.1 in the venv of the join; tracker and worker agent), home Wi-Fi. Working tree on commit `692f816` with the changes of the part: engine hash `1ef69edc03ea`, networking hash `80afab2f2052`. Model qwen2.5-1.5b-bf16, PP 2: M5 layers 0 to 14, Air 14 to 28. Workload W1, `--warmup 1 --link-probe --timeline --paths relay --network wifi`. The record is `experiments/session14_trust/VERIFY_INTERNET.md` section 10.

| run | tracker | operator | path of both links | shipped bytes | tokens | workload tok/s | identity |
|---|---|---|---|---|---|---|---|
| AW_lan_pp2_15b_relay_r1 | the Air, `--operator-key` | the M5, with the key | relay, tracker on the Air | 0 (1.777 GB from the Air's cache) | 320 | 11.29 | 8 of 8 |

One run. It shows that the layout of ADR-011 works on one LAN. It is not a rate between homes.

## 2026-12-19: session 14 part 5, runs between two homes (the Air at Ohad's home is the tracker, the M5 at Lior's home is the requester)

Folder `experiments/session14_trust/runs/`, placements in `experiments/session14_trust/placements/` (`AW_pp2_15b_m5_air.yaml`, `AW_pp2_7b_m5_air.yaml`, `V3_r3_tp2_m5_air.yaml`, `AW_pp3_7b_m5_air_lior.yaml`). Date 2026-12-19, 09:56 to 10:25. Our torch engine, no llama.cpp. Engine hash `1ef69edc03ea`, compute hash `dad1580611c2`, networking hash `80afab2f2052`, equal on the three hosts. Commits `7d1e324` to `d841928` (between them only predictions, notes and one placement changed; no code).

Hosts: the M5 (MMF4FWRG4R, mps, torch 2.14.1) at Lior's home on Wi-Fi, operator, coordinator and first stage, **on battery in every run** (79 to 73 percent). The Air (Apple M3, mps, torch 2.14.1) at Ohad's home on Wi-Fi and on power, tracker and worker agent. `lior` (NVIDIA RTX 2000 Ada laptop GPU, 8.6 GB, cuda, WSL2, torch 2.14.1+cu130) at Lior's home, worker agent, joined with the one line at about 10:07, on power in its runs. Models qwen2.5-1.5b-bf16 and qwen2.5-7b-bf16. Workload W1, `--warmup 1 --link-probe --timeline --network internet`. No VPN and no ssh between the homes. One port of Ohad's router goes to the tracker, by hand. The record is `experiments/session14_trust/VERIFY_INTERNET.md` section 11; the predictions are `PREDICTIONS.md` block I.

Splits: 1.5B PP 2 is M5 layers 0 to 14, Air 14 to 28. 7B PP 2 is M5 0 to 20, Air 20 to 28. 7B TP 2 is one group, shares 21 (M5) and 7 (Air) of 28. 7B PP 3 is M5 0 to 10, Air 10 to 18, lior 18 to 28, three requests in flight.

| run | split, K | path per pair (control link, data link) | round trip per pair, ms | shipped | tokens | workload tok/s | decode step, ms | compute per step, ms | identity |
|---|---|---|---|---|---|---|---|---|---|
| AW_net_pp2_15b_relay_r1 | PP2, 1 | m5 - air: relay (on the Air) | m5 - air 14.1 | 0.000 GB | 320 | 12.68 | 75.8 | m5 22.5, air 37.8 | 8 of 8 |
| AW_net_pp2_15b_relay_r2 | PP2, 1 | m5 - air: relay (on the Air) | m5 - air 13.8 | 0.000 GB | 320 | 11.97 | 80.5 | m5 28.7, air 37.4 | 8 of 8 |
| AW_net_pp2_15b_relay_r3 | PP2, 1 | m5 - air: relay (on the Air) | m5 - air 14.0 | 0.000 GB | 320 | 13.03 | 73.8 | m5 21.9, air 37.5 | 8 of 8 |
| AW_net_pp2_15b_ladder_r1 | PP2, 1 | m5 - air: relay (on the Air) | m5 - air 14.2 | 0.000 GB | 320 | 12.39 | 77.4 | m5 24.4, air 37.1 | 8 of 8 |
| AW_net_pp2_15b_ladder_r2 | PP2, 1 | m5 - air: relay (on the Air) | m5 - air 14.1 | 0.000 GB | 320 | 12.26 | 78.3 | m5 25.9, air 37.7 | 8 of 8 |
| AW_net_pp2_15b_ladder_r3 | PP2, 1 | m5 - air: relay (on the Air) | m5 - air 14.0 | 0.000 GB | 320 | 13.01 | 73.8 | m5 22.0, air 37.8 | 8 of 8 |
| AW_net_pp2_15b_ladder_upnp_r1 | PP2, 1 | m5 - air: reverse, mapped | m5 - air 13.2 | 0.000 GB | 320 | 12.62 | 75.9 | m5 23.0, air 37.7 | 8 of 8 |
| AW_net_pp2_15b_ladder_upnp_r2 | PP2, 1 | m5 - air: reverse, mapped | m5 - air 14.1 | 0.000 GB | 320 | 12.61 | 76.3 | m5 22.8, air 37.9 | 8 of 8 |
| AW_net_pp2_15b_ladder_upnp_r3 | PP2, 1 | m5 - air: reverse, mapped | m5 - air 12.3 | 0.000 GB | 320 | 12.82 | 74.9 | m5 22.5, air 38.0 | 8 of 8 |
| AW_net_pp2_7b_ladder_r1 | PP2, 1 | m5 - air: reverse, mapped | m5 - air 17.6 | 0.000 GB | 320 | 5.37 | 177.8 | m5 91.6, air 67.7 | 8 of 8 |
| AW_net_pp2_7b_ladder_r2 | PP2, 1 | m5 - air: reverse, mapped | m5 - air 14.0 | 0.000 GB | 320 | 5.40 | 179.1 | m5 94.5, air 67.7 | 8 of 8 |
| AW_net_pp2_7b_ladder_r3 | PP2, 1 | m5 - air: reverse, mapped | m5 - air 12.1 | 0.000 GB | 320 | 5.35 | 180.8 | m5 95.0, air 68.1 | 8 of 8 |
| AW_net_tp2_7b_r1 | TP2, 1 | m5 - air: reverse, mapped | m5 - air 14.0 | 0.000 GB | 320 | 1.14 | 795.9 | m5 252.3, air 169.9 | 8 of 8 |
| AW_net_pp3_7b_k3_r1 | PP3, 3 | m5 - air: reverse, mapped; m5 - lior: lan, none; air - lior: none, relay (on the Air) | m5 - lior 5.1; m5 - air 14.1; air - lior 12.0 | 5.751 GB | 320 | 18.61 |  | m5 40.7, air 45.5, lior 31.9 | 8 of 8 |
| AW_net_pp3_7b_k3_r2 | PP3, 3 | m5 - air: reverse, mapped; m5 - lior: lan, none; air - lior: none, relay (on the Air) | m5 - lior 5.2; m5 - air 14.0; air - lior 12.0 | 0.000 GB | 320 | 19.10 |  | m5 40.5, air 44.8, lior 30.8 | 8 of 8 |
| AW_net_pp3_7b_k3_r3 | PP3, 3 | m5 - air: reverse, mapped; m5 - lior: lan, none; air - lior: none, relay (on the Air) | m5 - lior 5.3; m5 - air 13.4; air - lior 12.6 | 0.000 GB | 320 | 18.21 |  | m5 44.7, air 46.6, lior 30.9 | 8 of 8 |

How to read the path column. A pair has a control link and, where two stages follow each other, a data link. `relay (on the Air)`: through the tracker, which runs on the Air, so the bytes cross the internet once. `mapped`: the Air dials a port that Lior's router mapped to the M5 by UPnP. `reverse`: the M5 dials out and the link is used the other way. `lan`: inside Lior's home. `none`: the pair has no link of that kind. The round trip is the median of the run's own probe on the data link.

Mean per step: 1.5B relay only 12.56; 1.5B ladder without UPnP on the M5 12.55; 1.5B ladder with UPnP 12.68; 7B PP 2 5.37; 7B TP 2 1.14 (one run); 7B PP 3 at K 3 18.64.

Notes, each needed to read the rows.
- **The M5 ran on battery.** The rates are what the M5 gives on battery. No row was repeated on power.
- `AW_net_pp2_15b_ladder_r1` to `r3` asked for the full ladder, but the engine Python of the M5 had no `miniupnpc` module, so Lior's router was asked by NAT-PMP only and both links stayed on the relay. The module was installed at 10:03 and the three runs were repeated as `ladder_upnp`.
- `AW_net_pp2_7b_ladder_r1` overlapped the join of `lior` (a torch download on the same line). Its probe read 17.6 ms. Its rate is the same as the other two.
- `AW_net_pp3_7b_k3_*`: the placement is by hand, not a planner's choice of today (the planner left `lior` out, VERIFY_INTERNET.md 11.5). `r1` shipped 5.751 GB to `lior` over Lior's LAN in 189 s before its first token; `r2` and `r3` shipped nothing.
- Lior's router: 10 runs with a mapping (port 50070 to the M5), table empty before and after each, cleanup verdict clean in all 10. Ohad's router and WSL2 on `lior` gave no mapping.
- The raw `record.json` and `job.json` of these 16 runs hold the public addresses of the two homes and are not in the repository. Copies of the records with the addresses replaced by names are in `experiments/session14_trust/away/records/`, with the sha256 of each raw file.

Not a result: the comparison with the home runs. They used another day, the M5 on power, and for PP 3 another third host (gtx).

## 2026-12-19: session 14 part 6, the TP question at Lior's home (`06_TP_CLOSE.md`): a wait between pieces, the floor, TP2 against one machine

Date 2026-12-19, 11:27 to 12:55, at Lior's home. Our torch engine, no llama.cpp. Engine hash `1ef69edc03ea`, compute hash `dad1580611c2`, networking hash `80afab2f2052`; no hashed file changed. Commits `9cebebd` to `8dfa42e` (tools under `experiments/session14_trust/tp_close/`, placements, predictions, records; no engine code). Predictions: `PREDICTIONS.md` block T, committed before each step. The record: `VERIFY.md` section 29. The Air was not used.

Hosts: the M5 (MMF4FWRG4R, Apple M5 GPU, mps, torch 2.14.1), on power in every run. `lior` (Lior's laptop, NVIDIA RTX 2000 Ada laptop GPU, 8188 MiB, cuda, WSL2 mirrored, torch 2.14.1+cu130), on power in every series and run. `lior2` (a second laptop, NVIDIA GeForce RTX 2050, 4.3 GB, cuda, WSL2 in NAT mode, torch 2.14.1+cu130), on power, S1 only. All three are Wi-Fi stations of one access point. No wired link.

### S1: a wait between two pieces on one device, no network

Tool `tp_close/t1_gap.py`: one slice of one layer at share 0.5 through the engine's layer code, 500 pieces per gap, the first 20 dropped. Raw files and GPU clocks: `tp_close/s1/`. The table per device and gap: `tp_close/S1_wait.md`. Factor of the median piece against back to back, the host asleep during the wait (`block`):

| device | slice | back to back, ms | 1 ms | 5 ms | 10 ms | 20 ms | 20 ms, host spinning | 20 ms, tiny kernels during the wait | GPU clock back to back, MHz | GPU clock at 20 ms, MHz |
|---|---|---|---|---|---|---|---|---|---|---|
| M5 | 7B | 1.30 | 2.88 | 3.07 | 3.18 | 3.31 | 2.27 | 1.03 | 1620 | 338 |
| M5 | 1.5B | 0.47 | 3.11 | 4.54 | 4.73 | 4.95 | 2.38 | 1.13 | not sampled | not sampled |
| lior | 7B | 1.1 | 1.10 | 1.47 | 2.13 | 4.47 | 4.02 | 1.28 | 1900 to 2100 | 210 to 255 |
| lior | 1.5B | 0.6 to 0.8 | 1.1 | 1.29 | 2.85 | 4.95 | 6.99 | 3.14 | 1455 | 210 to 255 |
| lior2 | 7B | 2.39 | 1.04 | 1.18 | 1.53 | 1.79 | 1.54 | 1.14 | 1717 | 210 |
| lior2 | 1.5B | 0.72 | 1.27 | 2.00 | 6.03 | 4.84 | 4.10 | 3.45 | 1155 to 1380 | 210 |
| lior, GPU clock locked at 2100 MHz | 7B | 1.09 | 1.01 | 1.30 | 1.42 | 1.60 | 1.41 | not run | 2100 | 2100 |
| lior, GPU clock locked at 2100 MHz | 1.5B | 0.53 | 1.19 | 1.66 | 2.38 | 2.67 | 2.93 | not run | 2100 | 2100 |

The M5's clocks are from a second series beside `sudo powermetrics` (`tp_close/s1/m5_pm/`), a sample every 28 ms. The locked series on `lior` is from the tool's printed lines; its files stayed on `lior` when the Wi-Fi fell.

### S2: the floor of the all-reduces, `arfloor`, 57 exchanges per round, 50 rounds, our transport, Wi-Fi

| pair | hidden | time | per exchange, ms | a round: median (10th to 90th percentile), ms | file |
|---|---|---|---|---|---|
| M5 and lior | 3584 | 11:51:03 | 5.02 | 286 (262 to 460) | printed only (the file name was used again) |
| M5 and lior | 1536 | 11:51:24 | 4.34 | 247 (230 to 294) | `tp_close/s2/arfloor_m5_lior_h1536_t1.json` |
| M5 and lior | 3584 | 11:51:42 | 5.16 | 294 (266 to 440) | `tp_close/s2/arfloor_m5_lior_h3584_t1.json` |
| M5 and lior | 1536 | 12:02:53 | 4.15 | 236 (227 to 259) | `tp_close/s3/arfloor_m5_lior_h1536_before_tp2_15b.json` |
| M5 and lior | 3584 | 12:03:10 | 4.77 | 272 (257 to 296) | `tp_close/s3/arfloor_m5_lior_h3584_before_tp2_15b.json` |
| M5 and lior | 1536 | 12:16 | 4.27 | 244 (231 to 283) | `tp_close/s3/arfloor_m5_lior_h1536_after_tp2_15b.json` |
| M5 and lior | 3584 | 12:16 | 5.06 | 289 (267 to 329) | `tp_close/s3/arfloor_m5_lior_h3584_after_tp2_15b.json` |
| M5 and lior | 1536 | 12:49:01 | 4.34 | 247 (232 to 331) | `tp_close/s3/arfloor_m5_lior_h1536_before_awake_15b.json` |
| M5 and lior | 3584 | 12:49:21 | 4.81 | 274 (260 to 302) | `tp_close/s3/arfloor_m5_lior_h3584_before_awake_15b.json` |

Not measured: the pairs with `lior2` (it cannot be dialed and has no shell; the pasted line did not run before the Wi-Fi fell). Not possible without a hashed change: `arfloor` between the M5 and the Air through the tracker.

### S3: TP2 against one machine, the M5 and `lior`, over ssh on Lior's LAN (no tracker)

Placements `B4_15b_single.yaml`, `T6_15b_single_lior.yaml`, `T6_15b_tp2_m5_lior.yaml` (one group, equal shares), `B4_7b_single.yaml`. Workload W1, `--warmup 1 --link-probe --network wifi --timeline --host-probe`. `lior` ran from its checkout at commit `5ee59a3` (same engine hash). Rank ports were bound to the LAN addresses for the time of a run; security is deferred by ADR-009.

| run | what | start | round trip m5 - lior, ms | tokens | workload tok/s | decode step, ms | compute per step, ms | all-reduce wait per step, ms | compute summed over devices per token, ms | identity |
|---|---|---|---|---|---|---|---|---|---|---|
| T6_15b_single_m5_r1 | 1.5B, one rank, M5 (mps) | 11:59 |  | 320 | 28.87 | 33.8 | m5 33.8 |  | 33.8 | 8 of 8 |
| T6_15b_single_m5_r2 | 1.5B, one rank, M5 (mps) | 12:00 |  | 320 | 26.53 | 37.0 | m5 37.0 |  | 37.0 | 8 of 8 |
| T6_15b_single_m5_r3 | 1.5B, one rank, M5 (mps) | 12:00 |  | 320 | 26.81 | 36.5 | m5 36.5 |  | 36.5 | 8 of 8 |
| T6_15b_single_m5_warm_r1 | 1.5B, one rank, M5, the warmer process beside it | 12:29 |  | 320 | 26.78 | 33.7 | m5 33.7 |  | 33.7 | 8 of 8 |
| T6_15b_single_m5_warm_r2 | 1.5B, one rank, M5, the warmer process beside it | 12:29 |  | 320 | 29.53 | 33.1 | m5 33.1 |  | 33.1 | 8 of 8 |
| T6_15b_single_m5_warm_r3 | 1.5B, one rank, M5, the warmer process beside it | 12:30 |  | 320 | 29.56 | 33.1 | m5 33.1 |  | 33.1 | 8 of 8 |
| T6_15b_single_lior_r1 | 1.5B, one rank, lior (cuda) | 12:00 |  | 320 | 29.32 | 33.8 | lior 33.7 |  | 33.7 | no reference for cuda |
| T6_15b_single_lior_r2 | 1.5B, one rank, lior (cuda) | 12:01 |  | 320 | 34.75 | 28.4 | lior 28.3 |  | 28.3 | no reference for cuda |
| T6_15b_single_lior_r3 | 1.5B, one rank, lior (cuda) | 12:02 |  | 320 | 33.66 | 29.4 | lior 29.3 |  | 29.3 | no reference for cuda |
| PRE_T6_15b_single_lior_r1 | 1.5B, one rank, lior, the trial run | 11:58 |  | 320 | 33.73 | 29.3 | lior 29.2 |  | 29.2 | no reference for cuda |
| PRE_T6_15b_tp2_m5_lior_r1 | 1.5B, TP2 equal shares, the cache fill run | 12:03 | 5.0, 5.5 | 320 | 2.4 | 393.1 | m5 91.2, lior 140.0 | m5 225.4, lior 191.6 | 231.1 | 8 of 8 |
| T6_15b_tp2_m5_lior_r1 | 1.5B, TP2, M5 and lior, equal shares | 12:06 | 5.0, 5.4 | 320 | 2.24 | 425.4 | m5 85.4, lior 151.4 | m5 263.8, lior 206.9 | 236.8 | 8 of 8 |
| T6_15b_tp2_m5_lior_r2 | 1.5B, TP2, M5 and lior, equal shares | 12:09 | 6.2, 6.6 | 320 | 2.16 | 430.9 | m5 82.5, lior 151.6 | m5 272.4, lior 213.3 | 234.1 | 8 of 8 |
| T6_15b_tp2_m5_lior_r3 | 1.5B, TP2, M5 and lior, equal shares | 12:12 | 11.6, 5.2 | 320 | 2.16 | 432.1 | m5 90.4, lior 148.0 | m5 263.0, lior 218.3 | 238.5 | 8 of 8 |
| T6_15b_tp2_m5_lior_lgc_r1 | 1.5B, TP2, lior's GPU clock locked at 2100 MHz | 12:49 | 5.0, 5.3 | 320 | 3.07 | 303.1 | m5 92.7, lior 50.6 | m5 144.4, lior 207.6 | 143.3 | 8 of 8 |
| T6_7b_single_m5_r1 | 7B, one rank, M5 (mps) | 12:42 |  | 320 | 8.0 | 122.6 | m5 122.6 |  | 122.6 | 8 of 8 |
| T6_7b_single_m5_r2 | 7B, one rank, M5 (mps) | 12:43 |  | 320 | 8.08 | 121.3 | m5 121.3 |  | 121.3 | 8 of 8 |
| T6_7b_single_m5_r3 | 7B, one rank, M5 (mps) | 12:44 |  | 320 | 7.95 | 123.5 | m5 123.5 |  | 123.5 | 8 of 8 |

Not result rows: `T6_15b_tp2_m5_lior_lgc_r2` (outcome error, LinkLost: the Wi-Fi fell at about 12:54), `T6_15b_tp2_m5_lior_lgc_r3` (preflight failed, no ssh), `T6_15b_tp2_m5_lior_awake_r1` (stopped by me before its first request). Not run: TP2 with the clock locked and the warmer on the M5, TP2 of the 7B model on this pair, the pair `lior` with `lior2` (rung 4).

The warmer (`tp_close/warmer.py`, a separate process, a 64 by 64 matmul and a sync in a loop) beside `t1_gap.py` in `block` on the M5, `tp_close/s3/warmer/`: without it a piece after a wait of 5 ms costs 4.3 times (1.5B slice) and 2.9 times (7B slice); with no pause between kernels 1.1 and 1.1 times (5000 kernels per second, 0.28 of one core); with a pause of 0.1 ms 1.2 and 1.3 times; with 0.3 ms 2.0 and 1.1 to 1.2 times; with 1 and 3 ms it does not hold. The first take of this check (`none`, `p0`, `p0.3`, `p1`, `p3`) had a disturbed run without a warmer and is kept as it is; the second take (`*_b`, `none_c`) is the one to read.

What it shows. A wait between two pieces makes the next piece 3 to 5 times slower on every device, with no network, and the GPU clock is the first cause. TP2 on a link of 4.2 ms per exchange gives 2.2 tokens per second against 27 to 29 for one machine, with 6.5 times the device seconds. With the laptop's clock locked, one run: 3.07 tokens per second, its compute a third. The numbers per token and the model for other links are in `FOR_CHEN.md`, section "Work against latency", and `tp_close/s4/`.

## 2026-12-19: session 14 part 6, added in the afternoon: TP2 kept awake, between the homes through the relay; the CUDA pair behind one stage on the M5

Date 2026-12-19, 13:49 to 15:45. Our torch engine, no llama.cpp. Engine hash `1ef69edc03ea`, compute hash `dad1580611c2`, networking hash `80afab2f2052`; no hashed file changed. Commit `b7bbf53` (clean tree in every record). Predictions: `PREDICTIONS.md` block T, "S3 between the homes", committed at 13:49:37, before the first run. The record: `VERIFY.md` section 30.

**Not the link of the prompt.** The M5 was back at Ohad's home. `lior` and `lior2` joined the tracker again at Lior's home. Every link of the M5 goes M5 to the Air on Ohad's Wi-Fi, the relay on the Air, the internet, Lior's Wi-Fi. The Air is the tracker and the relay, not a rank. `--paths lan,relay`: no router was asked. The relay is the tracker's port 50080, forwarded by hand since the morning; security is deferred by ADR-009.

Hosts: the M5 (mps, torch 2.14.1), operator and coordinator, on power. `lior` (RTX 2000 Ada, cuda, WSL2), an agent host, on power in every run (host probe at the start and the end of each run). `lior2` (RTX 2050, cuda, WSL2 in NAT mode), an agent host, on power in its runs.

### TP2 of 1.5B bf16, the M5 and `lior`, equal shares, four states

Placement `T6_15b_tp2_m5_lior.yaml`, workload W1, `--warmup 1 --link-probe --network wifi --timeline --host-probe`, script `tp_close/s3_net_series.sh`. Both links of the pair (control and data) took the relay path in every run. 0 bytes shipped (the slices were in `lior`'s cache from the morning). The clock of `lior` was locked at 2100 MHz from the morning (`nvidia-smi -lgc 2100,2100`, given again by Lior before the runs) and reset by Lior (`nvidia-smi -rgc`) at 14:42; neither can be read through the tracker. The warmer is `tp_close/warmer.py --device mps --period-ms 0`, a separate process on the M5 (4,674 kernels per second, 0.24 of one core in the first pair of runs).

| run | state | start | round trip m5 - lior, control and data link, ms | tokens | workload tok/s | decode step, ms | compute per step, ms | all-reduce wait per step, ms | compute summed over devices per step, ms | identity |
|---|---|---|---|---|---|---|---|---|---|---|
| PRE_T6N_15b_tp2_m5_lior_r1 | the trial run, lior's clock locked | 13:49 | 22.1, 39.9 | 320 | 0.57 | 1712.3 | m5 128.9, lior 112.7 | m5 1467.1, lior 1489.5 | 241.6 | 8 of 8 |
| T6N_15b_tp2_m5_lior_lgc_r1 | lior's GPU clock locked | 14:00 | 20.1, 42.0 | 320 | 0.56 | 1730.4 | m5 125.7, lior 113.9 | m5 1484.4, lior 1508.1 | 239.6 | 8 of 8 |
| T6N_15b_tp2_m5_lior_lgc_r2 | lior's GPU clock locked | 14:11 | 22.0, 45.9 | 320 | 0.56 | 1724.8 | m5 95.4, lior 121.8 | m5 1527.2, lior 1485.0 | 217.2 | 8 of 8 |
| T6N_15b_tp2_m5_lior_awake_r1 | clock locked and the warmer on the M5 | 14:21 | 21.9, 24.1 | 320 | 0.62 | 1580.1 | m5 37.1, lior 117.0 | m5 1488.3, lior 1352.6 | 154.1 | 8 of 8 |
| T6N_15b_tp2_m5_lior_awake_r2 | clock locked and the warmer on the M5 | 14:31 | 20.1, 42.3 | 320 | 0.62 | 1560.3 | m5 34.0, lior 108.9 | m5 1473.6, lior 1344.8 | 142.9 | 8 of 8 |
| T6N_15b_tp2_m5_lior_plain_r1 | plain, after the reset on lior | 14:43 | 22.0, 39.4 | 320 | 0.55 | 1791.4 | m5 75.4, lior 213.7 | m5 1617.2, lior 1452.9 | 289.1 | 8 of 8 |
| T6N_15b_tp2_m5_lior_plain_r2 | plain, after the reset on lior | 14:54 | 20.0, 40.0 | 320 | 0.54 | 1805.0 | m5 127.1, lior 217.4 | m5 1549.0, lior 1456.0 | 344.5 | 8 of 8 |
| T6N_15b_tp2_m5_lior_warm_r1 | the warmer on the M5 only | 15:05 | 20.1, 42.0 | 320 | 0.55 | 1782.1 | m5 37.6, lior 214.1 | m5 1674.2, lior 1433.1 | 251.7 | 8 of 8 |

Two runs per state and one for the warmer alone, not three: a run takes 10 minutes on this link. One all-reduce waits 24 to 29 ms here, against 3.6 to 4.8 ms on Lior's Wi-Fi in the morning. One rank of 1.5B on the M5 is 36.5 ms a step (the morning's rows).

What it shows. Each fix works on its own device inside a real run. The lock takes `lior` from 214 to 217 ms of compute a step to 109 to 122. The warmer takes the M5 from 75 to 129 ms to 34 to 38, against 27 ms for the same work back to back. Both together: 143 to 154 ms summed against 289 to 345 plain, still about 4 times one machine. The step moves by 13 percent only (1560 to 1580 ms against 1791 to 1805), because the wait for the other side is 1.35 to 1.67 s of it. The M5 without the warmer is not steady between runs (75 to 129 ms); the cause was not looked into.

The raw `record.json`, `job.json` and `rank_s0_1.log` of these runs hold the public addresses of both homes and are on the M5 only. Copies of the records with the addresses masked, and the sha256 of the raw files: `tp_close/s3/net_records/`.

### The CUDA pair behind one stage on the M5: no tokens

Placement `T6N_15b_hyb_m5_tp_lior_lior2.yaml`: 1.5B bf16, the M5 holds layer 0, then one TP group of `lior` and `lior2` on layers 1 to 28, equal shares. The nearest thing to rung 4 without a hashed change. Not result rows:

| run folder | start | what happened |
|---|---|---|
| PRE_T6N_15b_hyb_m5_tp_lior_lior2_r1, T6N_15b_hyb_m5_tp_lior_lior2_r1, PRE_T6N_15b_hyb_m5_tp_lior_lior2_r2 | 15:15, 15:15, 15:18 | refused at setup: `lior2` had no agent online (the laptop slept from 14:44) |
| PRE_T6N_15b_hyb_m5_tp_lior_lior2_r3 | 15:19 | every link came up: the M5 to each laptop on the relay, `lior2` to `lior` on the `lan` path in 0.85 s. 1.497 GB shipped to each laptop (189 s on `lior2`). Then rank s1/1 on `lior2` failed at load: "CUDA error: unknown error", "Sticky error detected" |
| PRE_T6N_15b_hyb_m5_tp_lior_lior2_r4 | 15:31 | after `wsl --shutdown` and a new join on `lior2`: its rank died at start, "Found no NVIDIA driver on your system". The coordinator waited 600 s for the link that rank never dialed, then ended with rpc_disconnect |

What it shows. The two laptops connect on Lior's LAN through the tracker with no router step, though `lior2` cannot be dialed. No TP2 number of the CUDA pair exists. The GPU of `lior2` inside WSL did not come back after that laptop slept; a restart of Windows was not tried.
