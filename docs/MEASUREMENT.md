# Measurement: where every number comes from

Status: session 11, part 1 (2026-12-02), with the changes after the Codex review of the same day (`experiments/session11_measure/REVIEW_CODEX.md`). Sections 1 to 8 are from session 10. Sections 9 to 15 are new: phases, device states, link probe, the config block, the run card, the report across runs. For the supervisor and for anyone who reads a record.
It covers our engine (`nocturne/engines/torch_tp/`). The design of the engine is in `docs/ENGINE_DESIGN.md`.
Rule T1 still holds: time is background, never a gate. The numbers below describe a run. They do not rank engines.

## 1. The files of a run

A run is one folder, `experiments/<session>/runs/<run_id>/`. A run id is never reused.

| file | written by | what it holds |
|---|---|---|
| `record.json` | the operator, `hybrid_run.main` | Everything about the run: placement, git SHA, preflight, plan, prompts and tokens, frames, memory, clocks, shipping, timeline summary |
| `coordinator_record.json` | the coordinator, `coordinate.run_job` | The coordinator's part, copied into `record.json` |
| `job.json`, `plan.json` | the operator; the coordinator (`coordinate --plan-only`) | The job as sent, and the planner's answer |
| `coordinator.log`, `rank_<rank>.log` | the operator | The output of every process, with wall time stamps of the operator |
| `first_logits.npz` | the coordinator | Logits of the first step of every prompt, float32 |
| `timeline_<rank>.jsonl.gz` | each rank, `Recorder.write` | Raw spans of that rank, on that rank's own raw monotonic clock. Only with `--timeline` |
| `samples_rank_<rank>.jsonl.gz` | each rank, `Sampler.write` | Raw counters of that process and its host, same clock |
| `samples_<host>.jsonl` | `timeline.write_host_samples` | The counters of one host, moved to the coordinator clock |
| `trace.json.gz` | `timeline.trace` | All spans in Trace Event Format. Open it at ui.perfetto.dev |
| `breakdown.csv` | `timeline.write_breakdown` | One row per step and rank: ms per kind, bytes per peer |
| `timeline.html` | `timeline.write_html` | The chart: per rank a compute row and a communication row, bytes per link, clock table |
| `run_card.html`, `card_run.png`, `card_prefill.png`, `card_decode.png`, `card_states.png` | `card.build` | The run card (section 13): one page with the same layout for every run, and its four figures as files. Only with `--timeline` |

The last four of session 10 and the card are derived. `python -m nocturne.engines.torch_tp.timeline <run_dir>` and `python -m nocturne.engines.torch_tp.card <run_dir> --in-place` build them again from the raw files and `record.json`. Both then write into the run folder: they replace derived files and touch no raw file. For a run folder of an earlier session use the card with `--out DIR` (section 13) and do not run the timeline command on it.

## 2. Clocks

Two machines never share a clock. We align them in two independent ways and compare.

### 2.1 Operating system level, before every run

Tool: `scripts/17_timesync.sh` (it calls `nocturne/bench/probes/timesync.py`, standard library only).
It asks one NTP server with SNTP (RFC 4330). From the four time stamps, offset = ((t2 - t1) + (t3 - t4)) / 2. That is the server clock minus the host clock.
It sends 8 queries (4 in preflight) and keeps the one with the smallest round trip. It also reads what the OS time service reports: `sntp` on macOS, `chronyc tracking` or `timedatectl timesync-status` on Linux and WSL2, and `w32tm` on the Windows side of a WSL2 host.

- One server for all hosts: `time.apple.com`, or `NOCTURNE_NTP_SERVER`.
- Without flags the script measures and sets nothing. `--set` steps the clock and needs sudo: `sntp -sS` on macOS, `chronyc makestep` or systemd-timesyncd on Linux, `hwclock -s` on WSL2 after `17_timesync.ps1 -Set` on Windows.
- Recorded per run and per host by `hybrid_run.preflight`: `record.json`, `preflight.hosts.<host>.timesync`: the server, the offset, the round trip, the time of the measurement (`at`), the OS tool with its source and its own offset, and the time of the last sync as far as the OS tells it. That is `last_sync_utc` from `chronyc` and `last_sync` from `w32tm`. macOS has no such line. `last_set` is the time, the server and the method of the last `17_timesync.sh --set` on that host.
- The OS services keep their own servers. On gtx, chrony inside WSL2 follows the Hyper-V clock and an Ubuntu NTS server, and Windows follows `time.windows.com`. `--set` on plain Linux adds the common server to chrony before it steps. On WSL2 it only reads the Windows clock, so the common server is set on the Windows side (`17_timesync.ps1 -Set`). The offset we report is always measured by our own SNTP query against the one common server, whatever the OS follows.
- Precision: half the round trip to the server (`bound_s`).

Measured on the M5 on 2026-11-28, home Wi-Fi, a VPN client installed:

| time | offset to `time.apple.com` | bound |
|---|---|---|
| 06:44 | +59 ms | 30 ms |
| 07:09 | +120 ms | 32 ms |
| 07:49 | +82 ms | 44 ms |

So over this path the OS level number is good to about 30 to 45 ms, and the M5 clock moved by tens of ms within an hour.
That is not enough to order events inside a decode step. It is enough to detect a host whose clock is seconds off. A time server on the LAN would make the bound a fraction of a ms.

### 2.2 Engine level, at the start and at the end of every run

Code: `clock.measure` (coordinator), `clock.answer` (rank), called from `Coordinator._bring_up` and `Coordinator.clock_sync`.
The coordinator sends 16 requests on the control link of each rank. The rank answers each with its wall clock and its monotonic clock.
From the round with the smallest round trip: offset = remote minus local minus half the round trip. It is computed twice, for the monotonic clocks and for the wall clocks.

- The monotonic clock is the raw one, `CLOCK_MONOTONIC_RAW` (`clock.now_ns`). Every recorder time stamp uses it. The OS time service does not touch it. Python's `time.monotonic_ns()` is `CLOCK_MONOTONIC` on Linux, and the time service runs that clock faster or slower while it corrects the wall clock. Measured on 2026-11-28 on the pc, whose wall clock was 370 ms off: its `CLOCK_MONOTONIC` ran 0.8 to 1.9 percent fast, and its offset to gtx moved by 110 ms in 6 s. On the raw clock the same pair drifts by 14 ppm. `clock.<rank>.drift.wall_minus_mono_change_ns` shows how far the wall clock moved against the raw clock during a run (66 ms in 27 s on the pc).
- Recorded always, also without `--timeline`: `record.json`, `clock.<rank>.start` and `.end` (`offset_mono_ns`, `offset_wall_ns`, `rtt_ns`, `rtt_median_ns`), and `.drift` (the change between start and end, also in ppm).
- Every recorded event time is converted with it: `clock.to_coordinator`. The offset is interpolated linearly between the start and the end measurement, which removes a constant drift.
- Precision of one exchange: at most half its round trip, when the two directions take the same time. Between the two exchanges the offset is interpolated, which is exact for a constant drift. Two measurements cannot bound a drift that changes during a long run, so for events in the middle the bound is an estimate.
- Every CLOCK frame travels on the control link of its rank.
- Measured: on loopback the round trip is about 0.2 ms. Between machines it is the round trip of the network: 5 to 8 ms on the home Wi-Fi on 2026-11-28.
- The check in the coordinator process that it runs on the right host uses the name the host reports when the operator asks it. It protects a coordinator started by hand on the wrong machine. In an operator run it cannot fail, because the operator starts the process on that host.
- The two levels are compared in `hybrid_run.clock_report`: the OS level predicts (server minus coordinator) minus (server minus rank). `clock.<rank>.os.gap_ns` is the engine's wall offset minus that prediction. `disagree` is true when the gap is over 2 ms. `os_bound_ns` is the sum of the two OS bounds, so the reader can see whether the gap means anything.

Loopback check on 2026-11-28 (1.5B, three ranks on the M5, one physical clock): offsets of -3.5 and +2.0 microseconds at start, +7.8 and -8.5 at end, round trips 0.12 and 0.19 ms. The offsets are inside the bound, as they must be on one host.

## 3. The recorder

Code: `recorder.Recorder`. On with `--timeline`. Off by default, and then the engine's code path is unchanged.
The recorder keeps a cursor on the raw monotonic clock (`clock.now_ns`, section 2.2). `lap(kind)` closes the span from the cursor to now. So every instant of a step belongs to exactly one span.

| kind | what it covers | where it is closed |
|---|---|---|
| `compute` | Device work: embedding, attention, MLP, output head. It ends after a device sync (`torch.mps.synchronize` or `torch.cuda.synchronize`), so queued device work is inside the span | `GroupComm.all_reduce` (start), `RankRuntime.step` (before the hidden state is sent, after the head) |
| `host_copy` | Tensor from the device to the host, the sum of the partials on the host, the result back to the device with a sync | `GroupComm.all_reduce` (twice), `RankRuntime.step`, `RankRuntime.serve` |
| `send` | The call that hands a frame to the kernel. With the destination and the bytes of the frame | after every `Link.send` of a data frame |
| `allreduce_wait` | Blocked until a group peer's partial has arrived. With the source and the bytes | `GroupComm.all_reduce` |
| `recv_wait` | Blocked on the upstream link (a rank), or on a head rank's answer (the coordinator). With the source and the bytes | `RankRuntime.serve`, `Coordinator._step` |
| `other` | The coordinator's Python between steps: choosing the token, the loop | `Coordinator._step`, `Coordinator.generate` |

Every span carries the step number and the request number; the rank and the host are in the header line of the file. The request number travels in the upper bits of an existing header field of the TOKEN and HIDDEN frames, only in runs with `--timeline`.
On a host with more than one GPU, `compute` ends after a sync of the rank's own device (`torch.cuda.synchronize(device)`).

What a reader must know:

- A step of a rank starts when the frame that triggers it arrives. The wait before it is part of that step. For the first step of a request that wait includes the idle time since the previous request.
- `send` is the time to hand the bytes to the kernel. It is not the time on the wire.
- A wait is the time blocked. It contains the peer's own compute and the network in both directions. The recorder does not split these two. They can be separated later by subtracting the peer's busy time in the same window, which needs the aligned clocks of section 2.
- An all-reduce frame leaves on a helper thread when it is large (prefill of a long prompt in a group), or when the frame before it on that link is still leaving. The hand over on the compute thread is a `host_copy` span. The helper thread records its own `tx_send` span, from just before its `Link.send` to its return, with the destination and the bytes. A helper waits for the helper of the frame before it on that link, so the transport of a queued frame starts later than its hand over. Until 2026-12-02 the hand over itself was recorded as `send`, so a queued frame was marked before its transport began. Codex showed it with a test link whose first send took 100 ms: the second frame of a pair was marked 105 ms early (finding 4). No saved run was measured for it. Timeline files recorded before that date keep the old marking. "Large" was "over 1 MiB" until session 10 part 3. Since then it is "more than fits half the send buffer the kernel granted": still 1 MiB on the Macs, 212992 bytes on Linux with default settings, which is every 7B prefill of 30 tokens or more. So on gtx and pc the `send` and `allreduce_wait` spans of a TP prefill are not comparable with recordings made before part 3. The bytes on the wire are the same.
- The device sync at the end of `compute` exists only with the recorder. Without it the same wait happens inside the copy that follows. So the recorder moves time from `host_copy` to `compute`; it does not add work. It is not free all the same: session 14 measured about 0.18 ms per all-reduce on MPS for the sync, the clock readings and the records together (section 20).

Overhead and identity, measured: section 6.

### 3.1 Several requests, the sender thread, and the overlap share (session 10, part 3)

Every span also carries the slot of its request. With several requests in flight the spans of two steps of one rank interleave; each still belongs to exactly one step.

With `--async-send` a rank has a second thread, the sender. It records two more kinds, which overlap the kinds above and are kept out of the per step bar. `tx_send` is also recorded without the option, by the helper thread of a large all-reduce frame (section 3). Only `tx_wait` marks a run with the option.

| kind | what it covers |
|---|---|
| `tx_wait` | The sender waits until a tensor has reached the host (CUDA: the event after the non blocking copy; MPS and CPU: nothing to wait for, the compute thread made the copy) |
| `tx_send` | The sender hands a frame to the kernel. With the destination and the bytes |

In such a run the compute thread does no device sync. It closes a `compute` span every time it hands a tensor to the sender. On CUDA `compute` is then the time of the compute thread, which hands work to the device and goes on; the device time shows in `tx_wait` and in the GPU sampler. On MPS the compute thread still makes the copy, which waits for the device; that wait falls into the span that follows the hand over (`allreduce_wait` in a group, the next `compute` in a pipeline rank), so on a Mac the split between compute and wait is less sharp with the option than without it. Compare `compute` between a run with the option and a run without it only with this in mind. The card and the summary say that a run sent in the background from the record (`overlap.async_send`), not from the spans: on MPS and CPU the copy is made inline and no `tx_wait` span is written, so the spans alone do not show the mode (Codex recheck finding 2).

**In flight.** A frame is in flight from the start of its send span (`send` or `tx_send`) to the end of the receiver's wait span for it (`recv_wait` or `allreduce_wait`). The k-th send on a socket is matched with the k-th receive on it. Two ranks can share two sockets (a first stage rank with head rows has a group link and a control link to the coordinator), so every send and wait span carries its channel and the match is per channel. `timeline.in_flight` does this, and `record.json` `timeline.overlap.unmatched_links` lists any link where the counts or the bytes do not agree. A run with a non empty list has no overlap share: the record then holds `null` for it and the page shows the busy share only (one missing receive shifts every later match on that socket). The end of a wait span for a HEAD frame is the moment the frame is off the socket. With several requests in flight a reader thread takes it off the socket and stamps that moment, and the scheduler closes the wait span at the stamp (`Recorder.lap_to`; `docs/ENGINE_DESIGN.md` section 11.2). Until 2026-12-02 the span ended when the scheduler took the frame from the reader's queue, which could be later. The reader takes its stamp right after the read returns. It can be late by the time the reader thread waits for the interpreter while the scheduler computes. That delay was not measured. The verification runs and their lists are in `experiments/session10_cuda_pair/VERIFY_overlap.md`.

**Busy share and overlap share**, per rank and per device (`timeline.overlap`):

- Time base: the time in which at least one request is in work (the union of the request intervals, coordinator clock).
- Busy share: the length of the `compute` spans inside the time base, divided by it. For a device, the union over its ranks.
- Overlap share: the length of the `compute` time during which a frame the rank sent, or a frame addressed to it, is in flight, divided by the time base. The record also gives the two parts alone (`overlap_out_share`, `overlap_in_share`).
- Per link: the number of frames and their mean flight time, over the frames of counted requests only. The frames of warm-up requests are given apart as `warmup_frames`.

Limits.

- "In flight" ends when the receiver reads the frame, not when the frame reaches the receiver's machine. The recorder cannot see the arrival. So a frame that waits in the receiver's socket buffer while the receiver computes still counts as in flight. When the receiver is already waiting, the two moments are the same.
- Because of that, a run with every option off already shows an overlap share in a TP group: both ranks compute their partials at the same time, the faster one sends first, and its frame waits until the slower one has finished. In the check `OVc_pair_tp2_off_r1` (gtx and pc, one TP group, Wi-Fi, options off) the overlap share was 24 and 30 percent, most of it the "addressed to it" part. The part that answers "does a machine compute while its own data travels" is `overlap_out_share`.
- The start of a frame is on the sender's clock and its end on the receiver's, so each in flight interval carries the alignment error of section 2.2 (half a control link round trip, a few ms on Wi-Fi, well under 0.1 ms on loopback).
- On a fast link a frame is in flight for a short time, so the overlap share is small even when the busy share is high. The busy share is the number that shows whether a machine still waits.

## 4. The sampler

Code: `recorder.Sampler`, a thread in every rank process, on with `--timeline`.
Every 20 ms it reads cumulative counters with `psutil`: CPU seconds of the rank process, and, in one rank per host, the busy CPU seconds of the host and the bytes in and out of the interfaces the rank listens on. Rates are formed later from differences.
On a host with a CUDA rank the host sampler also runs `nvidia-smi` every 100 ms, for every GPU of the host (index, utilization, memory used). It ran on gtx under WSL2 in the checks of 2026-11-28.
On a Mac there is no GPU sampler: `powermetrics` needs sudo and is not used.

Limits: CPU time is counted by the OS in ticks of 10 ms, so one 20 ms interval is coarse; use windows of a second or more. On loopback the interface counts every byte twice (in and out). `nvidia-smi` utilization is an average over its own window.

## 5. Bytes

Bytes are counted twice, independently.

1. Link counters: `transport.Counters`, per link and per direction, split into prefill and decode. They go into `record.json`, `link_counters` and `frames.bytes_per_step`. They exist in every run.
2. The recorder: the bytes of every `send` span. `timeline.summary` sums them per directed link.

Both count frame bytes: header, dims and payload. They do not count TCP and IP headers. A test requires the two to be equal (`test_recorded_spans_tile_every_step_and_bytes_equal_the_transport_counters`), and every `--timeline` run prints both.
"Total bytes per configuration" in `timeline.html` is the sum over all links: per decode step, over all decode steps, and over the whole run with prefill.
Bytes of shipped weights are separate: `record.json`, `shipping.ranks.<rank>`.

## 6. Table of reported numbers

| number | file and key | written by | clock | precision and limits |
|---|---|---|---|---|
| ms per decode step, per prompt | `record.json` `prompts[].ms_per_step` | `Coordinator.generate` | coordinator wall clock | Whole step, everything included. Background only (T1) |
| ms per step by kind, per rank | `record.json` `timeline.per_rank_ms_per_step`; `breakdown.csv` | `timeline.summary`, `timeline.breakdown` | each rank's monotonic clock; durations need no alignment | Microsecond stamps. With the recorder a step is about 2 percent slower (see below) |
| when a span happened, across ranks | `trace.json.gz`, `timeline.html` | `timeline.load` | coordinator monotonic clock | Half the control link round trip of that rank (section 2.2) |
| frames per decode step | `record.json` `frames.measured_per_step`, `.predicted` | `coordinate.run_job` from `transport.Counters`; `plan.frames_per_step` | none | Exact counts. `formula_holds` says whether they agree |
| bytes per decode step | `record.json` `frames.bytes_per_step`; `timeline.decode_bytes_per_step` | link counters; recorder | none | Exact frame bytes, no TCP or IP overhead |
| bytes per link | `record.json` `frames.per_link_per_step`, `timeline.links`; table in `timeline.html` | same | none | Sender side counts |
| clock offset per rank | `record.json` `clock.<rank>` | `Coordinator.clock_record`, `hybrid_run.clock_report` | both | Half the round trip |
| host clock against NTP | `record.json` `preflight.hosts.<host>.timesync` | `hybrid_run.preflight` | host wall clock | Half the round trip to the server, tens of ms from home |
| weights shipped, cached, time | `record.json` `shipping.ranks.<rank>` | `shipping.send_slices`, `shipping.receive_slices` | wall clock of each side | Exact bytes. Time is background |
| planned and loaded bytes, memory | `record.json` `planned[]`, `ranks[]` | `plan.plan`; `RankRuntime.metrics` | none | As in engine GGUF part 1 |
| CPU busy, process CPU, network bytes per host | `record.json` `timeline.hosts`; `samples_<host>.jsonl` | `timeline.write_host_samples` | coordinator monotonic clock | OS tick of 10 ms; whole run averages in the record |
| GPU utilization (CUDA) | same | same | same | `nvidia-smi`, 100 ms. Not on Metal |
| busy share and overlap share, per rank and per device | `record.json` `timeline.overlap`; figure and table in `timeline.html` | `timeline.overlap` | coordinator monotonic clock | Section 3.1. In flight intervals carry the alignment error; with `--async-send` compute is thread time |
| tokens per second of the whole system | `record.json` `throughput` | `coordinate.run_job` | coordinator wall clock | All prompts, prefill included. Background (T1) |
| prefill frames | `record.json` `frames.prefill_measured`, `.prefill_predicted` | link counters; `plan.frames_prefill` | none | Exact counts. `prefill_holds` says whether they agree |
| tokens, identical prompts, accuracy | `record.json` `prompts[]`, `correctness` | the coordinator; `hybrid_run.compare` | none | Exact |
| phases of the run: setup spans, requests, inference window, the time after the last token, teardown | `record.json` `phases` | `timeline.phases` from the recorder | coordinator monotonic clock | Section 9. Spans of other ranks carry the alignment error |
| device states: compute, transfer, two kinds of wait, idle | `record.json` `timeline.partition`; run card | `timeline.partition` | coordinator monotonic clock | Section 10. The five parts add up to the window exactly. The split between the two waits carries the alignment error |
| link round trip and MB/s before the run | `record.json` `link_probe` | `probe.run_all` | the probing process's monotonic clock | Section 11. One link at a time, on the engine's own sockets |
| what the run is | `record.json` `config` | `runconfig.config_of` | none | Section 12 |
| mean, spread and comparison over repeated runs | `report.json`, `report.csv`, `compare.html` | `report.build` | as the numbers it reads | Section 14 |

Recorder overhead and identity, measured on 2026-11-28 (`experiments/session10_cuda_pair/VERIFY.md`): on the M5, 1.5B with TP over three ranks, a decode step took 417.5 ms without the recorder and 426.7 ms with it (four and three runs), so the recorder costs 9.3 ms per step, 2.2 percent. On 7B the difference is inside the day to day spread. Tokens were identical with the recorder on and off in every pair.

Measured between machines on the home Wi-Fi on 2026-11-28 (same file): the control link round trip was 5 to 8 ms, so the alignment between machines is good to about 3 to 4 ms. The wall clocks differed by 24 to 82 ms. The offset drifted by 6 to 14 ppm during a run, which is why it is measured twice and interpolated.

## 7. The method of 23 November, and what the recorder replaces

The charts shown on 2026-11-23 were made from packet captures (`experiments/session9_timeline/existing_data/`, `tl.py`, `fig23.py`).

- `tcpdump` ran on the requester and on one worker, on the engine's port, with sudo.
- States were inferred from gaps between packets: a gap before an outgoing packet was called compute, a gap before an incoming packet was called waiting, gaps under 1 ms were called transfer.
- The two captures were aligned with ICMP echo packets seen by both (`capture.clock_offset`: the median over the echoes, each corrected by half its round trip).
- GPU activity came from `powermetrics` on the Macs, at 100 ms, with sudo.

Limits of that method:

- It infers. A gap before a send can be compute, a copy to the host, or Python. It cannot tell them apart.
- It sees two machines, the requester and one worker. Links between workers were not captured.
- It cannot see loopback runs, and it needs sudo on every host.
- The M5 and Windows drop ICMP, so the alignment does not work with gtx or with the M5 as the far side.
- Its bytes include TCP and IP headers and acknowledgements, so they are not the bytes the engine sends.

What the recorder replaces: the state inference (now measured inside each process, for any number of ranks), the alignment (now on the control link, no ICMP, no sudo), and the per link bytes (now exact frame bytes for every link, worker to worker included).
What a packet capture is still good for: an independent check of bytes on the wire, and llama.cpp runs, where we cannot put a recorder inside the engine.

## 8. Reproduce

```bash
bash scripts/17_timesync.sh
```

```bash
python -m nocturne.engines.torch_tp.hybrid_run --placement <placement.yaml> --session-dir experiments/<session> --run-id <id> --timeline
```

```bash
python -m nocturne.engines.torch_tp.timeline experiments/<session>/runs/<id> --req 9 --from-step 100 --steps 3
```

## 9. Phases of a run (session 11)

A run with `--timeline` records what every process did outside the steps. Each of these is a span with a name, a start and an end on the raw monotonic clock of the process that recorded it (`Recorder.phase`, `recorder.phase_span`). The spans are in the header of `timeline_<rank>.jsonl.gz` under `phases`. `timeline.load` moves them to the coordinator clock with the same rule as every other span (section 2.2). Without `--timeline` no span is recorded and no clock is read.

| span | recorded by | what it covers |
|---|---|---|
| `manifest` | coordinator | Hashing the slices and building the manifests. Only with shipped weights. With the number of slices it had to hash |
| `connect` | coordinator | Control connections to every rank and the data links of its own rank |
| `link_probe` | coordinator, every rank | The link probe of section 11. Only with `--link-probe` |
| `load` | coordinator, every rank | Loading that rank's tensors to its device |
| `ship` | coordinator, one span per rank | Sending the slices of the rank named in `to`: bytes, slices, and `cached` when nothing had to be sent. The ranks are sent to at the same time, while the coordinator loads its own tensors |
| `receive_slices` | every rank | Receiving and checking its slices, with the bytes that came from its cache |
| `ready` | every rank | From the end of the load to the ready message |
| `wait_ready` | coordinator | From the end of shipping until every rank is ready |
| `clock_sync` | coordinator, twice | The clock exchange at the start and at the end (`which`) |
| `tokenizer` | coordinator | Loading the tokenizer from the model file or folder. About 5 s for a GGUF file on the M5 |
| `warmup` | coordinator | The warm-up requests of section 12 |
| `results` | coordinator | After the last token: collecting the metrics of the ranks and writing the first logits file |
| `teardown` | coordinator | From the start of the shutdown to the point just before it writes its own file |

`timeline.phases` reads them and adds the requests. It is stored as `phases` in `record.json`:

- `spans`: the spans above, sorted by start, each with its rank and host.
- `requests`: for every request its prefill interval and its decode interval, and whether it is a warm-up request. They come from the step spans of the coordinator's rank: a step of one token is a decode step, a step of more tokens is prefill. With `--prefill-chunk` the prefill interval runs from the first chunk to the last.
- `inference`: the inference window. It starts when the first counted request starts and ends with the last token of the last counted request. Warm-up requests are before it.
- `setup`: from the first recorded span to the start of the inference window. The warm-up requests are inside it, as the `warmup` span. To compare the setup of a run with warm-up and of one without, take the warm-up time off (`warmup.s` in the record, `warmup_s` in the report).
- `post`: from the last token of the last counted request to the start of the teardown. It holds the `results` span and the clock exchange at the end. On `LF_pp3_all_r1` it was 660 ms, of which the clock exchange took 8 ms.
- `teardown`: the coordinator's teardown span.
- `run`: from the first recorded span to the last. `setup`, `inference`, `post` and `teardown` follow each other with no gap, so the four add up to the run.

A run folder from before session 11 has no spans. `recorded` is then false, and `requests` and `inference` are still given. A run without `--timeline` has no time line file at all. The card and the report then take the inference time from the wall time of the requests in the record, and the clock bounds from the `clock` block.

Limits.

- The spans of a rank before the first clock exchange are moved to the coordinator clock with the offset measured later and the drift between the two exchanges. On one host this is exact. Between hosts it adds the drift over a few seconds, far below the alignment error.
- A span is the time the process spent in that part of the code. `ship` on the coordinator and `receive_slices` on the rank overlap, and their lengths differ by what waited in the socket buffers.
- A prompt of one token would be read as a decode step. The chat template makes every prompt longer than that.
- The clock exchange at the start is after the load, so the first spans of a run are the ones that rely most on the extrapolation above.

## 10. Device states: where every instant of a device went (session 11)

`timeline.partition` answers one question for every device: over the inference window, what was the device doing at each instant. A device is a host and a device name (`gtx cuda:0`, `m5 mps`). `cuda` and `cuda:0` are one device and are written `cuda:0` (`runconfig.device_key`). Several ranks on one device are one device: their spans are merged first.

Every instant of the window gets exactly one state. The first rule that holds wins:

| state | holds when | group (Chen, 2026-12-01) |
|---|---|---|
| `compute` | some rank of the device is in a `compute` span | compute |
| `transfer` | some rank is in a `host_copy`, `send`, `tx_send` or `tx_wait` span | communication |
| `net_wait` | some rank is in a wait span (`recv_wait`, `allreduce_wait`), and the sender of the frame it waits for has already started to send it | communication |
| `peer_wait` | some rank is in a wait span, and the sender has not started to send yet. The label on every page is "wait, peer has not started to send" | idle |
| `idle` | none of the above: no span, or the coordinator's Python between steps (`other`) | idle |

The point that divides a wait span into `peer_wait` and `net_wait` is the start of the matching send span on the sender, on the coordinator clock. Sends and waits are matched per socket by their order, as in section 3.1 (`timeline.mark_waits`).

**What `peer_wait` does not say.** It says that the peer had not started to send. It does not say that the peer was computing. The peer can itself be waiting for a third rank. On `K2_m5coord_gtx_air_pp3_7b_q8_r1` the 13.30 s that gtx waited for its peer were 5.43 s of the sender's compute and 7.86 s of the sender's own wait. To see what the peer did, read the peer's row.

**Exact sums.** All times are rounded to whole nanoseconds first. The five interval lists are built by set subtraction in the order of the table, so they are disjoint and cover the window. Their lengths are integers and add up to the window with no remainder. Each row carries `sum_ns`, `window_ns` and `exact`. The run card prints a warning if a row is not exact. The tests check this on synthetic time lines with known answers and on runs the engine recorded.

**What is reported**, per device, for three windows:

- `window`: the inference window (section 9).
- `prefill` and `decode`: the same state function, restricted to the time in which some counted request was in prefill, or in decode. These windows are the union of the request intervals of section 9. With several requests in flight they overlap each other: a device can compute for one request during the prefill of another. So the prefill row and the decode row are not costs that add up. They say what the device did while some counted request was in that phase. For the work of a phase itself use `tagged_compute_ns`.
- For each: ns and share of every state, the three groups, `utilization` (the compute share), and three more numbers.
- `hidden_comm_ns`: compute time during which the device's own frames were being copied, sent or in flight. This is communication that cost the device no time. It is zero in a plain pipeline with one request at a time. It is large with `--async-send`, with several requests in flight, and in a TP group even with the options off: while one rank of a group waits, its own frame is still in flight to a rank that computes (11 percent of the window on `OVc_pair_tp2_off_r1`).
- `wait_ns`: the two waits together. `near_split_share_of_wait`: `near_split_ns` divided by it.
- `near_split_ns`: wait time that lies within one clock bound of its split point. The bound of a wait is the sum of the bounds of the two ranks (half the larger control link round trip of each, zero for the coordinator's rank). This part of the wait could belong to either kind of wait. A rank with no clock measurement has no bound at all. Since the review of part 1 (finding M8) a wait with such a rank at either end is not split: all of it counts as near its split point, it is counted as `no_clock_wait_ns`, and it is `unsplit` wait. The card, the report and the dashboard name it.
- `unsplit_wait_ns`: wait time on a link whose sends and receives do not match (a run that failed part way, or a file from before the channel column). It is counted as `net_wait` and the link is named in `unmatched_links`.
- `tagged_compute_ns` (prefill and decode only): the compute time of the prefill steps, or of the decode steps, by the step tag of each compute span, wherever it falls.

**Why the phase windows go by time and not by tag.** A middle stage finishes its part of a prefill and then waits for its next frame while a later stage still works on the same prefill. By the step tag that wait already belongs to the next decode step, so the prefill row of the middle stage would show the time as idle. By time it is what it is: waiting for a peer. On `K2_m5coord_gtx_air_pp3_7b_q8_r1` the tag rule gave gtx 43 percent idle in prefill; the time rule gives 73 percent waiting for a peer and no idle.

**Relation to the busy share of section 3.1.** `compute` here is the same union of compute spans. The time base differs: the busy share divides by the time in which at least one request is in work, the partition by the whole inference window, gaps between requests included. With requests one after another the two differ by the gaps (95.97 against 95.95 percent on `OVc3_gtx_pp4_off_l3_r1`).

Limits.

- **The split between the two waits is only as good as the clocks.** On loopback the bound is far below 0.1 ms and the split is sharp. Between machines on Wi-Fi it is 2 to 4 ms. A pipeline wait lasts hundreds of ms, so the split is sound there (under 1 percent of the window near the split on K2). A TP group exchanges twice per layer and each wait lasts a few ms, so a large part of its wait time is within one bound of the split point. On `OVc_pair_tp2_off_r1` (pair bound 2.8 ms) that part is 29 percent of the window on each device. The two waits together are 61 percent of the window on gtx and 52 percent on pc. So 48 percent of the wait time of gtx and 57 percent of that of pc could belong to either kind of wait (`near_split_share_of_wait`). An earlier version of this section said "nearly all"; that used the wrong base (Codex finding 8). For TP between machines, read the sum of the two waits. Do not read their ratio, and do not read Chen's communication against idle from it. The compute and transfer shares do not depend on the clocks of other ranks.
- **When the split is not read (part 1b).** If more than 20 percent of the two waits of a device lies within one clock bound of their split point (`timeline.SPLIT_LIMIT`, `timeline.split_reliable`), the card and the report do not show the split for that device and window. The bar has four segments: compute, transfer, one wait segment named "wait (network or peer, not separable at this clock bound)", and idle. The clock bound is printed. The communication group and the idle group are then ranges: from none of the wait to all of it. Compute and transfer never depend on the split. Below 20 percent the split is kept. In a report a config goes by its worst run. On `OVc_pair_tp2_off_r1` both devices are over the limit, so for TP between machines "communication against idle" is not a measured number, and the page says so in place of a number.
- A frame is in flight until the receiver reads it (section 3.1). `net_wait` therefore holds the time on the wire and the time the frame sat in the receiver's socket buffer while the receiver was already waiting, which is none. It does not hold time the frame waited while the receiver computed: that instant is `compute`.
- With `--async-send`, `compute` is the time of the compute thread (section 3.1). On CUDA the device may still be working after the thread went on. Use the GPU sampler for the device.
- `idle` includes the coordinator's own Python between steps: sampling, the tokenizer, bookkeeping. It is small.
- Several ranks on one device share it. The state of the device is the best state of any of its ranks, so a loopback run with three ranks on one GPU shows a high compute share even though each rank waits most of the time.

**Work per token (part 1b).** A share of the window says how busy a device is. It does not say what a token costs: on one GPU with four processes the compute share fell from 96 to 88 percent while the tokens per second rose from 12.3 to 18.6 (`OVc3_gtx_pp4_off_l3_r1` against `OVc3_gtx_pp4_s3_async_l3_r1`). So every run with device states also gets four numbers over the inference window (`card.work_per_token`), with the counted tokens of the record (`throughput.tokens`) as the divisor.

| number | definition |
|---|---|
| `compute_s_per_token.<device>` and `.sum` | compute time of the device in the window over the counted tokens, and the sum over the devices |
| `device_s_per_token` | the window over the counted tokens, added over the devices: the number of devices times the window per token. What the group pays for one token |
| `useful_share` | the sum of compute over the sum of device time. Every device has the same window, so this is the mean of the compute shares |
| `efficiency_vs_single` | only in a report whose baseline is one machine with no split: the compute seconds per token of the single machine (mean of its runs) over the device seconds per token of each run of a config |

A device is a host and its GPU; ranks on one device count as one device. With `--async-send` compute is the time of the compute thread (section 3.1), so these numbers carry the same limit. The prefill is inside the window and the prompt tokens are not counted tokens, so a workload with long prompts has a higher cost per token.

## 11. Link probe (session 11)

`--link-probe` measures every link of the run before any weight or data frame travels on it. Off by default. It uses the engine's own sockets, so it measures the path the run will use: the same addresses, the same tunnel if there is one, the same socket options.

- Order: the links are up, then the probe, then shipping. One link at a time, so two probes never share the network.
- Which links: the control link of every rank, and every data link (a group link or a pipeline link), each once (`probe.link_list`). The coordinator probes its own links. For a link between two other ranks it tells the lower rank, over that rank's control link, to probe it and to send back the result.
- One probe from the active end: one round trip that is not counted (the far end may not be listening yet), then 16 round trips of a 64 byte frame (minimum and median), then the bulk out, then the bulk back.
- Bulk: `--link-probe-mib` MiB (default 8) in frames of 1 MiB of random bytes. Out is timed from the first frame to the far end's answer. Back is timed from the request to the last frame. Each time includes one small frame trip. MB/s is 10^6 bytes of frame bytes per second.
- Record: `link_probe` in `record.json`: for every link its two ranks and hosts, the channel, `rtt_min_ns`, `rtt_median_ns`, and `out` and `back` with bytes, seconds and MB/s. Also the total time of the probe. The `config` block holds a summary, and the links table of the run card shows the probe speed next to each link.
- The frames are a kind of their own (`PROBE`). They are in no data counter. The counters that the frames per step come from are read after the probe.
- Time limits (`probe.OP_TIMEOUT_S`, `probe.SERVE_IDLE_S`): the active end gives up when the far end does not answer within 120 s. A rank that serves probes gives up when no frame comes on any link for 1800 s, or when a link stays silent for 120 s in the middle of a frame. The coordinator gives up on a rank that sends no result for a link within the time limit of its control link. The run then fails with a message that names the probe. The time limit of each socket is put back after the probe.

Limits.

- 8 MiB is short. On a fast link it ends inside the TCP slow start, so the number is a lower bound. On Wi-Fi it is a sample of a few hundred ms and moves from run to run; that is why it is taken on every run and averaged by the report.
- The round trip of a small frame includes the far end's Python (a `select` and a reply), about 0.1 ms on a Mac.
- The first link that is probed reads low on a fast link: on the M5 loopback about 300 MB/s against about 1000 on the links after it. The one time cost is about 20 ms, so on Wi-Fi it is a few percent of that one link.
- The config block gives the slowest and the fastest direction over all probed links. The report keeps, for two ranks that have a data link and a control link, the data link.
- The probe adds its time to the setup of the run and nothing to the inference window (checked in `experiments/session11_measure/VERIFY.md`).
- The time limits fit the default of 8 MiB. A rank is idle while links that do not touch it are probed, and the 120 s cover the wait for the answer to a whole bulk. So a probe of many hundred MiB on a link of a few MB/s can hit a limit and fail the run, and so can the default on a link below about 0.15 MB/s. Use a smaller `--link-probe-mib` on a slow link.
- Security: the probe opens nothing. It sends on links that are already open. ADR-009 still defers authentication.

## 12. What a run is: the config block, the workload, warm-up, a cold run (session 11)

**Config block.** Every record has `config` (`runconfig.config_of`): the model (key and sha256), the split kind, the ranks in stage order with host, device, layers and group size, the options (requests in flight, prefill chunk, pairs in a TP group, background sends), the dtypes, the workload, the number of warm-up requests, the cache state, the network label, a summary of the link probe with its bulk size, the git SHA and the coordinator host. Also the share of the heads, of the MLP rows, of the output head rows and of the embedding rows of every rank of a TP group, whether the tree had uncommitted changes, and the hash of the engine code on the hosts (the preflight value). The block is always derived from the other keys of the record, so a record of any session gets the same block.

The split kind is one of five words. They are the words in the title of every figure.

| kind | meaning |
|---|---|
| `single` | one rank |
| `pp` | a pipeline: one rank per stage, one stage after another |
| `pp_interleaved` | a pipeline in which a device holds stages that are not neighbours (gtx, pc, gtx, pc) |
| `tp` | one stage, split over a group |
| `hybrid` | several stages, at least one of them a TP group |

**Workload file.** `--workload FILE` gives the prompts as one JSON file, in place of `--subset`, `--tokens`, `--long` and `--fixed`. The record holds its path and the sha256 of its bytes. `experiments/session11_measure/workload_w1.json` is the set of the l3 runs of session 10 part 3: 8 eval prompts with up to 32 tokens, then 3 long prompts with 96 fixed tokens, and one warm-up prompt. A changed set is a new file with a new hash.

**Workload id.** The workload of a run is named by what was executed, not by the arguments. `runconfig.workload_id` is the sha256 over the ordered list of the prompts of the job: for each its text or token ids, its number of tokens and whether it ignores the end token. The operator stores it in `workload.id` of the record. For a record without it the id is derived from `job.json` in the run folder, and without that file it is the sha256 of the workload file the record names (`file:<sha256>`). The config says which under `workload.source`. A record with none of the three does not say which prompts were executed: prompt labels and lengths do not tell two texts apart. Such a run gets an id of its own (`not established:<run id>:<date>`), so it is averaged with no other run, and the refusal says why. On 2026-12-02 this holds for 62 completed runs in the repository, all from before session 10 (`engine_gguf`, `session6_hybrid` and other early folders). Each can still be shown alone or as a config of one run. A dashboard run with a custom prompt and a run of the default subset have different ids, whatever their arguments say (Codex finding 1 and recheck finding 1).

**Warm-up.** `--warmup N` runs N short requests before the counted ones (the warm-up prompt of the workload file, 8 fixed tokens by default). They go through the same code path as the counted requests, with the first logits collected as for a counted request. One warm-up request cannot fill several slots or run a step as a pair, and the warm-up prompt is short. So after the counted requests the coordinator compares the two: `warmup.not_exercised` names what the counted requests did and the warm-up did not (more requests in flight at once, steps as pairs, a prefill in chunks). The log prints it, the card shows it as a warning, and the operator notes before the run when `--warmup` is below `--slots`. Not compared: whether an all-reduce frame of the warm-up was large enough to leave on a helper thread (section 3). They are recorded and marked (`requests[].warmup`, the `warmup` block, the `warmup` span). They are before the first counter snapshot, so no frame, byte, step or token of them is in `frames`, `throughput`, the timeline summary, the partition, the overlap share or the links table. Two things do see them. `link_counters` and `ranks[].steps` in the record are the totals of the process since it started, so they include the warm-up and the probe; no number of this document is formed from them. And with `--timeline` the request number rides in a header field of the TOKEN and HIDDEN frames, so the counted requests carry numbers that start after the warm-up: the frames have the same count and size, and a header field differs. So with `--timeline` and `--warmup` together the counted frames are equal in count and size to those of the base run, not byte for byte.

**A cold run.** `--cold-cache` gives the rank processes an empty slice cache of this run (`~/.nocturne/cache_cold/<run id>.<8 hex digits>` on each host; ranks on one host share the folder), so every slice is sent. The hex digits are drawn by this invocation of the operator, so two runs with one run id, in two sessions or by two operators, never share a folder, and the removal touches only the folder of its own invocation. The folder is removed after the run, and the record says per host how many bytes it held and whether it is gone (`cold_cache`). The record names the folder before the ranks start. An operator that is killed hard (SIGKILL, power loss) leaves the folder behind, and no later run removes it: remove it by hand from the name in the record. It needs shipped weights and cannot be combined with `--cache-dir`. A warm run is the same command without the flag, after a run that filled the usual cache; its record shows 0 shipped bytes. The config block says `cold`, `warm`, `partly or fully sent` or `not shipped`. `cold` is said only when every rank was sent its whole manifest. A run with the flag that sent less says `cold asked, not all sent`, and is then a config of its own.

**Network label.** `--network LABEL` is the operator's word for the network (wifi, wired, loopback). It is a label only. The link probe is the measurement.

Limits.

- Cold means the slice caches of the ranks are empty. The model file on the coordinator host may still be in the operating system's page cache.
- The coordinator keeps its usual cache folder in a cold run. It holds the hashes of the model file, not slices.
- The workload id of a prompt given as token ids differs from that of the same prompt given as text. The operator always sends text.

## 13. The run card (session 11)

```bash
python -m nocturne.engines.torch_tp.card <run_dir> (--out DIR | --in-place)
```

One self contained page, `run_card.html`, with the same layout for every run, and its figures as PNG files. A run with `--timeline` gets it at the end. The command needs one of the two: `--out DIR`, or `--in-place` to write into the run folder. For a run folder of an earlier session give `--out`: a run folder is evidence and is not changed. What such a run did not record says "not recorded".

Layout, top to bottom: the header (model, split in words, ranks in stage order, options, workload, cache, network label, link probe, clock bound per rank, tokens per second, git SHA); the whole run in phases; the prefill of the request with the longest prompt; five decode steps in the middle of the longest request; the partition per device as stacked bars and as a table in ms and percent, with Chen's three groups and what was done with the two waits (split kept, or not separable with the clock bound); the work per token table; the links table; the clocks table. The rank rows of the whole run figure are in stage order. The bytes and frames of a link in the links table are what its sender recorded, so a link with a missing receive keeps its sent bytes; only its flight time is left out. The partition table gives the time near the split as a share of the two waits, and the whole run figure colours the time after the last token as its own phase.

Chart rules (Chen, 2026-12-01), fixed in `palette.py` and used by the card, the report and the dashboard:

- A color means one state on every device. Compute is blue, transfer is orange, wait with data in flight is light orange with a hatch, wait for a peer is gray with a hatch, idle is light gray.
- The peer of a wait or of a frame is never a color. It is a thin arrow between the two device rows, or a label.
- Stacked panels share one time scale.
- The title names the split in words.
- Every axis has a title with its unit.

The figures need matplotlib. The engine's Python has none, so `card.build_for_run` hands the work to the repository's `.venv` when it must. `card.collect` gives the same data without matplotlib.

## 14. The report across runs (session 11)

```bash
python -m nocturne.engines.torch_tp.report --config NAME=RUN_GLOB [--config NAME=RUN_GLOB ...] [--baseline NAME] --out DIR
```

A config is a name and the run folders its glob matches. The runs of one config must be the same experiment: the same model, workload, split kind, hosts, devices, layers and TP shares in stage order, options, cache state, dtypes of the activations and of the all-reduce, and what ran before the counted requests: the link probe with its bulk size and the number of warm-up requests (`runconfig.guard_key`). The shares include the output head rows and the embedding rows. If they are not, the tool says in what they differ and writes nothing. Runs that did not complete are left out and named on the page. A named config with no completed run is dropped and its runs are named with the config; the other configs are still reported. Only two cases stop the tool: the baseline has no completed run, or no config has one. A run folder counts once: a name given twice and globs that overlap are merged by the resolved path, and a copy of a run in a second folder (same run id and date) is refused. The network label and the engine code may differ. Not in the guard, although they change the setup time: the text of the warm-up prompt and `--verify-cache`. Only `cuda` is read as `cuda:0`; other device names are compared as written. The page notes per config: network labels that differ, engine code that differs between the runs (engine hash and git SHA), runs from a tree with uncommitted changes, a run with a link whose frames could not be matched, and a run with a rank that has no clock measurement.

Per config it gives n, mean, standard deviation (sample, n minus 1), minimum and maximum of:

- tokens per second of the whole system; ms per decode step, pooled over the prompts; prefill ms per prompt token (only for runs with time line files: it is taken from the step spans; the request stamps of a run without them start when the request gets its slot, which is another interval).
- Per device and for each of the three windows: utilization, the five states, the three groups, and the wait time near the split point as a share of the two waits. Hidden communication and the share near the split point of the inference window.
- Work per token (section 10): compute seconds per token per device and summed, device seconds per token, useful share, and the efficiency against one machine when the baseline is a single machine. The clock bound of the wait split per device (`split_bound_ms`).
- Bytes per decode step; bytes per run per link and in total (counted requests).
- Shipped bytes and ship time, in total and per rank; load time per rank; setup, warm-up, inference, post and teardown time.
- Link probe MB/s and round trip per direction; the clock bound of the worst rank.

Files: `report.json` (everything), `report.csv` (one row per config and metric), `compare.html`, `compare_timeline.png`, `compare_states.png`. The page shows, per config, the device rows of its representative run (the one with the median tokens per second, found by its folder, since two sessions may reuse a run id) on one shared time scale, the stacked state bars of the means, with compute, transfer, wait and idle written out at the right of each bar and, below them, what the wait is made of or that it is not separable (the title of each panel names the split and says how many runs the means are from), a table of means with spread, and the full table with the same cells as the csv.

`report.csv` has a column `split_reliable`. It is `yes` or `no` on the rows that depend on the split of the two waits (the two wait states, the communication group and the idle group, per device and window) and empty on every other row. On the page a group that is not reliable is a range, not a mean.

**The change rule**, fixed before any run and printed on the page: a difference between a config and the baseline counts only when their minimum to maximum ranges do not overlap, and only with two or more runs on each side. Otherwise the page says "no clear change" or "not enough runs". Ranges that touch overlap.

Limits.

- The rule is about these runs. With three repeats it is a coarse filter, not a test of significance. It says nothing about cause.
- The representative run is one run. The bars and the table are the means.
- A mean of shares over runs with different window lengths weights every run the same.

**Dashboard.** The run page links the run card when the run folder has one, and shows the device states with the same colors. In the runs list, tick two or more runs and press Compare: the server runs the report over them, puts runs of the same experiment in one config, leaves out the runs that did not complete and names them, takes the config of the oldest run as the baseline, and writes the page under `experiments/dashboard/compare/<id>/`. Nothing is written into a run folder.

## 15. Reproduce the session 11 measurements

```bash
python -m nocturne.engines.torch_tp.hybrid_run --placement <placement.yaml> --session-dir experiments/<session> --run-id <id> --timeline --link-probe --warmup 1 --workload experiments/session11_measure/workload_w1.json --network wifi --ship-weights
```

```bash
.venv/bin/python -m nocturne.engines.torch_tp.report --config A="experiments/<session>/runs/A_r*" --config B="experiments/<session>/runs/B_r*" --baseline A --out experiments/<session>/reports/A_vs_B
```

The checks behind these sections are in `experiments/session11_measure/VERIFY.md`.

## 16. A cpu or xpu rank: what is measured and what is inferred (session 13)

A host without a discrete GPU gives fewer direct readings than a CUDA host. This section says, per backend, which numbers are read from the device and which are derived. The code is `devices.py`, `hostprobe.py`, `recorder.py` and `timeline.py`; the backends are in `docs/BACKENDS_TORCH.md`.

| number | cuda | mps | cpu | xpu |
|---|---|---|---|---|
| end of a compute span | measured: `torch.cuda.synchronize(device)` | measured: `torch.mps.synchronize()` | measured: every operation has returned | measured by `torch.xpu.synchronize(device)`; not run on a device yet |
| memory of the rank | measured: CUDA allocator | measured: MPS allocator | measured: resident memory of the process (psutil). Holds mapped file pages; see below | measured: `torch.xpu` allocator; not run on a device yet |
| device utilization over time | measured: `nvidia-smi` sampler | not available without root: `n/a` | measured: CPU use of the rank process, in cores (psutil, every 20 ms) | not available without root: `n/a`. The CPU use of the process is recorded, and it is not the GPU |
| free memory of the device over time | measured: `nvidia-smi` | not sampled | measured: free RAM of the host (`ma` in the sampler rows) | the same as cpu: the GPU shares the RAM |
| device states (section 10) | from the spans | from the spans | from the spans | from the spans |

The device states of section 10 come from the recorder's spans on every backend, so they do not depend on a sampler. What differs is how sharp the end of a compute span is. On cpu it is exact. On mps, cuda and xpu it is as good as the synchronize call.

**Memory of a cpu rank.** `current_allocated_bytes` is the resident memory of the process and `memory_source` says so. Three things make it differ from the planned bytes.

- It holds the process itself (about 0.2 GB with torch) and, with a GGUF source, what the reader keeps (about 0.5 GB). The plan counts both in the host sum.
- It holds mapped file pages the process touched. After a GGUF load that is up to the size of the file. On Linux read `rss_anon_bytes` for the rank's own memory; `rss_file_bytes` is the mapped part.
- On macOS it misses pages the OS compressed. `phys_footprint_bytes` counts them and leaves out the mapped pages, so on a Mac the footprint is the number to hold against the plan.

The timeline summary adds `rss_peak_bytes` and `rss_last_bytes` per cpu or xpu rank, and `ram_available_first_bytes` and `ram_available_min_bytes` per host. The Perfetto trace gets an "rss GB" counter.

**The host probe** (`python -m nocturne.engines.torch_tp.hostprobe`, run on the host over ssh by the operator). A full probe runs at preflight on every host with a cpu or xpu rank; a light probe runs at the end.

| field | source | measured or not |
|---|---|---|
| `ram.available_bytes` | psutil, or `MemAvailable` of `/proc/meminfo` | measured. On Linux it is the kernel's estimate of what can be used without swapping |
| `cpu.model`, cores, `isa` | `sysctl` (macOS), `/proc/cpuinfo` and `lscpu` (Linux) | read from the OS |
| `state.power` | `pmset -g batt` (macOS), `/sys/class/power_supply` (Linux: a battery that discharges, else a supply that is online, a USB-C charger included), `Win32_Battery` through `powershell.exe` (WSL2; status 1, 4 and 5 are battery), then `/sys` as the fallback | read from the OS. `unknown` when none answers |
| `state.mhz`, `max_mhz`, `perf_percent` | `/proc/cpuinfo` and `cpufreq` (Linux), the Windows performance counter (WSL2) | measured where the OS gives it. None on Apple silicon without root. Inside WSL2 `/proc/cpuinfo` shows the nominal frequency, so the Windows counter is used |
| `state.throttled` | `pmset -g therm` CPU speed limit below 100 (macOS), the thermal throttle counters of `/sys` (Linux) | inferred. None when the OS records nothing, and always None on WSL2: the Windows counter is below 100 on an idle CPU too, so `perf_percent` is reported and no flag is derived from it |
| `bandwidth` | a copy and a read of 256 MiB of float32 with the torch threads, best of five | measured |
| `matmul.decode`, `matmul.prefill` | one product of the model's largest matrix shape, one token and 64 tokens, per dtype | measured: the median of 7 calls. A dtype and token count that takes more than 20 s in all stops there and is listed in `matmul.cut_short` |
| `matmul.bandwidth_bound_ms` | bytes of the matrix over the read bandwidth | derived: the time one pass over the weights takes at that bandwidth. A measured time under it means the weights were in cache |
| `idle_rss_bytes` | resident memory with torch imported | measured |

**Validity.** `record.json` gets `validity: {valid, reasons, forced, unknown}` when a host was probed. `unknown` lists the hosts whose power state was not read at the start or the end; such a run stays valid and is not proven to be. A host on battery at the start or the end makes `valid` false, unless `--allow-battery` moved the reason to `forced`. `host_probe.<host>.throttled_during_run` is true when the throttle counter rose or the end probe says throttled; it is reported and does not change `valid`. A run that is not valid is still recorded, and its run card carries a warning. The report across runs does not read the mark yet. Leave such a run out of tables of measurements, or mark it.

**What a run on a laptop cannot tell.** Without root there is no package power, no core temperature on macOS, and no per core frequency on Apple silicon. A frequency read at the start and the end can miss a dip in the middle; the per step compute times in the timeline show such a dip as a slower stretch.

## 17. Compute on the critical path (session 14)

Section 10 adds the compute time of every device. That sum is what the devices worked. It is not what a token waited for. Two ranks of one TP group compute side by side, so their compute seconds add up in the sum and overlap in time. `timeline.critical_compute` gives the compute that lies on the path of a step: the compute a step cannot finish without, if every transfer and every wait took no time.

**Stages and ranks.** A rank is named `s<stage>/<index>`. The ranks of one stage are a TP group. A stage with one rank is a pipeline stage. A coordinator that is not a rank of a stage counts as a stage of its own.

**A step.** A step is one pass of one request through the stages: a prefill step, or a decode step of one token. Every rank tags its spans with the request and counts its own steps. The k-th step of a request on one rank is the k-th step of that request on every other rank.

**A segment.** Inside a TP group a rank computes, then takes part in an all-reduce, then computes again. A segment is the compute of one rank between two all-reduces of a step: the sum of its `compute` spans from the end of one all-reduce wait to the start of the next one. The compute before the first all-reduce of the step is the first segment. The compute after the last one is the last segment. Every rank of a group has the same number of segments in a step, because every rank takes part in every all-reduce.

**The definition.**

- Critical compute of a stage in a step. One rank: the sum of its compute spans of that step. A TP group: for each segment the longest compute among the ranks, added over the segments. The group cannot pass an all-reduce before its slowest rank has its partial.
- `critical_compute_s` of a step: the sum over the stages. The stages of a pipeline work one after another on a step.
- `critical_compute_s` of a request: the sum over its steps. The prefill steps and the decode steps are also given apart.
- `critical_compute_s_per_token`: the critical compute of the decode steps of the counted requests over the number of those steps. A decode step is one token.

Host copies, sends and waits are never part of it. Warm-up requests are left out.

**Worked example: two ranks, two segments.** One step of a TP group of ranks A and B, one layer, so two all-reduces. The last segment after the second all-reduce is empty here.

| | segment 1 (before the first all-reduce) | segment 2 (before the second all-reduce) | sum of the rank |
|---|---|---|---|
| rank A | 3 ms | 2 ms | 5 ms |
| rank B | 1 ms | 4 ms | 5 ms |
| longest | 3 ms (A) | 4 ms (B) | |

The critical compute of the step is 3 + 4 = 7 ms. The sum of compute over the devices is 10 ms. The compute of the slowest rank is 5 ms. So the critical compute lies between the slowest rank and the sum: A holds the group up in the first segment and B in the second, and neither rank alone shows that. If the step took 20 ms, 7 ms of it were compute on the path and 13 ms were transfers and waits.

**Several requests in flight.** With K requests in flight the paths of the requests run side by side. Their critical computes do not follow each other on one time line, so their sum can be longer than the window. The value is therefore defined per request. The run then reports three numbers.

- `per_request_mean_s`: the mean over the counted requests. This is the compute on the path of one request.
- `critical_compute_s`: the sum over the counted requests, divided by the mean number of requests in flight. The mean number in flight is the sum of the request times over the time in which at least one request is in work. With one request at a time it is 1 and the value is the plain sum. With K requests that start and end together it is K and the value is the mean per request. In between (six requests over three slots) it is the compute on the path per slot.
- `share_of_window`: `critical_compute_s` over the inference window. `share_of_request_time`: the sum over the requests, over the sum of the request times. The two differ only by the gaps between requests.

The reason for the division: a share of the window must compare one path with one window. Without it a run of three requests in flight could show 250 percent.

**Bounds, checked on every run.** The critical compute of a request is not more than the time of the request: its segments and its stages follow each other in time. So `critical_compute_s` is not more than the inference window. It is not more than the sum of compute over the ranks: the longest of a segment is not more than the sum of that segment. With one rank per device that is the sum over the devices of section 10. The result carries `over_request` (requests whose critical compute is longer than their own time, which must be none) and `compute_sum_s`. The tests check the bounds on every recorded run of session 11.

**Who holds the path.** `per_rank_s` and `per_device_s` give each rank and each device the segments in which it was the longest of its group, and for a stage of one rank all of its compute. They add up to the sum over the requests. A device with a small part computes, and the path rarely waits for it.

**When the segments cannot be matched.** If the ranks of a group do not have the same number of segments in a step (a run that failed part way), the stage falls back to the compute of its slowest rank in that step. That is a lower bound of the definition. The step is counted in `unmatched_steps` and the card says so.

**A trace that is not complete** (the review of part 1, finding H6). The bounds above hold for a complete trace. A run folder that lost a timeline file, or holds one more than its record, can break them, so the function checks its own input and says what it found:

- The run value uses the same requests above and below the line: the sum of the critical compute of the timed requests, over their mean number in flight. A request with compute spans and no time of its own (no stamp in the request list, no span on the coordinator's rank) is left out of both and listed in `untimed_requests`. Before, its compute was in the sum and its time was not in the divisor.
- `missing_ranks`: requests for which some rank of the run recorded no span.
- `over_window`: the value is longer than the inference window. This is checked on the value itself.
- `incomplete` is the list of these findings as text, with `uneven_requests`, `unmatched_steps` and `over_request`. `complete` is true when the list is empty. The card, the table under a timeline and the run log print "trace not complete" with the reasons, and the value is then not a measurement of the run.

**A prefill step of one token** (finding M6). A step of one token is a decode step, except the prefill of a prompt of one token and the last chunk of a longer prompt. The request list holds the prompt length, so `timeline.mark_phases` counts the tokens of the first steps of a request up to that length and marks them as prefill. Without a request list the token count decides, as before. Nothing in the trace file or on the wire changed.

Limits.

- A segment is as sharp as the device sync at the end of a compute span (section 16). With `--async-send` the compute thread does not wait for the device, so the segments are thread time (section 3.1).
- Critical compute is not the time a faster network would give. A rank that finishes a segment early starts its send early, and its frame can be in flight while the slow rank still computes. The number says what part of a step is compute that no network can remove.
- Two ranks on one device (a loopback run) share the device. Their segments are then longer than on two devices, and the longest of each segment still counts once.

## 18. Seconds beside every share (session 14)

A share of the window says how busy a device was. It does not say how long. Two runs with the same shares can differ by a factor of ten in time. So every place that shows a share of section 10 also shows the seconds, seconds first and the share in brackets: `12.41 s (36.2%)`.

`timeline.device_table` builds the numbers once, and every view prints that one table:

| per device | meaning |
|---|---|
| compute, transfer, wait with data in flight, wait for a peer that has not started to send, idle | the five states of section 10, in seconds of the inference window, each with its share |
| the window | the inference window in seconds. It is the same for every device |
| on the path | the seconds in which the device held the critical path (section 17, `per_device_s`) |

| totals | meaning |
|---|---|
| per state | the sum over the devices. The sum of compute is `compute_sum_s` |
| critical compute | `critical_compute_s` of section 17, printed beside the sum of compute, with its share of the window |
| device time | the number of devices times the window |

A device whose two waits cannot be told apart (section 10) gets one wait cell, as in the bar.
Where it is shown: the run card (the bar labels and the table), the report across runs (rows in seconds before the rows in percent), the timeline page, the run page of the dashboard and the explorer export. The record keeps the table as `timeline.table`.

## 19. Bytes at both ends of every frame (session 14)

The recorder of the sender writes the wire bytes of each frame on its send span. The recorder of the receiver writes the wire bytes it read on its wait span. A socket keeps its order, so the k-th send span of a socket and its k-th wait span are the same frame (section 5 uses the same match for the time in flight).

`timeline.frame_check` compares the two numbers frame by frame, on every socket of the run, warm-up included:

- `checked`: frames with both ends recorded.
- `differ`: frames whose two byte counts are not equal. It must be 0.
- `tags_differ`: frames whose two ends name another request or another slot. It must be 0.
- `unpaired`: sends with no receive, or receives with no send. A run that ended in the middle of a step has some.
- `no_bytes`: wait spans on a data socket that carry no byte count. It must be 0.
- `bytes_sent`, `bytes_received`: per directed link and for the run.
- `ok`: all four counts are 0.

The run card prints `frames checked at both ends: N, differ: M`. A run with a difference or an unpaired frame carries a warning at the top of its card, and the record has `timeline.frames.ok` false.
On the timeline page a send block and its receive block show the same frame number and the bytes of both ends in their tooltips.

What the check can and cannot find. Both numbers come from the same header format, so a frame that was cut or doubled, a frame matched to the wrong socket, or a recorder that lost a span shows up. A payload whose bytes changed on the way and kept its length does not. TCP carries the checksum for that. A frame that is missing at both ends, or two frames of equal size and equal tags that changed places, are not seen either: that needs a frame number from the sender, which is not on the wire (the review of part 1, finding M7; adding it changes the frame header, so it is deferred).

**Which frames are checked.** A step span records the frames of a step: token, hidden state, all-reduce and head frames. The frames of setup and control (hello, plan, weights, clock, probe, metrics, ready) are outside every step span and are not checked. `timeline.counters_check` sets the count of checked frames against the counters of the transports by kind: the step kinds must equal the frames checked, and the rest is listed as out of scope. On `B4_7b_tp2_tl_r1`: 38,091 frames sent, 38,048 of step kinds and checked, 43 out of scope (hello 2, plan 1, weights 3, clock 33, metrics 2, ready 1, metrics reply 1).

## 20. The cost of the recorder (session 14)

The recorder takes a clock reading per span and, on a GPU rank, waits for the device at the end of a compute span. Session 10 measured its cost once: 9.3 ms per step on 1.5B with three TP ranks on the M5 (section 6). Session 14 measures it on the M5 loopback, where there is no network to hide it: the standard workload, three runs with `--timeline` and three without, in turns, for one rank, a TP group of two and a pipeline of two, on the 1.5B and the 7B model in bf16.

| model | placement | tokens per second without | with `--timeline` | difference | ms per decode token |
|---|---|---|---|---|---|
| 1.5B | one rank | 29.03 | 29.22 | +0.7% | -0.23 |
| 1.5B | TP 2 | 16.65 | 14.12 | -15.2% | +10.91 |
| 1.5B | PP 2 | 28.90 | 28.49 | -1.4% | +0.37 |
| 7B | one rank | 7.80 | 7.81 | +0.1% | -0.25 |
| 7B | TP 2 | 6.40 | 6.02 | -5.9% | +9.93 |
| 7B | PP 2 | 7.69 | 7.69 | 0.0% | -0.01 |

Medians of three runs. The spread between the runs of one cell is 0.3 to 1.4 percent, so a difference under about 1 percent is not shown.

- One rank and a pipeline: no cost that three runs can show, except about 1 percent on the 1.5B pipeline.
- A TP group pays 10.91 and 9.93 ms per decode token on the two models. Over the 57 all-reduces of a token that is about 0.19 and 0.17 ms per all-reduce for the whole change. Its share is 15 and 6 percent here because an all-reduce on loopback takes only 1.1 and 1.75 ms.
- These are aggregate differences. The recorder changes three things together: the wait for the device before an all-reduce, the clock readings, and the span records. No run changed one alone, and both ranks share one GPU. So the runs do not give the cost of the device sync by itself, and they do not show that the cost per all-reduce is a constant (the review of part 1, finding M12).
- So the note of section 3 needs a second half. The sync at the end of `compute` moves time from `host_copy` to `compute`, and the recorder as a whole costs about 0.18 ms per all-reduce on MPS in this setup.
- Tokens per second of a TP run with `--timeline` are therefore lower than the same run without. Compare runs with the recorder in the same state. Between hosts, where an all-reduce took 10 to 19 ms over Wi-Fi, the same change would be 1 to 2 percent if it stays the same per all-reduce, which is not tested; that half is measured in part 2 of session 14.

The 7B runs swapped (24 GB, applications open). The record with every run is `experiments/session14_trust/VERIFY.md` section 12; the note is in `experiments/RESULTS.md`.

## 21. Where the time of one all-reduce goes (session 14)

`python -m nocturne.engines.torch_tp.tpcost RUN_DIR [--out DIR]` reads a recorded run and splits every all-reduce of every rank of a TP group into its parts, in the order they happen on the rank:

| part | what the rank does | from which spans |
|---|---|---|
| compute | works on its partial since the end of the previous all-reduce | `compute` |
| device sync | waits for the device before the partial leaves it | `compute` with the mark `ch` = `y` |
| copy to the host | brings the partial to host memory | `host_copy` before the send |
| send | the send calls, one per peer | `send` |
| wait, data in flight | blocked on a peer whose frame was already on its way | `allreduce_wait` after the start of the peer's send |
| wait, peer has not started to send | blocked on a peer that was still computing | `allreduce_wait` before it |
| sum and copy back | adds the partials and takes the sum back to the device | `host_copy` after the wait |

Per rank and per phase (prefill steps, decode steps) it prints the median and the 90th percentile of each part in ms, and of the whole all-reduce. `--out` also writes `tpcost.json`, `tpcost.md` and `tpcost.html` with a stacked bar per rank. The bar uses the mean, because means add up to the mean of the whole and medians do not. Nothing is written into the run folder.

**The device sync mark.** Until session 14 a rank recorded one compute span that ended after the device sync. Now it records two: the work of its thread, then the wait for the device, marked `ch` = `y`. Both are `compute` to every other reader, so section 10 and section 17 give the same numbers as before. A run recorded before session 14 has no mark: its table has no sync column and says so.

**The two waits** are split at the start of the peer's send on the coordinator clock, as in section 10. Where the clock bound of the run cannot carry the split, the two are one column, `wait`.

**The read start.** With `--timeline` a link notes when the header of a frame had arrived (`transport.STAMP`, off without the recorder). The wait span carries it as `r0_ns`, column 11 of the timeline file. From `r0` to the end of the span the rank reads the payload. The timeline page draws that part as the receive block (section 23). Files from before session 14 have ten columns and no read start. The head frames of a run with several slots are read by a reader thread, not by the scheduler. That thread now hands the read start to the span with the frame (the review of part 1, finding M9), so it can lie before the span; files of 2026-12-11 and before have none on those spans. A process reads this clock only while one of its recorders lives: a recorder that was written, closed or dropped leaves the links as they are in a run without `--timeline` (finding L1).

Limits. The parts are thread time of the rank's own thread. A frame that left on a helper thread (a large frame, or `--async-send`) has its send outside the thread, so its `send` part is the handoff. With two ranks on one device (loopback) the device sync of one rank also waits for the other rank's work.

## 22. The floor of an all-reduce exchange (session 14)

`python -m nocturne.engines.torch_tp.arfloor --peer HOST --hidden 3584 --count 57 --repeats 50` measures what the all-reduces of a TP group of two cost if compute took no time: no model, no device, the transport alone. The result to carry is the time per exchange. A floor per token is that times the all-reduces of a token in the run it is compared with: 57 in a recorded decode step of the 7B model in a group of two, which is the default count. The numbers of 2026-12-09 were taken with 56.

One round is `count` exchanges. In an exchange each side sends one frame of `hidden` values in bf16 (2 bytes each, plus the frame header) and then reads the peer's. That is the order of a real all-reduce: every rank sends before it receives. The tool runs `repeats` rounds after 5 warm-up rounds and prints the median and the 90th percentile of a round and of one exchange, from both ends. `--peer 127.0.0.1` starts the far side itself. For another host, start `arfloor --serve --bind ADDR` there first.

**torch.distributed as an outside reference.** The second half runs `torch.distributed.all_reduce` over the gloo backend for the same tensor: CPU tensors, the same two addresses, a port of the run range. It is not the same work. A gloo all-reduce also adds the tensors and runs its own algorithm. So it says what a library collective costs on the same link. It does not say which part of our exchange could be saved. If the installed torch has no gloo, the tool says so and stops that half. Nothing is installed for it.

Ports: 50077 for our transport, 50078 for the gloo rendezvous. On loopback both bind 127.0.0.1. A gloo rank refuses a store address that is every interface, and a missing interface name, before it opens a socket. The peers of the gloo half open further ports that torch picks itself, on the named interface (`--gloo-ifname`; loopback picks its own; a remote pair with none skips the gloo half). Security is deferred by ADR-009.

Limits. Loopback has no wire, so the number is the cost of the system calls, the copies and the wake-ups of two processes. Between hosts the link adds its round trip. The gloo half adds the tensors on the CPU, so it also holds one add of `hidden` values that our half does not.

## 23. The timeline: two lanes per device (session 14)

Chen asked to see compute and communication apart, so that overlap can be seen and not only counted. Three views draw the same picture with the same code (`nocturne/engines/torch_tp/lanes.js`) from the same data (`timeline.lanes_data`):

| view | where | what it covers |
|---|---|---|
| `timeline.html` | the run folder, written by a run with `--timeline` | the request of the picked window when it has at most 12,000 spans, else the window of steps (`--steps`, 3 by default) |
| the run page of the dashboard | section "Timeline" | the whole inference window when the run has at most 150,000 spans, else one request, chosen on the page |
| the explorer export | `python -m nocturne.engines.torch_tp.explorer RUN_DIR [RUN_DIR ...] --out FILE.html [--req N]` | one page with no network for one or more runs; the whole window up to 400,000 spans per run, else one request |
| the explorer site | `python -m nocturne.dashboard.site --site DIR RUN_DIR [RUN_DIR ...]` (`docs/DASHBOARD.md` section 15) | a static site for a public host: the whole window of every run, in parts of at most 15 MB, with no address and no prompt or output text |

**The two lanes.** Every device has a compute lane above a communication lane. A device with several ranks (a loopback run, a TP group on one GPU) has one row per rank in each lane. Idle is empty space. So a compute block above a communication block is overlap, and a column with nothing in either lane is a device that waits for nobody and does nothing.

**What a block is.**

| block | lane | from | to |
|---|---|---|---|
| compute | compute | the start of a `compute` span | its end (the device sync of section 21 is part of it) |
| copy | communication, an outlined box | the start of a `host_copy` span | its end |
| send | communication, upper half | the start of the send call | its return |
| wait | communication, lower half, hatched | the start of the wait span | the start of the read (`r0`, section 21) |
| receive | communication, lower half, solid | the start of the read | the end of the wait span |
| in flight | a thin line between the rows of the sender and the receiver | the end of the send call | the start of the read; dashed where that start was not recorded, and the line then ends with the wait and read block |

A send block is narrow. The send call hands the bytes to the kernel and returns; it does not wait for the peer. The receive side is wider, because it holds the wait. The line "in flight" carries its duration. Time a frame spends in the buffer of a receiver that is still computing counts as in flight: the receiver had not started to read.

**The wait is split in two** where the split of its device can be read (section 10): "peer has not started to send" up to the start of the peer's send call, "data in flight" after it. On a device whose split cannot be read at the clock bound of the run, the wait is one block with the label of section 10. The legend lists only the kinds the view holds.

**A run from before session 14** has no read start in its files. The read of a frame is then part of the wait block before it (where the wait is split in two, of its part with the data in flight), a frame is in flight until that block ends, and the page says so. This is kept per frame, not per run: every flight carries whether its read start was recorded, the tooltip of a flight and of a wait block say it, and a note names the links and the count (the review of part 1, finding M9).

**A rank with no clock measurement** (finding M8). Its times are on its own clock, and nothing relates them to the coordinator clock. Its blocks keep their lengths. A wait with such a rank at either end is one block, the device is "not separable" in the table, a frame to or from it has no line in flight, and a note says how many. Section 10 counts all of such a wait as near its split point.

**The request row.** Above the lanes every request has a band in its color, in the row of its slot, with its number under it. Two requests in flight never share a row. A warm-up request has a hatched band, and the legend says so. A band or a block too narrow for its number names the request in its tooltip (finding M13).

**Precision.** Times in the page data are ms with six decimals, which is whole ns, so a span stays as long as it was at every zoom the page allows (finding L2).

**What the loader accepts** (findings M14 and M15). `timeline.load` reads only files that lie inside the run folder with every link followed, and stops with an error on one that leads outside. It holds every event row to the types the recorder writes: whole numbers for the step, the request, the bytes, the tokens and the slot, text or nothing for the peer and the channel, numbers for the times. The tooltip writes whole numbers, formatted numbers and escaped text only. The dashboard applies the same check to the record, the log and every file it serves from a run folder.

**A run with no decode step** shows its whole inference window, and the table under it is there in any case (finding L3).

**Moving in the picture** (session 14 part 7). The same in every view, because it is in `lanes.js`.

| input | what it does |
|---|---|
| the wheel | zooms at the cursor, with no key |
| a sideways swipe, or Shift and the wheel | moves along the time axis |
| a drag | moves; with a finger on a touch screen too (a vertical swipe still scrolls the page) |
| Shift and a drag | zooms to the range that was marked |
| a double click | zooms in four times at the cursor; with Shift, out |
| the buttons | whole time axis, zoom in, zoom out, earlier, later |

A page may give the lanes a time axis longer than the run (`opt.domain`) and be told every change of the view (`opt.onView`). The dashboard uses both to draw two runs on one axis that move together (`docs/DASHBOARD.md` section 14), and then a dashed line marks the end of the run (`opt.endLabel`). The outline of a marked range has a color of its own in `palette.py`, checked against every color it can lie on.

**The bytes of both ends.** The tooltip of a send block, of its receive block and of the line between them shows the frame number on its socket, the bytes the sender recorded and the bytes the receiver recorded (section 19). They are the same frame by the order of the frames on one socket.

**One lane per device.** A button switches to the view of before: one lane per device, every instant in one of the five states of section 10, idle drawn as a block. It is the picture of the run card and of the explorer prototype of 2026-12-03, kept so that old screenshots can be matched. The rows per rank of the old `timeline.html` are gone; a rank is now a row inside the lanes of its device.

**Too many frames.** A view that holds more than 400 frames in flight draws no line and says how many there are. A block narrower than a pixel is drawn as a column whose strength is the share of the pixel it covers, so a zoomed out lane is paler where the device was busy for less of the time. Nothing is widened to be seen.

**The table under the timeline (C4).** `timeline.table_page`: per device the seconds of the five states with their shares (section 18) and the seconds it held the critical path (section 17); a row for the sum over the devices with the critical compute beside it; per directed link the frames checked, the frames that differ and the bytes at both ends (section 19). The table is always the whole run, also when the picture shows one request. The run card has the same numbers in its own tables.

### 23.1 Colors

Every color of every page and chart is defined in `nocturne/engines/torch_tp/palette.py`. A test reads every `.py`, `.html`, `.js` and `.css` under `nocturne/` and `scripts/` and fails on a hex or `rgb()` color anywhere else. Two files are exempt: the live bench pages of sessions 5 and 6 (`nocturne/bench/live/page.html`, `hybrid_page.html`), which are not charts of a recorded run.

- **States** keep their colors (section 12). A lane uses them: compute blue, send, receive and copy in the transfer orange, the waits hatched.
- **Requests** take the eight colors of Okabe and Ito. No order of the eight keeps every pair of neighbours apart for protanopia (orange and bluish green stay at 11.4). So the color is a thin strip on the block and a band in the request row, and the request is told by its number: on a block wide enough for it (waits too), in the request row, and in the tooltip of every block. A request can be followed in grayscale by the number.
- **A peer is never a color.** The old `timeline.html` colored a send by the rank it went to. Now the line between two rows says who, and the tooltip names the rank.
- **The page colors** of the dashboard, the timeline page, the explorer page and the tracker page (`palette.PAGE`, light and dark) are served or filled in from the same file. A chart is always drawn on the white surface it was checked on, in a dark page too.

`python -m nocturne.engines.torch_tp.palette_check` simulates protanopia, deuteranopia and tritanopia (the matrices of Machado, Oliveira and Fernandes 2009 on linear RGB) and prints, per palette, the smallest difference between two neighbours in OKLab times 100. The bar is 14 for the three and 16 for full color vision. A pair under the bar passes only when `palette.py` names what else tells the two apart: a hatch, a pattern, a number or a text label. The table of the current palettes is in `experiments/session14_trust/VERIFY.md`.
