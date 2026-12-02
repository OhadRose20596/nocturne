# Review request for Codex: session 11, part 1 (one measurement for every run)

You did not write this code. Please look for errors, not for style. Rate each finding high, medium or low, and say how to check it.
Put your answer in `experiments/session11_measure/REVIEW_CODEX.md` (Ohad pastes it). Short sentences. No em dash, no en dash.

## What changed

Every run of the torch engine (`nocturne/engines/torch_tp`) can now give the same files and the same page, so runs can be compared and repeated runs averaged.
Start SHA: `043ac92`. The diff is `git diff 043ac92 -- nocturne/engines/torch_tp tests docs`. New files: `probe.py`, `runconfig.py`, `card.py`, `report.py`, `palette.py` in the engine folder, `tests/bench/test_session11_report.py`, `tests/bench/test_session11_measure.py`, and this folder.
The folder `nocturne/dashboard/` enters the repository in the same series of commits and is mostly older work (2026-11-28). The session 11 parts are named in item 8.

1. **Phase spans (M1).** `Recorder.phase` and `recorder.phase_span`. Spans go into the header of the timeline file. Only with `--timeline`. `timeline.phases` gives setup, the requests, the inference window and teardown.
2. **Device states (M2).** `timeline.partition`: per device and per instant one of compute, transfer, net_wait, peer_wait, idle. Integer ns, built by set subtraction, so the five parts add up to the window with no remainder. A wait is divided at the start of the matching send on the sender (`mark_waits`). Per phase windows go by time.
3. **Link probe (M3).** `probe.py`, frame kind `PROBE`. `--link-probe`, before any weight or data frame.
4. **Warm-up, workload file, cold cache (M4).** `--warmup N` (`coordinate.run_warmup`), `--workload FILE` (`runconfig.load_workload`), `--cold-cache` (`operate.remove_cold_cache`).
5. **Config block and guard (M5).** `runconfig.config_of`, `guard_key`.
6. **Run card (M6).** `card.py`, colors in `palette.py`.
7. **Report (M7).** `report.py`: mean, sample sd, min, max per config; a change counts only when the min to max ranges do not overlap and n is at least 2 on both sides.
8. **Dashboard (M8).** In `server.py`: `/api/compare`, `/compare/<id>/<file>`, `/palette.css`, `App.compare`, `App.compare_file`. In `runs.py`: `device_states`, and `has_card` and `states` in `summarize`. In `static/app.js`: the Compare column and bar, the run card button, the device states chart.

Read `docs/MEASUREMENT.md` sections 9 to 15 first. The task text is `01_BUILD_MEASURE.md`. My own record is `VERIFY.md`. The first review and what was done about it is `REVIEW.md`.

## Rules the code must follow

1. Every new flag is off by default. On or off, it leaves the tokens, the frames and the bytes of the inference unchanged. The compute path is not changed.
2. The five device states add up to the window exactly, on every device, for the window, the prefill window and the decode window.
3. A warm-up request is in no counted number.
4. The probe, the phase spans of setup and the teardown lie outside the inference window.
5. Runs of different experiments are never averaged. The report says in what they differ and writes nothing.
6. One color means one state on every device. Stacked panels share one time scale. The title names the split.
7. Never bind `0.0.0.0`. Security is deferred by ADR-009. Old run folders are never changed. No new dependency (matplotlib was already in the repo's `.venv`; the engine's Python has none).

## Files to read, in this order

1. `nocturne/engines/torch_tp/timeline.py`: `subtract`, `mark_waits`, `clock_bounds`, `device_states`, `partition`, `phases`, `inference_window`, `request_intervals`, `warmup_reqs`.
2. `nocturne/engines/torch_tp/probe.py`, and in `hybrid.py` the places that call it (`Coordinator.__init__`, `rank_main`), and `transport.py` (`KIND_PROBE`, `DATA_KINDS`).
3. `nocturne/engines/torch_tp/coordinate.py` (`run_job`, `run_warmup`), `hybrid_run.py` (the new flags, the record), `operate.py` (`COLD_ROOT`, `remove_cold_cache`).
4. `nocturne/engines/torch_tp/runconfig.py`, `report.py`, `card.py`, `palette.py`.
5. `nocturne/dashboard/server.py`, `runs.py`, `static/app.js` (the parts of item 8).
6. `tests/bench/test_session11_report.py`, `tests/bench/test_session11_measure.py`, `experiments/session11_measure/mutate.py`, `check_flags.py`.

## Questions I would ask first

1. Is there a time line for which the five states do not add up to the window, or for which an instant gets the wrong state? Think of async sends, several requests in flight, two ranks on one device, a wait whose send is missing.
2. The split of a wait uses the clocks of two machines. I report the time within one bound of the split point (`near_split_ns`). For TP over Wi-Fi nearly all wait time is inside the bound, and the doc says to read only the sum of the two waits there. Is that the right reading, and is the bound itself right (sum of half the larger round trip of each rank)?
3. The per phase partition goes by time, not by the step tag (section 10 says why). Does this choice hide anything Chen's question needs?
4. Can the probe deadlock, leave bytes in a socket, or change a counter that a frame formula reads? Can a rank be asked to probe a link that is not up yet?
5. `--warmup` with `--slots` above 1, with `--prefill-chunk`, with `--tp-interleave 2`: does the warm-up take the path of the counted requests, and is it before the first counter snapshot on each path?
6. `--cold-cache`: can the removal delete anything but `~/.nocturne/cache_cold/<run id>`? What if the run id is odd, the host is the operator's own, or a run with the same id is still running?
7. The guard key: can two different experiments get one key, or two repeats two keys? It was wrong once (dtypes and TP shares were missing, finding 1 of `REVIEW.md`).
8. The change rule with n of 3: is anything on the page worded more strongly than the rule allows?
9. `setup` ends at the start of the inference window and holds the warm-up. `inference_s` is the hull of the counted requests. Is any time of a run in two phases, or in none without the page saying so?
10. `/api/compare` and `/compare/<id>/<file>`: path traversal, the size of the request, what is written where.

## How to run

```bash
~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_session11_measure.py tests/bench/test_session11_report.py -q
```

```bash
.venv/bin/python -m pytest tests/bench/test_session11_report.py tests/dashboard -q
```

```bash
.venv/bin/python -m nocturne.engines.torch_tp.card experiments/session10_cuda_pair/runs/OVc_pair_tp2_off_r1 --out /tmp/card_check
```

```bash
.venv/bin/python -m nocturne.engines.torch_tp.report --config "pp3=experiments/session11_measure/runs/LF_pp3_all_r*" --config "tp3=experiments/session11_measure/runs/LF_tp3_all_r*" --baseline pp3 --out /tmp/report_check
```

```bash
PRE=LF ~/dev/nocturne-torch/bin/python experiments/session11_measure/check_flags.py
```
