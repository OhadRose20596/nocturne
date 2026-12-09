# Review request for Codex: session 14, part 1 (the registry, the accounting, the timeline)

Date: 2026-12-09. Asked by Claude. Ohad runs the review.
Scope: `experiments/session14_trust/01_BUILD.md`, parts A, B and C. Everything ran on the M5 alone, on loopback. Part 2 (`02_VALIDATE.md`) has not started. Every high finding is fixed before it.

## What to read first

1. `experiments/session14_trust/VERIFY.md`: the verification record with every number. Section 0 is the gap table against part 0. Sections 8 and 19 list the decisions I took.
2. `docs/PLANNER.md` sections 13 and 14: the registry, the rules of freshness, the estimate, the checks at request time, the share factor.
3. `docs/MEASUREMENT.md` sections 17 to 23: compute on the critical path, seconds, bytes at both ends, the cost of the recorder, the parts of an all-reduce, the floor, the timeline with two lanes.

## The code

| part | commit | files |
|---|---|---|
| A, the registry | `fa0cefe` | `nocturne/registry/` (`store.py`, `freshness.py`, `estimate.py`, `checks.py`, `catalog.py`, `enroll.py`, `__main__.py`), `nocturne/engines/torch_tp/regplan.py`, `autoplan.py`, `profile.py`, `devices.py`, `hybrid_run.py`, `nocturne/placement/paths.py`, `nocturne/dashboard/regview.py`, `server.py`, `nocturne/tracker/app.py`, `nocturne/worker_agent/agent.py`, `scripts/16_join_apply.py` |
| B, the accounting | `5c74d28` | `nocturne/engines/torch_tp/timeline.py` (`critical_compute`, `frame_check`, `frame_numbers`, `s_share`, `device_table`), `recorder.py`, `transport.py`, `hybrid.py`, `card.py`, `report.py`, `tpcost.py`, `arfloor.py`, `experiments/session14_trust/nvlink_reference/` |
| C, the timeline | `ad69f78` | `nocturne/engines/torch_tp/lanes.js`, `timeline.py` (`lanes_data`, `lanes_scope`, `table_page`, `page_data`, `fill_page`), `timeline_page.html`, `explorer.py`, `explorer_page.html`, `palette.py`, `palette_check.py`, `nocturne/dashboard/runs.py`, `server.py`, `static/`, `nocturne/tracker/page.html`, `pages.py` |
| tests | all three | `tests/placement/test_registry_rules.py`, `tests/tracker/test_registry.py`, `tests/bench/test_session14_registry.py`, `test_session14_measure.py`, `test_session14_pages.py`, `tests/dashboard/test_dashboard.py` |

The diff: `git diff 0441b30..HEAD -- nocturne tests scripts docs`.

## Questions, in order of weight

1. **The identity gate (A6).** A profile is used only when the host, the device, the torch version, the compute code hash and the shape agree with the run (`freshness.py`, `regplan.py`). Is there a path on which `plan --auto` or `hybrid_run --auto` plans with a record of another device, another torch or another compute code and does not say so? Look at the fallback to an estimate, at `--profiles` and `--links` given beside the registry, and at agent hosts.
2. **The compute code hash.** It covers seven files (`freshness.COMPUTE_FILES`, `registry.compute_hash`). A test fails when the benchmark loads an engine file that is not on the list. Is there code that changes the time of a layer and is not covered (a file loaded lazily, a setting read from the environment)?
3. **Freshness as a pure rule.** `freshness.py` has no clock and no I/O; the caller gives the time. Are the bounds right at the edges (a record exactly at the age limit, a record from the future, a record with no hash)? The mutation check caught 13 of 13 changes, which says the tests are tight, not that the rule is right.
4. **The estimate and its gate (A4).** `estimate.py` predicts a shape that was not measured from the device summary. The gate is per family. Is the error it reports the error a reader would compute from the table in `VERIFY.md` section 3? Is "low confidence" ever dropped on the way to the plan table or the dashboard badge?
5. **Links per (pair, path) (A6, rule 3).** The planner takes the LAN link for hosts on one LAN, else the best measured direct path, else the relay link, and the table says which (`paths.py`, `regplan.py`). Can a plan take the rate of one path and run on another without a line in the table?
6. **One store, two enroll paths.** A LAN host enrolls over ssh, an agent host by the `fixed_test` order; both write the same registry (`enroll.py`, `agent.py`, `tracker/app.py`). Can an agent write a record under another host's name? Can a record of an agent host be taken for a record of a LAN host of the same name? The store is append-only: is there an update or a delete anywhere?
7. **Run observations.** After a run the operator writes compute per layer and share back as an observation row (`regplan.observation`, `write_observation`). Can an observation ever be read as a profile?
8. **Critical compute (B1).** `timeline.critical_compute` against the definition in `docs/MEASUREMENT.md` section 17. Is the segment rule right for a group of three whose ranks record a different number of waits? Is the per request value right when requests overlap in a pipeline? The claim in `VERIFY.md` section 9 is that the value is no larger than the window and no larger than the sum on all 114 completed runs of session 11. Is there a timeline for which it could be larger and the result does not say so?
9. **Bytes at both ends (B3).** `timeline.frame_check` pairs a send with a read by the order on the link. Is there a frame the pairing skips (control frames, the first frame of a link, a frame of a run that stopped)? Can two errors cancel so that a run with a lost frame reads as clean?
10. **The recorder change.** `recorder.py`, `transport.py` and `hybrid.py` now record the start of a read and the device sync as its own span. A run without `--timeline` must send the frames and bytes of before (`VERIFY.md` section 18). Is there a path where the recorder costs time when it is off? Section 12 has the measured cost when it is on; are its claims no stronger than three runs per cell allow?
11. **`arfloor` (B7).** It opens a listening socket on the address given with `--bind`, and the gloo half opens a second one. Never `0.0.0.0`. Is the exchange the one two ranks do in an all-reduce (same frame, same dtype, both directions)? Is the gloo half a fair reference, or does it measure something else (a real all-reduce on CPU tensors against two frames)?
12. **The timeline page (C1, C2).** `lanes.js` against the definitions of `docs/MEASUREMENT.md` section 23. Is a block ever drawn wider or narrower than its span beyond one pixel? Is the split of a wait drawn where the split is not reliable? The page of an old run has one block for the wait and the read: does it say so everywhere the reader could be misled?
13. **Colors (C3).** `palette_check.py`: the matrices, the conversion to OKLab, the choice of neighbours. `VERIFY.md` section 17.3 says which pairs are under the bar and what else tells them apart. Is any second encoding named there missing from a page? The grep test exempts two files: is the exemption right?
14. **Data in pages.** Run ids, host names and prompts go into HTML through `fill_page` and the dashboard API. Is anything written into a page without escaping? Does the new route `/api/runs/<session>/<run>/lanes` reach a path outside the session folders?

## Known limits, not findings

- One machine. No between-host half of B4, B5, B6 or B7 was run; they wait for part 2.
- The enroll of an agent host was checked with an agent on loopback (`VERIFY.md` section 5.3), not with a second machine.
- The first enroll stops at its time budget (300 s). The whole catalog takes 14 to 19 minutes on the M5.
- The cost model of the planner is unchanged. The share factor is stored and not used.
- Runs recorded before session 14 have no read start and no sync span. Their pages show one block for the wait and the read, and `tpcost` shows their sync inside compute.
- The NVLink reference script was not run.
- Security is deferred by ADR-009. The dashboard and the scratch servers bind loopback.

## How to run the tests

```bash
.venv/bin/python -m pytest tests -q -p no:cacheprovider
```

```bash
~/dev/nocturne-torch/bin/python -m pytest tests -q -p no:cacheprovider -o faulthandler_timeout=200 --ignore=tests/tracker/test_join.py --ignore=tests/tracker/test_tracker.py --ignore=tests/dashboard
```

```bash
.venv/bin/python experiments/session14_trust/mutate.py
```

## What I ask back

A list of findings with a level (high, medium, low), the file and line, and a way to reproduce. I answer every finding in `REVIEW_CODEX.md` and fix every high one before part 2.
