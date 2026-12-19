# Session 14 part 7 dashboard review

Reviewed `dashboard-tracker` at `1c0ccf7` against `a826bf0`. The scope is D1 through D4 of `07_DASHBOARD.md` in the main checkout. All code references below are to the dashboard worktree. The tracker amendment is still proposed.

**Hold the merge and guest deployment.** The main blockers are publication control, private data in public artifacts and dashboard responses, and the handoff from a plan to a run. For ADR-011 I recommend live progress by default, with explicit publication of approved benchmark pages only. Keep publishing off until the controls work.

I found 8 high, 9 medium and 2 low issues. Checks marked reproduced used temporary files, saved records, simulated clients or loopback. Other findings follow from the cited code. No live tracker, remote agent, real inference, benchmark, router change or deployment was involved.

## High

### H1. A request to turn off publishing can leave automatic page uploads running

`nocturne/dashboard/__main__.py:84-96,123-127`, `server.py:73-74,85-88,188-192`, `push.py:90-92,138-149`, `static/app.js:67-70,853-860`.

Start in pages mode. Start the same version on that port with `--publish off` or a different tracker. The code compares only the build ID and exits successfully. The old process continues with the previous destination and mode. I reproduced exit 0 with a stubbed existing server. Even a newly started off-mode pusher sent a row and a card when I called the manual action with a fake client. The page enables it based on operator status alone. That contradicts the off-mode notice.

Expose effective mode and destination in the local version response. Reject reuse on a mismatch and explain which settings are still active. Enforce off at the publish action too. Keep removal available. Test a second invocation and manual publication independently.

### H2. A removed run can be published again by the retry loop

`nocturne/dashboard/push.py:48-62,94-121,153-159`.

The row goes up before the pages. If a page fails, the run stays pending. Removing it deletes the remote copy only. I simulated a refused card for A, then a successful removal. The next tick put A back. A second completed run B never got a turn because the exception exits the whole loop. A permanent failure can block B until its ten minute deadline expires.

Serialize removal and publication for each run. Cancel pending work and suppress a new automatic push for the removed run. Handle failures per run. Retry temporary failures only. Test that deletion remains effective across ticks and that B finishes even when A fails.

### H3. The static site can publish text that the build promises to reject

`nocturne/dashboard/site.py:64-107,251-281`, `nocturne/engines/torch_tp/coordinate.py:123-129`, `timeline.py:1286-1290`.

I built separate sites with the real builder and the small run fixture in `tests/dashboard/test_site.py`. Each build succeeded and put the supplied text in the page.

| Input | Why it passed |
|---|---|
| A warmup prompt repeated in the reading guide | The job has a separate `warmup` list. Only `prompts` is read. |
| A nine character prompt inside a longer caption | Short values require whole string equality. |
| A long prompt containing a closing tag in the reading guide | The HTML data escapes the slash. The two serialized spellings checked for long strings miss it. |
| A sentence ending with an IPv4 address followed by a period | The IPv4 pattern excludes a following dot. |

The record's `prompts[].text` is output. Ordinary input comes from the job or prompt set lookup. An unreadable job is silently ignored. Unknown custom inputs then have no coverage. Each run part is checked against its own secrets only. The combined index and HTML get the full set. Contrary to the question, the final HTML is checked for long text too. The separate renderer gets an empty secret set.

Collect the full set first, including warmups. Report unresolved input provenance. Compare decoded string values across all artifacts before serialization, then check the rendered files. Define a policy for short common words, such as requiring explicit review of ambiguous matches. Keep the four builds as negative tests. The supplied eleven runs built successfully. These counterexamples do not establish that the supplied site contains private text.

### H4. The Workers page prints a tracker-observed address

`nocturne/tracker/app.py:445-446,464`, `nocturne/registry/__main__.py:37-42`, `nocturne/dashboard/regview.py:28-32`, `server.py:116-119`, `static/app.js:325-327`.

The tracker stores a profile source as `agent@<peer address>`. I inserted a synthetic source of that form. `App.get("/api/registry", {})` returned it verbatim in the profile. Workers renders it in the From column. Link sources take the same API path. The plan response also includes raw provenance in `summary.sources` and `profile.sources` through `regplan.py:141-143`, `autoplan.py:450-466` and `planner.py:108-110`.

Return a source category to the UI. Keep raw provenance in private storage. Test the serialized API responses and the expanded Workers card with a synthetic source. Checking only fields named `observed` misses this.

### H5. Start run can drop the tracker needed by the second plan

`nocturne/dashboard/planner.py:58-66,94-110`, `jobs.py:292-303`, `nocturne/engines/torch_tp/hybrid_run.py:587-595`, `autoplan.py:290-294`.

I gave `jobs.build` a saved request for the operator and a tracker-only agent. The winning placement used the operator alone. The resulting command had `--auto --hosts m5,alice`, no `--tracker`, and `net=False`. The engine therefore skips the tracker peer merge and rejects the unknown host. This also happens when the first plan excludes an agent after a timeout. A run that fits locally can fail before launch.

Use the full candidate list for replan authorization and peer resolution. Alternatively pin the confirmed placement and its inputs. Decide the execution transport from the actual winner. Test the generated arguments through peer resolution with an unselected tracker-only candidate.

### H6. The current plan can use a profile the registry rejected

`nocturne/engines/torch_tp/regplan.py:217-228`, `autoplan.py:356-379,398`, `nocturne/registry/store.py:89-95`.

The lookup filters contradictory rows. The measurement fallback uses the returned object directly and labels it fresh even if the insert marked it invalid. I reused `kinds_profile(SHAPE, 0.05)` from the registry tests and made its one and three layer times eight and ten times its slope. The plan took 11.7 ms per layer with 93.2 ms for one layer. The source said fresh. History said invalid and the next profile lookup was empty. Direct fresh and cache measurements also reach the world before a successful validation is required.

Apply one validation rule before any measured profile enters candidate scoring, including alternative CPU modes. Keep the failed observation and reason. Retry once without the cache or exclude the candidate with an explanation. Extend the existing D1b5 test so the replacement measurement itself fails.

### H7. The copy can report a successful refresh while serving superseded records

`nocturne/registry/mirror.py:79-121`, `store.py:127-146,284-292`, `nocturne/dashboard/planner.py:136-148`.

I reproduced three independent cases with a temporary database and a history client.

- Reset the tracker history at the same endpoint. A forced pull succeeded and the old profile still won. A different body with the same host, kind, key, time and source was treated as already present.
- Return a later tracker ID with time 2.5 after a row with time 3. The tracker selects by insertion ID. The copy discarded the later row by timestamp. Clock differences between writers can also affect this comparison.
- Put one inventory before 500 newer link rows. The first pull reported a cut. The next pull reported success with no cut and the inventory was still absent. The dashboard ignores the first cut too. An existing copy can keep an obsolete value for a key outside that window.

Use a registry generation and stable remote row IDs. Page to a known checkpoint or fetch a complete latest-per-key snapshot. Reconcile remote rows separately from local-only rows. Keep incompleteness visible until repaired. A second identical body normally keeps the timing value, but it can change source and row time. Without a measurement time that changes freshness too. Local insertion order cannot represent both histories reliably.

### H8. A failed upload is counted as sent and skipped on the next attempt

`nocturne/registry/mirror.py:136-159,242-267`, `nocturne/dashboard/trackerview.py:194-202`, `planner.py:136-148`.

I let reads succeed and refused the profile POST. The first upload reported one sent and also recorded a failure. The next upload reported one kept and made no second POST. The existence check uses the local copy, where the unsent write already exists. The dashboard ignores `not_sent`. Another operator never receives the profile. The summary path has the same problem.

Track confirmed remote writes separately. Keep unacknowledged writes pending. Report sent counts only after acceptance. Check recovery with a second empty copy. Also make upload scope explicit. Every plan currently considers every non-agent peer, including unselected ssh machines.

## Medium

### M1. The storage cap is soft and can evict useful runs without meeting the limit

`nocturne/tracker/pushed.py:111-162`. I used a 1,024 byte cap and two 800 byte pages. Both writes succeeded. The run occupied 1,825 bytes including metadata in this check. Trimming always protects the current directory. Metadata alone has no cap check. Failed removal is counted as freed space. The default 1 GiB is larger than one normal run with two 16 MiB pages.

Check projected aggregate size including metadata and replacement deltas before committing. Reject a run that cannot fit before evicting others. Verify removals. A single normal write protects its own run. Separate requests for another run can evict it between row and page uploads. Test interrupted and interleaved publication.

### M2. Storage operations use different directory checks

`nocturne/tracker/pushed.py:27-30,108-148,173-189`. The write names are single plain components and the page names are fixed. The page read checks the resolved root and final file. The write, metadata scan and removal paths lack an equivalent rule for every parent directory. The temporary file also needs protection. This matters if the storage tree already contains filesystem links. The upload API itself does not create them.

Use one private storage root and a shared directory-relative helper that refuses symlinks throughout. Use exclusive temporary files and atomic replacement. Extend the existing file-link test to cover parents, metadata and cleanup. This is a static review of storage invariants.

### M3. The sandbox guarantee in the proposed amendment is too broad

`nocturne/tracker/pages.py:23-25,143-155`, `page.html:63`. Both local and pushed files get the header. The sandbox isolates origin and storage. Ordinary script fetches are restricted. Inline scripts can still control the displayed document, mislead visitors and navigate their own browsing context. A navigation request does not imply permission to read its response. The promise that the page can only display itself is too strong. See the [HTML navigation rule](https://html.spec.whatwg.org/multipage/browsing-the-web.html#allowed-by-sandboxing-to-navigate) and [CSP fetch fallback](https://www.w3.org/TR/CSP3/#directive-default-src).

Prefer a trusted renderer with validated data. Isolate arbitrary HTML on a separate origin and describe the remaining trust requirement. This conclusion uses the standards and source. I did not run a browser security test.

### M4. Guest publication has no benchmark-only check and masking is incomplete

`nocturne/dashboard/push.py:19-62,94-114,124-149`, `runs.py:21-24`, `static/app.js:522,546-550`. The form defaults to custom prompts. The follower watches terminal runs too. It sends existing HTML without checking the workload or regenerating the page. An external checkout with a matching session and run ID can select a different local record at completion. Metadata is sent separately without the HTML mask.

I checked 258 saved cards and 367 timelines beside records with prompts. I found no exact long prompt or answer match using the raw and JSON spellings from the site check. Current generators primarily include identifiers and counts. The warning that both pages always contain full prompts and answers is inaccurate. The card includes model key, workload name and file, labels, request IDs and phase details. The figures also render labels. The timeline embeds placement, model, clocks and host data. See `card.py:124-144,552-573,742-756`, `hybrid_run.py:850-852`, `timeline.py:1280-1289`.

Synthetic Windows home paths, hyphenated hardware addresses and IPv4 inside underscore-separated labels survived masking. A spaced home name was only partly masked. HTML replacement cannot clean text in an image. Bind completion to the original run directory. Publish from an approved field list, including image labels. Require explicit approval for non-benchmark or unknown workloads.

### M5. A successful agent measurement can be invisible to the same plan

`nocturne/registry/mirror.py:64-77,131-133`, `nocturne/net/netlinks.py:207-210`, `nocturne/engines/torch_tp/regplan.py:112-135,351-371`, `autoplan.py:362-365`.

With the mirror clock held inside the two second refresh gap, a stand-in link probe wrote both directions remotely. The check reported `probed=True`. The very next lookup raised “no link record”. A forced pull found both rows. An agent profile is also read immediately after a remote order. Invalidate the affected entries or await a forced pull after remote writes. Cover quick probes as well as slow ones.

### M6. Dashboard registry selection depends on whether the file already exists

`nocturne/dashboard/trackerview.py:121-130,190-202`, `planner.py:113-123,136-148`, `jobs.py:301-303`, `nocturne/registry/mirror.py:207-223`.

An existing plain database passed to a remote tracker is assumed to be the tracker's own. Refresh becomes a successful no-op. Conversely the dashboard defaults to a mirror even on the tracker host. In LAN mode the dashboard's explicit registry still disappears from plan and launch arguments because `via_tracker` returns an empty list. This leaves D0 row 3 open.

Use one resolver for the dashboard and subprocesses. Pass the chosen path even in LAN mode. Refuse an unrelated existing database for a remote mirror. Test new and pre-existing files on both paths.

### M7. A saved plan can price a LAN path after the pair moves

`nocturne/dashboard/planner.py:164-166`, `jobs.py:301-303`, `nocturne/engines/torch_tp/autoplan.py:315-319,380-387`, `regplan.py:265-282`.

The dashboard saves the first plan's links and reuses them as an explicit file. That disables the pair checks. File validation checks enabled steps without asking whether this pair still shares a home. If a worker moves between Plan and Start, the second search can still use LAN bandwidth. The live ladder can skip LAN and use the relay. Revalidate the home and endpoint identity on launch. Reprobe affected pairs or require a new plan.

### M8. Progress can stay at zero through a concurrent run

`nocturne/dashboard/jobs.py:158-181,203-210`, `nocturne/engines/torch_tp/coordinate.py:137-153`, `hybrid.py:1507`. With overlap, `generate_many` returns before the coordinator loop prints any counted token lines. Individual completions are logged earlier as `[hybrid] done`. The dashboard ignores those. A synthetic first completion of 30 tokens in three seconds gave no rate. Consume per-request completion events, exclude warmups and deduplicate the later summary. Test two slots with one still running.

### M9. Equal prompt labels can produce a false comparison claim

`nocturne/dashboard/site.py:145-154`, `site_page.html:155-158`, `jobs.py:318`. Two custom runs can both have `user_01` and equal token counts while asking completely different questions. The site hashes sorted labels, discarding content and order, then says the prompts are the same. Use the established workload identity from `runconfig.py:71-90`. When it is missing say only that the counts match.

## Low

**L1. Workers can label two different paths as LAN.** `nocturne/dashboard/trackerview.py:86-104`. With 99 MB/s forward on LAN and 1 MB/s back on relay, I got one LAN row and both rates. Reuse the directional handling of `placement/paths.py:107-121`. Show each direction's age and path.

**L2. A cancelled selection commits a zoom.** `nocturne/engines/torch_tp/lanes.js:280-310`. The Node harness began with the full 24,016 ms session 11 window. After Shift, move outside and cancel, the window began at 3,232 ms. Cancel and lost capture should discard selection. Track the active pointer ID and ignore other pointers. A normal captured release outside works by design. The harness stubs capture.

## Remaining checks and interpretation

- **Guest requests, Q1.** All four writes call `need_local` before reading input. Loopback and addresses owned by the tracker qualify without a key by design. Ordinary remote requests need the operator key. The remote refusal tests passed. The fixed dictionaries drop extra keys, including nested shipping fields. Allowed text fields can still contain arbitrary short text. Tracker-local live rows separately include a log tail. A local run takes precedence over a pushed one with the same identifiers. Removing the pushed copy does not withdraw a local page. See `tracker/app.py:102-127,196-207` and `tracker/pages.py:112-203`.
- **Work, Q5.** For `V3_r1_tp2_m5_loop_tl_r1` the independent device-state sum was 44.383818 s. The site gave 44.384 s, 138.7 ms per token for 320 tokens. The rank sum was 83.654842 s over a 53.060241 s window. Union per device matches `card.work_per_token` and is useful for device occupancy. It cannot establish arithmetic work, serialization on hardware or energy. Label it “device compute time per token, overlapping ranks counted once”. Give the two JSON aggregates distinct names. The pieces count still counts individual rank spans.
- **Home rule, Q6.** The registry picker requires a usable measurement for distinct agent hosts. I confirmed it keeps a recent LAN row without a new RTT. Equal public addresses are only a heuristic. Private and loopback observations share `tracker-lan`. The runtime ladder uses current candidates independently of measured bandwidth. A successful LAN connection can therefore carry traffic even if only relay timing was available at planning. See `placement/paths.py:11-66`, `registry/checks.py:11-24`, `net/ladder.py:45-57,80-106`. The dashboard also includes the current route address for ssh peers while `regplan.py:318-323` uses valid configured binds only. Align those inputs.
- **Outage and privacy, Q7.** A failed mirror read backs off for 30 seconds and serves existing rows. A partial pull can already have committed some hosts. Dashboard Plan refuses a failed forced refresh. CLI peer discovery and `whoami` can fail before cached inputs help. The filename tag separates endpoints. It provides no file protection. A scratch copy was mode 0644 under the test umask. Use an owner-only directory and database including SQLite side files.
- **Thresholds, Q8.** A perfectly linear 10 ms fixed cost plus 20 ms per layer gives 30 and 70 ms with `alone_ms=30`. The rule rejected it. `profile.py:252-260,351-360` explicitly models this intercept. Even a stable CPU profile can fail. This is a synthetic counterexample, with no estimate of real CPU incidence. Treat the threshold as a reason to repeat. Compare repeatability and a held-out depth before permanent rejection. New invalid rows are also omitted from `host_state` by the valid-only query, so a reason visible in history can be absent from the badge.
- **Read only, Q9.** The agent guard worked. The label applies only to tracker orders. LAN planning, local and ssh enrollment, launch, stop, receiver and Apply remain available through local handlers. The existing read-only test explicitly permits LAN arguments. Use a narrower label or guard every mutation if the document means the entire page. See `server.py:144-207`, `regview.py:109-123`. I found no direct observed field in normal peers, tracker or models responses. Configured tracker and advertised LAN addresses remain. Run errors and output are raw, `runs.py:170-172` masks only IPv4 in selected reasons, and local file links serve original records. The 30 saved network summaries I checked had no match under the site's address detector.
- **Lanes, Q10.** Both callers guard synchronous callbacks with `syncing` at `static/app.js:962-966` and `site_page.html:113-118`. The renderer alone always calls back. The wheel over the plot is consumed even at a zoom limit. The label area still scrolls and touch uses vertical panning. On session 11 `P3_all_r3` without the selection colors, all 5,246 initial drawing calls and the legend matched the base renderer.
- **Hashes, Q11.** I recomputed both revisions from Git blobs. Engine prefix changed from `1ef69edc03ea52` to `ff71645017dc47`. Networking stayed `80afab2f205242` and compute stayed `dad1580611c233`. Only `38562bf`, `8a75e41`, `d5fe1ca`, `7a58507` and `350b86e` touched hashed files. All five subjects begin with `[hash]`. They affect planning, probing, observation storage and presentation. I found no change to rank execution for a fixed placement. Preflight still requires matching engine versions.

## Verification

Used the main checkout's virtual environment with the worktree first on the Python path and the separate engine Python. Both imported the worktree package. These were focused reruns. The full-suite counts in `VERIFY_DASHBOARD.md` are the author's results.

| Check | Result |
|---|---|
| Repository Python, tracker mode, site, push, mirror, pushed pages and tracker registry tests | 104 passed |
| Engine Python, session 14 registry and page tests including Node | 74 passed |
| Temporary site from the repository presets | 11 runs, 8 presets, 126,352,234 bytes of run data |

To repeat the focused suites from the worktree root, set `REPO_PY` to the absolute path of the main checkout's `.venv/bin/python`.

```bash
PYTHONPATH="$PWD" "$REPO_PY" -m pytest -p no:cacheprovider -q tests/dashboard/test_{tracker_mode,site,push}.py tests/tracker/test_{mirror,pushed,registry}.py
PYTHONPATH="$PWD" ~/dev/nocturne-torch/bin/python -m pytest -p no:cacheprovider -q tests/bench/test_session14_{pages,registry}.py
```

No browser automation or fresh cross-home measurements were run. The small synthetic cases above were separate checks and are not added to the test counts. No implementation files changed.

## Answers (Claude Code, 2026-12-19)

Every finding is answered here. All eight high findings are fixed on the branch `dashboard-tracker`, each with a test that fails without the fix. The medium and low findings are fixed too, except the parts named under "stays open". Nothing was merged, deployed or run on a host. The tracker on the Air still runs the code from before part 7.

Hashed files changed in two commits of the answers: `fca44f1` (H6) and `0077d4f` (M5), both `[hash]`, both engine hash only. The networking hash and the compute hash are as before.

### High

| | What was done | Commit | Tests |
|---|---|---|---|
| H1 | With `--publish off` the page action "Show on the tracker's page" is refused and says how to turn publishing on. Removal works in every mode. A second start of the dashboard with another tracker or publish mode is refused, prints the settings that stay in force and names `--restart`. `/api/version` carries the settings. | `041c534` | `test_push.py`: `test_h1_with_publishing_off_the_page_action_sends_nothing_and_removal_still_works`, `test_h1_a_second_start_with_other_settings_is_refused_and_says_what_stays_in_force` |
| H2 | A run taken off the tracker's page is remembered and is not sent again by the retry. Each ended run is published by itself: a refusal (4xx) drops that run and says so, a busy tracker keeps it waiting, and neither holds the next run. One lock covers a publication and a removal. | `041c534` | `test_h2_a_run_taken_off_the_page_is_not_sent_again_by_the_retry`, `test_h2_a_run_that_fails_does_not_hold_the_next_one` (two cases) |
| H3 | The site check reads the warm-up prompts and the prompts of `job.json`. The texts of all runs are looked for in every piece of the site, `lanes.js` and the README too. A long text is found in decoded string values, so a closing tag or an escape does not hide it. A short text with a letter is matched as a whole phrase in the page texts unless a person listed it under `reviewed_short_texts`. An address at the end of a sentence is found. A run whose prompt text this machine does not hold stops the build, unless `--unchecked-inputs`. The 11 run site still builds and is byte identical to the build before the fix. | `43a5840` | `test_site.py`: the eight `test_h3_*` tests (eleven cases) |
| H4 | The registry answer of the Workers page and the plan answer give the writer of a record as its kind (`agent`), never as `agent@<address>`. | `166362e` | `test_review_part7.py`: the three `test_h4_*` tests |
| H5 | The run of a plan resolves every candidate of the plan's request, so `--tracker` is passed when any candidate is behind an agent, also when the winner is the operator alone. | `f96b46d`, `d9c45a9` | `test_h5_the_run_of_a_plan_keeps_the_tracker_when_a_candidate_that_did_not_win_is_behind_an_agent`; engine Python: `test_h5_the_hosts_of_the_run_command_resolve_through_the_trackers_peer_merge` |
| H6 | A profile measured for a plan, now or read from the cache, is held to the self contradiction rule before it prices anything. It is measured once more without the cache. A second contradiction ends the plan with the reason. With `--fresh`, a mode that contradicts itself is left out and named. | `fca44f1` `[hash]`, `d9c45a9` | engine Python `tests/bench/test_review_part7.py`: the three `test_h6_*` tests |
| H7 | The copy notes which of its rows is which row of the tracker and keeps the tracker's order, so the newest row of a key is the tracker's newest whatever the times say. The registry names a generation, and the last row read of a host is compared at every pull: another registry at the same address drops what was read and is read again. The history route takes `before=<row id>` and the copy reads in pages. A host that could not be read whole stays listed (`cut`) until a later read repairs it, and the plan names it. | `e582158` | `test_mirror.py`: `test_the_trackers_order_of_rows_rules_whatever_their_times_say`, the four `test_h7_*` tests (five cases) |
| H8 | A profile, a device summary or a link the tracker did not take waits in the copy, is the newest of its key there, is sent again before later reads and is counted as not sent. `upload` counts what the tracker took. A plan sends the records of its own hosts only, and says how many records were not taken and why. | `e582158` | `test_mirror.py`: the two `test_h8_*` tests; `test_review_part7.py`: `test_h8_the_plan_says_what_the_tracker_did_not_take_and_what_the_copy_does_not_hold`, `test_h8_a_plan_sends_the_records_of_its_own_hosts_only`; `test_dashboard.py`: `test_review_m7_h8_*` |

Two notes on H7 for the day of the merge. The tracker on the Air has no generation and no `before` until it is restarted with the new code. Against it the copy still works: a host with more than 500 rows is listed as cut and named in the plan. A copy file written by the older code is read again from the tracker, and the tracker's rows win (`test_h7_a_copy_made_by_the_code_before_the_review_is_read_again_and_the_trackers_rows_win`).

### Medium

| | What was done | Commit | Tests |
|---|---|---|---|
| M1 | The folder of the pushed pages never passes its cap. The line of a run counts. A run that does not fit alone is refused before anything is removed. A removal that failed frees nothing, and the write is then refused. | `a5fd613` | `test_pushed.py`: `test_review_m1_the_cap_is_never_passed_and_a_run_that_does_not_fit_removes_nothing` |
| M2 | One rule for a write, the list, a read and a removal: the pages folder, the session folder and the run folder must be real folders. A write goes to a new file of its own (exclusive, no link followed) and then in place of the target. Folders and files are made for their owner alone. | `a5fd613` | `test_review_m2_no_write_scan_or_removal_goes_through_a_link` |
| M3 | The wording of the proposed amendment 1 to ADR-011, of `docs/INTERNET.md` section 14 and of the pages now says what the sandbox does and does not do: the scripts cannot read the tracker's data, and they can still show false content and navigate the visitor's tab. It also says that no browser security test was run. | `e617890` | text only |
| M4 | The publisher does not send a page that holds a prompt or answer text of its run (16 characters and more; as it is, as JSON, as HTML), also when asked by name. A run whose prompt texts this machine does not hold sends its row by itself and its pages only on the operator's word for that run. The mask now finds an IPv4 address inside a label, a hyphenated hardware address, a Windows home folder and a home name with a space. The row is masked as the pages are. The warning texts were wrong and are corrected: I looked through 747 saved pages of 429 runs and none holds a long prompt or answer text. | `e617890` | `test_push.py`: the three `test_m4_*` tests |
| M5 | After an order of a plan made an agent write the tracker's registry (a link probe, a profile), the copy reads the tracker at once, not after its gap between reads. | `0077d4f` `[hash]`, `aee1d54` | engine Python: `test_m5_a_link_an_agent_wrote_on_this_plans_order_is_read_inside_the_gap_of_the_copy` |
| M6 | Without a tracker, the plan and the run get the registry file the page was started with. This closes D0 row 3 in LAN mode. A file that holds a registry of its own is refused for a tracker on another machine. | `7b290b9` | `test_review_m6_without_a_tracker_the_plan_and_the_run_read_the_registry_file_the_page_was_started_with`, `test_m6_a_plain_registry_file_is_refused_for_a_tracker_on_another_machine` |
| M7 | A plan in tracker mode keeps which of its hosts shared a network (host names only). Start run compares that with now and refuses with "Press Plan again" when a host moved. | `44ca47d` | `test_m7_a_plan_whose_hosts_changed_networks_does_not_start_a_run`, `test_review_m7_h8_*` |
| M8 | The progress counts a request when the engine writes that it ended (`[hybrid] done`), not when the summary is written. Warm-ups are left out and the later summary lines add nothing twice. | `fd281f6` | `test_m8_a_run_with_two_requests_in_flight_shows_progress_while_one_still_runs` |
| M9 | The site says "the same prompts" only when the workload ids of the two runs are equal (`runconfig.workload_of`). A run whose record does not establish its workload gets no claim. | `af2b8c4` | `test_m9_two_runs_use_the_same_prompts_only_when_their_workloads_are_equal` |

Stays open, medium:

- M4. A run started from another checkout with the same session and run id can still be picked at completion: the publisher finds a run by (session, run id) in the index of this checkout. Text inside an image is not read. Publication from an approved field list in place of masked HTML was not built.
- M4, the default. Whether pages go by themselves (`--publish pages`) or only on the button (`--publish live`) is Ohad's decision under amendment 1. Codex recommends `live`. I left the default as the task file set it.
- M6. With no `--registry`, the page keeps a copy also when the tracker is on this machine. This is on purpose: a scratch tracker on loopback must never make the page write this machine's own registry. The cost is one more file.
- M7. The check compares the grouping of hosts by network. It does not reprobe a pair, and it does not see a host that kept its network and changed its address inside it. The run's own ladder still decides the path it takes.
- M1. A run whose line is stored and whose pages are still on the way can be removed for another run. Its pages are then refused and the operator's side says so.

### Low

| | What was done | Commit | Tests |
|---|---|---|---|
| L1 | A pair whose two directions were read from different paths is shown as two paths, with the age of each. | `dab7926` | `test_a_pair_row_gives_the_path_a_run_takes_now_and_what_else_was_measured` (extended) |
| L2 | A range selection that the browser cancels, or whose capture is lost, zooms nothing. One pointer at a time: a second one is ignored. `lanes.js` is outside the code hashes. | `af2b8c4` | engine Python: `test_review_l2_a_range_that_is_cancelled_zooms_nothing_and_a_second_pointer_is_ignored` |

### Remaining checks

- **Q1, guest requests.** Agreed as read. The text fields of a row are now masked on the operator's side (M4). A local run still wins over a pushed one with the same names, and removing the pushed copy does not withdraw a local page: this only matters on a tracker host that also holds an experiments folder, which the layout of ADR-011 does not have. Stays.
- **Q5, work.** The label now says "device compute time per token, ranks of one device counted once", and `docs/DASHBOARD.md` section 15 says it is device occupancy, not arithmetic work or energy (`af2b8c4`). The two JSON fields keep their names (`compute_ms_per_token`, `device_ms_per_token`): the hand made site and its tests read them. Stays.
- **Q6, home rule.** Agreed: equal public addresses are a heuristic, and a LAN connection can carry a run that was priced on relay timing. The run record says which path each pair took. The dashboard and `regplan` do read different address lists for ssh peers (the current route address against the configured binds). Not aligned here: it would be one more change to a hashed file for a case that did not occur. Stays open, noted in `DEPLOY_DASHBOARD.md`.
- **Q7, outage and privacy.** The copy file and its SQLite side files are now mode 0600 (`e582158`, `test_the_copy_is_a_file_for_its_owner_alone`). The partial pull is gone: the rows of all hosts are written in one transaction after all of them were read. The command line still fails at peer discovery when the tracker is off, before the copy could help. Stays.
- **Q8, thresholds.** For a plan the rule is now a reason to repeat: one more measurement without the cache before the plan ends (H6). The stored record rule is unchanged, so a linear profile with a large fixed cost (10 ms plus 20 ms per layer) is still written not valid. The threshold came from the real gtx record of D1b, and I have no measured case of a stable profile that it refuses. A held out depth before permanent rejection is the better rule and is not built. A row written not valid is in `python -m nocturne.registry state` and in the history, and is not in the badge. Stays open.
- **Q9, read only.** The label now says "Read only for hosts behind an agent" and names what still works on this machine and over ssh (`af2b8c4`). Run errors and output on the local page are raw: the page is on loopback for its operator. The guest view gets none of them. Stays.
- **Q10, lanes.** No change beyond L2.
- **Q11, hashes.** Seven `[hash]` commits now: the five of part 7 and the two above. All touch `nocturne/engines/torch_tp/*.py` only. The list with what each changes is in `DEPLOY_DASHBOARD.md`.

### The recommendation

"Hold the merge and guest deployment" was right for `1c0ccf7`. The blockers named there (publishing controls, privacy checks, stale registry data, rejected measurements) are the findings H1 to H8, and they are fixed and tested on the branch. What still needs a decision before guests are invited is amendment 1 to ADR-011 and its default (`pages` or `live`). What still needs real hosts is in `DEPLOY_DASHBOARD.md`: nothing of this was run against the Air or the machines at Lior's home.

### Added after the answers (2026-12-19)

- H3, one more source of texts. In a clean checkout the three `AW_net_*` runs have no `job.json`, so the site build refused them for an unknown warm-up text. The check now also reads the workload file a record names, when this checkout holds that file with the sha256 of the record (`site.workload_prompts`). Test: `test_a_run_with_no_job_is_checked_by_the_workload_file_its_record_names_when_the_hash_is_the_records`. Five mutations of the rule are caught.
- The mutation check of the new code: 205 mutations, 202 caught at first, 205 after three more tests. `VERIFY_DASHBOARD.md`, "Step 2".
