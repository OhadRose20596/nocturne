# Session 14, part 0 review

**Hold section 3.** The tracker’s local-only order gate is bypassable in its production configuration. The operator can also ask its router to map a port outside the run range, and several failure paths lose the evidence needed to remove a mapping. These affect the conditions Ohad set for the first run between homes.

Reviewed `580f79d..a17024d` on 2026-12-09, including the additions in VERIFY_INTERNET section 8. The findings below describe that revision. Each has a source location and a check for the fix. Checks marked **observed** were run during this review. The other checks are regression criteria derived from the source. All router examples use fakes.

## High

**H1. A public HTTP request can acquire tracker-host privileges.** `nocturne/tracker/__main__.py:47`, `nocturne/tracker/app.py:51`, `nocturne/net/relay.py:205`. The front forwards HTTP bytes unchanged. The installed Uvicorn 0.56.0 trusts forwarded client information from its loopback peer by default. That peer is the front on *every* proxied request. Middleware can therefore replace the transport address and port before the application consults the front’s real-peer table. On a miss the application accepts the replacement address, and a local address passes every operator gate. HTTP keep-alive itself preserves the connection’s peer entry. A genuine direct connection to the inner listener is local because that socket binds to IPv4 loopback.

*Regression check*

Use the production Uvicorn configuration in the peer-identity regression. Assert that a synthetic outside transport peer remains outside regardless of request-supplied forwarding metadata, including on the second request on a connection. The existing outside-peer test at `tests/tracker/test_tracker.py:106` bypasses that middleware. Disable proxy-header processing on the inner server and make missing provenance fail closed for public-front traffic.

**H2. The order channel discloses job credentials to a caller claiming a worker name.** `nocturne/tracker/app.py:203`, `nocturne/tracker/app.py:232`, `nocturne/tracker/app.py:236`. A poll is bound only to the name of an announced host. The newest poll gets the full order arguments, including a job token for rank startup or collection. Results are bound only to a sent order ID. This gives a caller outside the traffic path access beyond the stranger capabilities in INTERNET section 11, even with H1 fixed.

*Regression check*

Model two worker sessions with the same display name. Only the enrolled session should receive that host’s orders or complete them. Bind delivery and results to a worker credential and keep job credentials out of unrelated sessions.

**H3. The operator’s router lacks the agent’s run-port restriction.** `nocturne/net/netrun.py:191`, `nocturne/engines/torch_tp/plan.py:308`, `nocturne/worker_agent/agent.py:226`. A placement supplies the local ports. Slot validation checks for duplicates, and the local operator passes each port straight to its mapper.

*Observed in this review*

A mocked local mapper received `add(50079, 'unit')`, one above the default range. The agent’s whole-list range check does work for internal ports. It checks the configured range, however, and has no assignment tying a particular port in that range to the named job. Validate the full placement and the run’s assigned ports before the first router call on any host. NAT-PMP can also grant a different **external** port, as the existing shifted-port test demonstrates. If both ends must be within the approved range, the implementation must decline and release an out-of-range grant. [RFC 6886 §3.3](https://datatracker.ietf.org/doc/html/rfc6886#section-3.3)

**H4. A lost mapping acknowledgement loses the cleanup obligation.** `nocturne/net/netrun.py:172`, `nocturne/net/netrun.py:145`, `nocturne/net/netrun.py:155`. If an agent maps successfully and the result times out, the error handler discards both the requested ports and the table read before the request. Teardown skips that host for unmapping and verification. Setup can continue.

*Observed in this review*

A fake tracker reporting a missing result saw only `list_ports, map_ports` across setup and teardown. The saved note contained only `error`. Record intent before dispatch and prevent a delayed acquisition from succeeding after job cancellation. An ambiguous outcome needs an idempotent release and an after-table even if the operator never learned which port succeeded.

**H5. Some exits after mapping skip operator cleanup altogether.** `nocturne/engines/torch_tp/hybrid_run.py:682`, `nocturne/engines/torch_tp/hybrid_run.py:690`, `nocturne/engines/torch_tp/hybrid_run.py:759`, `nocturne/engines/torch_tp/hybrid_run.py:776`. Default prompt loading and job construction run after mapping and outside a cleanup guard. An exception there bypasses `finish`. An interrupt during execution runs the rank-stop block but can unwind past the later `net_end`. A failed operator can leave its own ports open until lease expiry or a later cleanup without a run-end warning.

*Regression check*

With a fake mapper, raise a file-read error in `load_prompts` after `open_job`. Separately interrupt `run_coordinator`. Require both hosts’ release calls, job close and cleanup evidence in both cases. Establish the outer cleanup guard before acquiring the first resource.

**H6. An incomplete router table can certify a leftover mapping as clean.** `nocturne/net/portmap.py:144`, `nocturne/net/pathrec.py:94`, `nocturne/net/pathrec.py:154`. Enumeration treats every exception as end-of-table and silently stops at 256 entries. Cleanup only recognizes rows with the exact description `nocturne`. A timeout, clipped table, or rewritten description can conceal a run port.

*Observed in this review*

A fake first-entry timeout returned an empty list and `clean=True`. With an unavailable table and `held=[50071]`, the log explicitly said the process held no mapping. Distinguish complete, partial and unavailable tables. Match the acquired mapping identity and endpoint against before/after evidence. A known held port is a failed cleanup even if enumeration is unavailable.

**H7. Failed release or renewal can erase the last recovery record.** `nocturne/net/portmap.py:161`, `nocturne/net/portmap.py:205`, `nocturne/net/portmap.py:288`, `nocturne/net/portmap.py:296`. UPnP ignores the deletion return value. The mapper pops ownership before deletion, drops ownership on renewal failure and deletes the crash journal even if stale cleanup fails. Both bulk removal methods return a port as removed even when `remove` returned false. Some failures log locally, but a negative backend return can produce success without a warning. A lost renewal reply also leaves the old lease potentially active.

*Regression check*

Give a fake backend a retained live entry and return a failed deletion, then try a renewal timeout. Assert that the operator reports the outstanding port and a second cleanup can retry it from the journal. Persist unresolved and pending acquisitions until confirmed release or known expiry.

**H8. Link profiling hides teardown failures.** `nocturne/net/netlinks.py:154`. A failed agent unmap is silently swallowed. The probe closes the relay job, never reads an after-table, and can publish a successful measurement while its port stays mapped. A probe has no rank for the sweep to recognize as finished.

*Regression check*

Let a fake mapped probe complete, then have the fake tracker fail its unmap. Require the host, job, port, before/after evidence and an unresolved-cleanup warning in the result. This is a separate entry point from `hybrid_run`.

**H9. Collection lets a worker replace operator-owned evidence and publish active HTML.** `nocturne/net/netrun.py:366`, `nocturne/engines/torch_tp/operate.py:79`, `nocturne/tracker/pages.py:133`. Archive member checks reject paths and nonregular members. Every remaining basename is written into the common run directory, including names owned by the coordinator. The operator subsequently reads the coordinator result from that directory. The public file route serves any HTML there on the tracker’s origin and follows existing file symlinks. The upload limit also bounds only the supplied archive. Extraction accepts compression, reads each expanded member in full, and has no expanded-size or member-count budget.

*Regression check*

Use a temporary run with an existing coordinator sentinel, two host archives with the same benign filename, and an extra inert HTML page. Require the sentinel and both hosts’ artifacts to survive and only trusted generated pages to be publishable. Test extraction budgets using small fixtures and small limits. Isolate each host’s files and enforce ownership at publication.

**H10. Leaving can delete files that predated the join.** `nocturne/tracker/join.sh:52`, `nocturne/tracker/join.sh:65`, `nocturne/tracker/join.sh:88`. Leave recursively removes the venv, source, uv, bin, net and agent directories even without an installation marker. It also uses the ownership of `cache` to decide the fate of the separate `cache_cold` directory.

*Observed in this review*

In a fresh scratch home with only a pre-existing `.nocturne/bin/existing` sentinel and no marker, leave exited zero and removed the sentinel. Join itself can replace an existing source tree at line 116. Record ownership for each target and preserve pre-existing user files on both operations.

**H11. An accepted mapping order can run after agent shutdown releases its ports.** `nocturne/worker_agent/agent.py:404`, `nocturne/worker_agent/agent.py:230`, `nocturne/worker_agent/agent.py:424`. Orders run in daemon threads. Shutdown sets the stopping flag and removes the mappings currently held, but does not drain accepted orders. A pending map does not recheck that flag under the mapper lock.

*Observed in this review*

I paused a fake-router order just before it took the lock, let `stop()` finish, then resumed it. Port 50071 was held after shutdown. Serialize admission with shutdown and drain or cancel in-flight resource acquisition before the final release.

## Medium

**M1. The service lacks a handshake deadline and an admission limit across connections.** `nocturne/net/handshake.py:53`, `nocturne/net/handshake.py:78`, `nocturne/net/connector.py:74`, `nocturne/net/relay.py:173`. The 4 KiB first-frame size check precedes the body read. Blocking rank sockets restart the timeout on each receive. The relay has separate waits for the prefix, remaining header and body. The rank starts a thread for every accept and the front has no admission limit. The HTTP proxy branch also has no request-header deadline in the front. A token is unnecessary to occupy these resources.

*Regression check*

With a fake clock/reader and tiny configured limits, assert a single wall-clock deadline for incomplete handshakes and a fixed maximum of pending unauthenticated handlers. The relay’s per-job byte cap applies later.

**M2. Closing a job does not wake its unpaired handlers.** `nocturne/net/relay.py:55`, `nocturne/net/relay.py:96`, `nocturne/net/relay.py:109`. Writers enter the job’s close set only after pairing. A waiting half can remain until its peer disconnects or the pairing timeout elapses, normally 600 seconds. Closing in the interval between a pair being matched and its writers being registered also misses that pair.

*Regression check*

Close a fixture job with one pending half, then with a matched pair paused before registration. Both handlers should finish promptly. For an established splice the close set covers both writers. Ordinary pairing looks up the job before the link, rejects a third spliced half and applies backpressure through `drain`.

**M3. Finished orders can remain sent indefinitely or run twice after restart.** `nocturne/worker_agent/agent.py:373`, `nocturne/worker_agent/agent.py:400`, `nocturne/tracker/app.py:108`, `nocturne/tracker/app.py:217`. After five failed result posts, the agent drops the result and keeps the ID in its in-memory taken set. A later poll receives the redelivery and ignores it. TTL applies only while queued, and a poll can requeue and immediately mark the same order sent again. A restarted agent has an empty taken set and may repeat a side effect that already happened. A sent order whose agent disappears can also remain sent.

*Regression check*

Use a counting fake operation and drop result acknowledgements across the retry window. Repeat with an agent restart. Require one effect, replayable completion or an explicit terminal uncertainty, and bounded retention.

**M4. Two runs can release each other’s live mapping.** `nocturne/worker_agent/agent.py:264`, `nocturne/net/portmap.py:257`, `nocturne/net/netrun.py:126`. Agent unmap ignores the order’s job. Reacquiring an active port replaces its owner. Operator recovery checks the PID of the stale journal but deletes by port without checking whether a live run has since acquired that port. PID reuse can also suppress recovery of a dead run.

*Observed in this review*

An unmap naming a different job removed a live fake mapping.

*Additional regression check*

Give a dead and a live operator journal the same port on a fake router. Recovery must preserve the live owner. Reserve ports by run, including across processes, and verify ownership at release.

**M5. The sweep can remove a mapping while its run is starting.** `nocturne/worker_agent/agent.py:245`, `nocturne/worker_agent/agent.py:315`. A nonempty rank dictionary whose processes have all exited triggers immediate removal. Ending a run leaves that dictionary in place. Reusing the tag can therefore lose its new mapping before the first new rank registers. The 30-minute branch also does not distinguish a slow live setup from an abandoned one.

*Regression check*

With a fake clock, map a new generation of a previously stopped tag before registering its new ranks. Also advance a live setup beyond the grace interval. Keep a generation-specific setup lease or a heartbeat.

**M6. NAT-PMP uses the requested lifetime in place of the granted one.** `nocturne/net/portmap.py:84`, `nocturne/net/portmap.py:281`. The client reads the lifetime, returns only the outside port, and schedules renewal from its own 7,200-second setting. It also requests the internal port again even when the prior grant changed the external port. Deletion checks the response header/result but does not verify the echoed inner port and zero lifetime/outer port.

*Regression check*

Have a fake gateway grant 60 seconds and a different external port. Expect renewal near 30 seconds using the granted port, and validate deletion acknowledgements. The agent loop renews. The local operator mapper has no equivalent renewal loop for a long-running job. [RFC 6886 §§3.3–3.4](https://datatracker.ietf.org/doc/html/rfc6886#section-3.3)

**M7. A stale PID file can stop an unrelated process.** `nocturne/tracker/join.sh:28`. Join and leave treat a numeric, live PID as the worker and can escalate to a forced stop. Process identity and startup time are unchecked.

*Regression check*

The existing scratch test at `tests/tracker/test_join.py:47` actually puts a sleep process in the PID file and expects leave to terminate it. Invert that expectation for unrelated processes and check worker identity before signalling.

**M8. The Torch check can verify a different interpreter from the one executing orders.** `nocturne/tracker/join.sh:112`, `nocturne/tracker/join.sh:121`, `nocturne/worker_agent/agent.py:96`. The join checks the new venv, then starts an agent which can select an old `engine_python` from its config. The guest can pass the install check and run ranks with a different Torch.

*Regression check*

In the fake-installer fixture, configure a second engine interpreter reporting another version. Require a refusal or pin the effective engine interpreter to the one verified. The Host and normalized Torch base-version substitutions themselves pass through restrictive full-match grammars. Build suffixes are intentionally discarded.

**M9. Path finality can pass with incomplete evidence.** `nocturne/engines/torch_tp/hybrid.py:1257`, `nocturne/net/pathrec.py:20`, `nocturne/net/pathrec.py:64`. READY checks one control ID per remote rank. Missing data-link records do not fail the guard. The finality check sees only links present in its input and keeps the dialing end’s timestamp even if the other end recorded completion later.

*Observed in this review*

For same-clock synthetic end times 200 and 215 and first request 210, the reported moment was 200 and the verdict was true. Also omit both records of one expected data link while retaining the control records. Require the expected link set and both endpoints, or explicitly label the result as a dialer-only measurement. The rank-to-coordinator offset sign is correct, and both clocks use the same raw-monotonic convention. The timestamp is an estimate subject to clock measurement error.

**M10. Closing a relay job does not close its blob write authority.** `nocturne/tracker/app.py:309`, `nocturne/tracker/app.py:316`. Upload verifies the retained job token without checking the closed state, including after an upload begins. It also accepts any syntactically valid host and replaces its blob. Disk use across hosts/jobs has no quota or expiry here. The 512 MiB cap is per upload, and buffering chunks then joining them takes more memory than the blob itself.

*Regression check*

Use an in-memory job lifecycle and small payloads. Assert that close prevents new or unfinished uploads from being committed, different worker slots cannot overwrite each other, and retention has a bound.

**M11. The fixed benchmark bounds JSON length but not compute or memory.** `nocturne/net/orders.py:80`, `nocturne/worker_agent/agent.py:168`, `nocturne/engines/torch_tp/profile.py:152`. Dimensions, vocab, dtypes and thread counts are interpreted by the engine. A small valid JSON object can request allocations beyond the worker’s budget. The subprocess time limit cannot protect the host from those allocations. The `host_probe` dimension check at `orders.py:111` also lacks a bound on the matrix product size.

*Regression check*

Apply a tiny configured allocation budget and validate a shape exceeding it without starting Torch. Resolve approved catalog shapes or bound the dimensions, products and dtypes before launching the process. The fixed subprocess argv and JSON encoding avoid shell interpolation here.

**M12. Live pages can publish the router’s full before-table in log text.** `nocturne/net/netrun.py:261`, `nocturne/tracker/pages.py:120`. The mapping note contains the router’s LAN clients, forwarded ports and descriptions, including unrelated devices. It goes to the coordinator log, whose last 14 lines are returned verbatim by the public active-run API. This goes beyond showing progress bars and worker inventory.

*Regression check*

Put a harmless unique description into another device’s fake mapping. Keep it in the operator’s before/after evidence and assert it is absent from the public active response. Publish structured progress fields.

**M13. A ship-only run can report success with a corrupt cached slice.** `nocturne/engines/torch_tp/hybrid.py:1025`, `nocturne/engines/torch_tp/hybrid.py:1173`, `nocturne/engines/torch_tp/shipping.py:332`. Ship-only does not enable `verify_cache`. A cache hit of the expected size skips rehashing.

*Observed in this review*

Replacing a three-byte fixture with three different bytes gave a cache hit under the default and a miss with verification enabled. Enable verification for ship-only or narrow the promise before the day-before preload is used.

**M14. A reverse-only link probe misses a reachable path between homes.** `nocturne/net/netlinks.py:129`, `nocturne/net/ladder.py:97`, `nocturne/net/netrun.py:247`. The prober requests a mapping only for the mapped step. A real run also requests one for reverse. A dialer behind a home router can therefore be reachable in the run and appear unreachable in the profile used by the planner.

*Regression check*

Give the dialing host a fake dynamic mapping, put its peer in a different home, and compare the candidates for a reverse-only probe and run. They should agree for that direction.

**M15. Preflight can approve a guest with different networking code.** `nocturne/engines/torch_tp/hybrid_run.py:52`, `nocturne/net/netrun.py:315`. The hash covers Python files in the engine directory. It omits the connector, order rules, agent and mapper that enforce the section 3 conditions. A guest with an older copy of one of those modules can pass preflight after a networking-only fix on the operator.

*Regression check*

Compare two scratch source manifests that differ only in the mapper. Require incompatible builds to fail before mapping. Currently the hash comparison itself runs after acquisition at `hybrid_run.py:724`.

## Low

**L1. Wildcard bind validation compares spellings.** `nocturne/tracker/__main__.py:20`, `nocturne/net/relay.py:157`.

*Observed in this review*

With numeric resolution only, macOS resolved alternative IPv4 and IPv6 spellings to unspecified addresses that passed the predicate. Whether startup succeeds also depends on the separate loopback bind. Validate every resolved address before opening any socket.

**L2. Token and merged-peer file cleanup is incomplete on failures and concurrent tags.** `nocturne/net/netrun.py:214`, `nocturne/net/netrun.py:283`, `nocturne/net/netrun.py:405`, `nocturne/engines/torch_tp/hybrid_run.py:596`. Constructor or planning rejection can strand a private peer file. Shell token removal ignores a nonzero exit status, and the tag-prefix glob also matches another valid dotted tag. The normal creation mode is private, but a creation mode or shell umask does not repair an existing file’s permissions on truncation.

*Regression check*

Use a temporary net directory, a rejected plan, two tags where one prefixes the other, and a pre-existing file with broad permissions. Require exact-path removal, explicit cleanup failures, and mode 0600 for files in a 0700 directory.

**L3. The public job-stats route disagrees with the access table.** `nocturne/tracker/app.py:290`, `docs/INTERNET.md:52`. The GET handler returns counters, link endpoints and timings without a locality check. It omits the token.

*Regression check*

Compare the GET route’s policy with the POST and DELETE routes in the same table and add the expected access assertion.

**L4. The loopback figures support a narrower performance claim.** `experiments/session14_trust/VERIFY_INTERNET.md:153`, `nocturne/placement/paths.py:98`. Section 5 correctly qualifies the PP2 estimate. The approximately 2.95 ms difference from unrounded run means is relay versus **no tracker**. Relay versus the same tracker configuration ending direct is 1.49 ms. The three outbound probes retained roughly 62–67% of the direct rate, and the return direction roughly 50–55%. The cost on a home link is still a prediction. The plan text says every byte crosses the tracker host’s link twice even when the tracker is one endpoint.

*Regression check*

Compare the three pairs of run means separately and render the warning with `relay_local=True` and `False`. State which physical link each topology actually uses.

## Gate evidence and limits

- The requested repository suite passed **215 tests** in 68.41 s. The engine suite passed **16 tests** in 15.15 s. Each emitted one warning, for Starlette TestClient deprecation and a non-writable NumPy array in Torch respectively. The supplied commands used the repository venv and the separate engine venv. Bash 3.2.57 accepted the join script with `-n`.
- The archived equal-length LAN runs agree on prompt token sequences, the entire frames object, 74 decode steps, 2.0 frames and 3,112 bytes per decode step, and the sets of record and argument keys. Job and plan JSON match after normalizing the run ID. The two changed link counters are opposite ends of the same control direction, 1,524,814 versus 1,524,816 bytes. This is evidence for the measured placement. Default LAN execution still uses the old listener and PLAN fields. The planner adds path rows only when the supplied link profile contains path metadata. That explicit input can change the table without a tracker flag.
- In normal net-mode control flow, a final-direct link returns its direct socket from `Endpoint.open`, closes its relay socket and only then becomes an engine `Link`. There is no later socket switch. The saved LAN-final run counted 472 and 471 relay bytes for negotiation on its two links. The clock/coverage finding M9 affects what the report proves. One documentation correction at `docs/INTERNET.md:168` is that **control links open, PLAN is sent, then data links open** (`hybrid.py:1190`). All six saved performance runs had identical token sequences and decode-frame counts.
- The rank name’s slash is normalized in log filenames. Run tags exclude directory references and cold-cache names must match their run prefix and eight hex digits. Agent ranks and probes replace the tracker address in the order with their configured tracker. Their listen addresses are checked against loopback and their own interfaces. One remaining consistency check is to bind `start_rank.port` to `net.me.port` and the assigned slot. The net listener uses the latter (`connector.py:61`), so validating only the former cannot enforce that assignment.
- Router listing itself performs discovery and reads, with no add or delete. The agent’s `--no-map` list handler returns before discovery. Startup deliberately runs stale cleanup at `worker_agent/__main__.py:43`, so a restart with an old journal can contact the router to release a previous lease. The CGNAT test is a heuristic. The local operator constructs its mapper without the tracker-observed public address (`netrun.py:189`), so a public-address mismatch cannot be detected on that branch.
- The source bundle selected **119 files** in this checkout, all Python sources or the named planner JSON, with no source symlinks. The current saved run JSON contained no literal 64-hex job-token field in the scan. A run can contain private operational data, including router tables and shell command metadata. Four earlier run directories still contain ignored `peers_net.yaml` files with SSH fields, consistent with the historical note in VERIFY_INTERNET section 7. A new private merge goes under `~/.nocturne/net`.
- This review used source inspection, saved run records, loopback tests, scratch homes and in-memory router fixtures. The two-home runs, real mappings and a real Torch installation remain unverified. No application code was changed.

## Answers to the review (Claude, 2026-12-09)

The text above is the reviewer's and is unchanged. Everything below was added after it.
Every high finding is fixed, each with the regression check the finding names. Ten medium findings are fixed, one in part, and four are deferred with a reason. Every low finding is fixed.
Section 3 is still on hold. No real router was asked for anything in this work: every router in the tests is a fake.
Test files: `tests/tracker/test_tracker.py` (TT), `tests/tracker/test_join.py` (TJ), `tests/net/test_portmap.py` (TP), `tests/net/test_paths.py` (TPa), `tests/bench/test_session14_net.py` (TB, engine Python).

### High

**H1. Fixed.** The inner Uvicorn server runs with `proxy_headers=False` (`nocturne/tracker/__main__.py`). A request the front has no record of is `unknown`, never local (`TrackerState.is_local` in `nocturne/tracker/app.py`).
Tests: TT `test_forwarding_headers_do_not_make_an_outside_request_local` (the production server configuration, a synthetic outside peer, two requests on one connection) and `test_a_request_the_front_has_no_record_of_is_not_local`.
Mutation check: with `proxy_headers` back on, the first test fails.

**H2. Fixed.** The agent makes a random 64 hex key on its first start (`<root>/agent/worker.json`, mode 600) and sends it in the header `X-Nocturne-Worker`. The tracker binds a host name to the first key that announces it. Orders, results, heartbeats and uploads of that name need that key. The tracker stores only a digest (`<registry>.workers.json`). A leave gives the name back, and the tracker host can release a name.
The key travels in clear text. It is not a sign in (ADR-009): it keeps a stranger who knows a name away from that name's orders and from the job token inside them. A caller on the traffic path can still read it.
Tests: TT `test_a_stranger_who_knows_a_worker_name_gets_no_orders_and_no_job_token`, `test_the_name_binding_survives_a_tracker_restart_and_can_be_released`.

**H3. Fixed.** `check_run_ports` (`nocturne/net/netrun.py`) checks every port of the whole placement against the run range and against each agent host's own range, before the job is opened and before any router is asked. `PortMapper.add` refuses a port outside its range before the router call, for the operator's mapper too. An outside port that the router grants outside the range is released and declined.
Tests: TB `test_the_whole_placement_is_checked_for_run_ports_before_any_router_is_asked`, `test_the_operator_asks_its_router_for_no_port_outside_the_run_range`; TP `test_a_port_outside_the_run_range_never_reaches_the_router`, `test_an_outside_port_the_router_offers_outside_the_range_is_released_and_declined`.
The port of a rank is also bound to its job: see the gate note on `start_rank.port` below.

**H4. Fixed.** The mapping note is written before the order is sent. It names the run ports and holds the router's table from before the request. When the order gets no answer the note stays, with `error`. The end of the run then sends `unmap_ports` for those ports and reads the router again. The verdict of such a host is never "clean" without a readable table. On the agent, a mapping order that arrives after its job was unmapped is refused for 10 minutes, so a late order cannot map after the cancel.
Tests: TB `test_a_lost_mapping_answer_keeps_the_duty_to_unmap_and_to_look_again`, `test_a_failed_unmap_order_is_in_the_note_and_the_other_hosts_are_still_unmapped`; TPa `test_a_request_without_an_answer_keeps_the_duty_and_is_never_called_clean`; TJ `test_a_mapping_order_that_arrives_after_its_job_was_unmapped_is_refused`.

**H5. Fixed.** `hybrid_run.main` is now a guard around the run. The guard is set before the first resource is taken. Every way out (an error, an interrupt, a normal end) runs one release: close the job, remove the token files, remove the operator's mappings, unmap the agent hosts, read the routers again, write the record. Each step stands alone, so one that fails does not stop the others. The release runs once.
Tests: TB `test_an_exit_after_mapping_that_no_block_guards_still_releases_everything` (both cases of the finding: a file error in `load_prompts` after `open_job`, and an interrupt in `run_coordinator`), `test_every_way_out_releases_the_operators_mappings_once`, `test_a_step_of_the_end_that_fails_does_not_stop_the_others`.
Mutation check: with the guard switched off both cases of the first test fail.

**H6. Fixed.** A table read now has a status: complete, partial or unavailable, with the reason. UPnP tells the end of the table (error 713) from any other failure, and a table cut at the limit is partial. The cleanup verdict has three answers: clean, not clean, not proven. It matches a mapping by its identity (outside port, protocol, LAN address, inside port), not by its description. It needs a control: the table during the run must show the mapping, or the after table proves nothing. A port the process still holds is a failed cleanup whatever the table says. When the table is not complete, one read per run port can stand in for it.
Tests: TPa `test_an_incomplete_table_never_certifies_a_cleanup`, `test_one_call_per_port_can_stand_in_for_a_table_that_is_not_complete`, `test_a_host_that_never_asks_its_router_is_clean_without_a_table`; TP `test_a_table_that_could_not_be_read_is_not_an_empty_table`, `test_a_table_that_hides_a_held_mapping_is_partial`.

**H7. Fixed.** A mapping stays on record until the router confirms the removal or the lease has ended. UPnP removal checks the return value, and "no such entry" counts as removed. A failed removal keeps the record and is tried again. A failed renewal keeps the record, is tried again each minute, and is dropped only at the end of the lease. The journal is written before the request, so a crash between the request and the answer leaves a name. `remove_job` and `remove_all` return only confirmed removals, and the operator reports the rest as outstanding.
Tests: TP `test_a_failed_upnp_removal_is_reported_kept_and_tried_again`, `test_a_failed_renewal_keeps_the_mapping_on_record_until_its_lease_ends`, `test_a_lost_renewal_answer_may_have_renewed_the_lease`, `test_cleanup_forgets_a_mapping_only_when_its_lease_has_ended`, `test_a_request_with_no_clear_answer_is_on_record_and_settled`, `test_a_crash_between_the_request_and_the_answer_leaves_a_name`, `test_a_mapping_that_is_already_gone_counts_as_removed`; TJ `test_a_failed_removal_at_the_end_of_a_run_is_reported_and_stays_on_record`.

**H8. Fixed.** The link prober always sends the unmap, reads the routers after it, and keeps the evidence per probe: host, job, pair, step, ports, the unmap answer, the tables before, during and after, and the verdict. A mapping that is left is in the result and in the log, and the command exits with code 2. `--cleanup-out FILE` writes the full evidence. The profile file holds a summary with no table.
Tests: TB `test_a_link_probe_that_cannot_unmap_says_so_with_the_evidence`, `test_a_link_probe_that_unmaps_records_a_clean_router_and_reverse_maps_like_a_run`, `test_the_probe_command_exits_with_2_when_a_mapping_is_left`.

**H9. Fixed.** Collection from an agent host takes only the files of that host's ranks. A file that exists is never replaced. Any other member goes to `from_<host>/` or is refused, and the log says which. Extraction reads a plain tar only (no compressed stream), checks the whole archive before it writes, and has a budget of members and of bytes. The page route serves two names only, `run_card.html` and `timeline.html`, from the run folder itself, and follows no symlink.
Tests: TB `test_a_collected_archive_cannot_replace_the_operators_files_or_another_hosts`, `test_extraction_has_a_budget_of_members_and_of_bytes_and_reads_no_compressed_stream`, `test_the_operator_takes_from_an_agent_host_only_its_ranks_files`; TT `test_only_the_two_generated_pages_of_a_run_are_served`.

**H10. Fixed.** The join records what it made, one flag per target (`agent/joined.env`). Leave removes only those targets. With no record, leave removes nothing. `cache_cold` has its own flag. Join refuses a source tree or a venv that was there before and that it has no record of.
Tests: TJ `test_leave_without_a_record_of_a_join_removes_nothing`, `test_join_then_leave_keeps_every_file_that_was_there_before`, `test_join_does_not_replace_a_source_tree_it_did_not_make`.

**H11. Fixed.** A mapping order takes the mapper lock and checks the stopping flag under it. `stop()` takes the same lock, so an order either finishes before the final release or maps nothing. No order is accepted after stop, and no rank starts after it.
Tests: TJ `test_a_mapping_order_that_waited_while_the_agent_stopped_maps_nothing` (the reviewer's sequence: the order is paused before the lock, `stop()` ends, the order resumes), `test_no_rank_starts_after_the_agent_stopped`.

### Medium

**M1. Deferred.** No handshake deadline across reads and no limit on pending handlers yet. It costs a stranger no token to hold a slot. It is a denial of service limit, inside what ADR-009 defers, and it does not touch the conditions of section 3 (ports, cleanup, tokens). It is listed in `docs/INTERNET.md` section 12.

**M2. Deferred.** A waiting half of a closed job still waits for its peer or for the pairing timeout. The effect is a held socket on the tracker host for up to 600 s. Listed in `docs/INTERNET.md` section 12.

**M3. Deferred.** An order can still run twice after an agent restart. Two orders have side effects that matter here. A repeated `start_rank` fails on the port that is in use, or is refused after stop (H11). A repeated `map_ports` for a job that was unmapped is refused (H4), but only while the agent lives: the list of closed jobs is in memory. An agent that restarts can therefore map a port again after its run ended. Its sweep removes that mapping when no rank of the job starts within 30 minutes, and the lease ends it within two hours. A durable order log on the agent is the full fix and is not built. Listed in `docs/INTERNET.md` section 12. The rule for section 3 is in `VERIFY_INTERNET.md` section 9.2.

**M4. Fixed.** `unmap_ports` names its job and removes only that job's mappings. The operator's leftover recovery does not touch a port that a live journal on the machine names (another operator, the agent). A journal whose pid went to a younger process counts as a dead operator's file.
Tests: TP `test_removal_by_job_leaves_another_jobs_mapping`; TB `test_a_dead_operators_file_does_not_take_a_port_a_live_run_holds`, `test_what_a_killed_operator_left_is_removed_before_the_next_run_maps`.
Limit: two live operators on one machine that ask for the same port are not kept apart by a reservation. The second takes the mapping over and the log says so.

**M5. Fixed in part.** A run that reuses a tag gets a new generation: `map_ports` drops the ended ranks of the old one, so the sweep does not remove the new mapping.
Test: TJ `test_the_sweep_does_not_end_the_mapping_of_a_run_that_reuses_a_name`.
Not done: the 30 minute grace is still a fixed time, with no heartbeat. The ranks of a run start right after the mapping and before any weight moves, so a live setup has a rank within seconds. A grace that ends means the operator stopped between the two orders.

**M6. Fixed.** NAT-PMP returns the granted lifetime and the mapper renews at half of it, for the port the router granted. A removal is confirmed only when the answer echoes the inside port with lifetime zero. The operator's own mapper now has a renewal loop for a long run.
Tests: TP `test_the_lifetime_the_router_gives_sets_the_renewal`, `test_natpmp_removal_needs_the_routers_confirmation`; TB `test_the_operator_renews_its_own_mappings_while_a_run_lasts`.

**M7. Fixed.** The script signals a pid only when it is the agent: the start time matches the one written at the join (`agent.start`), or the command line is the agent's.
Test: TJ `test_an_old_pid_file_does_not_end_another_process` (the expectation the finding asked to invert).

**M8. Fixed.** The join starts the agent with `--engine-python` set to the interpreter it has just checked.
Test: TJ `test_join_installs_the_coordinators_torch_version_and_no_other` (the agent's command line).

**M9. Fixed.** The READY guard needs a path record from both ends of every expected link, data links included. The moment of a link is the later of its two ends, and the record says which end set it. A link with one end on record cannot pass the finality check, and the card says so.
Tests: TB `test_no_request_runs_when_one_end_of_a_data_link_left_no_record`; TPa `test_a_link_is_final_when_its_later_end_is` (the reviewer's 200, 215 and 210), `test_a_link_with_one_end_on_record_cannot_pass_the_check`.
The moment is still an estimate, within the error of the clock measurement.

**M10. Fixed in part.** An upload to a closed job is refused, also one that was on its way when the job closed. An upload needs the worker key of its host name, so one worker cannot replace another's blob.
Not done: a quota across hosts and jobs, expiry of blobs, and the buffering of an upload in memory. Listed in `docs/INTERNET.md` section 12.

**M11. Deferred.** The benchmark order has no budget on the product of its dimensions. The orders come only from the tracker host, which the worker already trusts to start ranks. A budget on shapes belongs with the catalog of approved shapes, which is not built. Listed in `docs/INTERNET.md` section 12.

**M12. Fixed.** The log line of a mapping is a summary: the backend, the NAT kind, the outcome per port and the number of entries. The table and the router's outside address stay in `record.json`, which no page serves.
Test: TB `test_every_way_out_releases_the_operators_mappings_once` (another device's port and the outside address are not in the log).
Not done: the active run API still returns log lines, not structured fields.

**M13. Fixed.** A ship-only run turns `verify_cache` on, so a cache hit is rehashed.
Test: TB `test_a_ship_only_run_asks_the_ranks_to_hash_a_slice_they_already_hold`.

**M14. Fixed.** The prober asks for a mapping for the `reverse` step as a run does.
Test: TB `test_a_link_probe_that_unmaps_records_a_clean_router_and_reverse_maps_like_a_run`.
This widens the open question to Ohad: a probe of `mapped` or `reverse` asks a real router for ports 50077 and 50078. Until Ohad answers, probes run with `--paths lan,relay` only.

**M15. Fixed.** The inventory of an agent carries two hashes: the engine and the networking code (`nocturne/net`, `nocturne/worker_agent`). The operator compares both before the job is opened and before any port is mapped.
Test: TB `test_a_worker_with_other_networking_code_is_refused_before_any_port_is_mapped`.
Consequence: every guest and the scratch agent must join again after this commit.

### Low

**L1. Fixed.** The bind check resolves the text as a number and refuses when any result is an unspecified address, before a socket is opened. A name that is not a number is refused too. Test: TT `test_every_spelling_of_all_addresses_is_refused`.

**L2. Fixed.** Private files get mode 600 also when the file existed. Token files are removed by their exact names and a failure is reported. A rejected placement leaves no private peer list.
Tests: TB `test_private_files_are_narrowed_and_a_rejected_placement_leaves_none`, `test_token_files_are_removed_by_their_exact_names_and_a_failure_is_said`.

**L3. Fixed.** `GET /api/jobs/{job}` is for the tracker host only, as the table in `docs/INTERNET.md` says. The assertion is in TT, with the other routes of the table.

**L4. Fixed.** `VERIFY_INTERNET.md` section 9 restates the loopback figures as the reviewer gives them, and says the cost on a home link is a prediction. The plan warning now tells a pair with both ends away from the tracker host (the link is crossed twice) from a pair with one end on it (once).
Test: TPa `test_the_relay_warning_of_a_plan_says_which_link_the_bytes_cross`.

### Gate notes

- The order of links in `docs/INTERNET.md` now reads: control links, PLAN, data links.
- `start_rank.port` must be inside the agent's range and equal to `net.me.port` of the same order. Test: TJ `test_a_rank_starts_only_on_the_run_port_its_own_candidate_names`.
- The operator's own mapper still has no outside observer for its public address, so a carrier NAT on the operator's side is not detected on that branch. This is a stated limit in `docs/INTERNET.md` section 12.
- Still unverified, as in the review: the two home runs, real mappings on a real router, and a real torch installation by the join script.
