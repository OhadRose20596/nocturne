# Nocturne. Current project context

Updated: 2026-12-12. This is a handoff note. It is not an ADR and not an experiment report. Older context is kept below.

## State on 2026-12-12, evening (a join is cold; the M5, the Air and the Surface in the registry)

1. **Ohad's decision, 2026-12-12: the test when a host joins runs no benchmark.** It records the operating system, the GPU or CPU, the memory (the total, and what is free then) and the links. This reverses "profile at join" of 2026-12-09. Both are in `docs/PLANNER.md` section 13. The record is `experiments/session14_trust/VERIFY.md` section 22.
2. The commands now:
   - `~/dev/nocturne-torch/bin/python -m nocturne.registry enroll HOST` is the join: inventory, free memory, links. Seconds. It takes no benchmark option.
   - `~/dev/nocturne-torch/bin/python -m nocturne.registry bench HOST` is the fixed test (the device summary and the profiles), only when the operator wants it. `--budget-s 0` for the whole catalog.
   - The tracker asks an agent for no benchmark at its announce (`--bench-at-join` restores that). The dashboard's background joins a host with no inventory and starts no benchmark. The Workers page has "Join now" and "Benchmark".
3. A host that only joined has no compute number. The planner measures the one shape of a request on it at the first request and keeps the result. That rule existed. An estimate of the rate from the cold facts alone is not built; it is a planner change and needs its own design step.
4. Why: the Surface. Its device summary alone ran about 16 minutes and the enroll cut it at 15, with nothing stored. The summary does not bound one measurement on a slow CPU. Not fixed: the repair is in `profile.py`, which is in the compute code hash.
5. The registry on the M5: the M5 and the Air hold the whole catalog (12 profiles each, fresh). The Surface is joined with no benchmark. gtx and pc did not join. Links of the three pairs were measured three times; one 2 MiB probe on this Wi-Fi moves by a factor of up to 2.7 between runs.
6. Checks: 530 passed and 18 skipped (repository Python), 958 passed and 11 skipped (engine Python), mutation check 73 of 73. No hash changed, so no host has to pull for a run.
7. Traps of the day: the join script must not run on the Air (git in its iCloud copy waited 17 minutes; apply an older report of the Air instead, or fix its two addresses). The entries of the M5 and the Air in `~/.nocturne/peers.yaml` still pointed at the hotspot network from the demo. Two enrolls at once disturb each other's links.
8. Open: gtx (turn it on, pull, `enroll gtx`). The cold estimate of item 3. The summary bound of item 4. The probe port question of part 0. Part 2 (`02_VALIDATE.md`) was not started.

## State on 2026-12-12 (session 14, part 1: the Codex review of `8ff99de`, every high finding fixed; M5 only)

1. The review is `experiments/session14_trust/REVIEW_CODEX.md`: 6 high, 16 medium and 4 low findings. **All six high findings are fixed, each with regression tests that fail on `8ff99de`.** Fifteen medium findings are fixed and M7 is fixed in part. The four low findings are fixed. The answers are at the end of the review file. The record of the checks is `VERIFY.md` section 21. **Part 2 (`02_VALIDATE.md`) has not started. Section 3 of `03_INTERNET.md` is still on hold until Ohad says start.** Nothing here touched a router or another machine.
2. What the fixes change for whoever plans a run (`docs/PLANNER.md` section 13, new 13.9):
   - Stale and wrong are two things. A stale record is read and marked. A record of another device kind, shape, machine or thread count is never read, also when nothing else exists. A field an old record does not hold is listed as "not verified".
   - An estimate rests only on fresh records of the device the run uses.
   - A pair has one path: the first of the ladder that the pair may take now and that is usable both ways. The LAN link is read only for two hosts in one home. A failed probe is a row of its own, so the older link of that path is no longer read.
   - One name is one machine. A second machine under a name is refused (the tracker answers 409). To move a name: `python -m nocturne.registry release NAME`, or `enroll NAME --new-machine`.
   - A `--profiles` or `--links` file still wins, and is now held to the same rules. A link file with relay or mapped links needs `--tracker` (and `--paths` when fewer steps are on); a LAN plan refuses it.
   - `--no-checks` measures nothing.
3. What the fixes change in the accounting and the pages (`docs/MEASUREMENT.md` sections 17 to 23):
   - Critical compute and its window hold the same timed requests. A partial trace is flagged, and the card prints "trace not complete" with the reasons.
   - Prefill is told by the prompt length, so a prefill step of one token is prefill.
   - A wait with a rank that has no clock measurement is not split, and its frames have no line in flight.
   - A flight whose read start was not recorded is dashed. New runs record it on every link.
   - The loader refuses a row of the wrong types and a file that leads outside the run folder.
4. Corrections to item 5 of the note of 2026-12-09 below (the note is left as it was):
   - "0.18 ms per all-reduce" is the whole change of turning the recorder on, spread over the 57 all-reduces of a token (10.91 and 9.93 ms per decode token). It is not a measured cost of the device sync, and the runs do not show that it is a constant.
   - A decode step of 7B in a group of two has 57 all-reduces, not 56. Carry the floor per exchange: 52 µs, so 2.96 ms per token. The gloo row is another amount of work; it shows only that a library collective is not faster on this link.
5. Checks after the fixes: repository suite 524 passed and 18 skipped; engine suite 954 passed and 11 skipped; mutation check 65 of 65 caught (the numbers after the order fix of section 21.6); the old gate holds (`G2_gate_rvwcode_r1` against `G1_gate_endcode_r1`: same tokens, frames and bytes per decode step).
6. **Before part 2:**
   - Every host needs `git pull`. All three hashes changed: engine `1ef69edc03ea...`, compute code `dad1580611c2...`, networking code `d0e1b5bc6724...`.
   - Every agent and every guest joins again.
   - Every LAN host enrolls again (`~/dev/nocturne-torch/bin/python -m nocturne.registry enroll HOST`; it needs the engine Python): the compute code hash changed because a profile now records its thread count. **The M5 is done** (2026-12-12, the whole catalog, 1161 s, `m5: fresh`, `VERIFY.md` section 21.5). The Air, gtx and the Surface are not.
   - The order of the fixed test is fixed: a stored type the device summary did not measure (Q5_0) is priced by the nearest measured type of its family, so a first enroll with the 300 s budget runs the cheapest benchmarks first (`VERIFY.md` section 21.6). No hash changed for it.
7. Deferred, with the reason: a frame number from the sender (M7). It changes the bytes of every frame, so it cannot go into a step that must keep the old gate.
8. Still open from part 0: may the link probe map ports 50077 and 50078 on the two home routers. Until the answer, probe with `--paths lan,relay`.

## State on 2026-12-09, evening (session 14, part 1: the registry, the accounting, the timeline; built and run on the M5 only)

1. The work prompt is `experiments/session14_trust/01_BUILD.md`. Parts A, B and C are done, one commit each (`fa0cefe`, `5c74d28`, `ad69f78`), and a closing commit with the numbers of the loopback runs. The record is `experiments/session14_trust/VERIFY.md`. **Part 2 (`02_VALIDATE.md`) has not started. Section 3 of `03_INTERNET.md` is still on hold until Ohad says start.** Nothing in part 1 touched a router or another machine.
2. **Part A, the registry.** A host is profiled once, when it joins, and a request only decides. One store (`nocturne/registry/store.py`, append-only SQLite) and two enroll paths into it: over ssh for a LAN host (`python -m nocturne.registry enroll HOST`), by the agent's `fixed_test` order for an agent host. `plan --auto` and `hybrid_run --auto` read profiles and links from the registry by default; `--profiles` and `--links` are no longer required and still win when given. A record is used only when the host, the device, the torch version, the compute code hash and the shape agree. A shape that was not measured is estimated, and the table says "estimated" or "estimated, low confidence". Links are per (pair, path): the planner takes the LAN link for hosts on one LAN, else the best measured direct path, else the relay link, and the table says which. `docs/PLANNER.md` section 13.
3. **Part B, the accounting.** The card no longer lets a reader add the compute of ranks that work at the same time: `critical_compute_s` is the compute on the path of a request (`docs/MEASUREMENT.md` section 17). Every share has its seconds first. Every frame is checked at both ends (3,091,703 frames of session 11, none differs). New tools: `tpcost` (the parts of one all-reduce), `arfloor` (the floor of the all-reduces of one token with no model, and gloo as a reference), `profile bench --share` (is half a layer half the cost). The NVLink reference is written and not run (`experiments/session14_trust/nvlink_reference/`).
4. **Part C, the timeline.** Two lanes per device (compute above communication), a send block, a line for the frame in flight, a receive block, a hatched wait. One renderer (`lanes.js`) for `timeline.html`, the dashboard run page and the explorer export (`python -m nocturne.engines.torch_tp.explorer`). Requests take the Okabe and Ito colors and a number. Every color of every page and chart is in `palette.py`; `palette_check` simulates the three color vision deficiencies; a test greps for a color anywhere else. A table of seconds, critical compute and bytes per link under every timeline.
5. Numbers of the M5 loopback (function checks, not result rows; `VERIFY.md` sections 12 to 15, the note in `experiments/RESULTS.md`):
   - The cost of the recorder (36 runs): a TP group of two loses 15 percent on 1.5B and 6 percent on 7B with `--timeline`, about 10 ms per decode token on both, 0.18 ms per all-reduce. One rank and a pipeline lose nothing that three runs can show (about 1 percent on the 1.5B pipeline). Compare TP runs with the recorder in the same state. The 7B runs swapped on the M5 (24 GB, applications open) and were steady all the same.
   - Where a TP all-reduce goes on loopback (`tpcost`): on 1.5B 1.1 ms, of which the device works 0.36 ms, the copies and the sum take 0.4 ms and the wait 0.1 ms. Over Wi-Fi in session 11 the same all-reduce took 10 ms, 6 to 7 ms of it the wait.
   - The floor: 56 exchanges of one hidden state of 7B take 2.9 ms on loopback over our transport (52 µs each). The same over gloo takes 27.9 ms.
   - The share factor on the M5: half a quantized layer costs half. Half a bf16 layer costs 1.23 times its share on 7B and 1.54 times on 1.5B once the rank's own all-reduce work is counted (about 1.1 ms per layer that does not shrink with the share).
6. The old gate holds: a LAN run with none of the new options has the same tokens, frames and bytes per decode step as before part 0 and before part 1 (`VERIFY.md` section 18). Net mode runs on loopback pass their tests.
7. Tests: the repository suite and the engine suite pass (`VERIFY.md` section 20). Mutation check of `freshness.py` and of the critical compute functions: 32 of 32 caught.
8. **Before part 2:**
   - Every host needs `git pull`. The engine hash changed (`93d6600e7a37...`), so a rank of the old code is refused. The compute code hash is `6e604b4b28c4...`; a profile stays fresh until one of its seven files changes.
   - Every guest and every agent must join again (the agent now runs the fixed test and sends its records to the registry).
   - Every LAN host must enroll once: `python -m nocturne.registry enroll HOST`. The old caches were imported as stale rows; the planner does not use a stale profile without saying so.
   - Ohad runs the Codex review: `experiments/session14_trust/REVIEW_REQUEST_CODEX.md`. Every high finding is fixed before part 2.
9. Still open from part 0: may the link probe map ports 50077 and 50078 on the two home routers. Until the answer, probe with `--paths lan,relay`.
10. Limits of part 1, said plainly: one machine; the between-host halves of B4 to B7 wait for part 2; an agent host was enrolled only with an agent on loopback; the first enroll stops at its time budget (300 s) and the whole catalog takes 14 to 19 minutes on the M5; the cost model of the planner is unchanged and the share factor is stored, not used.

## State on 2026-12-09 (session 14, part 0: runs over the internet, built and tested on the M5 only)

1. The work prompt is `experiments/session14_trust/03_INTERNET.md`. Sections 0 to 2 are done: the design (`docs/INTERNET.md`), the code, the tests. **Section 3, the runs between two homes, has not started.** Nothing has crossed a home router yet.
2. New: a tracker (`python -m nocturne.tracker`), a worker agent with outbound connections only (`python -m nocturne.worker_agent`), a connectivity ladder per link (lan, mapped, reverse, relay), a relay inside the tracker, port mapping (UPnP, NAT-PMP, by hand), `hybrid_run --tracker HOST:PORT [--paths ...] [--ship-only]`, a link profile per path type (`python -m nocturne.net.netlinks`), one command to join and to leave (`docs/GUEST_JOIN.md`), a read only page on the tracker's port.
3. A run without `--tracker` sends the same frames and bytes as commit 580f79d (`VERIFY_INTERNET.md` section 3). The engine hash changed, so every host needs `git pull` before its next run.
4. Decisions: ADR-005 is superseded and ADR-009 accepted with an amendment (no VPN, security deferred). **ADR-010 (tracker, agent, ladder) is accepted by Ohad (2026-12-09): the tracker host is the M5 for now, and the operator of a net mode run must sit on the tracker's machine. Lior has not signed yet.**
5. Not built: TCP hole punching, PCP. Not run: any real router mapping, Linux, WSL2, a second home. The operator of a net mode run must sit on the tracker's machine.
6. Found on the M5: its default route goes through a VPN tunnel while the work VPN is on; the macOS application firewall blocks incoming connections to an unsigned Python, so the `lan` step fails after 3 s and the link falls to the relay; `~/.nocturne/peers.yaml` gives m5 a bind address of an old hotspot.
7. The Codex review of `a17024d` (`experiments/session14_trust/REVIEW_INTERNET.md`): 11 high, 15 medium and 4 low findings. Every high finding is fixed, each with its regression test. Ten medium findings are fixed, M10 in part, and M1, M2, M3 and M11 are deferred with a reason. Every low finding is fixed. The answers are at the end of the review file; the state after them is `VERIFY_INTERNET.md` section 9. **Section 3 is on hold until Ohad says to start.** Still needed for it: a forwarded port for the tracker on Ohad's router.
8. Ohad's answers of 2026-12-09, which are the rules of section 3:
   - Real port mappings are allowed in section 3 only: Ohad's and Lior's home routers, run ports only, the lease as built (2 hours, renewed at half). The router's table is recorded before and after every run in `VERIFY_INTERNET.md`. The run does it by itself (`network.mapping[host].router_before`, `router_after`, `cleanup`); `python -m nocturne.net.portmap md RECORD.json` prints the Markdown.
   - Closed on the way (they could have left a mapping on a real router): an agent maps only inside its run port range 50070 to 50078, and the link probe's ports moved into it (50077, 50078); the operator removes the mappings of its agent hosts on every way out; an agent removes a mapping when its run's ranks have ended or none started within 30 minutes; a killed operator's mappings are removed by the next run that maps.
   - The supervisor's machine joins with `--no-map`. Its agent then never asks its router, not even for the table.
   - A link moves from the relay to a direct path during setup, never during decode. The moment is recorded per link. Tokens per second count requests only, after every link is final; the card says so (`docs/INTERNET.md` section 7).
   - The join script installs the coordinator's torch version, pinned. Start the tracker with `--engine-python ~/dev/nocturne-torch/bin/python` or `--torch 2.14.1`; without one of them no guest can join.
   - The guest rehearsal (3.4) hides `uv` from `PATH`, so the branch that downloads it runs.
9. Records: `experiments/session14_trust/VERIFY_INTERNET.md`; `experiments/RESULTS.md`, the section of 2026-12-09 (function checks on loopback, not result rows).
10. What the review changed for whoever runs section 3:
   - Every guest and every agent must join again. An agent now announces a hash of its engine and of its networking code, and the operator refuses a host whose hashes differ before any port is mapped. The engine hash changed as well: `git pull` on every host.
   - An agent has a worker key (`~/.nocturne/agent/worker.json`). The tracker gives the orders of a name only to the first key that announced it. A machine that joins again under an old name after its folder was deleted is refused: release the name on the tracker host (`DELETE /api/hosts/NAME/key`, `Tracker.release_name`) or join with `--name`.
   - The cleanup verdict of a router has three answers: clean, not clean, not proven. "Not proven" means the table could not be read whole, or the table during the run did not show the mapping. A run on a real router must end with "clean" on every host; anything else goes into `VERIFY_INTERNET.md` with the table.
   - A mapping stays on record (`mappings*.json` under `~/.nocturne/agent`) until the router confirms the removal or the lease has ended. No file means nothing is outstanding.
   - The whole placement is checked against the run ports 50070 to 50078 before the job opens. A port outside the range stops the run before any router is asked.
   - Leave removes only what the join made. With no `joined.env` it removes nothing. When the router did not confirm a removal, leave stops before it deletes anything: run it again.
   - **Open question to Ohad:** the link probe (`python -m nocturne.net.netlinks`) now asks the routers for the `reverse` step too, as a run does. May it map ports 50077 and 50078 on the two home routers? Until the answer, probe with `--paths lan,relay` only.

## State on 2026-12-07, 00:45 (session 13, part 2, not complete)

1. Part 2 puts the Surface inside real placements of 7B with the M5, the Air and gtx. The work prompt is `experiments/session13_igpu_cpu/02_PLACEMENTS.md`. Phase A is done (`PHASE_A.md`): profiles, twelve link directions, four calibration runs for the Surface, the planner's tables, predictions in `PREDICTIONS.md` block D (commit `4863bcf`, before any phase B run).
2. **The Surface left the network at 23:54 on 2026-12-06** in the third run of round 1. WSL on it was shut down; Windows stays on the network. The join command must run again on the Surface. Until then the nine configs with the Surface, D4, D3, the residency pair and the TP pair with the Surface are open. `PHASE_B.md` has the state and the order of what is left; `p2_resume.sh` runs it.
3. Done without the Surface: three rounds of the three configs without it (6 to 17 percent from the gated prediction), the TP control on the M5 and the Air, the residency reference, the 32B profiles of three hosts, the table of D5 (PP of the M5 and gtx; the Surface is not in the group, D5 is skipped).
4. First numbers with the Surface, one run each: 2.09 and 2.07 tokens per second against 2.96 and 2.62 predicted. The Surface was slower than in its calibration runs and had steps of 300 to 1000 ms. Cause not established.
5. The calibration of phase A: inside a pipeline the Surface computes a layer of 7B 1.8 times slower than in its profile (44 against 24 ms) and adds 23 ms per step. A profile alone does not predict a stage on this host.
6. A trap on gtx: Windows can take ports 50070 to 50074 as temporary ports, and a rank then fails with "Address already in use" for about 2 minutes.

## What changed on 2026-12-06 (session 13, part 1, the new host measured)

1. The new host is a Surface: Intel Core i5-8250U, 8 GB, Windows 11 with WSL2, no usable GPU for torch. It is the peer `surface` in `peers.yaml` (`backend: cpu`, ssh port 2222). It joined with `15_join.ps1 -Install -TorchIndex <cpu wheel index>`; the parameter is new and passes the wheel index into WSL.
2. M1 to M4 are done (`experiments/RESULTS.md`, the section of 2026-12-06; `experiments/session13_igpu_cpu/VERIFY.md` section 10). Decode per layer of 7B: 25.4 ms in bfloat16, at the memory bandwidth bound. The M5 on mps takes 4.2 ms. float32 is twice as slow for one token and 4 times faster for a prompt. Dense Q8_0 is 27 times faster than chunked. Alone the host holds 0.5B, 9.3 tokens per second. Link to the M5 on 5 GHz: about 170 Mbit/s, round trip 8 ms.
3. The first exit condition of step 6 holds. The planner gives the Surface no layer of 7B; the best layout that uses it is 22 to 28 percent slower than the chosen one. Ohad decided on 2026-12-06: the Surface stays a slow cpu worker and part 2 goes ahead with it. A path that reads fewer bytes per weight (a product on the quantized blocks, or another engine) is future work. No ADR was opened and nothing of that was started.
4. WSL2 on an 8 GB machine needs `memory=6GB` in `.wslconfig`, or the RAM budget rejects every plan. With it the budget is 2.13 GB.
5. Open: `profile.bench` leaves the mode keys out of a float32 chunked profile (a record gap, not fixed, since an engine file changes the engine hash on every host). The links of the Surface to the Air and to gtx are not measured. No pipeline with the Surface was run.

## What changed on 2026-12-04 (session 13, part 1, a worker with no discrete GPU on our engine)

1. A rank of our torch engine can run on `cpu` or on an Intel GPU (`xpu`). What depends on the device is in one file, `nocturne/engines/torch_tp/devices.py`. `docs/BACKENDS_TORCH.md` says what each backend needs. `cpu` is verified on the M5 with recorded runs. `xpu` is unit tested with a stand-in and has not run on a device.
2. A cpu or xpu host gets its memory budget from a measurement at preflight: free RAM x 0.8 minus 2 GiB, printed with the arithmetic (`--ram-fraction`, `--os-reserve-gib`). The engine planner stays the authority. On the M5 with apps open the free RAM moved by 3 GB within minutes, so the same placement passed once and was rejected later; for a series give `host_budget_gb` in the placement.
3. A rank may compute in another dtype than the wire (`compute_dtype`, `--compute-dtype`) and hold quantized weights dense (`resident`, `--resident`). On the M5 CPU: dense Q8_0 decodes 9 times faster than chunked (45 against 411 ms per step on 1.5B) for 1.45 GB more; float32 is 1.9 times slower than bfloat16 for one token and 4 to 7 times faster for a prompt. Tokens: 8 of 8 in every mode. The planner profiles the modes of such a host and tries two (`docs/PLANNER.md` section 12).
4. Runs with a cpu or xpu rank probe the host at both ends (`hostprobe.py`): power, CPU frequency where the OS gives it, a throttling flag. A run on battery is recorded and marked not valid (`validity` in `record.json`, `--allow-battery`). `docs/MEASUREMENT.md` section 16 says what is measured and what is inferred per backend.
5. The join report carries the host inventory (CPU, ISA flags, RAM, memory bandwidth, display adapters, power, the devices torch sees). The backend of a new host is decided from that report, not guessed.
6. Found by the runs and fixed: a cpu rank kept safetensors weights as mapped file pages (it now owns a copy); the GGUF reader costs 0.5 GB that the plan did not count (now in the host sum of cpu and xpu ranks); a dtype given by the flag was missing from the comparison rule.
7. Not done, needs Ohad and the new machine: the join report, then M1 to M4 (profile per dtype and residency, threads, largest model alone, link to the M5). Predictions are registered in `experiments/session13_igpu_cpu/PREDICTIONS.md` block B. The engine hash changed (`1605aa29` at commit `0f4a6e5`): every host needs `git pull` before the next run across machines.
8. Records: `experiments/session13_igpu_cpu/VERIFY.md`, `REVIEW.md`, `REVIEW_REQUEST_CODEX.md`; `experiments/RESULTS.md`, last section.

## What changed on 2026-12-03, evening (session 12, part 2, the planner on three machines)

1. 33 runs of the 7B model and one of 32B Q4_K_M on the M5, the Air and gtx, with every prediction registered first. The planner's choice reaches the hand placement of session 11 (17.5 against 14.4 tokens per second at K = 3, no clear change). Median error of the predicted rate: 11.3 percent. Records: `experiments/session12_planner/PHASE_A.md`, `PHASE_B.md`, `FOR_CHEN.md`; `experiments/RESULTS.md`, section "Session 12, part 2".
2. The registered gate failed in one place, as expected: with room on the M5 the rule "smallest group first" takes two hosts, and at K = 3 three hosts are 35 percent faster. At K = 1 the two hosts are faster. Ohad decided on 2026-12-04 to keep the rule as it is.
3. Open, each needs a decision before code (`PHASE_B.md` section 4): the planner's link probe port (50068) is outside the gtx firewall rule, so `--auto` needs `--links FILE` there; a cost term for the idle gap between a host's steps in place of the factor per host; `tp_fixed_ms` per host; a second alpha for TP groups of three.
4. `nocturne/placement/fit.json` now holds the part 2 fit (session 10 part 3 plus six calibration runs). The idle link keepalive was tested with 390 s of idle time and holds; a cold 7B run shipped for 405 s and then computed.
5. The pc over the internet: ssh only, through a port forward to the Air and a reverse tunnel. A rank behind another router needs an engine change (a reach address apart from the bind address) or an overlay network. Not done. Security of the forward is deferred by ADR-009, not forgotten; remove the forward after use.

## What changed on 2026-12-03 (session 12, part 1, the partition planner)

1. The planner exists: `plan --auto` and `hybrid_run --auto` profile the hosts and links, build every layout, check memory with the engine planner and choose by the rule "smallest group that holds the model, with the requester, then the highest predicted rate" (`docs/PLANNER.md`). For the session 11 setup it chooses the hand made P3 (10, 12, 6 layers).
2. The backtest gate failed: median error 32.2 percent against a limit of 25, 2 of 108 pairs in the wrong order. Pipelines of three stages are within 25 percent, TP groups are predicted far too fast (`experiments/session12_planner/BACKTEST.md`). Part 2 (`02_VALIDATE.md`) starts with profiles of the Air and gtx and the idle link fix between hosts.
3. Two reviews, a subagent and Codex (`experiments/session12_planner/REVIEW_CODEX.md`). Codex found 2 high faults: the search refused placements the engine accepts, and the simulation let a link carry more than its rate. Both are fixed, with 17 more findings handled (`VERIFY.md` section 9). The gate outcome and the session 11 choice did not change. The engine hash changed: every host needs `git pull`.

## What changed on 2026-12-02, night (session 11, part 2, PP against TP on three machines)

1. 48 runs on the M5, the Air and gtx over the home Wi-Fi, three per config: 42 of the 7B model, 6 of the 1.5B model for the shipping question. Best PP (three stages, three requests in flight) gives 15.1 tokens per second, best TP 0.69, the M5 alone 8.0. Six interleaved stages lose to three. A warm run ships 0 bytes. Tables: `experiments/RESULTS.md`, last section. One page: `experiments/session11_measure/FOR_CHEN.md`.
2. Open: a link that is idle for more than about 300 s can be dead afterwards and the engine does not notice (`experiments/session11_measure/VERIFY_part2.md` section 3). A cold 7B run needs a cache fill run first until the engine gets a keepalive. That fix is not made and needs approval.
3. One 32B run (Q4_K_M, PP over the three machines, default memory limits): shipping 11.7 GB to the two workers took 500 s, once. A decode step takes 19 s, nearly all of it compute. `experiments/RESULTS.md`, section X32.

## What changed on 2026-12-02 (session 11, part 1, one measurement for every run)

1. Every run of our torch engine can now give the same files and the same page: phases of the run, per device compute, transfer, two kinds of wait and idle that add up to the window exactly, per link bytes with a probed link speed, the config block, the run card, and a report across repeated runs with a fixed change rule. Flags: `--timeline --link-probe --warmup N --workload FILE --network LABEL --cold-cache`, all off by default. Definitions: `docs/MEASUREMENT.md` sections 9 to 15. Checks: `experiments/session11_measure/VERIFY.md`.
2. No experiment rows yet. Part 2 (`experiments/session11_measure/02_EXPERIMENTS.md`) runs them on three machines. The chart shown on 2026-12-01 has a correction note at the end of `experiments/RESULTS.md`.
3. The Codex review of the same day found 22 issues, 5 high: runs with different prompts could be averaged, the guard lost the output head shares, one folder could count twice, a queued TP frame was marked before it left, and two cold runs could share a cache folder. All are fixed, with a fresh review of the fixes. Answers: the end of `experiments/session11_measure/REVIEW_CODEX.md`. State after it: `VERIFY.md` section 8. The engine hash changed to `8d0daed5f6a4` then; it is `6c87d19856f0` now (item 4). Reading rule that changed: "peer wait" means the peer had not started to send, not that it computed; for TP over Wi-Fi about half of the wait time is inside the clock bound, so read the sum of the two waits.
4. Evening of the same day: a Codex recheck (six findings, one high: older records with no workload id could still merge) and a fresh review of its fixes, all answered, and part 1b (`experiments/session11_measure/01b_BEFORE_PART2.md`). New in the card and the report: work per token (`compute_s_per_token`, `device_s_per_token`, `useful_share`, `efficiency_vs_single`), and the wait rule: when more than 20 percent of the two waits of a device is within one clock bound of their split point, they are one segment and `report.csv` says `split_reliable` false. Older runs with no recorded workload stand alone in a report (62 runs). Code commit `a98d8c2`, engine hash `6c87d19856f0`: pull on every host before part 2. Checked on that commit with a new loopback series (`LI`) and six extra runs: `VERIFY.md` section 9. On the M5 `/usr/bin/git` stops until the Xcode license is accepted (`sudo xcodebuild -license`); until then start runs with `/opt/homebrew/bin` first in `PATH`, or the record has no git SHA.

## What changed on 2026-11-28 (dashboard)

1. New: `nocturne/dashboard/`, a local web page on the operator machine. Start it with `.venv/bin/python -m nocturne.dashboard` and open http://127.0.0.1:8095/. Described in `docs/DASHBOARD.md`.
2. Pages: overview with charts, workers (reachable now and not, with a probe history), connect a device (wraps the join tool), new run (placement, prompts, time estimate, start), runs (every record under `experiments/*/runs`, with machines, prompts and time per rank).
3. It reads the existing files and calls the existing operator and join tool. No engine file changed. A run with prompts of your own goes through `nocturne/dashboard/launch_run.py`.
4. Runs started from the page go to `experiments/dashboard/runs/`. One check run exists there: `D_Q8_15b_1rank_20261128-111101` (1.5B Q8_0, one rank on the M5, one prompt, 24 tokens). It is a function check, not an experiment row.
5. Not done: sign-in and remote access (ADR-009), a run queue, llama.cpp bench records in the run list. The Apply step of the join page ran in preview mode only.
6. Automatic placement, version 1 (`nocturne/placement/auto.py`, pure, with tests; `check.py` asks the engine planner). On the New run page you choose a local model and the machines; the engine takes one rank when the model fits on this machine, else the fewest machines and the split with the lowest expected time from the recorded runs. Today that means PP. The policy is a proposal for the team: `docs/DASHBOARD.md`, "Automatic placement".
7. Check run of that path: `D_auto_Qwen2.5-1.5B-Instruct-Q8_0_PP_2m_c4096_20261128-113329`. The M5 budget was set to 1.5 GB on purpose, the engine chose PP over m5 and air, 1.44 GB was shipped to the Air, 16 tokens, frames as predicted. A function check, not an experiment row.
8. The overview compares one machine with many per model and split. A model key of `peers.yaml` and its file now count as one model in the run index.

## What changed on 2026-11-28 (session 10, part 3, overlap options of our torch engine)

1. Built and verified, all off by default: `--slots K` (several requests in flight), `--prefill-chunk C`, `--tp-interleave 2`, `--async-send`, and a host in several pipeline stages with a per host sum in the planner. With every option off the engine sends the same frames and bytes as before; that gate held on 1.5B and 7B. Record: `experiments/session10_cuda_pair/VERIFY_overlap.md`. Design: `docs/ENGINE_DESIGN.md` section 11.
2. Next is one session on the CUDA pair: part 2 with the options off, then part 4. Open before it: the pc is off and was not prepared for remote use, and the pairing policy with two slots is Ohad's call. The Codex review ran on the evening of 2026-11-28 and found a high issue: with several requests in flight, a large head frame could block the coordinator and a head rank for good. It is fixed with a reader thread on the coordinator, with the nine other findings (`experiments/session10_cuda_pair/REVIEW_CODEX_overlap.md`). The fixes ran on the M5 only: start the pair session with `git pull` on gtx and the overlap test file there. Found on the way: Linux grants 426 kB socket buffers, not the 8 MiB asked for; the engine now reads the grant back and adapts.

## What changed on 2026-11-28 (session 10, part 1, our torch engine)

1. Any joined host can be the coordinator and planner (`coordinator: {host: ...}` in the placement), and the coordinator ships every worker its slices, so only the coordinator host holds the model. `hybrid_run` is now only the operator. Design: `docs/ENGINE_DESIGN.md`.
2. Clocks are measured before every run (`scripts/17_timesync.sh`) and by the engine on the control link; `--timeline` records compute, copies, sends and waits per rank and writes `timeline.html`. Where every number comes from: `docs/MEASUREMENT.md`. Record: `experiments/session10_cuda_pair/VERIFY.md`.

## What changed on 2026-11-02

1. Bench schema v3 (`nocturne/bench/schema/record.schema.json`, v2 kept). The number to cite is `decode_ms_per_step_pooled`, the pooled ms per decode step over prompts. The old per prompt median counted the first token as a step. Existing records are not changed; their v3 values are in `results/derived_v3.json`.
2. New bench options: `--prompt-set eval_long`, `--fixed-tokens N`, `--capture-worker`, `--added-delay-ms`. The capture keeps packet direction, a background ping runs for the whole run, the AWDL state is recorded, one warm-up request precedes the prompts.
3. Correction note in experiments/RESULTS.md: A1 is the plain PP control, A2 is speculative. Row B against A1: torch TP about 7.6 times slower per step, llama.cpp tensor mode about 14 times, not 19.

## What changed on 2026-10-24 and 2026-10-25

1. Connectivity guide: docs/he/CONNECTIVITY.md. Wi-Fi stays the baseline. Wired links are diagnostic only. Internet without a VPN through port forwarding, UPnP or a relay on the tracker host. Recorded as ADR-009 (proposed). Security deferred by team decision.
2. Repository prepared for git. Scripts carry a two-line header and minimal comments. `.gitignore` keeps run evidence (`stderr.log`, `placement.log`) under `experiments/r0/runs` and `experiments/r3`, drops worker and smoke logs, and excludes the private working log `docs/he/SHARED_RESEARCH_AND_DECISIONS.md` and its HTML. Team decisions T1 to T3 are now in DECISIONS.md so the public repo is self-contained.
3. Documents aligned to v4: ARCHITECTURE.md sections 6 and 7, SETUP_GUIDE.md intro and section 9, README status, CLAUDE.md layout and next steps, env.example. Older operational docs (RUNBOOK_R0, GUIDE_R0_TO_R3, R0_PROTOCOL, STATUS, ONE_PAGER, PARTITIONING_DEEP_DIVE, BACKENDS) carry a status line that maps their internal names to O1 to O5. RESEARCH_PLAN.md moved to docs/archive/ (its R0 to R4 gates are referenced by ADR-007).
4. `scripts/08_r0.sh` accepts `LINK=thunderbolt|internet` and `OVERLAY=portforward|relay|tunnel`. `scripts/14_build_he_html.sh` skips private docs.
5. Git how-to for the team: docs/he/GIT_HOWTO.md.

## What changed on 2026-10-17

1. The supervisor's notes from 2026-10-11 are in docs/he/MEETING_CHEN_2026-10-11.md and as team decision T3 in the shared doc.
2. GOAL_AND_OBJECTIVES.md is now v4. The goal is one paragraph about peer-to-peer. Five short objectives come first: O1 single machine; O2 split by layers (PP); O3 scale out (more than two machines, internet, generic Hugging Face models); O4 performance study (PP vs TP, saturation, model to processor, trade-offs); O5 peer-to-peer application with liveness. The old v3.2 is in docs/archive/.
3. New documents, all proposed: FLOW.md (what happens when a model arrives, Mermaid diagram), PLATFORM.md (machines, software, GPU vs CPU and Metal vs CUDA as a review), BACKGROUND_AND_DESIGN.md (definitions, PP vs TP in practice, model format and manifest, the TP question).
4. Writing rule from the supervisor: short sentences, no long dash. Applies to new and rewritten Markdown.
5. Git was initialized in `nocturne/`. The first commit must run on a Mac. See docs/he/NEXT_STEPS_2026-10-17.md.
6. `scripts/10_capacity.sh` takes `SPLIT_MODE=tensor` to repeat the TP attempt with logs.

## Direction: T1, T2, T3

T1: latency is not a metric. T2: run a huge model over the internet on several home machines and succeed. T3: document structure and objectives per the supervisor. Full text in DECISIONS.md, "Team decisions".

## Open questions

- Q7: why did `--split-mode tensor` fail on 32B between the two Macs. No log of the old failure exists. The mechanism works on 7B. On 2026-10-27 `1e7bcf3` built a Meta device from MTL0 and an RPC device on one Mac, split the 7B weights in half, forced flash attention and decoded with output identical to the baseline. `-fit off` is mandatory. `--split-mode row` fails at load: the RPC device does not support split buffers. On 2026-10-31 the two-Mac run over Wi-Fi worked as well (M5 requester, Air worker, 8 ms RTT, records `B1_wifi_qwen2.5-7b-q4km_m5_r3` to `_r5`). Each Mac holds 2084 MiB of the 7B weights. Output is identical to the baseline in every run. Corrected numbers (2026-11-02, pooled per decode step): 1472 to 1606 ms per step, 0.62 to 0.68 tok/s. The plain PP control A1 on the same pair is 106 to 126 ms per step, so tensor mode over RPC in this build is 13 to 15 times slower at 8 ms RTT. The cost is 57 blocking `get_tensor` per step and 16.6 MB of graph descriptors per step, because the RPC graph cache never hits in tensor mode. Q7 is answered for 7B. The 32B attempt is Part 6 of session 4. Details in experiments/RESULTS.md, Q7 mechanism check, the B1 two-Mac note and the 2026-11-02 correction.
- From I017: quality protocol, interruption protocol, memory budget for long context. Not decided.
- ADR-007 (engine) is open. Decision due 15 Nov 2026. Amendments 1 and 2 accepted 2026-10-27: row B of the bench measures three engines (B1 llama.cpp tensor mode over RPC, B1t own PyTorch TP engine as the engine B spike, B1d distributed-llama). Engine A evidence: tensor mode over RPC works on 7B on one Mac and on two Macs (Q7 above). Engine B evidence: the B1t engine exists (`nocturne/engines/torch_tp`, two ranks, own TCP transport, MPS). It reproduces transformers greedy output on 20 prompts with one rank and with two ranks, on loopback and between the two Macs. Stage 3 ran on 2026-10-31 (`B1t_wifi_qwen2.5-7b-bf16_m5_r4` to `_r6`, 7B bf16, rank 1 on the Air). Task accuracy 1.0, 31 of 33 outputs identical to the one-rank baseline, 56 all-reduces and 0.78 MB per token, rank 1 holds 6.5 GB. Corrected numbers (2026-11-02, pooled per decode step): B1t 830 to 865 ms per step, 1.16 to 1.21 tok/s. One-rank bf16 baseline on the M5 141.5 ms per step. Row B against the plain PP control A1 (110 ms per step) on the same pair at 8 ms RTT: torch TP about 7.6 times slower, llama.cpp tensor mode about 14 times slower. Both TP engines pay 57 blocking waits per step, about 13 ms each in B1t and about 26 ms each in B1, against a 4 ms one-way time. Session 4 measures where that time goes (transport overhead, AWDL, added delay sweep). B1d (distributed-llama) is ready and not run. Details in experiments/RESULTS.md, B1t notes and the 2026-11-02 correction.
- Supervisor to confirm v4, FLOW.md and the flow diagram.

## Three machines and the join tool (2026-11-20, session 8)

- The torch engine ran on three machines over the home Wi-Fi: M5 (MPS), Air (MPS) and `gtx` (GTX 1070, WSL2, CUDA). PP in three stages and one TP group of three both gave 8 of 8 identical against the MPS and both CUDA references on 1.5B. Frames per step as planned (3 and 346). Rows in experiments/RESULTS.md, "Session 8".
- `gtx` stands in for Lior's P16v (`pc`), which was away. The `pc` peer and the `p16v` ssh alias still hold the hotspot address. Run the join tool on it when it returns.
- New: `scripts/15_join.sh`, `15_join.ps1`, `16_join_apply.py` prepare a machine and report to the coordinator (docs/JOIN.md). Windows works through WSL2 only. A native Windows peer needs an engine change (`import resource` in `hybrid.py`), not approved.
- A GTX 10 card needs the `cu126` torch wheel. The CUDA 13 wheels fail on it with "no kernel image".
- 7B on three machines with our engine (session 8b): PP in two and three stages and one TP group (heads 14, 7, 7) all gave 8 of 8 identical against the MPS and CPU references. gtx held 3.8 to 5.3 GB of the 15.2 GB model.
- 32B Q8_0 with llama.cpp on three machines (session 8c): loads and completes, PP and TP (tensor mode over three devices), task accuracy 1.0 on 8 prompts. Session 5 failed every Q8 split on two Macs. PP at context 512 ran under the default memory policy. TP and PP at context 4096 ran with the M5 GPU limit raised to 20 GiB (`iogpu.wired_limit_mb`), recorded as a separate policy. One run each, short prompts only.
- Engine B now reads GGUF (Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K, kept quantized on the device) and qwen2, llama, qwen3 (engine GGUF part 1, 2026-11-21, M5 only). The Q8 proposal is closed: tested against gguf-py, transformers and llama.cpp, reviewed by a fresh subagent, results in experiments/engine_gguf/VERIFY.md.
- Engine GGUF part 2 (2026-11-22): 7B Q8_0 and Q4_K_M ran over m5, air and gtx in PP, TP and hybrid, 8 of 8 against the one rank runs and llama.cpp, frames and bytes as planned (experiments/RESULTS.md, "Engine GGUF, part 2"). The planner rejects a K quant head split that cuts a 256 column block, and chose heads 14, 8, 6 instead.
- Engine GGUF part 2, 32B Q8_0 (2026-11-22): R5b (PP m5 0-34, air 34-53, gtx 53-64, M5 GPU limit 20 GiB) completed with task accuracy 1.0 and the same answers as llama.cpp, frames and bytes as planned; about 45 s per token against 0.35 s for llama.cpp, M5 swap is the suspect. R5 run 1 at the default limit failed (Air MPS out of memory, 1 to 1.7 GB above the plan).
- Open: R6 (hybrid TP pair m5 and air plus gtx stage, 32B) loaded and ran the 8 eval prompts, then gtx left the Wi-Fi at 00:06 and the run failed. Rerun it, and diagnose the 45 s per token on the M5 first (swap).
- The bench live page shows one card per machine for any number of workers.
- Not done on three machines: long context, repeats, fault recovery, internet. Chen's asks from 16.11 (shared timeline, community prompts, prompt queue) are still open for the long session.

## Documents not yet synced to v4 and T3

RESEARCH_PLAN.md, ARCHITECTURE.md, docs/he/GUIDE_R0_TO_R3.md, docs/he/ONE_PAGER_2026-10-11.md, CLAUDE.md "what to build next", the Word doc for the supervisor. Their technical evidence stands. Their objective numbering is the old one (O1 to O10). When they say O4 or O6, check the archive to map it.

## Earlier context (2026-10-11, Codex)

The project aims to enable a large model, beyond an individual participant's capacity under a declared memory policy, to run across volunteer consumer machines over the internet, complete a task, and deliver a high-quality answer. The "submit a task before sleep, receive an answer in the morning" example explains why interactive speed is not the priority. It is not a hard deadline and not the only use case. Network time and traffic are not optimization objectives. Existing timing and traffic measurements remain background evidence.

Priorities under T2: (1) capability and useful output, (2) reliability, (3) automatic planning. Memory planning must include weights, the total input plus generated context, KV cache, runtime buffers and headroom per machine.

Evidence: a two-Mac LAN pilot runs Qwen2.5-32B Q4 under the documented accelerator memory policy. It does not establish internet operation, long-context completion, fault recovery or better answer quality. R2 (the TP implementation experiment) has not been demonstrated. R3a/b/c have pilot evidence only. llama.cpp and layer splitting are the existing path. ADR-007 remains open. The requester coordinates its own job; the tracker has a discovery role.
