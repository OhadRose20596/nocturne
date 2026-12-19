# Session 14, part 1: verification record

Work prompt: `01_BUILD.md`. Built on the M5 alone, loopback only, 2026-12-09. No router was asked and no other machine was used.
`03_INTERNET.md` section 3 is on hold and was not touched. The record of part 0 is `VERIFY_INTERNET.md`.

## 0. Gap table of part A, written before any code

Part 0 (`03_INTERNET.md`) built some of part A. This table is the state at commit `0441b30`, item by item.
"Built" means the code is there and tested. "In part" names what is there and what is not. Only the missing halves are built in this part.
There is one store (`nocturne/registry/store.py`) and one enroll path per kind of host: over ssh for a LAN host, through the agent's `fixed_test` order for an agent host. Both write the same registry.

| item | what the prompt asks | state at `0441b30` | where | built in this part |
|---|---|---|---|---|
| A1 | `docs/PLANNER.md` section 13 "The registry" | missing. The tracker side is described in `docs/INTERNET.md` section 3 | `docs/INTERNET.md:55`, `:76`, `:82` | section 13 |
| A2 | `Registry(path)` with `put_host`, `put_profile`, `put_device_summary`, `put_link`, `get_profiles`, `get_links`, `host_state`, `history` | built | `nocturne/registry/store.py:57` to `:70`, `:101`, `:110`, `:127`, `:147` | nothing |
| A2 | every write appends with time and source, reads give the newest valid row, one transaction, two writers | built, tested | `store.py:43`, `:73`; `tests/tracker/test_registry.py` | nothing |
| A2 | `stale_reasons(...)` | in part: age only (30 days) | `store.py:142` | the other rules, through `freshness.py` |
| A2 | `freshness.py` (pure): compute code hash, torch, device with a hardware id, 30 days | missing | none | new file |
| A2 | the compute code hash, its file list in the docs, a test for a new file on the layer path | missing. Profiles carry the whole engine hash | `nocturne/engines/torch_tp/profile.py:275` | the hash, the list, the test |
| A2 | `python -m nocturne.registry import-cache` | missing. The package has no `__main__` | none | new |
| A3 | the agent runs the fixed test when it connects and when its records are stale | in part: it runs the items the tracker lists. Stale is age only. Nothing writes the `--catalog` file | `nocturne/worker_agent/agent.py:185`, `:458`; `nocturne/tracker/app.py:134`; `nocturne/tracker/__main__.py:51` | the stale rules, a catalog builder |
| A3 | `python -m nocturne.registry enroll <host>` | missing | none | new, one command for both kinds of host |
| A3.1 | host inventory | built for an agent host (announce). No power state, no single hardware id. A LAN host is not in the registry | `nocturne/net/hostside.py:13`, `agent.py:403`, `app.py:227` | the hardware id, the power state, the ssh half |
| A3.2 | profile of every catalog shape and every mode, with contention; skip a shape whose layer does not fit | in part: one benchmark per listed item with contention. No modes, no skip | `agent.py:196` | modes, the skip |
| A3.3 | device summary that does not depend on a shape | missing. The store and the API accept one, nothing measures it | `store.py:63`, `app.py:414` | the measurement |
| A3.4 | links to every registered host, both directions, a port in the run range, the port recorded | in part: `netlinks` probes per path type on run ports 50077 and 50078 and writes the registry. It is a separate command. The LAN probe uses port 50068 and writes no registry. The port is not recorded | `nocturne/net/netlinks.py:20`, `:123`, `:197`; `nocturne/engines/torch_tp/linkprofile.py:17` | run at enroll, the LAN half into the registry, the port |
| A3.5 | the time of each part | in part: seconds per item in the order's result | `agent.py:204`, `:207` | a line per part |
| A3 hook | `16_join_apply.py apply` ends with `enroll`; the join page too | missing | `scripts/16_join_apply.py:453` | both |
| A3 hook | the dashboard `Prober` enrolls a host that comes back with stale records | missing | `nocturne/dashboard/peers.py:104` | new |
| A3 hook | `enroll --refresh-links` | missing | none | new |
| A4 | `estimate.py` (pure), the leave one out check, the gate | missing | none | new |
| A5 | reachable now | in part: the dashboard probes the ssh port. The planner does not ask | `nocturne/dashboard/peers.py:73` | a check the planner runs |
| A5 | the memory budget now | built for a cpu or xpu host (free RAM now). A GPU host as before | `nocturne/engines/torch_tp/autoplan.py:229`, `:309`; `nocturne/placement/budget.py:17` | nothing, the registry never holds a budget |
| A5 | power: planned, the record marks the run not valid | built in the run, not in the plan | `nocturne/engines/torch_tp/hostprobe.py:245`, `hybrid_run.py:189` | a note in the plan |
| A5 | one round trip per pair; probe again when it moved by 50 percent or the record is older than 6 hours | missing | none | new |
| A5 | the background refresher, every 30 minutes | missing | none | new |
| A6 | `plan --auto` and `hybrid_run --auto` read the registry by default; `--fresh`; files still win | missing. The planner measures, or reads files. An agent host is refused without both files | `autoplan.py:317` to `:334`; `hybrid_run.py:591` | the default, `--fresh`, agent hosts without files |
| A6 | the path a run will take for every pair, said in the table | built for a links file that carries `path`; the pick in ladder order is built | `nocturne/placement/paths.py:36`; `autoplan.py:382`; `nocturne/placement/table.py:74`; `store.py:121`; `netlinks.py:28` | the same for links read from the registry, and the steps of the run decide the path |
| A6 | source, age and stale rule of every host and link in the table, the record and the card | missing | `autoplan.py:426` | new |
| A6 | run observations go back to the registry | missing | none | new |
| A6 | wall time of planning before and after; the identity gate | missing | none | measured in section A6 below; a pure test |
| A7 | Workers page: state of the records, age of each link, "Enroll now" | missing. The tracker serves the state of one host as JSON | `app.py:439` | new |
| A7 | New run page: a badge "from registry, N minutes old" or "estimated" | missing | none | new |
| A7 | the read only pages of the tracker show the same | missing | `nocturne/tracker/pages.py:97` | new |

Two things this table settles for the code:

1. A profile today is tied to the whole engine hash. Every commit to the engine makes every profile stale. The compute code hash replaces it for profiles only.
2. The cached profiles under `~/.nocturne/profile/` were measured on 2026-12-03 and 2026-12-07 with other compute files than today's, and this part changes `profile.py` again. So the import finds every one of them stale by the first rule. Section A2 below says what the import does with them.

## 1. A2: the registry on the M5 and the import of the old caches

Commands, on the M5, 2026-12-09, engine Python (torch 2.14.1), registry `~/.nocturne/registry.sqlite`:

| step | command | result | wall time |
|---|---|---|---|
| catalog | `python -m nocturne.engines.torch_tp.autoplan catalog` | 12 models of `peers.yaml`, 12 shapes. `qwen3-8b-dllama` is left out: it has no model file for our engine | 23.5 s |
| import | `python -m nocturne.registry import-cache` | 0 fresh, 60 stale and not kept, 3 skipped, 0 links | 0.3 s |

The import kept nothing, as the gap table said it would. Every cached profile was measured before the compute code hash existed, so rule 1 of `docs/PLANNER.md` section 13.3 holds for each. `--keep-stale` writes them as stale rows. It was used only in a scratch registry, for the wall time of section 4.
The import skips an entry that is not a complete profile, or one the registry already holds with the same time. Three entries were skipped. The log does not say which of the two reasons applied to each.

## 2. A3: the time of the fixed test on the M5

Target of the prompt: under 5 minutes per host. Measured: the whole catalog takes 14 to 19 minutes on the M5. So `enroll` stops starting benchmarks after 300 s and the rest stays owed.

Two enrolls of the real registry, `--links none` (no other host is on):

| enroll | inventory | device summary | profiles | total |
|---|---|---|---|---|
| `enroll m5 --links none` (budget 300 s) | 0.7 s | 67.3 s | 8 profiles, 244.6 s | 312.6 s, 4 benchmarks left |
| `enroll m5 --links none --budget-s 0` (the rest) | 0.9 s | not owed | 4 profiles, 825.9 s | 826.8 s |

Per benchmark, in the order they ran:

| shape | model | seconds |
|---|---|---|
| `qwen2_h896_i4864_q14_bf16` | 0.5B bf16 | 8.0 |
| `qwen2_h1536_i8960_q12_bf16` | 1.5B bf16 | 8.1 |
| `qwen2_h5120_i27648_q40_q6_k` | 32B Q6_K | 91.0 |
| `qwen2_h896_i4864_q14_q5_0` | 0.5B Q4_K_M | 13.1 |
| `qwen2_h1536_i8960_q12_q4_k` | 1.5B Q4_K_M | 20.6 |
| `qwen2_h5120_i27648_q40_q8_0` | 32B Q8_0 | 36.8 |
| `qwen2_h3584_i18944_q28_bf16` | 7B bf16 | 9.5 |
| `qwen3_h4096_i12288_q32_q4_k` | Qwen3 8B Q4_K_M | 57.4 |
| `qwen2_h3584_i18944_q28_q4_k` | 7B Q4_K_M | 121.9 |
| `qwen2_h5120_i13824_q40_q4_k` | 14B Q4_K_M | 141.5 |
| `qwen2_h5120_i27648_q40_q4_k` | 32B Q4_K_M | 242.5 |
| `qwen2_h5120_i27648_q40_q5_k` | 32B Q5_K_M | 320.0 |

Readings:

- A bf16 shape costs 8 to 10 s. A quantized shape costs 13 to 320 s, because the benchmark expands quantized weights at every step, as a run does. A shape with four layer kinds runs four benchmarks.
- The order above was by the bytes of the benchmark layers. It put the 91 s benchmark third. After this run the order was changed to the summary's own rates (`enroll.cheapest_first`), which puts the benchmarks in the order of their real cost. The real registry was not enrolled again for it.
- The device summary took 38.0 s before the share factor of B6 and 67.3 s with it (three shares per stored type, without the plain measurement). With the plain measurement it took 95.6 s, so the summary leaves it out.
- An earlier enroll of the same catalog into a scratch registry, before B6: 1113.6 s in all (12 profiles 1074.8 s, summary 38.0 s). The two enrolls agree per shape within 1 to 5 percent.
- One 21 s test run overlapped the first real enroll by mistake. The profiles it could have touched agree with the scratch enroll within the same 1 to 5 percent, so nothing was measured again.
- State after both: `python -m nocturne.registry state` says `m5: fresh`, 12 profiles, the device summary, 0 owed.

The time of the link part (A3.4) is not measured: it needs a second host. It waits for `02_VALIDATE.md`.

## 3. A4: the estimate, checked on the M5

`python -m nocturne.registry check`, on the fresh records of section 2. Each shape is estimated from the device summary and the host's other shapes (leave one out).

| shape | measured decode, ms per layer | estimated | error |
|---|---|---|---|
| 0.5B bf16 | 0.482 | 0.750 | +55.7 percent |
| 1.5B bf16 | 0.938 | 1.034 | +10.2 percent |
| 7B bf16 | 4.001 | 2.497 | -37.6 percent |
| 1.5B Q4_K_M | 27.656 | 27.409 | -0.9 percent |
| 7B Q4_K_M | 134.974 | 134.501 | -0.4 percent |
| 14B Q4_K_M | 158.093 | 158.066 | -0.0 percent |
| 32B Q4_K_M | 281.195 | 280.827 | -0.1 percent |
| 32B Q5_K_M | 376.886 | 378.534 | +0.4 percent |
| 32B Q6_K | 375.404 | 373.637 | -0.5 percent |
| 32B Q8_0 | 124.900 | 128.363 | +2.8 percent |
| Qwen3 8B Q4_K_M | 111.516 | 111.081 | -0.4 percent |
| 0.5B Q4_K_M | 12.226 | no estimate | no rate for the stored type Q5_0 |

| gate (15 percent, three estimates or more) | estimates | median absolute error | outcome |
|---|---|---|---|
| all shapes | 11 | 0.5 percent | met |
| quantized shapes | 8 | 0.4 percent | met |
| unquantized shapes | 3 | 37.6 percent | **failed** |

Readings:

- The estimate is good for quantized layers. Their time is weights times a rate, and the rate is the same at every size.
- The estimate is not good for bf16 layers on MPS. A bf16 layer takes 0.5 to 4 ms and its time does not follow one rate: the small layers are dominated by a fixed time per operation, the 7B layer runs slower per weight than the reference layers. One line through two reference sizes does not hold.
- One gate per host would have said "met" (0.5 percent) and marked a bf16 estimate as trusted. So the gate is now per family (`docs/PLANNER.md` section 13.4). On the M5 an estimate of a bf16 shape is marked "estimated, low confidence", and an estimate of a quantized shape is marked "estimated".
- The 0.5B Q4_K_M file stores some layers as Q5_0. No other shape of the catalog has that type and the device summary does not measure it, so there is no rate. The planner then measures that shape on the host instead of estimating it.
- The prefill estimate is weaker (errors up to 50 percent in the table of the command) and is not gated.
- This is one host. The same check on the Air, gtx and the Surface waits for `02_VALIDATE.md`.

## 4. A5: the checks at request time

No second machine is on today, so every case here is a test with fake hosts (`tests/bench/test_session14_registry.py`, `tests/placement/test_registry_rules.py`). The real hosts wait for `02_VALIDATE.md`.

| what the prompt asks | test |
|---|---|
| the checks of all hosts run in parallel and a link that did not move is kept | `test_the_checks_run_in_parallel_and_keep_links_that_did_not_move` |
| a pair is probed again when its round trip moved by 50 percent, or its record is older than 6 hours | `test_a_pair_is_probed_again_when_its_round_trip_moved_or_its_record_is_old`, `test_a_link_is_kept_until_it_is_old_or_its_round_trip_moved` |
| a host that does not answer is left out and the table says so; a requester that does not answer ends the plan | `test_a_host_that_does_not_answer_is_left_out_and_a_requester_that_does_not_ends_the_plan` |
| the budget of a cpu host is its free RAM now, never a registry value | `test_the_budget_of_a_cpu_host_is_its_free_ram_now_and_never_a_registry_value` |
| what the plan keeps of a host probe (power, free RAM) and what it says | `test_what_the_plan_keeps_of_a_host_probe_and_what_it_says` |
| the background refresher enrolls only where a registry exists and only what is owed | `tests/dashboard/test_dashboard.py::test_the_background_enrolls_only_where_a_registry_exists_and_only_what_is_owed` |

`--no-checks` skips them (the plan then says so). The option is off by default and stays out of a record that does not use it (`test_the_new_options_are_off_by_default_and_stay_out_of_a_record_that_does_not_use_them`).

## 5. A6: the planner reads the registry by default

### 5.1 The identity gate

The gate is a pure test with equal inputs: the same profiles and the same links, once as `--profiles` and `--links` files and once as registry rows.

| case | test | outcome |
|---|---|---|
| three LAN hosts, K 1, 2, 3 | `test_the_registry_and_the_files_give_the_same_table_and_choice_on_a_lan` | same table, same choice |
| a host behind an agent, relay link | `test_the_identity_gate_holds_for_a_host_behind_an_agent` | same table, same choice |
| the path a run takes: LAN link for hosts on one LAN, else the best measured direct path, else the relay | `test_the_planner_reads_the_path_the_run_takes`, `test_the_link_of_the_path_a_run_takes`, `test_a_lan_run_reads_lan_links_only` | the table names the path |
| files still win, `--fresh` never opens the registry | `test_files_win_over_the_registry_and_fresh_never_opens_it` | passes |
| a shape the host did not measure | `test_a_missing_shape_is_estimated_and_a_host_with_nothing_is_measured_now`, `test_a_plan_with_an_estimate_says_so_in_its_table` | estimated and marked, or measured now |

### 5.2 Wall time of planning, before and after

`plan --auto --hosts m5,air,gtx --model qwen2.5-7b-bf16 --k 3 --budget m5=16,air=11,gtx=7`, on the M5, three times each. The Air and gtx were off.

| source of the numbers | run 1 | run 2 | run 3 | rows in the table |
|---|---|---|---|---|
| files: `--profiles` (the caches of 2026-12-03) and `--links experiments/session12_planner/links_s11.json` | 2.56 s | 2.16 s | 2.11 s | 14 |
| the registry (a scratch copy, records imported from the same caches, `--no-checks`) | 2.23 s | 2.18 s | 2.20 s | 14 |

Readings:

- Reading the registry costs the same as reading two files. Almost all of the 2.2 s is the import of the planner and the search.
- The comparison the prompt asks for is against planning that measures (`--fresh`, the behavior before this part). It could not run today: it needs the Air and gtx on. No earlier record holds its wall time. Its floor is the benchmark of every host (8 to 320 s per shape on the M5, section 2) plus the link probes. It waits for `02_VALIDATE.md`.
- The rates of the two tables differ slightly, because the links of the scratch registry came from another file than `links_s11.json`. So this table is the wall time only. The identity gate is section 5.1.
- With the checks on (the default) the wall time adds one round trip per pair and one probe per host, in parallel. Not measured between hosts today.

### 5.3 A host behind an agent, with no files, on loopback

Everything on `127.0.0.1`, tracker on port 50181, the agent with `--no-map`, paths `lan,relay` only. No router was asked. A scratch registry and a scratch catalog of two models.

| step | result |
|---|---|
| the catalog of two models | written in 0.8 s |
| `registry enroll m5` (the LAN kind, run in a local shell) | 85.8 s: inventory 0.7 s, device summary 67.3 s, two profiles 17.7 s |
| the agent `guest` joins | it announced, ran the fixed test from its order, and posted its two profiles by itself. Source of the rows: `agent@127.0.0.1` |
| `registry enroll guest --tracker 127.0.0.1:50181 --paths lan,relay` | 87.9 s: device summary 86.6 s, links to m5 1.3 s |
| the links it wrote | lan: no link (the guest has no LAN address). relay: round trip 0.59 ms, 118.70 MB/s out, 136.38 MB/s back |
| `plan --auto --hosts m5,guest --model qwen2.5-7b-bf16 --k 1 --tracker 127.0.0.1:50181 --paths relay --budget m5=10,guest=10`, no `--profiles`, no `--links` | 2.05 s wall. Choice: PP over m5 and guest |
| what the table says about its sources | "profile from the registry, 3 minutes old" for both hosts, "relay link from the registry, 25 s old" |
| the paths section | names the relay and warns that 9.48 GB of weights would go through it |

Both kinds of host went into the same registry, through the two enroll paths of section 0. The tracker and the agent were stopped after the check.
A first try with budgets of 8 GB each gave no layout (7B bf16 does not fit). That is the planner's right answer, not a fault.

### 5.4 Run observations

After a run the operator writes compute per layer and share of each host back to the registry, as an observation row, never over a profile (`test_the_observation_of_a_run_is_compute_per_layer_and_share`, `test_a_run_writes_its_observation_only_where_a_registry_exists`). The run card says where the numbers of its plan came from (`test_the_run_card_says_where_the_numbers_came_from`).

## 6. A7: what the pages show

- Workers page, checked in the browser preview against a scratch registry of imported records: every host card carries a badge. `m5`, `air`, `gtx` and `surface` showed "Records stale, the compute code changed (the record has no compute code hash)". `pc` showed "No records, the host has not enrolled". No console error. "Enroll now" starts the enroll in the background and the join page shows its progress.
- New run page: the badge of a plan is "from registry, N minutes old", "estimated" or "estimated, low confidence" (`test_the_badge_of_a_plan_says_registry_estimated_or_low_confidence`, `test_the_registry_routes_of_the_page`).
- The read only page of the tracker lists a host of the registry also after a tracker restart (`test_a_host_of_the_registry_is_listed_as_gone_after_a_tracker_restart`, `test_registry_api`).
- The badge logic is `nocturne/dashboard/regview.py` (pure). The dashboard still binds loopback by default; `--bind` is the operator's choice and security is deferred by ADR-009.

## 7. Mutation check of the pure rules

`experiments/session14_trust/mutate.py` copies `nocturne/` and `tests/` to a temporary folder, applies one change, and runs the tests. As in session 12, a change the tests do not catch is a missing test.

| file | mutations | caught |
|---|---|---|
| `nocturne/registry/freshness.py` | 13 | 13 |
| the critical compute functions of `timeline.py` (part B1) | 15 | 15 |
| the frame check of `timeline.py` (part B3) | 3 | 3 |
| `timeline.s_share` (part B2) | 1 | 1 |

The first round caught 31 of 32. The survivor was the report of a request with more compute on its path than its own time. A test was added (`test_a_request_with_more_compute_on_its_path_than_its_own_time_is_reported`). The second round caught 32 of 32. The result is `mutation_part1.json`.

## 8. Decisions I took in part A, for Ohad to read

1. Profiles are tied to a compute code hash over seven files (`arch.py`, `config.py`, `devices.py`, `model.py`, `profile.py`, `quant.py`, `shard.py`), not to the whole engine hash. A commit to the recorder or the card no longer makes every profile stale. A test fails when the benchmark starts to load a file that is not on the list.
2. The import of the old caches keeps them as stale rows (0 fresh, 60 stale, 3 skipped). They carry no compute code hash, so the first rule cannot vouch for them. The planner does not use a stale profile without saying so.
3. The fixed test has a time budget (default 300 s per host) and runs the cheapest shapes first, by the rates of the device summary. On the M5 the whole catalog takes 14 to 19 minutes (section 2), so a first enroll stops at the budget and the rest runs in the background. A shape not yet measured is estimated.
4. The gate of the estimate is per family, because one gate over all shapes hid the failure on bf16 (section 3).
5. `--profiles` and `--links` still win over the registry. `--fresh` is the old behavior. A LAN run without the new options calls the planner exactly as before.
6. The link probe of an agent host uses `--paths lan,relay` until Ohad answers the open question about mapping ports 50077 and 50078 on the two home routers.

## 9. B1: compute on the critical path

The definition was written first, in `docs/MEASUREMENT.md` section 17, with a worked example of two ranks and two segments. The code is `timeline.critical_compute`. The run card, the report, the timeline page, the dashboard run page and the explorer show it beside the sum.

Tests with a known answer (`tests/bench/test_session14_measure.py`): two ranks in one group, a group of three, a pipeline of three, prefill and decode apart, three requests in flight, requests one after another and in two waves, ranks whose segments do not match, a warm-up request, and a request with more compute on its path than its own time.

Every recorded run of session 11 that has a timeline, read with the new code (117 run folders; 114 completed):

| kind of run | runs | critical over the sum of all devices (min, median, max) | critical over the window (min, median, max) |
|---|---|---|---|
| pipeline (PP3, PP6) | 56 | 0.34, 1.00, 1.00 | 0.37, 0.89, 1.00 |
| TP group of three | 41 | 0.29, 0.39, 0.70 | 0.04, 0.91, 0.92 |
| hybrid (a stage and a TP group of two) | 7 | 0.23, 0.42, 0.70 | 0.13, 0.18, 0.44 |
| other (one rank, cold and warm starts) | 10 | 1.00, 1.00, 1.00 | 0.67, 0.81, 1.00 |

- In all 114 completed runs the critical value is no larger than the window and no larger than the sum. No request had more compute on its path than its own time, and no step had ranks whose segments did not match.
- The three runs that did not complete (`PS_h2_7b_r1`, `TM_p3_7b_r1`, `X32_cold_r1`) are read too. The bounds are not claimed for them. `PS_h2_7b_r1` breaks one, and the result names it (`uneven_requests`, `over_request`).
- A pipeline with one request in flight gives a ratio of 1.00: the sum is the path. The pipelines below 1.00 are the runs with several requests in flight (for example `P6_all_r1`: 15.4 s on the path of a request, 45.3 s over all devices, a window of 38.3 s).
- In a TP group of three the sum counts the same instant three times. The median ratio is 0.39.

One run in full, `A5_t3_15b_wifi_r1` (1.5B, TP3 over Wi-Fi, m5, gtx, air):

| | seconds |
|---|---|
| compute, m5 | 38.37 |
| compute, gtx | 58.21 |
| compute, air | 37.74 |
| the sum of the three | 134.3 |
| compute on the critical path | 59.28 (17.3% of the window) |
| the window | 341.7 |

The card of session 11 would have read "134 s of compute in a window of 342 s". The job waited 59 s for compute.

## 10. B2: seconds beside every share

Every place that showed a share now shows seconds first and the share in brackets (`timeline.s_share`): the run card (`card.py`), the report across runs (`report.py`), `timeline.html`, the dashboard run page and the explorer export. Per device: compute, transfer, wait with data in flight, wait for a peer that has not started to send, idle, and the window. Then the totals of the run and the critical compute beside the sum. `docs/MEASUREMENT.md` section 18.

Tests: `test_seconds_come_first_and_the_share_in_brackets`, `test_the_table_has_seconds_per_state_the_sums_and_the_critical_compute_beside_the_sum`, and the page tests of part C (section 17). Checked on scratch copies of `A5_t3_15b_wifi_r1` (card and timeline page) and on a report over six runs of session 11.

## 11. B3: bytes at both ends of every frame

`timeline.frame_check` pairs every send with the read of the same frame at the other end (the order on the link, section 3.1 of MEASUREMENT) and compares the bytes. The card prints the frames checked and the frames that differ. A run with any difference, or with a send that has no read, is marked. `docs/MEASUREMENT.md` section 19.

All completed runs of session 11 with frames between ranks (111 runs):

| | |
|---|---|
| frames checked | 3,091,703 |
| frames whose two ends differ | 0 |
| sends with no read | 0 |
| bytes handed to the kernel by senders | 46,960,563,880 |
| bytes read by receivers | 46,960,563,880 |

Every wait span that ends a read carries bytes; a span without bytes would show as an unpaired send, and there is none. The tooltip of a send block and of its receive block shows the frame number and the bytes of both ends (checked in the browser, section 17.2).

Tests: `test_every_frame_is_checked_at_both_ends`, `test_a_frame_whose_two_ends_differ_is_counted_and_named`, `test_a_send_with_no_receive_is_unpaired_and_its_bytes_stay_in_the_sent_total`, `test_frame_numbers_tie_a_send_block_to_its_receive_block`, `test_every_recorded_tp_run_of_session_11_that_completed_has_no_frame_that_differs`.

## 12. B4: the cost of the recorder

**What ran.** M5 alone, loopback, mps, torch 2.14.1, 2026-12-09 from 18:40 to 19:11, commit `ad69f78`, engine hash `93d6600e7a37`. The standard workload (`experiments/session11_measure/workload_w1.json`: 11 prompts, 320 tokens generated, one warm-up prompt). Per model three placements: one rank, a TP group of two, a pipeline of two (14 and 14 layers). Per placement three runs without `--timeline` and three with it, in turns (off, on, next placement), three rounds. 36 runs, `experiments/session14_trust/runs/B4_*`, started by `b4_series.sh`. The table is made by `b4_table.py` from the records.

All 36 runs completed. Within a placement the tokens are the same with the recorder on and off. Every run meets the identity criterion against its R0 reference (8 of 8).

Tokens per second, all prompts, prefill included (the number of the run card):

| model | placement | without `--timeline`, r1 r2 r3 | median | with `--timeline`, r1 r2 r3 | median | difference of the medians | spread of the runs without |
|---|---|---|---|---|---|---|---|
| 1.5B bf16 | one rank | 27.89 29.03 29.44 | 29.03 | 29.05 29.22 29.41 | 29.22 | +0.7% | 5.4% |
| 1.5B bf16 | TP 2 | 16.65 16.70 16.63 | 16.65 | 14.12 14.02 14.12 | 14.12 | -15.2% | 0.4% |
| 1.5B bf16 | PP 2 | 28.77 28.90 28.91 | 28.90 | 28.49 28.14 28.63 | 28.49 | -1.4% | 0.5% |
| 7B bf16 | one rank | 7.79 7.84 7.80 | 7.80 | 7.76 7.82 7.81 | 7.81 | +0.1% | 0.6% |
| 7B bf16 | TP 2 | 6.40 6.36 6.41 | 6.40 | 5.98 6.02 6.03 | 6.02 | -5.9% | 0.8% |
| 7B bf16 | PP 2 | 7.66 7.76 7.69 | 7.69 | 7.74 7.69 7.67 | 7.69 | +0.0% | 1.3% |

Tokens per second of decode alone:

| model | placement | without `--timeline`, r1 r2 r3 | median | with `--timeline`, r1 r2 r3 | median | difference of the medians | spread of the runs without |
|---|---|---|---|---|---|---|---|
| 1.5B bf16 | one rank | 28.49 29.68 30.09 | 29.68 | 29.72 29.89 30.09 | 29.89 | +0.7% | 5.4% |
| 1.5B bf16 | TP 2 | 17.10 17.15 17.11 | 17.11 | 14.42 14.32 14.42 | 14.42 | -15.7% | 0.3% |
| 1.5B bf16 | PP 2 | 29.55 29.70 29.69 | 29.69 | 29.36 28.92 29.40 | 29.36 | -1.1% | 0.5% |
| 7B bf16 | one rank | 7.95 7.99 7.95 | 7.95 | 7.91 7.98 7.97 | 7.97 | +0.2% | 0.6% |
| 7B bf16 | TP 2 | 6.58 6.54 6.60 | 6.58 | 6.13 6.18 6.19 | 6.18 | -6.1% | 1.0% |
| 7B bf16 | PP 2 | 7.83 7.93 7.85 | 7.85 | 7.90 7.86 7.84 | 7.86 | +0.0% | 1.4% |

The cost in time per decode token (medians):

| model | placement | without, ms per token | with, ms per token | difference | every run with is slower than every run without |
|---|---|---|---|---|---|
| 1.5B bf16 | one rank | 33.69 | 33.46 | -0.23 ms | no |
| 1.5B bf16 | TP 2 | 58.46 | 69.37 | +10.91 ms | yes |
| 1.5B bf16 | PP 2 | 33.68 | 34.05 | +0.37 ms | yes |
| 7B bf16 | one rank | 125.79 | 125.54 | -0.25 ms | no |
| 7B bf16 | TP 2 | 151.94 | 161.87 | +9.93 ms | yes |
| 7B bf16 | PP 2 | 127.31 | 127.30 | -0.01 ms | no |

What it says:

- **One rank and a pipeline: no cost that three runs can show**, except about 1 percent on the 1.5B pipeline (0.37 ms per token, and all three runs with the recorder are below all three without). On one rank the two sets overlap. The first run of the series (`B4_15b_single_off_r1`, 27.89) is the low one of its cell; that is the spread of 5.4 percent in the table.
- **A TP group pays.** 15 percent on 1.5B and 6 percent on 7B. In time the two differences are close: 10.91 and 9.93 ms per decode token. Spread over the 57 all-reduces of a token that is about 0.19 and 0.17 ms per all-reduce for the whole change. The share is large here because an all-reduce on loopback takes only 1.1 ms on 1.5B and 1.75 ms on 7B (section 13.2).
- **What these two numbers are, and are not** (review finding M12). They are aggregate differences between a run with the recorder and a run without, three repeats each, two model sizes, both ranks on one GPU. Turning the recorder on changes three things together: the wait for the device before an all-reduce, the clock readings, and the span records. No run changed one of them alone. So the runs do not give a cost of the device sync by itself, and they do not show that the cost per all-reduce is a constant. They show the size of the whole change in this setup.
- This agrees with the one earlier number: 9.3 ms per step on 1.5B with three TP ranks on the M5 (session 10, `docs/MEASUREMENT.md` section 6).
- What the recorder adds per all-reduce: a wait for the device at the end of the compute span, so that compute and copy can be told apart, and a clock reading and a record for each of about six spans. `docs/MEASUREMENT.md` section 3 said the sync "moves time, it does not add work". The runs say the recorder as a whole costs about 0.18 ms per all-reduce on MPS in this setup. Which part of that is the sync is not measured. Section 20 of MEASUREMENT says so.
- **What it means for the numbers of a TP run.** Tokens per second of a run with `--timeline` are lower than the same run without. On loopback the gap is 6 to 15 percent. Between hosts an all-reduce took 10 to 19 ms over Wi-Fi (section 13.1); if the whole change per all-reduce is the same there, the gap is 1 to 2 percent. That is an expectation built on an assumption the runs do not test, not a measurement. The between-host half of B4 is part 2.

Limits and one repeated run:

- Three runs per cell. The spread between runs of one cell is 0.3 to 1.4 percent (5.4 percent in the one cell with the first run of the series). A difference below about 1 percent is not shown by this series.
- Both ranks of TP 2 and PP 2 share one GPU. A TP rank on its own GPU waits for the device for less time.
- **The 7B runs swapped.** The M5 has 24 GB and Ohad's applications were open. Swap in use went from 2.7 GB before the first 7B run to between 6.0 and 9.9 GB during the series (the script prints it before every run: `b4_series_7b.out`; the highest reading, 9.9 GB, was taken by hand during the second run). The rates were steady all the same: the three runs of a cell are within 1.4 percent.
- `B4_15b_single_tl_r1` was made twice. I started the series first with a time limit that was too short, stopped it ten seconds into this run, and started it again detached. The half-written folder (no outcome, no token) was moved out of the session folder, and the run was made at the end of the 1.5B series instead of second. `B4_15b_single_off_r1` is from the first start and completed whole.

Critical compute and the frame check of the 18 runs with a timeline:

| runs | compute on the critical path | sum over the ranks | window | frames checked | differ |
|---|---|---|---|---|---|
| 1.5B one rank | 10.87 to 11.01 s | the same | 10.88 to 11.02 s | 0 | 0 |
| 1.5B PP 2 | 10.93 to 11.12 s | the same | 11.18 to 11.37 s | 656 | 0 |
| 1.5B TP 2 | 12.56 to 12.77 s | 23.78 to 24.35 s | 22.66 to 22.82 s | 38,048 | 0 |
| 7B one rank | 40.93 to 41.25 s | the same | 40.93 to 41.26 s | 0 | 0 |
| 7B PP 2 | 41.05 to 41.42 s | the same | 41.34 to 41.70 s | 656 | 0 |
| 7B TP 2 | 41.76 to 42.74 s | 81.43 to 83.51 s | 53.05 to 53.47 s | 38,048 | 0 |

The TP rows show why B1 was needed: the sum over the two ranks (24 s, 83 s) is longer than the window (23 s, 53 s). The compute on the path is 55 percent of the window on 1.5B and 79 percent on 7B.

## 13. B5: where the time of one all-reduce goes

`python -m nocturne.engines.torch_tp.tpcost RUN_DIR [--out DIR]` reads a recorded run. Per TP group, per rank and per phase it gives the parts of one all-reduce as the rank's recorder saw them: compute, device sync, copy to the host, send, wait with data in flight, wait for a peer that has not started to send, the sum and the copy back. Median and 90th percentile. It writes a table (`tpcost.md`), the numbers (`tpcost.json`) and a page with a stacked bar per rank (`tpcost.html`). It never writes into the run folder unless `--out` points there. `docs/MEASUREMENT.md` section 21.

### 13.1 Runs of session 11

Run on seven runs of session 11: `A5_t3_15b_loop_r1`, `A5_t3_15b_wifi_r1`, `T3_pair_r1`, `T3_pair_async_r1`, `PS_t3_7b_r1`, `H2_best_r1`, `H2_off_r1`. Output went to a scratch folder. Four decode tables are below. The prefill tables are in the tool's output.

Three things to know when reading them:

- These runs were recorded before session 14. They have no sync span, so the device sync is inside compute.
- Where one wait column is filled, the two kinds of wait cannot be told apart at the clock bound of the run (section 10 of MEASUREMENT).
- The median of a whole all-reduce is not the sum of the medians of its parts.

`A5_t3_15b_loop_r1` (1.5B bf16, TP3, three ranks on the M5, loopback, 14.06 tokens per second), group s0, decode steps: ms per all-reduce, median (90th percentile)

| rank | host | all-reduces | compute | copy to the host | send | wait (network or peer) | sum and copy back | one all-reduce |
|---|---|---|---|---|---|---|---|---|
| s0/0 | m5 mps | 17613 | 0.521 (0.749) | 0.139 (0.215) | 0.036 (0.063) | 0.265 (0.362) | 0.148 (0.182) | 1.129 (1.386) |
| s0/1 | m5 mps | 17613 | 0.525 (0.885) | 0.147 (0.232) | 0.034 (0.045) | 0.095 (0.408) | 0.158 (0.209) | 1.147 (1.436) |
| s0/2 | m5 mps | 17613 | 0.530 (0.891) | 0.144 (0.222) | 0.034 (0.043) | 0.118 (0.411) | 0.158 (0.210) | 1.143 (1.414) |

`A5_t3_15b_wifi_r1` (1.5B bf16, TP3 over Wi-Fi, m5, gtx, air, 0.94 tokens per second), group s0, decode steps: ms per all-reduce, median (90th percentile)

| rank | host | all-reduces | compute | copy to the host | send | wait (network or peer) | sum and copy back | one all-reduce |
|---|---|---|---|---|---|---|---|---|
| s0/0 | m5 mps | 17613 | 1.963 (2.377) | 0.745 (0.854) | 0.157 (0.213) | 7.176 (23.531) | 0.768 (1.065) | 10.587 (27.447) |
| s0/1 | gtx cuda | 17613 | 2.509 (2.980) | 0.193 (0.277) | 0.081 (0.126) | 6.771 (22.898) | 0.557 (0.761) | 10.188 (26.385) |
| s0/2 | air mps | 17613 | 1.840 (2.219) | 0.740 (0.948) | 0.243 (0.375) | 6.334 (23.465) | 0.971 (1.377) | 10.117 (27.664) |

`T3_pair_r1` (7B bf16, TP3 over Wi-Fi, m5, gtx, air, 0.64 tokens per second), group s0, decode steps: ms per all-reduce, median (90th percentile)

| rank | host | all-reduces | compute | copy to the host | send | wait, data in flight | wait, peer has not started to send | wait (network or peer) | sum and copy back | one all-reduce |
|---|---|---|---|---|---|---|---|---|---|---|
| s0/0 | m5 mps | 17613 | 3.304 (3.890) | 0.676 (0.864) | 0.183 (0.243) |  |  | 13.752 (32.281) | 0.843 (1.192) | 19.345 (38.221) |
| s0/1 | gtx cuda | 17613 | 3.704 (9.838) | 0.203 (0.331) | 0.086 (0.127) | 10.985 (30.548) | 0.000 (5.607) |  | 0.536 (0.767) | 18.683 (41.243) |
| s0/2 | air mps | 17613 | 2.541 (2.969) | 0.702 (0.804) | 0.204 (0.286) |  |  | 14.159 (37.179) | 0.969 (1.225) | 18.553 (41.930) |

`H2_best_r1` (7B bf16, hybrid: m5 as a stage, then a TP group of air and gtx, 2.70 tokens per second), group s1, decode steps: ms per all-reduce, median (90th percentile)

| rank | host | all-reduces | compute | copy to the host | send | wait (network or peer) | sum and copy back | one all-reduce |
|---|---|---|---|---|---|---|---|---|
| s1/0 | air mps | 11124 | 3.228 (3.545) | 0.445 (0.695) | 0.108 (0.141) | 3.723 (10.527) | 0.808 (0.961) | 8.026 (14.049) |
| s1/1 | gtx cuda | 11124 | 2.290 (4.213) | 0.153 (0.208) | 0.060 (0.078) | 5.118 (11.214) | 0.383 (0.541) | 8.667 (13.939) |

What the tables say:

- On loopback (1.5B, three ranks on one M5) one all-reduce takes 1.13 ms. Compute is 0.52 ms of it. The rank's own work around the all-reduce (two copies and the send) is 0.33 ms. The wait is 0.10 to 0.27 ms.
- Over Wi-Fi the same placement takes 10.1 to 10.6 ms per all-reduce, and 6.3 to 7.2 ms of it is the wait. The 90th percentile of the wait is 23 ms: the tail of the Wi-Fi link, 57 times per token.
- On 7B over Wi-Fi the wait is 11 to 14 ms of 19 ms.
- Compute per all-reduce on the Macs is 1.8 to 2.0 ms over Wi-Fi against 0.52 ms on loopback for the same slice of 1.5B. A rank that waits long between two short pieces of compute does not keep its device warm. This is the idle gap of session 12 (`docs/PLANNER.md` section 9), seen here per all-reduce.
- `PS_t3_7b_r1` shows 0.000 for the copy and the send: it was recorded at a detail level without those spans. The tool prints the zero; it does not guess.

The B4 runs of TP2 on loopback, recorded with the sync span, are in section 13.2.

### 13.2 The B4 runs of TP 2 on loopback

Run on the six B4 runs of TP 2 with a timeline. These are the first runs with the sync span, so the device sync has its own column. The second run of each model is below; the other two agree within a few percent (the outputs are reproducible with the command of section 13).

`B4_15b_tp2_tl_r2`, group s0, decode steps: ms per all-reduce, median (90th percentile)

| rank | host | all-reduces | compute | device sync | copy to the host | send | wait (network or peer) | sum and copy back | one all-reduce |
|---|---|---|---|---|---|---|---|---|---|
| s0/0 | m5 mps | 17613 | 0.129 (0.154) | 0.362 (0.867) | 0.196 (0.239) | 0.023 (0.026) | 0.097 (0.421) | 0.164 (0.257) | 1.120 (1.479) |
| s0/1 | m5 mps | 17613 | 0.126 (0.150) | 0.371 (0.865) | 0.198 (0.240) | 0.023 (0.026) | 0.094 (0.392) | 0.167 (0.260) | 1.098 (1.478) |

`B4_15b_tp2_tl_r2`, group s0, prefill steps: ms per all-reduce, median (90th percentile)

| rank | host | all-reduces | compute | device sync | copy to the host | send | wait (network or peer) | sum and copy back | one all-reduce |
|---|---|---|---|---|---|---|---|---|---|
| s0/0 | m5 mps | 627 | 0.163 (0.208) | 0.557 (1.110) | 0.201 (0.227) | 0.100 (0.159) | 0.503 (1.060) | 0.236 (0.326) | 1.795 (2.436) |
| s0/1 | m5 mps | 627 | 0.154 (0.202) | 0.544 (1.031) | 0.198 (0.248) | 0.100 (0.189) | 0.527 (1.149) | 0.229 (0.274) | 1.812 (2.831) |

`B4_7b_tp2_tl_r2`, group s0, decode steps: ms per all-reduce, median (90th percentile)

| rank | host | all-reduces | compute | device sync | copy to the host | send | wait (network or peer) | sum and copy back | one all-reduce |
|---|---|---|---|---|---|---|---|---|---|
| s0/0 | m5 mps | 17613 | 0.132 (0.154) | 0.882 (3.464) | 0.202 (0.266) | 0.023 (0.026) | 0.160 (0.415) | 0.170 (0.268) | 1.748 (4.205) |
| s0/1 | m5 mps | 17613 | 0.132 (0.153) | 0.887 (3.493) | 0.200 (0.262) | 0.024 (0.027) | 0.109 (0.399) | 0.174 (0.268) | 1.771 (4.177) |

`B4_7b_tp2_tl_r2`, group s0, prefill steps: ms per all-reduce, median (90th percentile)

| rank | host | all-reduces | compute | device sync | copy to the host | send | wait, data in flight | wait, peer has not started to send | sum and copy back | one all-reduce |
|---|---|---|---|---|---|---|---|---|---|---|
| s0/0 | m5 mps | 627 | 0.187 (0.232) | 1.275 (4.258) | 0.219 (0.503) | 0.215 (0.395) | 0.585 (1.600) | 0.000 (1.854) | 0.298 (0.867) | 4.744 (7.994) |
| s0/1 | m5 mps | 627 | 0.185 (0.232) | 1.317 (4.479) | 0.219 (0.494) | 0.222 (0.319) | 0.593 (1.690) | 0.000 (1.728) | 0.291 (0.958) | 4.996 (7.171) |

What the tables say:

- The compute column is now thread time only: 0.13 ms to queue the work of a slice. The work itself shows as the device sync: 0.36 ms on 1.5B and 0.88 ms on 7B per all-reduce, with two ranks on one GPU.
- The rank's own work around an all-reduce does not depend on the model: copy to the host 0.20 ms, send 0.02 ms, the sum and the copy back 0.17 ms. Together about 0.4 ms per all-reduce, 22 ms per token. On 1.5B that is more than the device work.
- The wait is 0.09 to 0.16 ms. On loopback the network is not the cost of TP. The copies are.
- The device sync on 7B has a median of 0.88 ms, a mean of 1.95 ms and a 90th percentile of 3.5 ms, the same in all three runs. A layer has two all-reduces, a small one after attention and a large one after the MLP, and the tool does not tell them apart. I read the two sizes as these two; that is a reading, not a measurement. For the time of a token the mean is the number to multiply, not the median.
- The compute column is the mean of the thread time in the same way: 0.10 ms.
- This matches B6 (section 14) from another side: the work of a rank around its all-reduce is about 1.1 ms per layer, two all-reduces per layer, and does not shrink with the share.

## 14. B6: is a slice of a layer cheaper by its share

`python -m nocturne.engines.torch_tp.profile bench --share 1,0.5,0.33`. One layer of the shape with the heads and the MLP rows of one TP rank at that share, cut by `shard.py` as for a rank. The decode step does the rank's own all-reduce work with no peer: sync the device, copy the partial to the host, add, copy back. `factor = decode_ms(share) / (weights_share * decode_ms(1))`. The definition and the reading are in `docs/PLANNER.md` section 14.

M5, mps, torch 2.14.1, 2026-12-09, 20 repeats, a KV length of 256. Milliseconds per layer per decode step.

1.5B bf16 (hidden 1536, 12 heads):

| share | heads | KV heads | MLP rows | share of the weights | with the all-reduce work | factor | matrix products only | factor |
|---|---|---|---|---|---|---|---|---|
| 1 | 12 | 2 | 8960 | 1.000 | 2.102 | 1.00 | 0.975 | 1.00 |
| 0.5 | 6 | 1 | 4480 | 0.500 | 1.618 | 1.54 | 0.527 | 1.08 |
| 0.33 | 4 | 1 | 2944 | 0.332 | 1.501 | 2.15 | 0.423 | 1.31 |

7B bf16 (hidden 3584, 28 heads):

| share | heads | KV heads | MLP rows | share of the weights | with the all-reduce work | factor | matrix products only | factor |
|---|---|---|---|---|---|---|---|---|
| 1 | 28 | 4 | 18944 | 1.000 | 5.146 | 1.00 | 4.046 | 1.00 |
| 0.5 | 14 | 2 | 9472 | 0.500 | 3.158 | 1.23 | 2.077 | 1.03 |
| 0.33 | 9 | 2 | 6272 | 0.333 | 2.580 | 1.51 | 1.495 | 1.11 |

7B Q4_K_M (its layers come in four kinds by the stored types; the two kinds below hold 24 of the 28 layers):

| kind | share | heads | MLP rows | with the all-reduce work | factor | matrix products only | factor |
|---|---|---|---|---|---|---|---|
| first, 12 layers | 1 | 28 | 18944 | 143.615 | 1.00 | 142.745 | 1.00 |
| first, 12 layers | 0.5 | 14 | 9472 | 72.325 | 1.01 | 71.858 | 1.01 |
| first, 12 layers | 0.33 | 10 | 6144 | 48.623 | 1.02 | 47.657 | 1.01 |
| second, 12 layers | 1 | 28 | 18944 | 127.675 | 1.00 | 126.862 | 1.00 |
| second, 12 layers | 0.5 | 14 | 9472 | 64.562 | 1.01 | 63.850 | 1.01 |
| second, 12 layers | 0.33 | 10 | 6144 | 43.362 | 1.03 | 42.285 | 1.01 |

The two kinds of two layers each give the same factors (1.01 to 1.03).

What it says:

- Half a quantized layer costs half. The time is the dequantization, and it follows the bytes.
- The matrix products of half a bf16 layer cost about half (1.03 to 1.08). At a third, 1.11 to 1.31.
- With the rank's own all-reduce work, half a bf16 layer costs 1.23 times its share on 7B and 1.54 times on 1.5B. The work around an all-reduce (the device sync and two copies) is about 1.1 ms per layer on MPS and does not shrink with the share. This is a real part of the TP compute.
- The device summary of the M5 in the registry carries the factor per stored type at shares 0.5 and 0.33 (`estimate.share_factor`). The cost model is not changed in this session.
- Only the M5 is measured. The Air and gtx are part 2.

## 15. B7: the floor of the network, and gloo as a reference

`python -m nocturne.engines.torch_tp.arfloor --peer 127.0.0.1 --hidden 3584 --count 56 --repeats 50`, M5, loopback, 2026-12-09, torch 2.14.1, with nothing else running. The result file is `experiments/session14_trust/arfloor_m5_loopback.json`. One round is 56 exchanges of one hidden state of 3584 values in bf16 (7192 bytes per frame), both directions, with no compute. A recorded decode step of 7B in a group of two has 57 all-reduces, not 56 (review finding M10: `B4_7b_tp2_tl_r1`, every decode step of rank `s0/0`). So the number to carry is the time per exchange, and a floor per token is 57 times that. The tool now defaults to 57. `docs/MEASUREMENT.md` section 22.

| transport | median of a round, ms | 10th percentile | 90th percentile | min | per exchange, µs |
|---|---|---|---|---|---|
| our transport, this side | 2.907 | 2.863 | 2.930 | 2.772 | 51.9 |
| our transport, far side | 2.883 | 2.846 | 2.907 | 2.753 | 51.5 |
| `torch.distributed`, gloo | 27.927 | 27.683 | 28.200 | 27.307 | 498.7 |

- The installed torch has gloo, and its all-reduce accepts bf16 tensors. Nothing was installed.
- Our transport: 52 µs per exchange (2.9 ms for the 56 of a round). For the 57 all-reduces of a decode token that is 2.96 ms. Both ends agree within 1 percent.
- The far side made its random payload inside its first round. That round is one of the five warm-up rounds, which are not counted, so no timed round held it. The tool now makes the payload once per side and the test checks it.
- gloo is 9.6 times slower on this link. I do not read this as "our transport is better". On loopback there is no wire, so both numbers are the cost of system calls, copies and wake-ups. The gloo half also does an all-reduce (an add on the CPU and its own algorithm), not two bare frames. So the two rows are not the same work. What the gloo row shows is only this: a library collective for the same tensor, on the same link, is not faster than our exchange. It does not show that our exchange has no overhead that could be removed (review finding M10).
- The use of the number is in part 2, between hosts: if the TP token time is close to compute plus this floor measured on the real link, the TP is network bound.
- Ports: 50077 (our transport) and 50078 (the gloo rendezvous), both bound to 127.0.0.1. gloo opens further ports of its own choice on loopback. Security is deferred by ADR-009.

## 16. B8: the NVLink reference, written and not run

`experiments/session14_trust/nvlink_reference/`: `README.md`, `run.sh` and `vllm_client.py`. On a machine with two NVIDIA GPUs joined by NVLink the script runs our engine as one rank, TP2 and PP2 on 7B bf16 with the standard workload, and then the same model under vLLM with `--tensor-parallel-size 2` if vLLM installs there. Nothing was run and nothing was rented. `bash -n` passes. Ohad and Lior decide.

## 17. Part C: the timeline with two lanes per device

### 17.1 What was built (C1, C2, C4)

One renderer, `nocturne/engines/torch_tp/lanes.js`, draws the timeline in three places: `timeline.html` of a run, the run page of the dashboard, and the explorer export (`python -m nocturne.engines.torch_tp.explorer RUN_DIR [RUN_DIR ...] --out FILE.html`). The data comes from one function, `timeline.lanes_data`. The definitions are in `docs/MEASUREMENT.md` section 23.

- Every device has a compute lane above a communication lane. A device with several ranks has one row per rank inside each lane. Idle is empty space.
- A send block is the send call. A receive block is the read. A thin line joins the end of the send call to the start of the read, with the label "in flight" and its duration when the line is 64 px or longer.
- The wait before a read is a hatched block in the lane of the receiver. It is split into "data in flight" and "peer has not started to send" where the split is reliable (section 10 of MEASUREMENT). Else it is one wait block.
- A run recorded before the read start existed (sessions 10 to 13) has one block for the wait and the read, and the page says so.
- The legend under the chart says why a send block is narrow, why the receive side is wider, and that the bytes are the same at both ends.
- The tooltip of a send block and of its receive block shows the frame number and the bytes at both ends.
- The button "one lane per device, the view before session 14" draws one lane with the five states of the run card.
- Under every timeline: the table of seconds per device (share in brackets), the sums, the critical compute beside the sum, the frames checked and the frames that differ, and the bytes sent and received per link. The dashboard run page shows the same table.

### 17.2 Pages checked in the browser

All checks ran on a dark page in the browser preview, on scratch copies of recorded runs. No run folder was edited. No console error on any page.

| page | run | what it draws | size |
|---|---|---|---|
| `timeline.html` | `LI_pp3_all_r1` (session 11) | the whole of request 10, 1538 blocks | 165 KB |
| `timeline.html` | `A5_t3_15b_wifi_r1` (session 11, TP3) | decode steps 49 to 51, 3626 blocks (the whole request is over the limit) | 330 KB |
| explorer export | the two runs above and `H2_off_r1` | 387,000 blocks. Mount 105 ms, one draw 4 ms | 43.1 MB |
| dashboard run page | `session11_measure/H2_off_r1` | the request select, the lanes, the two tables | data by request |

Checked by hand on these pages: the tooltips of a compute block, a copy, a send (frame 2877, 3,096 bytes sent, 3,096 received), a flight line and a wait; the one lane view; zoom, pan and the presets.

Limits, so a page stays small and fast:

| where | limit | what happens above it |
|---|---|---|
| `timeline.html` | 12,000 blocks (`timeline.LANES_MAX`) | the page shows the window of steps and says so |
| dashboard run page | 150,000 blocks (`runs.LANES_LIMIT`) | one request at a time |
| explorer export | 400,000 blocks (`explorer.EXPLORER_MAX`) | the export asks for `--req N` |
| flight lines in view | 400 | no line is drawn and a hint asks to zoom in |

### 17.3 Colors (C3)

The tool is `python -m nocturne.engines.torch_tp.palette_check` (pure). It was written in `docs/LEARNING_RESOURCES.md` first: the matrices of Machado, Oliveira and Fernandes (2009) at severity 1.0, and the distance in OKLab times 100. The bar of `palette.py`: 14 or more under each of the three deficiencies, 16 or more for full color vision. A pair under the bar passes only when `palette.py` names a second encoding for it.

Smallest difference between neighbours:

| palette | full color | protanopia | deuteranopia | tritanopia | under the bar, and what else tells the pair apart |
|---|---|---|---|---|---|
| device states (stack order) | 16.2 | 18.8 | 14.1 | 17.8 | none |
| device states, the two waits as one | 17.7 | 13.2 | 15.5 | 19.0 | transfer and wait: a cross hatch on the wait |
| groups | 21.4 | 13.5 | 18.5 | 24.0 | communication and idle: table columns with a head, never stacked |
| phases of a run | 17.2 | 9.6 | 4.4 | 15.7 | warm-up and prefill: a hatch on the warm-up request |
| requests (Okabe and Ito, cyclic) | 20.4 | 11.4 | 19.7 | 18.9 | orange and bluish green: the request number, on a block wide enough for it, in the request row above the lanes, and in the tooltip of every block |
| parts of an all-reduce | 0.0 | 0.0 | 0.0 | 0.0 | pairs share a color on purpose: dots, upright lines, a slanted hatch, a cross hatch |
| dashboard series, light | 33.6 | 24.7 | 31.7 | 30.8 | none |
| dashboard series, dark | 25.2 | 25.3 | 23.9 | 20.0 | none |
| status, light and dark | 13.6 | 11.3 | 11.3 | 9.6 | a text label beside every status color |

What this says, plainly:

- The device states pass the bar with no second encoding. This is the palette of session 11, unchanged.
- The request colors are the eight of Okabe and Ito. As a cycle they do not pass on color alone: orange next to bluish green is 11.4 under protanopia. A request is told by its number, so it can be followed in grayscale. That is the second encoding C3 asked for. Where the number is (review finding M13, checked on the canvas itself by `tests/bench/lanes_harness.js`): on every block that is wide enough for it, waits included; in the request row above the lanes, which has one row per slot, so two requests in flight never share a band; and in the tooltip of every block and of every band. A block narrower than its number has the strip of the request color only. At the zoom of the whole window that is most blocks of a long run, so there the request row and the tooltip carry the number. A warm-up request has a hatched band, and the legend says so.
- The status colors (good, warn, serious, critical) do not pass on color alone under any view. They never appear without a text label.

A second tool was run as a cross-check: the palette validator of the chart skill used in this session (`validate_palette.js`). It agrees on the numbers: 14.1 (deuteranopia) and 16.2 (full) for the states, 11.4 (protanopia) for the requests. It also applies rules that are not in our bar, and both palettes fail them: a lightness band and a chroma floor (our pale grays and light orange are pale on purpose; yellow and black are part of the Okabe and Ito set), and a contrast warning below 3 to 1 against the surface, which it says must be answered by labels or a table. Labels and the table are there. I did not change the colors to pass a bar that is not ours.

### 17.4 One place for every color

- `palette.py` holds every color: the chart colors (`js_colors()` for the canvas), the page colors for light and dark (`page_css()`), and the SVG patterns (`svg_patterns()`).
- The pages that take them: `timeline.html`, the run card, the report, the tpcost page, the explorer export, the dashboard (`/palette.css`), the tracker page, and the two matplotlib scripts `derive_hybrid.py` and `nocturne/bench/plot_edge.py`.
- `test_no_color_is_defined_outside_palette_py` greps every `.html`, `.css`, `.js` and `.py` under `nocturne/` and `scripts/` for a hex color, `rgb(` or `hsl(`. Two files are exempt and named in the test: `nocturne/bench/live/page.html` and `nocturne/bench/live/hybrid_page.html`, the live pages of sessions 5 and 6. `hybrid_page.html` has uncommitted changes of Ohad, so I did not touch either.
- Charts are drawn on the white chart surface also in a dark page, so the checked colors are the ones a reader sees.

### 17.5 Tests of part C

`tests/bench/test_session14_pages.py` (14 tests) and one new test in `tests/dashboard/test_dashboard.py`. They cover: a send block is the send call and a receive block is the read; the split of the wait; a flight with the bytes of both ends; a run with no read start; a device whose split cannot be read; the one lane view; a window; the scope of a page; the table; a filled page; every palette against the bar; a red and green pair that must fail; the Okabe and Ito requests with a number; no color outside `palette.py`.

## 18. The old gate at the end of part 1

A LAN run with none of the new options must send what it sent before. The gate placement is `placements/I0_pp2_15b_bf16_loop.yaml` (PP2 on loopback), with `--subset 4 --tokens 16 --long 1 --fixed 64`. `experiments/session14_trust/gate_compare.py OLD NEW` compares two run folders.

| old run | new run | tokens | the frames block | link counters | record, args and file names |
|---|---|---|---|---|---|
| `G0_gate_580f79d_r1` (the code before part 0) | `G1_gate_endcode_r1` (commit `ad69f78`, parts A, B and C) | 79 of 79 equal | 0 of 30 values differ | 2 of 60 differ, by 2 bytes | equal |
| `G0_gate_newcode_r1` (the code of part 0) | `G1_gate_endcode_r1` | 79 of 79 equal | 0 of 30 values differ | 0 of 60 differ | equal |
| `G0_gate_review_r1` (part 0 after the Codex review, the state of `0441b30`) | `G1_gate_endcode_r1` | 79 of 79 equal | 0 of 30 values differ | 2 of 60 differ, by 1 byte | equal |
| `G0_gate_newcode_r1` | `G1_gate_bcode00_r1` (parts A and B, before part C) | 79 of 79 equal | 0 of 30 values differ | 2 of 60 differ, by 4 bytes | equal |

- 74 decode steps, 2.0 frames and 3112 bytes per decode step, in every run.
- The link counters that differ are on the control link only. From the rank to the coordinator: 2 to 4 bytes in 1.5 MB. The READY and METRICS_REPLY frames carry measured values as text, so their length moves by a digit between two runs of the same code. From the coordinator to the rank: 1 byte against `G0_gate_review_r1`, whose run id is one character shorter; the run id travels in the PLAN frame. No data frame differs.
- The net mode tests on loopback pass (they are part of the engine suite, section 20).

## 19. Decisions I took in parts B and C, for Ohad to read

1. **Critical compute with several requests in flight.** The value is defined per request. The run reports the mean per request, and a value for the window that is the sum over the requests divided by the mean number of requests in flight. Without the division a run of three requests in flight could show a share of 250 percent. The reason is in `docs/MEASUREMENT.md` section 17.
2. **Ranks whose segments do not match** (a run that failed part way) fall back to the compute of the slowest rank in that step, which is a lower bound, and the step is counted and named on the card.
3. **New spans.** The recorder now records the start of a read and the device sync as its own span. Both exist only with `--timeline`. Old runs have neither; their pages and their `tpcost` tables say so. B4 measured the recorder as it is now, with the new spans.
4. **The gloo half of `arfloor`** calls `torch.distributed.all_reduce`, not a bare send and receive. It is the library operation a reader would use, so it is the fair outside reference, and it also holds an add that our half does not. Section 15 says what the comparison shows and what it does not.
5. **The share factor** is measured with the rank's own all-reduce work and also without it, so the two causes can be told apart. It is stored in the device summary and not used by the cost model.
6. **The timeline page.** The rows per rank of the old `timeline.html` are now rank rows inside the lanes of their device. The "one lane" button gives one lane per device with the five states of the run card. That is the view of the card and of the explorer prototype, not the old rows per rank. An old screenshot of the rows per rank is matched by the rank rows of the two lane view.
7. **The explorer** is a new export (`explorer.py`, `explorer_page.html`). The prototype in `experiments/session11_measure/explorer_proto/` is Ohad's and was not touched.
8. **Colors that changed.** The third series color of the dashboard went from green to violet, so that green stays a status color. The tracker page takes the page colors of the dashboard. Charts are drawn on the white chart surface also in a dark page.
9. **Two files are exempt from the color test**: the live bench pages of sessions 5 and 6 (`nocturne/bench/live/page.html`, `hybrid_page.html`). `hybrid_page.html` holds uncommitted work of Ohad.
10. **The extra rules of the second palette tool** (a lightness band, a chroma floor) were not adopted. Section 17.3 reports that both palettes fail them.
11. **Page limits.** A `timeline.html` holds at most 12,000 blocks and falls back to a window of steps; the dashboard serves one request at a time above 150,000 blocks. The numbers are in section 17.2.
12. **Order of work.** The loopback series (B4, B7, the last gate) ran after the code of parts A, B and C was committed, with the engine frozen at `ad69f78`. So the commit of part B holds the code, and the numbers are in the closing commit.

## 20. Tests, hashes, and what is not done

**Tests** (2026-12-09, M5, on the code of commit `ad69f78`):

| suite | command | result |
|---|---|---|
| repository Python (`.venv`) | `.venv/bin/python -m pytest tests -q -p no:cacheprovider` | 496 passed, 16 skipped, 1 warning |
| engine Python (torch 2.14.1) | `~/dev/nocturne-torch/bin/python -m pytest tests -q -p no:cacheprovider -o faulthandler_timeout=200 --ignore=tests/tracker/test_join.py --ignore=tests/tracker/test_tracker.py --ignore=tests/dashboard` | 913 passed, 11 skipped |

The engine suite holds the net mode tests on loopback (`tests/bench/test_session14_net.py`, `tests/net/`). They pass.

New tests of part 1, by item:

| item | tests |
|---|---|
| A2 (the store, the import) | `tests/tracker/test_registry.py`, `tests/bench/test_session14_registry.py` |
| A4 (the estimate and its gate) | `tests/placement/test_registry_rules.py` |
| A5 (the checks at request time, fake hosts) | `tests/placement/test_registry_rules.py`, `tests/bench/test_session14_registry.py` |
| A6 (the identity gate, both kinds of host) | `tests/bench/test_session14_registry.py` |
| B1, B2, B3, B5, B7 | `tests/bench/test_session14_measure.py` |
| C1 to C4 | `tests/bench/test_session14_pages.py`, `tests/dashboard/test_dashboard.py` |

Mutation check: section 7 (32 of 32 caught).

**Hashes** at the end of part 1:

| | |
|---|---|
| engine hash (`nocturne/engines/torch_tp/*.py`) | `93d6600e7a377df9564b0da71a8034b458284dcbf5bb24b479e995bbaa8fa536` |
| compute code hash (the seven files of section 8, item 1) | `6e604b4b28c41ceb3a6b3f4fd40187032301461c1e49b00d6370f5b9fbb47851` |
| networking code hash (`nocturne/net/`) | `7486e4aed9ed175452b209dee616c758746eb905af9ec896bbe8acd71b17ca9c` |

The compute code hash did not change through parts B and C, so the profiles of section 2 are still fresh. The engine hash changed: every host needs `git pull` before part 2, and every agent must join again.

**Not done in part 1, on purpose:**

- No second machine. The between-host halves of B4, B5, B6 and B7 are in `02_VALIDATE.md`.
- No router was asked. Section 3 of `03_INTERNET.md` is on hold.
- The NVLink reference was not run and nothing was rented.
- Nothing was installed. torch was not touched.
- The cost model of the planner was not changed.

## 21. The Codex review of `0441b30..8ff99de`, and the state after the fixes

2026-12-12, M5 alone, loopback, temporary registries and local files. No router was asked. No other machine was used. Part 2 was not started.

The review is `experiments/session14_trust/REVIEW_CODEX.md`: 6 high, 16 medium and 4 low findings. The reviewer's text is unchanged. My answer to every finding is at the end of that file, with the tests by name. Sections 1 to 20 above describe the state at `8ff99de` and are left as they were, except three wordings the review found wrong (section 12 for M12, section 15 for M10, section 17.3 for M13).

### 21.1 State per finding

| finding | state | what changed, in one line |
|---|---|---|
| H1 | fixed | A record is read only when it is a record of this run: device kind, shape and mode, machine, thread count (`freshness.identity`). Enrollment runs on the configured device and threads. |
| H2 | fixed | An estimate and its leave one out set rest only on records that are fresh and of this device. What was left out is named. |
| H3 | fixed | Every mode is checked before it competes. The source of a host is the record of the mode that won. |
| H4 | fixed | One path per pair, only a path the pair may take now, a failed probe is kept as a row and is not a link, two directions on two paths are printed apart. |
| H5 | fixed | One name, one machine, for both enroll paths (`AliasConflict`, the tracker answers 409, `release`, `--new-machine`). |
| H6 | fixed | Critical compute and its window hold the same timed requests. A partial trace is flagged (`incomplete`, `complete`) and the card says so. |
| M1 | fixed | An explicit file is held to the identity rule and to the paths of the run, and every plan carries its sources. |
| M2, M16 | fixed | A new shape joins the catalog before anything is asked. `--no-checks` measures nothing. |
| M3 | fixed | A cache hit is source `cache` with its age, not "measured now". |
| M4 | fixed | Every profile records its thread count. A cpu record of another count is not read. |
| M5 | fixed | A time ahead of the clock, or not a number, makes a record stale. |
| M6 | fixed | Prefill is told by the prompt length of the request list, so a prefill step of one token is prefill. |
| M7 | fixed in part | The check compares tags and counts waits with no bytes, and it is set against the transport counters. A frame number from the sender is deferred: it changes the wire. |
| M8 | fixed | A wait with a rank that has no clock relation is not split and has no flight. |
| M9 | fixed | Every flight says whether the start of its read was recorded. The head reader thread now hands it over. |
| M10 | fixed | The floor counts 57 exchanges, is read per exchange, and no timed round makes a payload. The gloo sentence is corrected. |
| M11 | fixed | A gloo rank refuses every interface and an unnamed interface before a socket is opened. |
| M12 | fixed by wording | The recorder cost is an aggregate difference. No cost of the sync alone is claimed. |
| M13 | fixed | A hatched warm-up band, one request row per slot, the number on waits, and the claim corrected. Tested on the canvas calls under node. |
| M14 | fixed | A timeline, sample, record, job or log file that leads outside the run folder is not opened. |
| M15 | fixed | The loader refuses a row of the wrong types. The tooltip writes numbers and escaped text only. |
| L1 to L4 | fixed | The recorder clock is scoped to live recorders. Page times keep whole ns. A run with no decode step keeps its table. The skip filter covers the unpaired tail. |

Found in passing and closed: the dashboard route that serves a file of a run folder followed a link out of the folder and would have served the target (same class as M14).

### 21.2 Checks after the fixes

| check | command | result |
|---|---|---|
| repository Python (`.venv`) | `.venv/bin/python -m pytest tests -q -p no:cacheprovider` | 523 passed, 18 skipped, 1 warning |
| engine Python (torch 2.14.1) | the command of section 20 | 953 passed, 11 skipped (913 and 11 at `8ff99de`) |
| mutation check | `.venv/bin/python experiments/session14_trust/mutate.py experiments/session14_trust/mutation_review.json` | 62 of 62 caught (the 32 of section 7 and 30 for the rules of the review) |
| the old gate | `gate_compare.py runs/G1_gate_endcode_r1 runs/G2_gate_rvwcode_r1` | tokens equal (79), 0 of 30 frame values differ, 74 decode steps, 2.0 frames and 3112 bytes per decode step, 0 of 60 link counters differ |
| the new tests on a copy of `8ff99de` | the copy is `git archive 8ff99de` plus the new test files, in a temporary folder | 41 new tests fail there (40 under the engine Python, the tracker test of H5 under `.venv`), and so do the two dashboard tests that were extended |
| frame counters, recorded runs | `timeline.counters_check` over the 123 completed runs with a timeline | the step frames equal the frames checked in every run; no tag differs |

The gate run `G2_gate_rvwcode_r1` is the gate placement with none of the new options (`--subset 4 --tokens 16 --long 1 --fixed 64`, qwen2.5-1.5b-bf16, PP 2, both ranks on mps, loopback). Its folder is in `runs/`, without `first_logits.npz`. The sleep guard the run started was stopped after it.

The first engine suite run after the fixes had 3 failures out of 964. All three were old tests whose expectation the review fixes change on purpose. They were updated, and the suite was run again in full:

| old test | why it changed |
|---|---|
| `test_a_profile_of_the_default_mode_keeps_the_keys_of_before` (session 13) | A profile of the default mode now holds `torch_threads` (M4). It still holds no `compute_dtype` and no `resident`. |
| `test_a_link_profile_per_path_type_puts_the_paths_into_the_plan` (part 0) | A link file with a relay link is refused by a plan with only the LAN step on (M1). The test now asserts the refusal, then plans with the steps on. |
| `test_the_import_keeps_what_passes_the_rules_and_says_why_for_the_rest` (part 1) | The fixture's link file had the time of the test run, ahead of the fixed clock of the test. That is now stale (M5). The fixture sets the file time. |

Other old tests changed with the fixes: the test of a plan from two files asserts the source labels (M1); the identity gate test for an agent host passes the relay step (M1); two tests of the head reader queue read five fields (M9); the exact rows of flights and of communication blocks gained a column (M9); the dashboard lanes fixture carries a clock record, and the case with no clock is asserted apart (M8).

### 21.3 Hashes

| | at `8ff99de` | after the fixes | why |
|---|---|---|---|
| engine hash | `93d6600e7a37...` | `1ef69edc03ea527154f0393023c53f50396a9a4276e7904eefda8340cc0ff0f5` | the recorder, the timeline, the planner side |
| compute code hash | `6e604b4b28c4...` | `dad1580611c23309bbfaf20b867ff807eb30c7b92cabad3b97cd09fca884f555` | `profile.py` records the thread count (M4) |
| networking code hash | `7486e4aed9ed...` | `d0e1b5bc67246fc254a4f2466931dc642160ef49dd380e62791a6207b815a1a3` | the inventory (H1), the failed probe row (H4) |

What follows for the hosts:

- Every host needs `git pull`. A rank of the old code is refused.
- Every agent and every guest joins again.
- Every LAN host enrolls again: `python -m nocturne.registry enroll HOST`. The compute code hash changed, so the profiles of 2026-12-09 are stale by rule 1. A plan still reads a stale record and says so; it never reads a record of another device, shape, machine or thread count.
- The M5 was enrolled again later the same day, on Ohad's word (section 21.5).

### 21.4 Not done, and limits

- M7: no frame number from the sender. Two frames of equal size and equal tags that change places, and a frame missing at both ends, are not seen by the check. It needs a field in the frame header, which changes the bytes of every frame and so breaks the old gate. It belongs in a step that may change the wire.
- M12: no run that changes the device sync alone was made. The cost of the sync by itself is not known.
- M13: no text alternative per block for a screen reader. The table under the timeline is the text form of the seconds.
- The pages in a browser. Two pages were built with the new code from recorded runs and opened, with no console error: `timeline.html` of a copy of `A5_t3_15b_wifi_r1` (session 11, three hosts: the request row, the number on waits, dashed flights, since that run did not record the start of a read) and the explorer export of `B4_15b_tp2_tl_r1`, request 1 (the hatched warm-up band and its legend entry). Not opened: the dashboard run page, a run with several slots, and a run with no decode step (L3). For those the tests check the page data, the order of the calls in the template, and the drawing calls of `lanes.js` under node.
- The identity rule compares what a record holds. A record from before the fix lacks some fields; it is read and marked "not verified".
- A host that is not behind an agent counts as on the LAN of the tracker (ADR-010 as it stands). A LAN host in another home would be read with its LAN link.
- Everything here ran on one machine. Section 3 of `03_INTERNET.md` is on hold. Part 2 was not started.

### 21.5 The M5 enrolled again (2026-12-12, on Ohad's word)

`~/dev/nocturne-torch/bin/python -m nocturne.registry enroll m5 --links none --budget-s 0`, on the M5, in a local shell, on commit `a0ed2c3`. `--links none`: no other host was reached. The command needs the engine Python; with `.venv` it stops at the torch import and writes nothing.

| part | time |
|---|---|
| inventory | 1.0 s |
| device summary | 69.8 s |
| 12 profiles | 1090.2 s |
| total | 1161.0 s |

Per benchmark, in the order they ran: 0.5B bf16 8.2 s, 1.5B bf16 8.2 s, 32B Q6_K 92.4 s, 0.5B Q4_K_M 13.1 s, 1.5B Q4_K_M 20.6 s, 32B Q8_0 38.7 s, 7B bf16 10.0 s, Qwen3 8B Q4_K_M 60.1 s, 7B Q4_K_M 124.5 s, 14B Q4_K_M 144.7 s, 32B Q4_K_M 247.7 s, 32B Q5_K_M 322.0 s. Each is within 6 percent of its time in section 2 (the largest gaps: 32B Q8_0 36.8 to 38.7 s, 7B bf16 9.5 to 10.0 s).

State after it: `python -m nocturne.registry state` says `m5: fresh`, 12 profiles, the device summary, 0 owed. Every new record holds the compute code hash `dad1580611c2`, the device `mps` and the thread count 4 (the count torch reports on this machine).

Found while it ran, and fixed after it (section 21.6): the order of the benchmarks is still the order by bytes, with the 92 s benchmark third. Section 2 says the order was changed to the rates of the device summary. The code does that only when the summary holds every stored type of every shape. The 0.5B Q4_K_M shape holds a Q5_0 tensor, the summary has no Q5_0 rate, and `enroll.cheapest_first` then orders the whole catalog by bytes. With the whole catalog (`--budget-s 0`) the order changes nothing. With the default budget of 300 s it decides which benchmarks stay owed.

### 21.6 The order of the fixed test, fixed (2026-12-12, on Ohad's word)

`enroll.cheapest_first` now prices a stored type the summary did not measure at the rate of its stand-in (`enroll.stand_in`): the measured type of its own family, plain or quantized, nearest in bits per weight. For Q5_0 on the M5 that is Q5_K. A quantized type never takes a plain rate. When the summary holds no type of the family, the whole catalog is ordered by bytes, as before. The stand-in prices the order only. The profile itself is measured.

Check against the real registry, read only: with the device summary of section 21.5 the new order of the 12 shapes is exactly the order of their measured benchmark times (8.2, 8.2, 10.0, 13.1, 20.6, 38.7, 60.1, 92.4, 124.5, 144.7, 247.7, 322.0 s). By these times a first enroll with the default budget of 300 s would run the device summary (70 s) and then the eight cheapest shapes: the eighth starts at about 229 s and ends at about 321 s, and no benchmark starts after 300 s. The four longest stay owed (7B, 14B and 32B Q4_K_M, 32B Q5_K_M). That is worked out from the times above, not run. The M5 was not enrolled again for this: nothing it measured depends on the order.

The same function orders the items of an agent host (`tracker/app.py`), so both enroll paths have the fix.

| check | result |
|---|---|
| new test | `test_a_stored_type_the_summary_did_not_measure_is_priced_by_its_stand_in_and_the_rate_order_holds` (`tests/tracker/test_registry.py`) |
| mutation check | 65 of 65 caught (`mutation_review.json`; three new mutations of the stand-in rule) |
| repository Python | 524 passed, 18 skipped |
| engine Python | 954 passed, 11 skipped |
| hashes | unchanged: `registry/enroll.py` is in none of the three, so no host owes anything new for this |

One more thing changed. `test_an_order_is_never_run_twice` (part 0) failed once in a repository suite run that shared the machine with the mutation check, and passed five times alone. The agent posts the result of an order first and clears the order from its running set after it. The test read the set at once. It now waits up to 5 s for the set to clear. The agent code is unchanged.

## 22. The join made cold (2026-12-12, Ohad's decision), and the hosts joined that day

### 22.1 What happened before the change

Ohad pushed `9d9df1e`. The hosts were then enrolled from the M5, on the home Wi-Fi, with the code of that commit (a join still ran the fixed test).

| host | what ran | result |
|---|---|---|
| M5 | `15_join.sh --self`, `16_join_apply.py apply --peer m5 --no-enroll` | its `bind` in `~/.nocturne/peers.yaml` moved from the hotspot address to the Wi-Fi address. The first report had one failed check (a VPN held the default route); the second, with the VPN off, had none |
| Air | the join line, then `apply` of its report of 2026-12-06 with `--no-enroll`, then `enroll air` | the join script waited more than 17 minutes in `git status` and an automatic `git repack` of the iCloud copy, and was stopped by hand. Its report of 2026-12-06 held today's Wi-Fi address, so that one was applied. Engine hash on the Air read over ssh: `1ef69edc03ea`. Enroll: inventory 77.8 s, device summary 104.0 s, 4 profiles 128.6 s, 8 left after 300 s, total 319.8 s |
| Air, later | `enroll air --links none --budget-s 0` | the 8 owed benchmarks: 33.4, 49.1, 167.6, 126.6, 255.4, 286.9, 449.8, 581.5 s. 8 profiles 1950.2 s, inventory 84.0 s, total 2034.2 s. The Air holds the whole catalog |
| Surface | the Windows join line, then `enroll surface` | the join pulled it to `9d9df1e`. The enroll failed: the device summary ran past the 900 s limit of that step (`subprocess.TimeoutExpired`). Nothing but the inventory was stored |
| gtx | nothing | it did not answer on its ssh port all day |

The Surface in detail. The summary process was still running on the Surface 15 minutes 23 seconds after its start, at about 180 percent CPU, and was gone about 20 seconds later. Read: it finished at about 15.5 minutes and had nowhere to write, since the enroll had cut the connection at 15 minutes. This is an inference; the end was not seen. The summary limits itself to 45 s per stored type and 150 s in all, but it checks those limits only between measurements. One measurement of a quantized reference layer on that CPU is far longer, and nothing cuts it. The summary had run only on the M5 (70 s) before that day. Not fixed: the repair is in `profile.py`, which is in the compute code hash.

Two things of that day that disturb numbers. The Air and Surface enrolls ran at the same time for some minutes, so the links measured at the end of the Air's enroll were taken while the Surface computed. They were measured again (22.4).

A mistake of mine: I sent the join line to the Air. Its repository comes through iCloud, and git in that folder was known to wait for minutes (the note of session 11). The M5's own repository was checked after it: `9d9df1e`, the same three modified files as before.

### 22.2 The decision and what changed

Ohad, 2026-12-12: the test when a device joins runs no benchmark. It records the memory that is available, the GPU, the connectivity (rate and round trip) and the operating system. The benchmark is good, and it is a separate thing. This reverses his decision of 2026-12-09 ("profile at join"), which is kept in `docs/PLANNER.md` section 13 beside the new one.

| part | before | now |
|---|---|---|
| `python -m nocturne.registry enroll HOST` | inventory, device summary, profiles (300 s), links | the join: inventory, the light host probe (the RAM that is free now), links. No benchmark. `--shapes`, `--budget-s` and `--no-contend` are refused |
| `python -m nocturne.registry bench HOST` | did not exist | the fixed test: inventory, device summary, profiles. No link. The code of the old enroll, unchanged (`enroll_shell`, `enroll_agent`) |
| an agent that announces | the tracker's answer listed the benchmarks it owed, and the agent ran them | the answer lists none. `--bench-at-join` on the tracker restores the old answer. `enroll HOST --tracker T` asks the agent for the light probe (the order `host_probe`, which existed) |
| the dashboard's background | enrolled every online host with stale, missing or owed records | joins a host with no inventory. It starts no benchmark |
| the Workers page | "Enroll now" (the fixed test) | "Join now" and "Benchmark", and the memory that was free at the join |
| `registry state` | a host with no profile was "missing" | it is "joined, no benchmark", with its OS, its RAM or GPU memory, and the free memory of the join |
| the registry | six kinds of row | a seventh, `probe`: the light probe of a join |

What a plan does with a host that only joined did not change, because the rule was already there: no record and nothing to estimate from, so the planner measures the one shape of the request on that host and keeps it (`docs/PLANNER.md` 13.4, last row). An estimate from the cold facts alone is not built.

Files: `nocturne/registry/enroll.py` (`join_shell`, `join_agent`, `light_probe`), `store.py` (`put_probe`, `probe`), `__main__.py`; `nocturne/tracker/app.py` and `__main__.py`; `nocturne/dashboard/regview.py`, `server.py`, `__main__.py`, `static/app.js`; `scripts/16_join_apply.py` (its message). No file of `engines/torch_tp`, `net` or `worker_agent`.

### 22.3 Checks

| check | result |
|---|---|
| new tests | 4 in `tests/tracker/test_registry.py` (the LAN join, a failed probe, the agent join, the refused options), 2 in `tests/tracker/test_tracker.py` (the announce, an agent that joins) |
| old tests changed, each because the rule changed on purpose | the state test (a host with an inventory and no profile is `cold`, and the text holds the OS and the RAM); the two tracker tests of the fixed test at connect now start the tracker with `bench_at_join`; three dashboard tests (the background, the command line of a job, the badge) |
| mutation check | 73 of 73 caught (`mutation_join.json`; 8 new mutations of the join rule) |
| repository Python | 530 passed, 18 skipped |
| engine Python | 958 passed, 11 skipped |
| hashes | unchanged: engine `1ef69edc03ea`, compute code `dad1580611c2`, networking `d0e1b5bc6724`. No host has to pull for a run, and no record went stale |
| on a real host | `enroll surface --links none`: inventory 10.2 s, 5.6 of 6.2 GB RAM free, total 15.1 s, no benchmark. State: `surface: joined, no benchmark` |

The Workers page was opened in a browser against a scratch registry (`dashboard-scratch`, no background job): "Join now" and "Benchmark" show on each of the five hosts, with the memory line, and the console has no error. Not checked: a click on either button, and the "Joined" badge on the page (that registry holds no host that only joined; the badge is covered by the tests). The join of an agent host against a real agent (the test uses a tracker that answers the order). A plan with the Surface as a host that only joined.

### 22.4 The registry at the end of the day

| host | state |
|---|---|
| M5 | fresh, 12 profiles, device summary |
| Air | fresh, 12 profiles, device summary |
| Surface | joined, no benchmark: inventory, 5.6 of 6.2 GB free at the join |
| gtx, pc | not joined that day |

Links, measured three times in a row with `enroll --refresh-links`, no host busy, AWDL down on the M5 (2 MiB per direction, port 50078):

| pair | round trip, ms | out, MB/s | back, MB/s |
|---|---|---|---|
| Air and M5 | 8.29, 9.99, 8.83 | 3.7, 8.8, 10.0 | 4.0, 13.3, 11.1 |
| Air and Surface | 9.99, 9.88, 8.00 | 15.4, 13.7, 15.3 | 9.6, 10.8, 19.5 |
| M5 and Surface | 9.96, 9.94, 6.07 | 13.2, 14.9, 16.5 | 15.7, 17.3, 19.8 |

The registry holds the third of each. One probe of 2 MiB on this Wi-Fi moves by a factor of up to 2.7 between two runs a few seconds apart (Air to M5: 3.7 and 10.0 MB/s). A plan that reads one such number reads noise of that size.

## 23. Part 2 (`02_VALIDATE.md`), started 2026-12-12 evening on Ohad's word: section 0 and V1

Ohad, 2026-12-12 about 19:25: start without gtx, with the Air and the Surface. At about 19:47: gtx is on. Later: test every open thing on the four computers through the night, then send all of them to sleep. So part 2 runs on the M5 (coordinator), the Air and gtx as the file says, and the Surface is an extra host. The pc is not here (rung 4 of V3 is not run). No Thunderbolt cable (rung 2 and V4 step 1 are not run).
Predictions: `PREDICTIONS.md`, committed before the runs of each step (`60b8390` 19:33, `50bc6dc` 19:49, `f686593` 20:15, and the rung 3 note). Files of V1: `v1/`.

### 23.1 Section 0, before any run

| host | commit | engine hash | compute hash | networking hash | clock against `time.apple.com` (bound 30 ms) |
|---|---|---|---|---|---|
| M5 | `07dcb00` | `1ef69edc03ea` | `dad1580611c2` | `d0e1b5bc6724` | +102 ms |
| Air | `07dcb00` (the ref file, through iCloud) | `1ef69edc03ea` | `dad1580611c2` | `d0e1b5bc6724` | +8 ms |
| gtx | `07dcb00` | `1ef69edc03ea` | `dad1580611c2` | `d0e1b5bc6724` | +124 ms |
| Surface | `9d9df1e`, then `git pull --ff-only` to `07dcb00` | `1ef69edc03ea` | `dad1580611c2` | `d0e1b5bc6724` | +304 ms |

- The hashes agree on all four. The Surface was one commit behind; that commit touches no hashed file.
- No clock was stepped: `17_timesync.sh --set` needs sudo. The offsets are far under a second, which is what the OS level check is for (`docs/MEASUREMENT.md` section 2.1). Every run aligns its ranks with the engine level exchange.
- AWDL was up on the M5 and on the Air for the whole night. In sessions 11 and 12 it was up on the M5 and held down on the Air. The hold-down loop needs sudo on the Air. Ohad was given the line at about 19:55 and answered "done", but no loop ran on the Air or on the M5 afterwards and `awdl0` stayed up on both. Every number of this part with the Air in it is with AWDL up.
- The Air fell asleep once at about 19:45 (I had stopped its keep-awake earlier that day). One floor measurement broke on it (connection reset). I started `caffeinate -dimsu` on the Air again at 19:48.
- A try of the floor tool hung for ten minutes because of my wrapper script (it waited for the wrong first line of the far side). No number came from it. The wrapper is `arpair.py`, fixed.

### 23.2 V1 step 1: the hosts in the registry

`import-cache`: 0 fresh, 63 skipped (all already held or stale). The join is cold since `07dcb00`, so the fixed test (the benchmarks) is the `bench` command.

| host | what ran | time |
|---|---|---|
| M5 | the fixed test, whole catalog (section 21.5) | 1161 s |
| Air | join and the fixed test (section 22.1) | inventory 77.8 s, device summary 104.0 s, 12 profiles 128.6 s and 1950.2 s |
| Surface | cold join | inventory 10.2 s, total 15.1 s |
| gtx | cold join, 2026-12-12 19:54 | inventory 5.6 s, links to the Air and the M5 13.4 s, total 22.5 s; 7.6 of 8.3 GB RAM free |

The fixed test of gtx is in section 26.

### 23.3 V1 step 2: the 7B bf16 profile against session 12 phase A

Milliseconds per layer. Session 12 is the median of three profiles. The M5 and Air values of tonight are the profiles in the registry (the fixed test of 2026-12-12). The gtx value is the median of four `profile bench` runs of tonight (2.947, 2.998, 2.813, 2.903).

| host | number | session 12 | 2026-12-12 | change | spread in session 12 |
|---|---|---|---|---|---|
| M5 | decode | 4.173 | 4.243 | +1.7 percent | 8.4 percent |
| M5 | prefill per token | 0.0277 | 0.0324 | +16.7 percent | |
| M5 | per step | 0.366 | 0.321 | -12.2 percent | |
| M5 | output head | 9.631 | 9.573 | -0.6 percent | |
| Air | decode | 5.325 | 5.298 | -0.5 percent | 4.9 percent |
| Air | prefill per token | 0.0939 | 0.0943 | +0.4 percent | |
| Air | per step | 0.759 | 0.731 | -3.8 percent | |
| Air | output head | 12.146 | 12.235 | +0.7 percent | |
| gtx | decode | 2.917 | 2.925 (2.813 to 2.998) | +0.3 percent (-3.6 to +2.8) | 3.0 percent |
| gtx | prefill per token | 0.1424 | 0.139 to 0.143 | -2 to +1 percent | |

- Decode per layer is inside the session 12 spread on the M5 and on the Air. On gtx the median is, and one of four runs is 0.6 points outside.
- The prefill and the per step numbers of the M5 moved by 12 to 17 percent. The M5 had apps open and 2 GB of swap in use. The decode number, which the planner's decode rate uses, did not move.

### 23.4 V1 step 3: B6, a slice of a layer against its share

`profile bench --shape <7B bf16> --device D --share 1,0.5,0.33 --no-contend`, 20 repeats, KV length 256, milliseconds per layer per decode step. The factor is the time over (the share of the weights times the time at share 1). The M5 rows are those of part 1 (section 14, 2026-12-09).

| host | share | with the all-reduce work | factor | matrix products only | factor |
|---|---|---|---|---|---|
| M5, mps | 1 | 5.146 | 1.00 | 4.046 | 1.00 |
| M5, mps | 0.5 | 3.158 | 1.23 | 2.077 | 1.03 |
| M5, mps | 0.33 | 2.580 | 1.51 | 1.495 | 1.11 |
| Air, mps | 1 | 6.684 | 1.00 | 5.312 | 1.00 |
| Air, mps | 0.5 | 4.718 | 1.41 | 2.726 | 1.03 |
| Air, mps | 0.33 | 3.296 | 1.48 | 1.873 | 1.06 |
| Surface, cpu | 1 | 28.70 | 1.00 | 29.40 | 1.00 |
| Surface, cpu | 0.5 | 15.45 | 1.08 | 16.53 | 1.12 |
| Surface, cpu | 0.33 | 12.99 | 1.36 | 15.01 | 1.53 |
| gtx, cuda, four runs | 1 | 7.258, 4.240, 3.829, 3.968 | 1.00 | 3.597, 2.924, 2.932, 2.921 | 1.00 |
| gtx, cuda, four runs | 0.5 | 2.733, 2.550, 3.231, 3.110 | 0.75, 1.20, 1.69, 1.57 | 1.604, 0.605, 1.330, 1.704 | 0.89, 0.41, 0.91, 1.17 |
| gtx, cuda, three runs | 0.33 | 1.700, 2.499, 2.557 | 0.70, 1.77, 2.01 | 1.370, 1.407, 1.355 | 1.14, 1.45, 1.39 |

Against the predictions:

- The Air: every number is inside its range. The work around an all-reduce is 1.4 to 2.0 ms per layer on the Air (1.1 on the M5). One run; the middle row (2.0 ms at share 0.5) is higher than its neighbours, so the factor 1.41 carries about 0.15 of doubt.
- The Surface: share 1 and 0.5 are inside the range. At 0.33 the factor is 1.36, outside my range (0.95 to 1.15). A third of a layer on this CPU does not cost a third. I do not know why; the thread count is 4 on 8 logical cores and the slice is small.
- gtx: a miss. The matrix products alone at share 1 are 2.9 ms, under my range (I used the wrong session 12 number, 4.45 ms is its two process test). The rows of gtx do not repeat: the same share gives 0.6 to 1.7 ms without the all-reduce work and 2.5 to 3.2 with it, and the first run of all had 7.3 ms at share 1. Twenty repeats on this card are too few to give one number. What holds across the runs: with the all-reduce work, a half share costs 2.6 to 3.2 ms, so 1.2 to 1.7 times its share, and a third costs about 2.5 ms, so 1.8 to 2.0 times its share (the first run aside).
- So on every GPU host a TP rank pays a fixed 1 to 2 ms per layer for the work around the two all-reduces, and a slice costs more than its share. With 28 layers that is 30 to 55 ms per token that the cost model of the planner does not hold.

The dtype on gtx (the question of `02_VALIDATE.md` V1 step 3). The profile builds the layer in the dtype of the shape and computes in it; nothing is converted on the device. One layer of 7B on the GTX 1070, same code, three dtypes:

| dtype | decode per layer, ms | prefill per token per layer, ms | with the all-reduce work, share 1 | share 0.5 |
|---|---|---|---|---|
| bfloat16 (four runs) | 2.81 to 3.00 | 0.139 to 0.143 | 3.83 to 7.26 | 2.55 to 3.23 |
| float32 | 4.748 | 0.139 | 5.923 | 3.005 |
| float16 | 3.887 | 0.085 | 4.748 | 4.898 |

- bfloat16 is not emulated slowly on this card. One decode step in bfloat16 is 1.6 times faster than in float32 (it reads half the bytes), and the prefill is equal to float32. float16 is the fastest in prefill and slower than bfloat16 in decode.
- My prediction that the prefill in bfloat16 is 2 to 20 times slower than in float32 was wrong. The decode prediction (float32 takes 0.8 to 1.6 times) holds at its edge.
- So "bf16 on gtx" explains none of the TP compute of gtx. That part of Q3 is zero.

### 23.5 V1 step 4: B7, the floor of the all-reduces of one token between hosts

`arfloor`, hidden 3584, 57 exchanges per round, 50 rounds after 5 warm-up rounds, our transport, port 50077 bound to the LAN address of the far side for the time of the measurement (security deferred by ADR-009). One exchange: both sides send one hidden state (7192 bytes) and read the other's. Home Wi-Fi, AWDL up on both Macs.

| pair | time | per exchange, ms | a round of 57: median (10th to 90th percentile), ms |
|---|---|---|---|
| M5 and Air | 19:47, the Air just woken | 16.9 | 962 (851 to 1251) |
| M5 and Air | 19:52 | 16.6 | 945 (861 to 1186) |
| M5 and Air | 19:57 | 7.6 | 434 (350 to 443) |
| M5 and gtx | 20:12 | 4.8 | 274 (246 to 290) |
| Air and gtx | 20:12 | 4.7 | 270 (252 to 298) |
| M5 and Air | 20:12 | 18.1 | 1029 (931 to 1219) |

The floors measured beside every rung of the ladder are in section 24. On loopback on the M5 the same exchange takes 0.052 ms (section 15).

- Against the predictions: the pairs with gtx are inside (2.5 to 7 and 3 to 8 ms). The M5 and Air pair is outside in three of four takes (3 to 8 ms predicted, 16.6 to 18.1 measured), and it moves between 7.6 and 18 ms within minutes with nothing changed by us.
- A Mac reaches gtx in 4.7 ms and the other Mac in 8 to 18 ms. Both Macs are Wi-Fi stations of one access point, so a frame between them crosses the air twice. The two states of 7.6 and about 17 ms differ by close to one AWDL period (16 ms). I did not establish the cause; holding AWDL down on both Macs is the test, and it needs sudo.
- The 90th percentile against the median: 1.02 to 1.30. My prediction of "at least 1.3" does not hold; inside one state the link is steady, and the spread is between states.
- The floor per token on the Mac pair is 0.43 to 1.03 s with no compute at all. On a pair with gtx it is 0.27 s.

The gloo reference between hosts: not obtained.

- The tool's own gloo half between the M5 and the Air did not end in 180 s, twice. Run by hand with 3 rounds of 2 all-reduces it still did not end in 150 s.
- On the Air the gloo rank listened for its pair on an IPv6 link local address of `en0` (seen with `lsof`), not on the IPv4 address of the LAN. `GLOO_SOCKET_IFNAME=en0` makes gloo take the first address of the interface. The M5 rank never completes that connection. This is how gloo picks its address on macOS, not a fault of the link: our transport ran on the same pair before and after.
- The tool takes one interface name for both sides, so a Mac and a WSL host (whose interface has another name) cannot run the gloo half through it. The hidden rank options allow a name per side; see section 26 for the try between gtx and the Surface.
- So the gloo row exists on loopback only (section 15: our exchange 0.052 ms, gloo 0.50 ms). The Q1 criterion "our transport within 20 percent of gloo on the same link" is not checked on a real link. Fixing the address choice is an engine change, not made during a run series.

## 24. V3: the TP ladder (2026-12-12, 20:16 to 22:37)

`v3_series.sh` ran the rungs in the order 3, 5, 6, 1, 0. Per rung: the floor of its links (`arpair.py`, files in `v3/`), a short cache fill run (`PRE_*`, not a result), three runs with `--timeline`, one without, the floor again. Every run: `--link-probe --warmup 1 --workload experiments/session11_measure/workload_w1.json`, one request in flight, `--reference experiments/session11_measure/runs/S1_off_r1`. Model 7B bf16. 20 runs, all completed. The table of every run is `v3/table.json` (`v3_table.py`).

Not run: rung 2 (no cable), rung 4 (no pc), and one rank on gtx for rung 0 (7B bf16 plans at 15.6 GB, the card has 8 GB).
Changed against the file: rung 3 has shares 21 and 7 of 28, not equal shares. The Air's disk had 5.6 GB free and an equal share needs 7.6 GB of new slices (the three attempts `PRE_r3_tp2_m5_air`, `V3_r3_tp2_m5_air_tl_r1`, `_tl_r2` ended at shipping; their folders are kept). Rung 5 has shares 17 and 11: gtx is held at its 6.5 GB budget.

### 24.1 The table

Tokens per second are for the whole workload (320 tokens, prefill included). The three numbers are the three runs with the recorder, in run order.

| rung | config | tokens per second | without the recorder | decode step, ms | all-reduces per decode token | bytes per decode step | compute, sum over devices, s | compute on the critical path, s | window, s |
|---|---|---|---|---|---|---|---|---|---|
| 0 | one rank on the M5 | 7.85, 7.90, 7.89 | 7.87 | 125, 124, 124 | 0 | 0 | 40.8, 40.5, 40.6 | 40.8, 40.5, 40.6 | 41 |
| 1 | TP2 on the M5, loopback (two ranks share one GPU) | 6.03, 6.04, 6.02 | 6.44 | 162, 162, 162 | 57 | 819,932 | 83.7, 83.8, 84.0 | 42.7, 42.8, 42.9 | 53 |
| 3 | TP2 M5 and Air, Wi-Fi, shares 21 and 7 | 0.571, 0.673, 0.672 | 0.666 | 1676, 1426, 1436 | 57 | 819,932 | 201.3, 178.6, 180.2 | 148.5, 127.0, 128.2 | 560, 475, 476 |
| 5 | TP2 M5 and gtx, Wi-Fi, shares 17 and 11 | 1.773, 1.832, 1.071 | 1.137 | 505, 497, 847 | 57 | 819,932 | 113.4, 110.0, 159.9 | 76.4, 75.2, 99.7 | 180, 175, 299 |
| 6 | TP3 M5, gtx, Air, Wi-Fi, shares 10, 11, 7 | 0.533, 0.644, 0.586 | 0.628 | 1628, 1308, 1441 | 57 | 2,459,752 | 265.3, 218.4, 238.5 | 152.7, 116.9, 131.2 | 601, 497, 546 |

- The token check passes in all 20 runs: 8 of 8 short prompts identical to the one rank reference, accuracy 1.0, criterion met. Rung 0 has a logit difference of 0.0 against the session 11 reference. In the TP rungs the long open prompts leave the reference after 24 to 76 tokens (one at token 2 in rung 6), with a largest first step logit difference of 0.31 to 0.50. That is the float32 sum of two or three partial results against one bf16 product, as in sessions 10 and 11.
- The counts match the Megatron count: 57 all-reduces per decode token (two per layer on 28 layers, and one for the output), 116 frames and 819,932 bytes per decode step in a group of two (57 times two frames of 7192 bytes, plus the token and the logits), 2,459,752 bytes in a group of three (six frames per all-reduce).
- Rung 5 slowed in its third run and in the run without the recorder (step 847 and 775 ms against 500). Section 24.3.

### 24.2 One all-reduce, split (B5), and the floor of the link

`tpcost`, decode steps, milliseconds per all-reduce. "Compute" is compute plus the device sync that ends it. "Copies" is the copy to the host, the send call and the sum with the copy back. "Wait" is the wait with data in flight plus the wait for a peer that has not sent yet. The run of each rung with the middle rate.

| rung, run | rank | compute, mean | copies, mean | wait, mean | one all-reduce: median (90th percentile), mean |
|---|---|---|---|---|---|
| 1, `tl_r1` | M5, half | 2.11 | 0.40 | 0.16 | 1.7 (4.2), 2.7 |
| 1, `tl_r1` | M5, half | 2.11 | 0.40 | 0.15 | 1.7 (4.2), 2.7 |
| 3, `tl_r3` | M5, 21 of 28 | 5.88 | 1.76 | 16.92 | 15.5 (57.5), 24.6 |
| 3, `tl_r3` | Air, 7 of 28 | 3.00 | 1.93 | 19.47 | 16.1 (59.0), 24.4 |
| 5, `tl_r1` | M5, 17 of 28 | 3.62 | 1.25 | 3.78 | 8.0 (13.2), 8.6 |
| 5, `tl_r1` | gtx, 11 of 28 | 2.06 | 0.61 | 5.96 | 8.1 (14.4), 8.6 |
| 6, `tl_r3` | M5, 10 of 28 | 3.85 | 1.73 | 19.07 | 16.5 (47.5), 24.6 |
| 6, `tl_r3` | gtx, 11 of 28 | 4.61 | 0.89 | 19.03 | 14.2 (51.0), 24.5 |
| 6, `tl_r3` | Air, 7 of 28 | 3.00 | 1.99 | 19.53 | 14.9 (52.9), 24.5 |

The floor of one exchange with our transport and no compute, measured beside each rung (ms per exchange):

| pair | before rung 3 (20:16, 20:20) | after rung 3 (21:05) | before rung 5 (21:06) | after rung 5 (21:32) | before rung 6 (21:33) | after rung 6 (22:24) |
|---|---|---|---|---|---|---|
| M5 and Air | 16.1, 7.5 | 18.6 | | | 18.1 | 17.5 |
| M5 and gtx | | | 4.6 | 4.7 | 4.7 | 4.4 |
| Air and gtx | | | | | 4.7 | 7.9 |

The simple model of a decode step: the compute on the critical path per decode step, plus 57 times the floor.

| rung, run | critical compute per decode step, ms | floor used, ms | model, ms | measured step, ms | measured against the model | share of the step that is the floor |
|---|---|---|---|---|---|---|
| 3, `tl_r1` | 451 | 18.6 | 1511 | 1676 | +11 percent | 63 percent |
| 3, `tl_r2` | 383 | 18.6 | 1443 | 1426 | -1 percent | 74 percent |
| 3, `tl_r3` | 390 | 18.6 | 1450 | 1436 | -1 percent | 74 percent |
| 5, `tl_r1` | 229 | 4.65 | 494 | 505 | +2 percent | 52 percent |
| 5, `tl_r2` | 227 | 4.65 | 492 | 497 | +1 percent | 53 percent |
| 5, `tl_r3` | 299 | 4.65 | 564 | 847 | +50 percent | 31 percent |
| 6, `tl_r1` | 452 | 18.1 (the slowest pair) | 1484 | 1628 | +10 percent | 63 percent |
| 6, `tl_r2` | 334 | 18.1 | 1366 | 1308 | -4 percent | 79 percent |
| 6, `tl_r3` | 374 | 18.1 | 1406 | 1441 | +2 percent | 72 percent |
| 1, `tl_r1` | 132 | 0.052 (section 15) | 135 | 162 | +20 percent | 2 percent |

- With the floor of the state the link was in, the model gives the step within 5 percent in six of the nine Wi-Fi runs and within 11 percent in eight. The ninth is the disturbed run of rung 5.
- The M5 and Air link was in its slow state (about 18 ms) for the three runs of rung 3. The floor taken before the rung said 7.5 ms. With that number the model is 43 percent under. One floor measurement does not describe this link for the next ten minutes.
- On loopback the 27 ms that the model misses is the copies around the all-reduce (0.40 ms times 57 is 23 ms), which the model does not hold.

### 24.3 Rung 5, the two slow runs

`tl_r1` and `tl_r2` (21:14 to 21:21): step 505 and 497 ms. `tl_r3` (21:21 to 21:27) and `off_r1` (21:27 to 21:33): 847 and 775 ms. The floor of the link was 4.6 ms before and 4.7 ms after, so the link did not change.
In `tl_r3` the compute of the gtx rank per all-reduce doubled (4.03 ms against 2.06 and 1.89), its wait with data in flight rose to 7.6 ms (2.7 before), and the M5 waited 5.4 ms per all-reduce for a peer that had not sent (1.1 before). The critical path moved to gtx (59 of 100 s; 11 of 76 s in `tl_r1`). So gtx was slower as a host for about 12 minutes. The first run of rung 6 (21:38) still shows it (gtx compute 5.71 ms per all-reduce against 3.95 in the next run).
Cause not established. Nothing of ours ran on gtx in that time. A reading of `nvidia-smi` at 21:35 shows the card at 683 MHz of 1911 MHz in power state P5 with a rank loaded, and Windows Defender among the large processes. My reading: the Windows side was busy. It is a reading, not a measurement.

### 24.4 The questions

**Q1. Is our TP right?** Four criteria.

- Rung 1 against rung 0: 6.03 against 7.87 tokens per second with the recorder (0.77), 6.44 against 7.87 without (0.82). The step grows from 125 to 151 ms without the recorder. Two ranks share one GPU there, so no speedup can be expected; the 26 ms are 57 all-reduces at 0.46 ms each (two copies, a send, a sum). Holds, with that cost named.
- Outputs against the one rank reference: holds in all 20 runs (section 24.1).
- The all-reduce count and the bytes against the Megatron count: hold.
- Our transport within 20 percent of gloo on the same link: not checked on a real link. gloo does not complete between the two Macs (section 23.5). On loopback our exchange is 9.6 times faster than gloo's all-reduce (section 15).
- One more check that the ladder gives: the step is the compute on the path plus 57 times the floor of the link, within 5 percent in six of the nine Wi-Fi runs. No part of the step is left without a source.

**Q2. Does mixing CUDA and MPS cost?** No sign of it.

- Time of one all-reduce, mean: rung 5 (M5 and gtx, mixed) 8.5 to 8.6 ms in the two undisturbed runs. Rung 3 (M5 and Air, both MPS) 24.4 to 28.7 ms. The mixed pair is the faster one, because its link is the faster one tonight (4.7 against 18 ms per exchange).
- Take the link out: the all-reduce minus the wait is 4.9 ms on the M5 and 2.7 ms on gtx in rung 5, and 7.6 ms on the M5 and 4.9 ms on the Air in rung 3. The mixed pair has no extra term. In both cases a frame is bf16 bytes on the wire and each rank makes the sum in float32 on its own device; no tensor crosses between the two device kinds.
- Rung 4 (two CUDA hosts) was not run, so the comparison is against one same-architecture pair, not two.
- Ohad's claim of 2026-12-07 (the TP cost comes from mixing CUDA and MPS) does not hold in these runs. What separates the pairs is the link.

**Q3. Why did TP show more compute than the whole PP run?** Rung 6, the three runs, in seconds.

| part | `tl_r1` | `tl_r2` | `tl_r3` |
|---|---|---|---|
| compute, the sum over the three devices (what the old card showed) | 265.3 | 218.4 | 238.5 |
| compute on the critical path (B1) | 152.7 | 116.9 | 131.2 |
| so counted more than once in the sum | 112.6 | 101.5 | 107.3 |
| of the critical path: prefill | 12.9 | 13.7 | 15.6 |
| of the critical path: decode, 309 steps | 139.8 | 103.2 | 115.6 |
| decode, a: each rank's share of what one machine needs for the step (44 ms per step) | 13.7 | 13.7 | 13.7 |
| decode, b: a slice costs more than its share, back to back (B6: about 84 ms per step for the slowest rank, so 40 ms more) | 12.4 | 12.4 | 12.4 |
| decode, c: the device syncs the recorder adds (B4: at most 0.18 ms per all-reduce, measured on loopback) | at most 3.2 | at most 3.2 | at most 3.2 |
| decode, d: bf16 on gtx (section 23.4) | 0 | 0 | 0 |
| decode, e: what is left | 110.5 | 73.9 | 86.3 |

- Rows a and b are estimates from the profiles and from B6, not from the run: one machine needs 124.5 ms per step (rung 0), so the M5's 10 of 28 is 44 ms; back to back the slowest rank at its share needs about 84 ms per step (the Air at a quarter, about 3.0 ms per layer with the all-reduce work).
- What is left is the largest part: 74 to 111 s of 117 to 153 s. It is compute that takes longer because the rank waits 13 to 20 ms between two pieces of about 1 ms. Per all-reduce, against the back to back time of the same slice: the M5 3.7 to 4.2 ms against 1.3 (2.8 to 3.1 times), gtx 4.0 to 5.7 against 1.4 (2.8 to 4.1 times), the Air 2.9 to 3.2 against 1.5 (2 times). The M5 with a 3.8 ms wait (rung 5, 17 of 28) is at 2.0 times its back to back time, and with a 0.16 ms wait (rung 1, a half, two ranks on the one GPU) at 1.3 times. So the slowdown grows with the wait. This is the idle gap of session 12 (`docs/PLANNER.md` section 9), here per all-reduce. The one `nvidia-smi` reading during a TP run (683 of 1911 MHz, state P5) fits a device that clocks down between the pieces.
- So the answer to Chen has three parts. The card added ranks that work at the same time: 102 to 113 s of the sum. A slice costs more than its share: about 12 s. And the compute itself is 2 to 4 times slower when it comes in 1 ms pieces with a 15 to 20 ms wait between them: 74 to 111 s. The recorder and bf16 on gtx are small or zero.
- Against one machine: the whole workload needs 40.6 s of compute on the M5 alone. TP3 over Wi-Fi puts 117 to 153 s of compute on the path of the same tokens.

**Q4. Is TP network bound here?** Yes on every Wi-Fi rung, when no host is disturbed.

- The floor of the link is 74 percent of the decode step in rung 3, 52 to 53 percent in rung 5, 72 to 79 percent in rung 6 (the last column of the model table; the first run of rungs 3 and 6 is at 63 percent).
- The network also causes most of the rest, through the idle gap of Q3. With a floor of zero and compute back to back, the model gives about 130 to 160 ms per step, which is rung 1.
- This is the condition under which Megatron-LM does not use TP: it keeps a TP group inside one node with a fast link.

### 24.5 The recorder between machines (B4)

| rung | with the recorder, three runs | without, one run | reading |
|---|---|---|---|
| 0 | 7.85 to 7.90 | 7.87 | no cost |
| 1 | 6.02 to 6.04 | 6.44 | 6.4 percent, 0.18 ms per all-reduce, as in part 1 |
| 3 | 0.571 to 0.673 | 0.666 | inside the spread |
| 5 | 1.071 to 1.832 | 1.137 | inside the spread, which is wide because of section 24.3 |
| 6 | 0.533 to 0.644 | 0.628 | inside the spread |

Between machines the cost of the recorder cannot be told from one run without it. The loopback number bounds it: 0.18 ms of 8 to 28 ms per all-reduce, under 2.5 percent.

### 24.6 Against the predictions (`PREDICTIONS.md`, commit `f686593` and the rung 3 note)

| prediction | result |
|---|---|
| rung 3: step 600 to 1300 ms, 0.64 to 1.45 tokens per second, 10.5 to 23 ms per all-reduce | miss: 1426 to 1676 ms, 0.57 to 0.67, 24 to 29 ms. The compute on the path was 383 to 451 ms per step where I assumed 150 to 255, and the link stayed in its slow state |
| rung 5: step 370 to 520 ms, 1.55 to 2.4 tokens per second, 6.5 to 9 ms | holds for the first two runs (497 to 505 ms, 1.77 to 1.83, 8.5 ms); the two disturbed runs are outside |
| rung 6: step 1100 to 1700 ms, 0.5 to 0.75, 19 to 30 ms | holds (1308 to 1628 ms, 0.53 to 0.64, 22 to 28 ms) |
| rung 1: step 150 to 176 ms, 5.7 to 6.3 with the recorder, 6.1 to 6.7 without | holds (162 ms, 6.03, 6.44) |
| rung 0: step 120 to 132 ms, 7.5 to 8.0 | holds (124 to 125 ms, 7.85 to 7.90) |
| the token check passes everywhere; 57 all-reduces; 0.82 MB per step in a group of two | holds |
| the step within 25 percent of the simple model | holds with the floor measured after rung 3 and before rungs 5 and 6, in eight of nine runs. Fails with the floor measured before rung 3 |
| compute on the path over Wi-Fi is 1.3 to 2.2 times the back to back number | miss: 2 to 4 times |
| the recorder is inside the spread between machines | holds |
| Q1 ratio 0.74 to 0.80 | holds (0.77) |
| Q2: rung 5 has the lower time per all-reduce | holds |
| Q4: the floor is more than half of the step on every Wi-Fi rung | holds except the disturbed run of rung 5 (31 percent) |
| floor share: rung 3 65 to 85, rung 5 50 to 70, rung 6 70 to 90 percent | rung 3 63 to 74, rung 5 52 to 53 (and 31), rung 6 63 to 79 |

## 25. V2: the planner from the registry (2026-12-12, 22:37 to 22:55, and the two plans of step 3 at 23:13)

Hosts `m5,air,gtx`, model `qwen2.5-7b-bf16`, K 3, budgets m5 7.0, gtx 6.5, air 6.0 GB, workload W1. The command is that of session 12. Scripts: `v2_series.sh`. Plans are in `v2/`, runs in `runs/V2_auto_*`. The predictions are in `PREDICTIONS.md` (commit `2d979ef`, before any planner run).

### 25.1 Step 1: the plans

Eleven plan commands, in this order.

| plan | source | wall s | result |
|---|---|---|---|
| `reg_1` | registry | 6 | no group: the light probe of the Air and of gtx gave no answer in 4.0 s, so both were left out |
| `reg_2` | registry | 30 | PP `m5 0-10, air 10-18, gtx 18-28`. gtx had no profile and no device summary, so the planner measured the shape on gtx now |
| `reg_3` | registry | 13 | the same choice, 19.15 tokens per second predicted |
| `fresh_1` | `--fresh` | 178 | failed: profiles of the M5 and the Air measured, then the link probe M5 to gtx timed out |
| `fresh_2` | `--fresh` | 70 | failed at the same probe |
| `reg_4` | registry | 6 | no group: gtx gave no answer in 4.0 s |
| `reg_5` | registry, links 20 s old | 7 | the same choice, 19.31 |
| `fresh_links_1` | `--fresh --links FILE` | 9 | the same choice, 19.31 |
| `reg_6` | registry | 13 | the same choice, 19.31 |
| `fresh_links_2` | `--fresh --links FILE` | 5 | the same choice, 19.31 |
| `reg_7` | registry | 7 | no group: the Air gave no answer in 4.0 s |

The choice is the same in every plan that planned: a pipeline over the three hosts, cuts at 10 and 18, K 3. The second row is `m5 0-10, gtx 10-22, air 22-28` at 18.99 to 19.01. The hybrids are listed and not chosen (2.48 to 2.51 for `m5 0-11, TP(air 10h + gtx 18h) 11-28`). `R(K)` of the chosen row is 7.3, 14.6, 21.9, 23.2 for K 1 to 4.

Three things did not go as the step assumes.

1. `--fresh` as built cannot finish with gtx in the group. It probes the link on port 50068 and gtx's firewall opens 50070 to 50079 only. This is the session 12 limit, still there. I measured the links with `registry enroll --refresh-links` (port 50078) at 22:42, wrote them to `v2/links_2242.json`, and gave `--fresh` that file. With the file, `--fresh` takes each host's profile from the cache file, so it measures nothing and takes 5 to 9 s. The only `--fresh` plan that measured compute is the one inside `V2_auto_reprofile_r1` (`--fresh --reprofile --links FILE`): 66 s.
2. `fresh_1` wrote new 7B bf16 profiles of the M5 and the Air into the registry too. From `reg_5` on, the registry and the `--fresh` plans read the same numbers, so their tables are identical. The comparison of "old registry against measured now" is `reg_3` (profiles 4 and 10 hours old, links 3 hours old) against `reg_5`: the same layout, 19.15 against 19.31, under 1 percent.
3. Three of seven registry plans, and two of four registry runs below, ended with "no group holds the model". The cause is the check at request time, not the registry: the light probe of a host over ssh has a limit of 4.0 s (`checks.TARGET_S`, 3 s plus 1 s). I timed the probe by hand: the Air 0.32 to 0.41 s, gtx 3.53 to 4.23 s, the Surface 3.58 to 6.34 s. A bare ssh round trip to the same hosts is 0.2 to 0.4 s, so the time is the start of Python and the probe under WSL. On gtx the probe sits at the limit. The Air's two timeouts are of another kind (see 25.2). A plan that leaves a host out says so, but the first line says "no group holds the model", which reads as a memory problem.

The message of a host left out prints the ssh command of the probe, with the target of `peers.yaml`, into the plan table. Run records have always held the command line of each rank (161 committed records of earlier sessions do); what is new is that the text lands in a table meant for reading. In the `.out` files and tables of `v2/` I replaced it by `<target>`. The two refused run folders (`V2_auto_reg_r2`, `_r4`) hold it in their tables and are left uncommitted.

### 25.2 Step 2: `hybrid_run --auto`

| run | plan | plan written after s | ranks ready after s | predicted tok/s | measured tok/s | error |
|---|---|---|---|---|---|---|
| `V2_auto_reg_r1` | registry | 10.6 | 110 | 19.31 | 15.51 | +24.5 percent |
| `V2_auto_fresh_r1` | `--fresh --links` | 5.9 | 25 | 19.31 | 13.91 | +38.8 percent |
| `V2_auto_reg_r2` | registry | | | | | exit 3, no group (probe timeout) |
| `V2_auto_fresh_r2` | `--fresh --links` | 5.8 | 101 | 19.31 | 13.97 | +38.2 percent |
| `V2_auto_reg_r3` | registry | 8.1 | 28 | 19.31 | 18.60 | +3.8 percent |
| `V2_auto_reprofile_r1` | `--fresh --reprofile --links` | 66.3 | 83 | 19.02 | 17.94 | +6.0 percent |
| `V2_auto_reg_r4` | registry | | | | | exit 3, no group (probe timeout) |

The error is predicted over measured, minus one. Three of five runs are over the planner's own gate of 21 percent. The five runs have the same placement and the same weights. The counted window is 17 to 23 s (320 tokens), so one slow stretch of the Wi-Fi link moves the rate. Compute on the critical path is 14.0 to 14.9 s in all five (121 to 130 ms per decode step); the measured step is 146 to 199 ms. So the spread is outside compute. The token check passes in all five (8 of 8 identical to the reference).

The time to "ranks ready" has two values: 25 to 28 s, or 101 to 110 s. The extra time is not planning and not loading (rank load is 1 to 2 s in all, 11 s once on gtx). In the two slow starts the first answer of the preflight, which is the Air's, came 55 and 57 s after the plan was written; in the fast starts it came after 2 to 3 s. The cause is not established. The Air had `caffeinate` on. The same wait would explain the Air's two probe timeouts in 25.1.

The run writes its observation back to the registry: m5 4.21, air 5.37, gtx 3.56 ms per layer in `V2_auto_reg_r3`. gtx in a run is 22 percent slower than its profile (2.92).

### 25.3 Step 3: the estimate path

A copy of the registry with the Air's 7B bf16 profile rows removed (the registry itself was not changed), planned with `--registry COPY --no-checks`, beside the same command on the full registry (`v2/est_nochecks`, `v2/reg_nochecks`).

| | full registry | copy without the Air's profile |
|---|---|---|
| the Air's source | profile, 21 minutes old | "estimated, low confidence, from the device summary and the host's profiles of 11 other shapes" |
| the Air's decode, ms per layer | 5.27 measured | 3.19 estimated, 39.4 percent low (`registry check`) |
| choice | `m5 0-10, air 10-18, gtx 18-28` | `m5 0-7, air 7-18, gtx 18-28` |
| predicted workload rate | 19.02 | 21.59 |
| the Air's planned memory | 4.3 of 6.0 GB | 5.7 of 6.0 GB |

The form and the order of hosts hold. The cut moves by three layers toward the Air, because the estimate makes the Air faster than it is. The estimate is marked low confidence, which is right: `registry check` gives a median error of 39.4 percent over the Air's three unquantized shapes (it fails the gate of 15 percent), against 1.1 percent over its eight quantized shapes. On the M5 the same shape is estimated within 0.3 percent. The estimated layout was not run: its slice for the Air is not in the Air's cache, and the Air has 5 GB of free disk.

### 25.4 Step 4: request to first token

The first counted token comes 4 to 6 s after "ranks ready" (the warm-up request is 2 to 5 s). So the request to first token is the ready column of 25.2 plus about 5 s: 33 and 115 s from the registry, 30 and 106 s with `--fresh --links`, 88 s with `--reprofile`. Planning from the registry costs 8 to 11 s of that. Measuring compute now costs 66 s. The unexplained wait of 55 s before the Air's first answer is as large as the whole difference, and it fell on both kinds of run.

### 25.5 Against the predictions

| prediction | result |
|---|---|
| the same form and order of hosts from the registry and `--fresh`, cuts within 2 layers | holds: identical |
| workload rate of the chosen row within 10 percent | holds: 19.15 against 19.31. After `fresh_1` the two read the same profiles, so the later tables are equal by construction |
| first plan from the registry 30 to 150 s | the first was a rejection after 6 s; the first that planned took 30 s (it measured gtx) |
| the next registry plan 3 to 20 s | holds: 6 to 13 s |
| `--fresh` 60 to 300 s, at least 5 times a registry plan | `--fresh` alone failed after 70 and 178 s. With the links from a file and `--reprofile`: 66 s, 5 to 10 times a registry plan |
| the `--auto` run: 12 to 19 tokens per second, error 21 percent or less | the rate holds (13.9 to 18.6). The error misses in three of five runs (24.5, 38.8, 38.2 percent) |
| the Air's estimate within 25 percent, the choice does not change | miss: 39.4 percent low, and the cut moves by three layers |
| `--fresh` is later to the first token by its own planning time, 60 to 300 s | holds only for the `--reprofile` run (58 s more planning). A wait of 55 s of unknown cause is as large |

## 26. V4: the hybrid as Megatron places it (2026-12-12, 23:05 to 23:31)

No cable exists, so this is step 2 of V4: the hybrid with the TP group on the pair with the best measured link, against the pipeline of three. Megatron-LM is in `docs/LEARNING_RESOURCES.md` already (Shoeybi et al. 2019, the split our engine uses).

The pair. Tonight's floors per exchange: M5 to gtx 4.4 to 4.8 ms (7.6 once, at 23:03), Air to gtx 4.6 to 4.7 ms (7.9 once), M5 to Air 7.5 to 18.6 ms. Both pairs with gtx are the best. The placement is the planner's own best hybrid, row 3 of every table of section 25: `m5 0-11, TP(air 10 heads + gtx 18 heads) 11-28` (`placements/V4_hybrid_m5_tp_air_gtx.yaml`, the session 12 placement `C1_r3_k1.yaml`, so its slices were in the Air's cache and nothing was shipped). Script `v45_series.sh`.

One run before the series is not a result: I read the slow start of the cache check as a hang and ended it at 23:02 (`runs/PRE_v4_hybrid_stopped_by_me`, with a note). It was healthy. The check ran again and passed.

| run | K | tokens per second | ms per decode step of a request | compute on the path, ms per decode step | one all-reduce, mean ms (air, gtx) |
|---|---|---|---|---|---|
| `V4_hybrid_k1_r1` | 1 | 2.30 | 384 | 164 | 8.4, 8.5 |
| `V4_hybrid_k1_r2` | 1 | 1.94 | 459 | 170 | 10.3, 10.7 |
| `V4_hybrid_k1_r3` | 1 | 2.05 | 433 | 167 | 9.5, 9.8 |
| `V4_hybrid_k2_r1` | 2 | 2.61 | 577 | 163 | 8.9, 9.0 |
| `V4_hybrid_k2_r2` | 2 | 2.74 | 561 | 162 | 8.5, 8.6 |
| `V4_hybrid_k2_r3` | 2 | 2.74 | 551 | 164 | 8.3, 8.4 |

All six completed. The token check passes in all six (8 of 8 identical to the reference). A decode step has 34 all-reduces (17 layers in the group, two each) and 503,472 bytes. The floor of 34 exchanges between the Air and gtx is 157 to 161 ms (4.62 ms per exchange before the series, 4.74 after). That is 34 to 42 percent of the step at K 1.

The planner's prediction for this row: `tau1` 421 to 423 ms, so `R(1)` 2.36 to 2.38 and `R(2)` 2.74 to 2.75, limited by "the TP group of air, gtx is held 364 ms per token". Measured at K 1: 2.30, 1.94, 2.05 (the prediction is 3, 22 and 16 percent high). Measured at K 2: 2.61, 2.74, 2.74 (5, 0 and 0 percent). The second request in flight fills the time the M5 stage waits for the group, and nothing more: the group is the limit, as the planner says.

Against the pipeline of three on the same hosts, the same night (section 27): at K 1 the pipeline gives 5.85 and 5.90 tokens per second, 2.5 to 3.0 times the hybrid. At K 2 it gives 7.03 and 8.99, 2.6 to 3.4 times. From K 3 the pipeline gives 14 to 20 and the hybrid cannot pass 2.75.

The planner's rule would not choose the hybrid. Its note on the row: "not chosen: a pipeline fits on these hosts, so no TP group is needed". It lists it third, behind two pipelines.

Said plainly: no fast domain exists in our setting. Megatron puts TP inside a node because the link there costs almost nothing. Our best link costs 4.6 ms per exchange, about 90 times the 0.052 ms of loopback on the M5, and 34 exchanges per token is 160 ms before any compute. That is the condition under which Megatron itself would not use TP. The cable (step 1) was not tested: there is none.

Against the predictions: the pair is a pair with gtx (holds). The hybrid at K 1 is 1.8 to 2.8 tokens per second (holds: 1.94 to 2.30). The pipeline is 2 to 4 times faster at K 1 (holds: 2.5 to 3.0). The planner lists the hybrid and does not choose it (holds).

## 27. V5: requests in flight, K 1 to 6 (2026-12-12, 23:31 to 23:55)

The planner's choice for `m5,air,gtx` at K 3 (`placements/V5_pp3_choice.yaml`: `m5 0-10, air 10-18, gtx 18-28`), run at every K from 1 to 6 with `--slots K`. One layout for all K, so only K changes. The planner asked for another K moves a cut or swaps two hosts (`v5/plan_k1` to `plan_k6`); those layouts were not run, their slices are not in the Air's cache.

K 6 on this layout is refused: it plans 6.528 GB on gtx against a budget of 6.5 GB (`V5_k6_r1`, `_r2`, exit 3 after 5 s). The two K 6 runs of the table ran with the budget of gtx at 6.6 GB, noted in `PREDICTIONS.md` before they ran (commit `187c811`). They are outside the budget the planner was given.

| K | runs | tokens per second | planner `R(K)` | planner, simulated workload | compute on the path, ms per decode step | sum of the times to first token of the 11 requests, s |
|---|---|---|---|---|---|---|
| 1 | 2 | 5.85, 5.90 | 7.18 | 6.83 | 141 to 144 | 4.8, 4.9 |
| 2 | 2 | 8.99, 7.03 | 14.36 | 10.52 | 134 to 135 | 5.3, 5.9 |
| 3 | 3 | 14.63, 15.19, 14.59 | 21.54 | 19.02 | 129 to 132 | 6.0 to 6.9 |
| 4 | 2 | 19.65, 17.28 | 22.95 | 19.97 | 121 to 133 | 6.0, 6.1 |
| 5 | 2 | 18.97, 15.99 | 22.95 | 20.12 | 123 to 130 | 7.7, 7.6 |
| 6, gtx budget 6.6 | 2 | 16.69, 15.25 | 22.95 | 20.41 | 125 to 128 | 10.6, 13.6 |

All 13 completed runs pass the token check (8 of 8). The five `--auto` runs of section 25 are the same layout at K 3: 13.91, 13.97, 15.51, 17.94, 18.60. So K 3 has eight runs between 13.9 and 18.6. The chart is `v5/k_curve.png` (`v5_curve.py`, `v5_plot.py`); `R(K)` and the simulated rate are computed with the planner's own functions from the inputs of `v5/plan_k3` and the requests as the run served them (the planner's table says 19.02, 19.97, 20.12 at K 3, 4, 5).

Where it saturates. In the model at K 4: up to K 3 the limit is the number of requests (`K / tau1`, 139 ms per token each), from K 4 it is the compute of one host (the M5, 44 ms per token, 22.9 tokens per second). The step from K 3 to K 4 is 6.5 percent in `R(K)` and 5 percent in the simulated workload rate. Measured, the rate rises to K 3 or K 4 and does not rise after: K 5 and K 6 give no more than K 4. At K 4 the devices compute 79 to 88 percent of the window (`V5_k4_r1`: m5 85.5, air 88.1, gtx 78.9 percent), so there is no room left.

Does K above the number of hosts help? One step, K 4, may: the two K 4 runs (19.65, 17.28) are above the three K 3 runs made in the same quarter of an hour (14.59 to 15.19). But K 3 runs an hour earlier reached 17.94 and 18.60, so the gain is inside the spread between runs on this Wi-Fi. Above K 4 nothing is gained, and the time to the first token grows (the sum over the 11 requests goes from 6 s to 11 to 14 s at K 6).

The planner is high at every K: the simulated workload rate over the median of the runs is +16 percent at K 1, +31 at K 2, +28 at K 3 (eight runs), +8 at K 4, +15 at K 5, +28 at K 6. Part of it is compute: at K 1 the run's own observation is m5 4.83, air 6.52, gtx 4.38 ms per layer, against 4.28, 5.27 and 2.98 in the profiles. At K 4 it is 4.24, 5.35 and 3.58. A device that waits for its turn computes slower per layer than one kept busy (the idle gap of section 24.4, here in a pipeline), and gtx in a run is about 20 percent slower than its profile even when it is kept busy (3.56 to 3.58 against 2.98).

Against the predictions: K 1 5.0 to 6.3 (holds). K 2 8.5 to 12.5 (one run holds, 8.99; one is below, 7.03). K 3 13 to 19 (holds). K 4, 5, 6 within 10 percent of K 3 with no gain (miss for K 4 against the K 3 runs of this series: +18 and +34 percent over their median; K 5 +9 and +30; K 6 +4 and +14. Five of the six runs lie inside the range of all eight K 3 runs, 13.9 to 18.6; the 10 percent of the prediction is tighter than the spread at K 3 itself).

## 28. What else was tested on the four hosts that night (2026-12-12 23:23 to 2026-12-13 00:25)

Ohad's word for the night: test every open thing on the four hosts, then send them to sleep. Sections 23.4 and 23.5 point to a "section 26" for the fixed test of gtx and the gloo try; it is this section.

### 28.1 The fixed test of gtx (`registry bench gtx --budget-s 1800`)

gtx had only joined (section 23.2). The fixed test ran after the last run of V5, so nothing else used gtx: inventory 5.8 s, device summary 37.8 s, 11 profiles 992.4 s, total 1036.0 s (`v1/bench_gtx.out`). The first start failed at once: the command needs the engine Python on the operator's side, and I gave it the repo's `.venv` (`v1/bench_gtx_wrong_python.out`). Per shape: 12.8 s for the smallest, 353.8 s for 32B q5_k.

`registry check` on gtx after it: the estimate has a median error of 17.5 percent over 11 shapes and fails the gate of 15 percent on both families. So an estimate on gtx stays "low confidence". The M5 meets the gate (2.5 percent), the Air meets it on quantized shapes only (1.1 percent, against 39.4 on unquantized).

One profile of the fixed test is wrong. For 32B q6_k the registry now holds a decode of 50.9 ms per layer on gtx. The same record holds `alone_ms` 178.5 for the same layer, and the neighbours are 160.5 (q4_k), 237.9 (q5_k) and 92.9 (q8_0). I ran the same benchmark twice more by hand: 137.0 and 145.0 ms (`v1/profile_gtx_32b_q6k_repeat1.json`, `_repeat2.json`). The registry row is 2.7 times too fast. I did not change the registry: a row is written by the tools only. The fixed test measures each shape once and has no check of a profile against its own `alone_ms`.

### 28.2 The device summary of the Surface, timed with no limit

`registry bench surface` fails because the device summary runs past the 900 s limit of that step (section 22.1). I ran the summary on the Surface by hand, detached, while the Surface was in no run: 1071 s by the wall clock, 1067.5 s by its own count, exit 0 (`v1/summary_surface_1071s.json`). So the limit is 19 percent too short for this host. The result was not written to the registry (the tool that writes it is the one that times out). The Surface stays "joined, no benchmark".

### 28.3 gloo between gtx and the Surface

The one pair with the same system on both sides (WSL2, Linux), each side with its own interface name (`eth0` on gtx, `eth1` on the Surface), by hand, because `arfloor` takes one name for both.

- Our transport, 57 exchanges of 7B: 4.35 ms per exchange with the Surface serving, 4.44 with gtx serving (`v1/arfloor_gtx_surface.json`, `v1/arfloor_surface_gtx.json`).
- gloo with the store on the Surface: "Gloo connectFullMesh failed ... timed out connecting" to a port of its own choice on the Surface. With the store on gtx: no result in 150 s. gloo opens ports of its own choice for the pairs, and both hosts open only the ports we asked for (50070 to 50079 on gtx).

So the criterion "our transport within 20 percent of gloo on the same link" (Q1) is not checked on any real link: gloo hangs between the two Macs (section 23.5), a Mac to WSL pair cannot be named, and between the two WSL hosts the firewalls stop it. On loopback it was checked in part 1 (section 15).

### 28.4 B6 on the Air, two repeats

Section 23.4 lists one run. Two more (`v1/b6_air_7b_bf16_r2.json`, `_r3.json`), ms per layer with the all-reduce work at share 1, 0.5, 0.33: 6.73, 4.13, 3.16 and 6.60, 4.26, 3.46 (the first run: 6.68, 4.72, 3.30). The factor of half a layer over half the cost of a layer is 1.41, 1.23, 1.29; of a third, 1.48, 1.41, 1.58.

### 28.5 Small things found on the way

- The explorer export with `--req N` prints "(4,594 spans in the run, more than 400,000)" for a run that is under the limit. The heading text is wrong for that case; the data is right.
- `V5` at K 6 is 28 MB over the budget of gtx on the layout the planner chose for K 3. The planner knows (it moves to another layout at K 6); the run refuses, with a clear message.
- The clock of gtx (WSL) moved from +124 ms at the start of the evening to +217 ms at 22:46. The runs align on the offsets measured at their own start, so the timelines hold.
- Two processes of mine were left on the Surface after the gloo try; both were ended by their process id. Nothing of mine runs on any host at the end.

### 28.6 Not done, and why

- Rung 2 (no cable), rung 4 (the pc was not there), one rank on gtx (does not fit), rung 3 with equal shares (the Air's disk).
- The estimated layout of section 25.3 and the planner's own layouts at K 1, 2 and 6 were not run: each needs a slice that is not in the Air's cache, and the Air has 5 GB free.
- No clock was stepped (it needs sudo). AWDL stayed up on both Macs: the line Ohad ran did not take effect (no loop process on either Mac), and it needs sudo too.
- Section 3 of `03_INTERNET.md` did not start. No router was touched. Nothing was pushed.

### 28.7 The hosts at the end (2026-12-13, 00:27 to 00:32)

On Ohad's word the four hosts were sent to sleep after the last commit.

- The Surface and gtx: from inside WSL, PowerShell `[System.Windows.Forms.Application]::SetSuspendState('Suspend', $false, $false)`, started detached with a delay of 4 s. Both stopped answering on their ssh port within 40 s.
- The Air: the `caffeinate` I had started was ended by its process id, then `pmset sleepnow`. Its power log shows "Entering Sleep state due to 'Software Sleep'" at 00:27:06. On AC a sleeping Mac still answers ping and ssh for a moment (it wakes in the dark and sleeps again), so the log is the check, not ssh.
- The M5: the `caffeinate` of the runs was ended by its process id, then `pmset sleepnow` with a delay, as the last action of the session.

## 29. Part 6 (`06_TP_CLOSE.md`): the TP question at Lior's home (2026-12-19, 11:10 to 13:05)

The question: TP needs about 0.7 s of device compute per token against 0.13 s for one machine, and section 24.4 explains it by a device that computes slower after a wait. Part 6 tests that directly, finds which side it is, and runs TP2 on the shortest link in this home. The tables are in `experiments/RESULTS.md`, block of 2026-12-19 "session 14 part 6". The page for the supervisor is `FOR_CHEN.md`, section "Work against latency". Predictions: `PREDICTIONS.md` block T, each committed before its step (`9cebebd` 11:25, `a826bf0` 11:47, `6a27fbe` 11:57).

### 29.1 The rules of the prompt, and whether they held

- No file of the engine hash, the compute hash or the networking hash changed. The hashes at the end are `1ef69edc03ea`, `dad1580611c2`, `80afab2f2052`, the same on the M5, the Air, `lior` and `lior2`. Every new tool is under `tp_close/` and imports the engine's code.
- The Air was used in no run. Its tracker and agent kept running at Ohad's home.
- Power. The M5 was on AC in every series and run (`pmset`, and the host probe of each run). `lior` was on battery at S0 (62 percent); Lior plugged it in before its first series, and every series and run of `lior` is on AC. `lior2` was on AC.
- No router was asked for anything. The runs of S3 went over ssh on Lior's LAN with no tracker. Rank ports were bound to the LAN addresses for the time of a run. Security is deferred by ADR-009.

### 29.2 S0: what is here

`tp_close/S0_inventory.md`. Three machines, all Wi-Fi stations of one access point: the M5 (mps), `lior` (RTX 2000 Ada laptop GPU, 8 GB, WSL2 mirrored, ssh on the LAN), `lior2` (RTX 2050, 4.3 GB, WSL2 in NAT mode, no ssh, cannot be dialed). No wired link. Two CUDA machines are here, but rung 4 could not run (29.9).

### 29.3 S1: a wait between two pieces, one device, no network

The tool `tp_close/t1_gap.py` runs one slice of one layer at share 0.5 through the engine's layer code, 500 pieces per gap, the first 20 dropped. Modes: `block` (the host sleeps in the wait), `cpu_spin` (the host polls), `gpu_warm` (tiny kernels on the device in the wait). The record per device is `tp_close/S1_wait.md`. The raw files are under `tp_close/s1/`.

- The slowdown exists on all three devices with no network at all. At a wait of 20 ms a piece costs 3.3 times (M5), 4.5 times (`lior`) and 1.8 times (`lior2`) on the 7B slice, and 4.8 to 5.0 times on the 1.5B slice.
- The M5 is the most sensitive at short waits: 2.9 times at 1 ms. The CUDA laptops need 10 ms and more.
- `gpu_warm` removes it on the M5 (1.03 to 1.13) and on the 7B slice of the CUDA laptops (1.14 to 1.28). It does not remove it on their 1.5B slice at 20 ms (3.1 and 3.5).
- `cpu_spin` removes part of it on the M5 (2.3 to 2.4 at 20 ms) and none of it on `lior`.
- The clocks say the same. `lior`: about 2000 MHz back to back, 210 to 255 MHz at waits of 10 ms and more (`nvidia-smi`, a sample beside each series). `lior2`: 1717 MHz, then 210 MHz. The M5, from a second series beside `sudo powermetrics` that Ohad started (`tp_close/s1/m5_pm/`, a sample every 28 ms, read by `tp_close/t1_pm.py`): the GPU at 1620 MHz back to back and 338 MHz from a wait of 1 ms on in `block`; in `gpu_warm` 1620 MHz at every gap; in `cpu_spin` 1620 MHz at 1 ms and 338 MHz at 20 ms. The fast CPU cluster falls from 4455 MHz to 2347 MHz at 20 ms in `block` and stays at 4400 to 4500 MHz in `cpu_spin`.
- So on the M5 both sides take part: the GPU clock (the larger part) and the CPU clock of the host that issues the kernels. On the CUDA laptops it is the GPU clock first.
- The sampler itself costs: the factors of the M5 in the series beside `powermetrics` are 1.60, 2.50 and 2.32, lower than in the series without it. The clock table is from that series, the factor table from the series without it.

The same series on `lior` with its GPU clock locked at 2100 MHz (Ohad ran `nvidia-smi -lgc 2100,2100` in an administrator PowerShell; the lock was accepted, and `nvidia-smi` showed 2100 MHz idle and under load):

| slice | back to back, ms | 1 ms | 5 ms | 10 ms | 20 ms | 20 ms, `cpu_spin` |
|---|---|---|---|---|---|---|
| 7B | 1.09 | 1.01 | 1.30 | 1.42 | 1.60 | 1.41 |
| 1.5B | 0.53 | 1.19 | 1.66 | 2.38 | 2.67 | 2.93 |

With the lock the device part (the sync time) no longer rises with the wait: 0.62 to 0.92 ms on the 7B slice, 0.13 to 0.15 ms on the 1.5B slice. What still rises is the host's issue time (0.48 to 1.11 ms and 0.41 to 1.04 ms). The cause of that part was not found; `cpu_spin` does not remove it. These numbers are from the tool's printed lines. The files are in `~/tp_close/out_lgc` on `lior` and were not fetched before the Wi-Fi fell.

### 29.4 S2: the floor of the all-reduces

`arfloor`, our transport, 57 exchanges per round, 50 rounds, `lior` serving on port 50075 of its LAN address, the M5 the client. Nine rounds of measurements between 11:51 and 12:49. Per exchange: 4.77 to 5.16 ms at hidden 3584, 4.15 to 4.34 ms at hidden 1536. The 90th percentile of a round is 1.1 to 1.6 times the median. The link did not show two states.

- The pairs with `lior2` were not measured. It cannot be dialed and has no shell, so its side is a line that Ohad pastes there. The listeners on the M5 and on `lior` waited for it. The power cut came first and the listeners expired.
- `arfloor` between the M5 and the Air through the tracker cannot run without a hashed change: it dials a plain TCP port on the far side, the Air is reached only through the tracker, and the agent's order list has no such order. The wait of one all-reduce in the C4 run (7.9 ms) stands in.

### 29.5 S3: TP2 against one machine

The pair is the M5 and `lior`, not the two CUDA laptops (29.9). How the runs were made: the M5 is the operator, `lior` is reached over ssh on the LAN, the peers file is `~/.nocturne/peers_tpclose.yaml` on the M5, and the series script is `tp_close/s3_series.sh`. `lior` ran from its own checkout, brought from `1d39b45` to `5ee59a3` with `git pull --ff-only` (the same engine hash). The model is 1.5B bf16, because one rank of 7B does not fit on `lior` (8 GB) and equal shares of 7B do not fit either.

Medians of three runs, W1, 320 tokens, the token check 8 of 8 on every run with the M5 in it:

| what | tok/s | decode step, ms | compute per step, ms | all-reduce wait per step, ms | compute summed per token, ms |
|---|---|---|---|---|---|
| one rank, M5 | 26.8 | 36.5 | 36.5 | | 36.5 |
| one rank, `lior` | 33.7 | 29.4 | 29.3 | | 29.3 |
| TP2, equal shares | 2.16 | 430.9 | m5 85.4, lior 151.4 | m5 263.8, lior 213.3 | 236.8 |
| TP2, `lior`'s clock locked (one run) | 3.07 | 303.1 | m5 92.7, lior 50.6 | m5 144.4, lior 207.6 | 143.3 |

- The floor of the link is 57 times 4.2 ms, 240 ms: 56 percent of the plain TP2 step and 79 percent of the locked one.
- The piece against back to back, as in 24.4. The M5: 1.45 to 1.59 ms against 0.47 ms, 3.1 to 3.4 times. `lior`: 2.60 to 2.66 ms against 0.6 to 0.8 ms, 3.3 to 4.4 times. S1 said 1.3 times for `lior` at a wait of 5 ms, so the run is harder on it than the series. In the run the device idles for the all-reduce wait (3.6 to 3.8 ms) and the host copy (about 1 ms) and works about a third of the time. The exact cause was not established.
- With the clock locked `lior`'s piece is 0.89 ms against 0.53 ms back to back with the lock, 1.7 times. Its compute per step fell to a third. The step fell by 30 percent. This is one run. The second run died with the Wi-Fi.
- The compute summed over both devices is 6.5 times one machine in plain TP2 and 3.9 times with the laptop locked. The M5's part did not change (it was not kept awake in that run).
- The TP2 with both devices kept awake (the lock on `lior` and the warmer on the M5) did not run.

The warmer (`tp_close/warmer.py`): a separate process, a 64 by 64 matmul and a device sync in a loop.

- Its cost alone: one rank of 1.5B on the M5 with the warmer beside it, three runs, 26.8 to 29.6 tok/s and 33.1 to 33.7 ms a step, against 26.5 to 28.9 and 33.8 to 37.0 without it. No cost is visible; the runs with it are a little faster, inside the spread of the day.
- Whether it holds the clock: `t1_gap.py` in `block` beside it (`tp_close/s3/warmer/`, the folders with `_b` and `none_c`). Without it a piece after a wait of 5 ms costs 4.3 times (1.5B) and 2.9 times (7B). With no pause between kernels: 1.1 and 1.1 (5000 kernels a second, 0.28 of one core). With a pause of 0.1 ms: 1.2 and 1.3. With 0.3 ms: 2.0 and 1.1 to 1.2. With 1 ms and 3 ms it does not hold.
- So a separate process can hold the M5's GPU clock, as predicted, but only at a high rate of kernels. A low duty does not do it.
- The first take of this check had a run without a warmer that showed no slowdown at all (0.86 ms back to back). The cause was not found; Microsoft Defender and the DLP agent were busy on the M5 at that minute. The take is kept as it is (`none`, `p0`, `p0.3`, `p1`, `p3`) and is not the one to read.

One rank of 7B on the M5 today: 7.95 to 8.08 tok/s, 121.3 to 123.5 ms a step.

### 29.6 S4: the table and the chart

`tp_close/s4_table.py` reads the records of parts 1, 2, 5 and 6 and writes `tp_close/s4/table.json`. Latency per token is the sum of the request times over the sum of the steps of the counted requests. Device milliseconds per token is the device compute in the window over the tokens. Both are in `FOR_CHEN.md`.

`tp_close/t3_chart.py` draws the decode step against the time of one exchange, from the NVLink class to Wi-Fi, for two equal devices of the M5's class: one machine, PP2 at K 1, TP2 of our engine with the slowdown of S1, TP2 with the devices kept awake, and TP2 of a data centre engine (half the work each, the exchange only). The constants and the crossings are in `tp_close/s4/t3_model.json`.

- 7B: TP2 of our engine beats one machine below 0.33 ms per exchange, kept awake below 0.70 ms, a data centre engine below 1.09 ms. 1.5B: our engine never beats one machine; a data centre engine does below 0.32 ms.
- The model against the runs: rung 5, 502 ms measured and 502 ms in the model. Rung 3, 1437 against 1220 (18 percent under). C4, 796 against 692 (15 percent under). Today's TP2, 431 against 364 (18 percent under). Today with the laptop locked, 303 against 279. The model has two equal devices and the M5's slowdown curve; the runs have a slower second device and unequal shares, so it is low for them.
- Measured: every point, the floors, the piece times, the slowdown curve of the M5. Assumed: the NVLink class exchange time (two sources in `docs/LEARNING_RESOURCES.md`), the Thunderbolt exchange time, the data centre engine line, the 2 ms of PP2.

### 29.7 Predictions against results

| step | prediction | result | |
|---|---|---|---|
| S1 | the slowdown exists with no network | yes, on all three | held |
| S1 | M5 `block` at 1, 5, 20 ms: 1.3 to 2.0, 2.5 to 3.5, 2.5 to 4.5 | 2.9, 3.1, 3.3 (7B) | 1 ms above the range |
| S1 | M5 `gpu_warm` 1.2 or less; `cpu_spin` 1.5 to 2.5 | 1.03 to 1.13; 2.3 to 2.4 | held |
| S1 | CUDA `block` at 1, 5, 20 ms: 1.0 to 1.5, 1.3 to 3, 1.5 to 4 | `lior` 1.1, 1.5, 4.5; `lior2` 1.0, 1.2, 1.8 (7B) | `lior` at 20 ms above |
| S1 | CUDA `gpu_warm` 1.3 or less at every gap | held on the 7B slice, 3.1 and 3.5 on the 1.5B slice at 20 ms | missed on the small slice |
| S1 | the two slices within 30 percent | the 1.5B slice is hit harder (up to 5.0 against 3.3) | missed |
| S2 | M5 and `lior`: 3 to 5.5 ms per exchange | 4.15 to 5.16 | held |
| S2 | the two hidden sizes within 15 percent | about 16 percent apart | at the edge |
| S2 | 90th percentile of a round 1.05 to 1.4 of the median | 1.1 to 1.6 | above on some rounds |
| S3 | one rank M5 26 to 29; `lior` 18 to 35; 7B M5 7.6 to 8.0 | 26.5 to 28.9; 29.3 to 34.8; 7.95 to 8.08 | held, 7B just above |
| S3 | TP2 step 330 to 520 ms, 1.9 to 3.0 tok/s, the floor 50 to 75 percent | 425 to 432 ms, 2.16 to 2.24, 56 percent | held |
| S3 | compute summed 3 to 6 times one rank | 6.5 | above |
| S3 | piece against back to back: M5 3 to 5, `lior` 1.2 to 2 | 3.1 to 3.4; 3.3 to 4.4 | `lior` missed |
| S3 | the clock lock works, 6 in 10 | it works | |
| S3 | kept awake: the step shorter by 10 to 30 percent | 30 percent with the laptop alone locked, one run | at the edge, and not the run that was predicted |
| S3 | the warmer costs 0 to 5 percent alone; holds the factor at 1.3 or less | no visible cost; 1.1 with no pause, not at a low duty | held only at a high rate |

### 29.8 Misses and traps of mine

- An ssh command that starts a server in the background on the far side hangs until the server ends, unless the server's input and output are redirected. My first floor run hung on this.
- My own floor run used up the listener on `lior` that waited for `lior2` (the server takes one client and exits). After that my floors went to another port.
- The first S3 table took the decode step from the critical compute. Fixed to the largest `total_ms` of a rank before any number was written to a record.
- The first S4 table took the 7B reference row for the 1.5B rows. Fixed before the table was committed.
- `s2/arfloor_m5_lior_h3584_t1.json` was written twice under one name. The first take (5.02 ms per exchange) exists only in the printed output.
- One address of Lior's home appeared once in tool output through a masking mistake of mine. It is in no file of the repository.

### 29.9 Not done, and why

- Rung 4, the two CUDA laptops. `lior2` has no ssh and runs WSL2 in NAT mode. The coordinator must be on a host the operator reaches over a shell, and the control link from `lior` to `lior2` would need a router mapping or the relay on the Air across the internet. Said in block T before S3.
- The floors of the pairs with `lior2` (29.4).
- TP2 with both devices kept awake, and TP2 of the 7B model on this pair, plain and kept awake. The power fell at about 12:25. The Wi-Fi came back at 12:48 and fell again at about 12:54, in the second locked run. The M5 moved to a phone hotspot each time. `T6_15b_tp2_m5_lior_lgc_r2` ended with LinkLost, `lgc_r3` failed its preflight, and I stopped `T6_15b_tp2_m5_lior_awake_r1` before its first request. The three folders are kept and are not result rows.
- A wired link: none exists here.
- `arfloor` between the homes (29.4).

### 29.10 The hosts at the end

- `lior`: the GPU clock was still locked at 2100 MHz when the link fell (12:54), and I could not read it after that. At 13:33 the M5 is on the LAN of Ohad's home, so the day at Lior's home is over and nothing more can run on that link. The reset, `nvidia-smi -rgc` in an administrator PowerShell on `lior`, is a step for Ohad or Lior. It is not confirmed here. Left on `lior` by this part: `~/tp_close` (the tool, the shapes, the series files), the checkout at `5ee59a3`, 1.5 GB of 1.5B slices in `~/.nocturne/cache`, the run folders `~/.nocturne/runs/T6_*`. A rank process of the two dead runs may still be there; it could not be ended after the link fell.
- `lior2`: `~/tp_close` from the pasted line of S1.
- The M5: no engine process, warmer or listener of mine is left. The registry got the run observations of the runs, as every run writes them.
- The Air: untouched by this part.

## 30. Part 6, added in the afternoon: TP2 kept awake between the homes, and the CUDA pair try (2026-12-19, 13:45 to 15:45)

Section 29 closed with the kept awake runs not done. Ohad then had Lior join `lior` and `lior2` again, with the M5 back at Ohad's home. The tables are in `experiments/RESULTS.md`, block "added in the afternoon". Predictions: `PREDICTIONS.md` block T, "S3 between the homes", commit `b7bbf53` at 13:49:37, before the first run.

### 30.1 What differs from the prompt, said before the runs

- The link is not the shortest link at Lior's home. It is M5 to the Air on Ohad's Wi-Fi, the relay on the Air, the internet, Lior's Wi-Fi. So these rows do not fill the missing rows of section 29.5; they are rows of their own.
- The Air is used, as the tracker and the relay. It is not a rank. The prompt said the Air is not used in these runs.
- Two runs per state, not three, and one for the warmer alone: a run takes 10 minutes on this link.
- No router was asked: `--paths lan,relay`. The relay is the tracker's port 50080, open since the morning. Security is deferred by ADR-009.
- No hashed file changed. The three hashes are equal on the M5, `lior` and `lior2` (preflight of 13:46).
- Power. At 13:47 both laptops said "battery", and Ohad said to go on. The host probe at the start and the end of every run says AC for `lior` and for the M5, so the counted runs are on power after all. `lior2` was on AC in its tries.

### 30.2 The link

Both links of the pair (control and data) took the relay in every run. The link probe: round trip 20 to 22 ms on the control link and 39 to 46 ms on the data link (24 ms once), 10 to 21 MB/s. One all-reduce waits 24 to 29 ms, against 3.6 to 4.8 ms on Lior's Wi-Fi in the morning. A relayed link with neither end on the tracker's machine had never run before today; it held for 9 runs of 10 minutes.

### 30.3 The four states

1.5B bf16, TP2 of the M5 and `lior`, equal shares, W1, identical tokens 8 of 8 in all eight runs. Per step, ms:

| state | runs | decode step | m5 compute | lior compute | compute summed | m5 piece against back to back | lior piece against back to back |
|---|---|---|---|---|---|---|---|
| plain | 2 | 1791 to 1805 | 75.4, 127.1 | 213.7, 217.4 | 289 to 345 | 2.8 to 4.8 times | about 5 times |
| the warmer on the M5 only | 1 | 1782 | 37.6 | 214.1 | 252 | 1.4 times | about 5 times |
| `lior`'s clock locked | 2 (and the trial) | 1712 to 1730 | 95.4 to 128.9 | 112.7 to 121.8 | 217 to 242 | 3.6 to 4.8 times | 3.7 to 4.0 times |
| both kept awake | 2 | 1560 to 1580 | 34.0, 37.1 | 108.9, 117.0 | 143 to 154 | 1.3 to 1.4 times | 3.6 to 3.9 times |

Back to back: 0.47 ms a piece on the M5, 0.6 to 0.8 ms on `lior` and 0.53 ms with its clock locked (section 29.3). One rank of 1.5B on the M5 is 36.5 ms a step.

- The warmer works inside a real run. The M5's compute falls to 34 to 38 ms a step, against 27 ms for the same 57 pieces back to back. The warmer ran 4,674 kernels a second and used 0.24 of one core (`tp_close/s3/warmer/run_net_awake/warmer.json`).
- The lock halves `lior`'s compute, and no more. At a wait of 24 to 29 ms a locked piece still costs 3.6 to 4.0 times its back to back time. This fits the locked series of section 29.3, where the device part stayed flat and the host's issue time rose with the wait (2.67 times at 20 ms). So on `lior` the GPU clock is about half of the slowdown at this wait, and the host side is the other half. A warmer for the host side was not built.
- Both together bring the compute summed over the devices from 289 to 345 ms to 143 to 154 ms, about 4 times one machine in place of 8 to 9.5 times.
- The decode step is 13 percent shorter (1570 against 1798 ms, medians). The wait for the other side is 1.35 to 1.67 s of every step.
- The chart's model at 26 ms per exchange says 1522 ms for two devices kept awake and 1627 ms plain; measured 1570 and 1798. The kept awake line is 3 percent under its runs, the plain line 10 percent under.
- The M5 without the warmer is not steady between runs: 75.4, 95.4, 125.7, 127.1, 128.9 ms. Not looked into.
- The clock state of `lior` was never read during these runs (the tracker has no order for it). It rests on Ohad's word for the lock and the reset, and on the step in `lior`'s compute right after the reset (109 to 122 ms, then 214 to 217 ms).

### 30.4 Predictions against results

| prediction | result | |
|---|---|---|
| the pair's path: relay, data and control | relay, both | held |
| all-reduce wait 10 to 25 ms; step 650 to 1500 ms; 0.65 to 1.5 tok/s | 24 to 29 ms; 1560 to 1805 ms; 0.54 to 0.62 | missed, the link is slower than I assumed |
| identical tokens | 8 of 8, eight runs | held |
| locked: m5 110 to 150 ms, lior 60 to 95 ms | 95 to 129; 113 to 122 | lior above |
| both kept awake: m5 28 to 50 ms, lior 60 to 95 ms | 34 to 37; 109 to 117 | m5 held, lior above |
| both kept awake: compute summed 90 to 145 ms, 2.5 to 4 times one machine | 143 to 154 ms, 3.9 to 4.2 times | at the edge |
| plain: m5 110 to 150 ms, lior 150 to 240 ms, summed 260 to 390 ms | 75 and 127; 214 to 217; 289 to 345 | held but for one M5 run |
| the warmer alone: m5 28 to 50 ms, lior 150 to 240 ms | 37.6; 214.1 | held |
| kept awake against plain: step shorter by 5 to 20 percent | 13 percent | held |
| kept awake against plain: compute summed lower by 55 to 75 percent | 53 percent | just under |
| the warmer lowers the M5's compute in a real run, 7 in 10 | it does | |
| the CUDA pair connects and runs, 5 in 10 | it connects, it does not run | |
| the path of `lior` with `lior2`: lan | lan, 0.85 s | held |

The miss on `lior` under the lock has one cause: I took the S1 factor of the locked series at 20 ms (2.4 to 2.7 times) and the wait here is longer and the piece in a run costs more than in the series, as in section 29.5.

### 30.5 The CUDA pair behind one stage on the M5

Placement `T6N_15b_hyb_m5_tp_lior_lior2.yaml`: the M5 holds layer 0, then TP2 of `lior` and `lior2` on layers 1 to 28. Five folders, no tokens:

- Three refusals at setup (15:15 to 15:18): `lior2` had no agent online. The tracker saw it last at 14:44; the laptop slept. One of the three is my mistake: I started the script without waiting for the agent after Ohad wrote that it joined.
- 15:19: every link came up. The M5 to each laptop on the relay, and `lior2` to `lior` on the `lan` path in 0.85 s, so the laptop in NAT mode dials the other one on the LAN as hoped. 1.497 GB went to each laptop (189 s on `lior2`). Then the rank on `lior2` failed at load with "CUDA error: unknown error" and "Sticky error detected".
- 15:31, after `wsl --shutdown` and a new join on `lior2`: its rank died at start with "Found no NVIDIA driver on your system". The coordinator was not told and waited 600 s for the link that rank never dialed.
- A restart of Windows on `lior2` was not tried. Ohad stopped the try here.

To fix, found here: a rank that dies before it dials leaves the coordinator waiting for the full link timeout. The agent knows the rank process ended and could say so.

### 30.6 Misses and traps of mine

- I told Ohad the series would take about 40 minutes before I had a run on this link. A run takes 10 minutes, not 3. The plan was cut to two runs per state and took 85 minutes.
- My check "the trial exists" for the counted pair run looked for the record file, which a refused run also writes. So one more refused folder exists (`T6N_15b_hyb_m5_tp_lior_lior2_r1`).
- `s3_table.py` run while a run was in flight wrote a row of that run with no numbers into `s3/table.json`. The table was rebuilt after the runs.
- The raw `record.json`, `job.json` and the rank logs of the agent hosts hold the public addresses of both homes. They are not committed. Masked copies of the records and the sha256 of the raw files are in `tp_close/s3/net_records/`.

### 30.7 The hosts at the end

- `lior`: the clock was reset by Lior at 14:42 (Ohad's word). Left there: `~/tp_close` with the locked series of the morning (`out_lgc`, still not fetched), the slices in its cache, the agent joined.
- `lior2`: joined, its GPU not visible inside WSL. Left there: `~/tp_close`, 1.5 GB of slices in its cache.
- The M5: no engine process or warmer of mine is left; the `caffeinate` of the runs was ended by its process id.
- The Air: the tracker and the agent run as before. The forward of port 50080, the operator key and the Air's automatic update are still as in the morning (Ohad's steps).
