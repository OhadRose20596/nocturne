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
