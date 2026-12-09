# Session 14, part 2 of 2: validate

Work prompt for Claude Code. Written 2026-12-09 by Claude (Cowork) with Ohad. Run it on the M5 inside the `nocturne` repo, after part 1 is committed, reviewed and pulled on every host.
Hosts: the M5 (coordinator), the Air, gtx. The pc for step V3 rung 4. Home Wi-Fi unless a step says otherwise.

## 0. Before any run

1. `VERIFY.md` of part 1 is complete and every high Codex finding is closed.
2. Every host is on the commit of part 1. Print the engine hash and the compute code hash of each host. They must agree.
3. Clocks: `scripts/17_timesync.sh` on every host, as in session 11.
4. Write `PREDICTIONS.md` in this folder before the first run of each step, and commit it. A prediction written after a run is marked as such and does not count.
5. Every run: `--timeline --link-probe --warmup 1 --workload experiments/session11_measure/workload_w1.json --network wifi` (or the link of the rung), 7B bf16, three runs per config unless a step says otherwise. Run folders under `experiments/session14_trust/runs/`.
6. The runs between homes are in `03_INTERNET.md` section 3. This file runs at home on the LAN, so the numbers stay comparable with sessions 11 and 12.
7. Order matters. If time runs out, stop after V3 and write `FOR_CHEN.md` from what exists. V3 is what Chen asked for first.

## V1. Enroll the hosts through the new path

1. `python -m nocturne.registry import-cache`, then `enroll` the Air, gtx and the M5 itself. Print the time of every part of the enrollment.
2. Compare the new profiles of the 7B bf16 shape with session 12 phase A (`experiments/session12_planner/phase_a/`). Expected: within the spread seen there (8.4 percent on the M5, 4.9 on the Air, 3.0 on gtx). A larger change is reported, with the host state (power, apps, temperature).
3. Run B6 (`profile --share 1,0.5,0.33`) on the Air and gtx. On gtx also report the dtype the layer really computed in. A GTX 1070 (Pascal) has no fast bfloat16 path; if bf16 is emulated there, that alone can explain part of the TP compute of gtx. Say what you find, with the numbers.
4. Run B7 (`arfloor`) on every pair: M5 and Air, M5 and gtx, Air and gtx, and later gtx and pc. Our transport and gloo, 50 repeats. Table in `VERIFY.md`.

## V2. The planner from the registry

1. `plan --auto --hosts m5,air,gtx --model <7B bf16 key> --k 3` from the registry, and the same with `--fresh`. Same choice? Same table within the profile spread? Wall time of each.
2. One run of the chosen placement with `hybrid_run --auto` from the registry. Predicted against measured in the card. Gate: the error of the workload rate within the session 12 median plus 10 points (so 21 percent or less).
3. The estimate path: take a model of the catalog whose shape is not enrolled on one host (or remove one shape from a copy of the registry with `--registry PATH`). Plan with the estimate, then let the background profile finish, then plan again. Report the estimated and the measured `decode_ms` and whether the choice changed.
4. Time from "request" to "first token" for the same run with the registry and with `--fresh`. This is the number for Ohad's question "how much faster".

## V3. The TP ladder: is our TP right, and where does its time go

Same model, same workload, same flags on every rung. TP groups use equal shares unless the memory forces otherwise. Record the RTT and rate of each link from the probe of the run.

| rung | config | what it isolates |
|---|---|---|
| 0 | one rank on the M5. One rank on gtx | the compute of one machine per architecture |
| 1 | TP2 on the M5, loopback | TP math and transport with no network. Two ranks share one GPU: say so |
| 2 | TP2 M5 and Air on a Thunderbolt bridge (only if the cable exists; diagnostic link) | same architecture, fast link |
| 3 | TP2 M5 and Air on Wi-Fi | same architecture (MPS), slow link |
| 4 | TP2 gtx and pc on Wi-Fi | same architecture (CUDA), slow link |
| 5 | TP2 M5 and gtx on Wi-Fi | mixed MPS and CUDA |
| 6 | TP3 M5, Air, gtx on Wi-Fi | the run shown to Chen, again |

Run order: 3, 5, 6, 1, 0, then 4 when the pc is there, then 2 if the cable is there.
For every rung, one more run without `--timeline` (tokens per second only), so the cost of the recorder (B4) is seen between machines too.

For every run report:
- tokens per second, time per decode step, all-reduces per token (expect 56 for TP2 on 28 layers), bytes per token;
- compute per token as the sum over devices and on the critical path (B1);
- the `tpcost` split of one all-reduce (B5), median and 90th percentile;
- the floor of that link from V1 step 4, and a simple prediction of the decode step: critical compute per step plus 56 times the floor of one exchange. Measured against this prediction.

Then answer, each with the rows that show it:
- Q1. Is our TP right? It is right if rung 1 is close to rung 0, if outputs match the one rank reference (the token check), if the all-reduce count and bytes match the Megatron count, and if our transport is within 20 percent of gloo on the same link. Say which of these hold.
- Q2. Does mixing CUDA and MPS cost? Compare rung 5 with rungs 3 and 4 at a similar round trip. If the per all-reduce time of rung 5 is within the spread of 3 and 4, Ohad's claim of 2026-12-07 does not hold and we say so to Chen.
- Q3. Why did TP show more compute than the whole PP run? Split the answer into: the sum against the critical path (B1), the device syncs added by the recorder (B4), the cost of a slice against its share (B6), bf16 on gtx (V1 step 3), and what is left. Give seconds for each part for the run of rung 6.
- Q4. Is TP network bound here? Share of the decode step that is the floor of the link.

## V4. The hybrid as Megatron places it

Megatron-LM (Narayanan et al., SC 2021) puts TP inside a node with a fast link and PP across nodes. Add the paper to `docs/LEARNING_RESOURCES.md` if it is not there.
1. If the cable exists: TP2 {M5, Air} on the Thunderbolt bridge as one stage, gtx as a second PP stage over Wi-Fi. Against the best PP3 of the planner on the same hosts and against the same hybrid with the TP group on Wi-Fi.
2. Without the cable: the hybrid with the TP group on the pair with the best measured link, against PP3. Say plainly that no fast domain exists in our setting, which is the condition under which Megatron itself would not use TP.
3. The planner's prediction for each, and whether the planner's rule would choose it.

## V5. Requests in flight

The planner's choice for `m5,air,gtx`, K from 1 to 6, two runs each (three at K 3, to match session 11). Plot tokens per second against K with the planner's `R(K)` and simulated workload rate. Say where it saturates and which term of `R(K)` limits it. Answers Chen's "there is more room": does K above the number of hosts help?

## V6. Close

1. `RESULTS.md`: a section "Session 14" with the V2, V3, V4, V5 tables. Old rows are not edited.
2. `FOR_CHEN.md` in this folder, one page, English, short sentences: the ladder table, Q1 to Q4 in one paragraph each, the hybrid, the K curve, two screenshots of the new timeline (rung 6 against the chosen PP, same time scale, both full length, token ticks visible). Never trim one side of a comparison.
3. `docs/CURRENT_CONTEXT.md`: a new top section. `VERIFY.md`: what was checked. Review by Codex of the analysis code if any was added.
4. List what is left open and what needs a decision by Ohad and Lior, apart from what is done.
