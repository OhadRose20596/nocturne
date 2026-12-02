# Session 11, part 1b: four items before part 2

Work prompt for Claude Code. Written 2026-12-02 by Claude (Cowork) with Ohad, after a review of part 1 (`VERIFY.md`, the cards in `rebuilt/`, `report_loopback_LG/`). Run it on the M5. Small. Same rules as `01_BUILD_MEASURE.md`.

## 1. Commit and push

The Codex fixes and the `LG` series are not committed (47 files, `git status`). Commit them in small commits, push, and write the final SHA and engine hash (`8d0daed5f6a4` or its successor) at the top of `VERIFY.md` section 8. Part 2 pulls this SHA on the Air and gtx.

## 2. Work per token, beside the share of the window

The share of the window says how busy a device is, not how much work the system spends per token. `VERIFY.md` already shows it: on one card the compute share fell from 96 to 88 percent while tokens per second rose from 12.3 to 18.6. Chen's question "does PP use compute better than TP" needs both.
Add to `report.run_metrics` and to the card, per run:
- `compute_s_per_token.<device>` and the sum over devices: compute time in the inference window divided by counted tokens.
- `device_s_per_token`: number of devices times window divided by counted tokens (what the group pays per token).
- `useful_share`: the sum of compute over the sum of device time. Same as the mean of the shares; say so.
- When a single machine config is in the report (`--baseline` of kind `single`), `efficiency_vs_single` = (single run's compute seconds per token) / (this config's device seconds per token).
Tests with a synthetic run where the answer is known. One mutation each.

## 3. Chen's three groups when the wait split is uncertain

`VERIFY.md` section 7 item 5: on TP over Wi-Fi about half of the wait lies within one clock bound of the point that divides `net_wait` from `peer_wait`. Then "communication against idle" is not measured for TP.
- In the three group bar (card and report), when `near_split_share_of_wait` of a device is above 20 percent, draw the two waits as one segment named "wait (network or peer, not separable at this clock bound)" and print the bound. Below 20 percent keep the split.
- Compute and transfer are never affected. Say it in the legend note.
- Same rule in `report.csv`: a column `split_reliable` per device and window.

## 4. Small things seen in the cards

- `card_run.png`: rank rows are in the order s0, s2, s1. Use stage order.
- `compare_states.png`: label "comm." in the totals is ambiguous; write "transfer", "wait", "idle" as in item 3.

## 5. Verify

Tests pass, the five rebuilt cards and the `LG` report built again, the new numbers checked by hand on one run, mutations of items 2 and 3 caught. Append a short section 9 to `VERIFY.md`. No new runs needed.
Final message under 10 lines.
