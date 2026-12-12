"""Session 14 part 1, measurement (docs/MEASUREMENT.md sections 17 to 19): compute on the critical path, seconds beside
every share, bytes at both ends of every frame. Pure: runs under either Python.
Run: python -m pytest tests/bench/test_session14_measure.py"""
import json
from pathlib import Path

import pytest

from nocturne.engines.torch_tp import timeline

from .test_session11_report import E, REQ, mk

ROOT = Path(__file__).resolve().parents[2]
S11 = ROOT / "experiments" / "session11_measure" / "runs"
MS = 1_000_000


def tp_step(t, a, b, step=0, req=1, tokens=1, me="s0/0", peer="s0/1"):
    """One rank's spans of a step with two all-reduces: compute a ms, exchange, compute b ms, exchange. Starts at t ms."""
    ev, t = [], t * MS
    for c in (a, b):
        ev.append(E("compute", t, t + c * MS, step=step, req=req, tokens=tokens))
        t += c * MS
        ev.append(E("send", t, t + 1, peer, 64, step=step, req=req, tokens=tokens, ch="g"))
        ev.append(E("allreduce_wait", t + 1, t + 5 * MS, peer, 64, step=step, req=req, tokens=tokens, ch="g"))
        t += 5 * MS
    return ev


# ---- B1: compute on the critical path ------------------------------------------------------------------------------------------
def test_two_ranks_in_one_group_the_longest_of_each_segment_counts():
    """The worked example of section 17: A computes 3 then 2 ms, B 1 then 4 ms. The path holds 3 + 4."""
    run = mk(("s0/0", 0, "m5", "mps", tp_step(0, 3, 2)), ("s0/1", 1, "gtx", "cuda", tp_step(0, 1, 4, me="s0/1", peer="s0/0")))
    c = timeline.critical_compute(run, [REQ(1, 0, 20 * MS)])
    assert c["critical_compute_s"] == pytest.approx(0.007) and c["compute_sum_s"] == pytest.approx(0.010)
    assert c["per_rank_s"] == {"s0/0": pytest.approx(0.003), "s0/1": pytest.approx(0.004)}
    assert c["per_device_s"] == {"m5 mps": pytest.approx(0.003), "gtx cuda:0": pytest.approx(0.004)}
    assert c["share_of_window"] == pytest.approx(7 / 20) and c["critical_compute_s_per_token"] == pytest.approx(0.007)
    assert c["unmatched_steps"] == 0 and c["over_request"] == [] and c["requests_in_flight_mean"] == 1.0
    assert timeline.segments(tp_step(0, 3, 2)) == [3 * MS, 2 * MS, 0.0]                       # one more entry than all-reduces


def test_the_waits_of_one_all_reduce_in_a_group_of_three_close_one_segment():
    ev = [E("compute", 0, 2 * MS), E("allreduce_wait", 2 * MS, 3 * MS, "s0/1", 8, ch="g"), E("allreduce_wait", 3 * MS, 4 * MS, "s0/2", 8, ch="g"),
          E("host_copy", 4 * MS, 5 * MS), E("compute", 5 * MS, 6 * MS), E("compute", 6 * MS, 9 * MS)]
    assert timeline.segments(ev) == [2 * MS, 4 * MS]
    assert timeline.stage_critical({"a": [2, 4], "b": [3, 1], "c": [1, 1]}) == (7, {"a": 4, "b": 3, "c": 0.0}, True)


def test_a_pipeline_of_three_adds_the_stages():
    def stage(t, c, step=0, tokens=1):
        return [E("recv_wait", 0, t * MS, "up", 64, step=step, tokens=tokens, ch="p"), E("compute", t * MS, (t + c) * MS, step=step, tokens=tokens),
                E("send", (t + c) * MS, (t + c) * MS + 1, "down", 64, step=step, tokens=tokens, ch="p")]
    run = mk(("s0/0", 0, "m5", "mps", stage(0, 2) + stage(20, 2, step=1)), ("s1/0", 1, "gtx", "cuda", stage(3, 5) + stage(23, 6, step=1)),
             ("s2/0", 2, "air", "mps", stage(9, 4) + stage(30, 4, step=1)))
    c = timeline.critical_compute(run, [REQ(1, 0, 40 * MS)])
    assert c["critical_compute_s"] == pytest.approx(0.023) == c["compute_sum_s"]             # no group: the path is the sum
    assert c["per_stage_s"] == {"s0": pytest.approx(0.004), "s1": pytest.approx(0.011), "s2": pytest.approx(0.008)}
    assert c["decode_steps"] == 2 and c["critical_compute_s_per_token"] == pytest.approx(0.0115) and c["steps"] == 2


def test_prefill_and_decode_steps_are_given_apart():
    ev = [E("compute", 0, 8 * MS, step=0, tokens=6), E("compute", 10 * MS, 11 * MS, step=1), E("compute", 12 * MS, 13 * MS, step=2)]
    c = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", ev)), [REQ(1, 0, 14 * MS, first=9 * MS, n_gen=3)])
    assert (c["prefill_s"], c["decode_s"], c["decode_steps"]) == (pytest.approx(0.008), pytest.approx(0.002), 2)
    assert c["critical_compute_s_per_token"] == pytest.approx(0.001)


def test_three_requests_in_flight_the_value_is_per_request_and_stays_inside_the_window():
    """Three requests side by side over 30 ms, each with 12 ms of compute on its path, on three stages that take turns."""
    ranks = []
    for si, host in enumerate(("m5", "gtx", "air")):
        ev = []
        for req in (1, 2, 3):
            t = (si * 10 + (req - 1) * 3) * MS
            ev.append(E("compute", t, t + 4 * MS, step=req - 1, req=req, tokens=1))
        ranks.append((f"s{si}/0", si, host, "cuda", ev))
    c = timeline.critical_compute(mk(*ranks), [REQ(r, 0, 30 * MS) for r in (1, 2, 3)])
    assert [r["critical_compute_s"] for r in c["requests"]] == [pytest.approx(0.012)] * 3
    assert c["sum_over_requests_s"] == pytest.approx(0.036) and c["sum_over_requests_s"] > c["window_s"]      # the sum is longer than the window
    assert c["requests_in_flight_mean"] == pytest.approx(3.0)
    assert c["critical_compute_s"] == pytest.approx(0.012) == c["per_request_mean_s"]
    assert c["share_of_window"] == pytest.approx(0.4) == c["share_of_request_time"] and c["over_request"] == []


def test_requests_one_after_another_give_the_plain_sum_and_two_waves_give_the_path_per_slot():
    ev = [E("compute", (i * 10) * MS, (i * 10 + 4) * MS, step=i, req=i + 1) for i in range(4)]
    one = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", ev)), [REQ(i + 1, i * 10 * MS, (i * 10 + 10) * MS) for i in range(4)])
    assert one["requests_in_flight_mean"] == 1.0 and one["critical_compute_s"] == pytest.approx(0.016) == one["sum_over_requests_s"]
    waves = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", ev)), [REQ(1, 0, 20 * MS), REQ(2, 0, 20 * MS), REQ(3, 20 * MS, 40 * MS), REQ(4, 20 * MS, 40 * MS)])
    assert waves["requests_in_flight_mean"] == pytest.approx(2.0) and waves["critical_compute_s"] == pytest.approx(0.008)


def test_ranks_whose_segments_do_not_match_fall_back_to_the_slowest_rank_and_say_so():
    a = tp_step(0, 3, 2)
    b = tp_step(0, 1, 4, me="s0/1", peer="s0/0")[:3]                                         # the run stopped inside the step
    c = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", a), ("s0/1", 1, "gtx", "cuda", b)), [REQ(1, 0, 20 * MS)])
    assert c["unmatched_steps"] == 1 and c["critical_compute_s"] == pytest.approx(0.005)      # the slowest rank: a lower bound


def test_a_warmup_request_and_spans_outside_a_step_are_not_on_any_path():
    ev = [E("compute", 0, 5 * MS, step=0, req=0), E("compute", 10 * MS, 12 * MS, step=1, req=1), E("compute", 13 * MS, 14 * MS, step=-1, req=1)]
    c = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", ev)), [REQ(0, 0, 6 * MS, warmup=True), REQ(1, 10 * MS, 15 * MS)])
    assert c["critical_compute_s"] == pytest.approx(0.002) and [r["req"] for r in c["requests"]] == [1]
    assert timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", [])), []) is None


def test_a_request_with_more_compute_on_its_path_than_its_own_time_is_reported():
    """It cannot happen in a sound record: the segments of a request follow each other in time. A record that says so is flagged."""
    ev = [E("compute", 0, 5 * MS, step=0, req=1)]
    ok = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", ev)), [REQ(1, 0, 6 * MS)])
    bad = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", ev)), [REQ(1, 0, 2 * MS)])         # the request list says 2 ms, the spans 5 ms
    assert ok["over_request"] == [] and bad["over_request"] == [1]


def recorded_runs():
    return sorted(d for d in S11.iterdir() if (d / "record.json").exists() and list(d.glob("timeline_*.jsonl.gz"))) if S11.exists() else []


def test_every_recorded_run_of_session_11_has_a_critical_value_inside_its_window_and_its_sum():
    runs = recorded_runs()
    if not runs:
        pytest.skip("the session 11 run folders are not on this machine")
    seen, failed, counted = 0, [], 0
    for d in runs:
        rec = json.loads((d / "record.json").read_text())
        run = timeline.load(d, rec.get("clock"))
        c = timeline.critical_compute(run, rec.get("requests"))
        if c is None:
            continue
        if rec.get("outcome") != "completed":                # a run that stopped part way has no request list and may hold half a step:
            failed.append(d.name)                       # the bounds are not claimed for it; where it breaks one, the result says so
            assert c["critical_compute_s"] <= c["window_s"] or c["uneven_requests"] or c["unmatched_steps"] or c["over_request"], d.name
            continue
        seen += 1
        assert c["critical_compute_s"] <= c["window_s"], d.name
        assert c["critical_compute_s"] <= c["sum_over_requests_s"] <= c["compute_sum_s"] * (1 + 1e-9), d.name
        assert c["over_request"] == [] and c["unmatched_steps"] == 0 and c["uneven_requests"] == [], d.name
        assert c["complete"] and c["incomplete"] == [] and c["untimed_requests"] == [] and c["missing_ranks"] == {} and not c["over_window"], d.name
        assert sum(c["per_rank_s"].values()) == pytest.approx(c["sum_over_requests_s"]), d.name
        f = timeline.frame_check(run)                    # the review of part 1: the tags agree too, and the count is the transports' own
        assert f["ok"] and f["tags_differ"] == 0 and f["no_bytes"] == 0, d.name
        k = timeline.counters_check(rec.get("link_counters"), f)
        if k is not None:
            counted += 1
            assert k["ok"] and k["in_scope"] == f["checked"] and set(k["out_of_scope"]) <= {"hello", "plan", "weights", "clock", "probe", "metrics", "ready", "metrics_reply"}, d.name
    assert seen >= 100 and len(failed) <= 5 and counted >= 100, failed


# ---- B3: bytes at both ends of every frame ------------------------------------------------------------------------------------
def pair(n=3, far_bytes=64, drop_last_receive=False):
    """Two ranks of a group and n all-reduces: each sends 64 bytes and waits for the other's."""
    a, b = [], []
    for k in range(n):
        t = k * 10 * MS
        a += [E("compute", t, t + MS), E("send", t + MS, t + MS + 10, "s0/1", 64, ch="g"), E("allreduce_wait", t + MS + 10, t + 4 * MS, "s0/1", far_bytes, ch="g")]
        b += [E("compute", t, t + 2 * MS), E("send", t + 2 * MS, t + 2 * MS + 10, "s0/0", far_bytes, ch="g"),
              E("allreduce_wait", t + 2 * MS + 10, t + 4 * MS, "s0/0", 64, ch="g")]
    if drop_last_receive:
        b = b[:-1]
    return mk(("s0/0", 0, "m5", "mps", a), ("s0/1", 1, "gtx", "cuda", b))


def test_every_frame_is_checked_at_both_ends():
    f = timeline.frame_check(pair())
    assert f["checked"] == 6 and f["differ"] == 0 and f["unpaired"] == 0 and f["ok"] and f["bytes_sent"] == f["bytes_received"] == 6 * 64
    assert set(f["links"]) == {"s0/0 -> s0/1", "s0/1 -> s0/0"} and all(l["checked"] == 3 and l["bytes_sent"] == 192 for l in f["links"].values())


def test_a_frame_whose_two_ends_differ_is_counted_and_named():
    run = pair()
    run["ranks"][1]["events"][5]["bytes"] = 60                 # the second frame that s0/1 read: 60 of the 64 bytes s0/0 sent
    f = timeline.frame_check(run)
    assert not f["ok"] and f["differ"] == 1 and f["checked"] == 6
    l = f["links"]["s0/0 -> s0/1"]
    assert l["differ"] == 1 and l["first_differ"] == {"frame": 1, "channel": "g", "sent": 64, "received": 60, "req": 1}
    assert l["bytes_sent"] == 192 and l["bytes_received"] == 188 and f["links"]["s0/1 -> s0/0"]["differ"] == 0


def test_a_send_with_no_receive_is_unpaired_and_its_bytes_stay_in_the_sent_total():
    f = timeline.frame_check(pair(drop_last_receive=True))
    l = f["links"]["s0/0 -> s0/1"]
    assert not f["ok"] and f["unpaired"] == 1 and f["differ"] == 0 and l["checked"] == 2 and l["bytes_sent"] == 192 and l["bytes_received"] == 128


def test_frame_numbers_tie_a_send_block_to_its_receive_block():
    run = pair()
    timeline.frame_numbers(run)
    sends = [e for e in run["ranks"][0]["events"] if e["kind"] == "send"]
    waits = [e for e in run["ranks"][1]["events"] if e["kind"] == "allreduce_wait"]
    assert [e["frame"] for e in sends] == [0, 1, 2] == [e["frame"] for e in waits]
    assert all(s["far_bytes"] == w["bytes"] and w["far_bytes"] == s["bytes"] for s, w in zip(sends, waits))


def test_every_recorded_tp_run_of_session_11_that_completed_has_no_frame_that_differs():
    runs = [d for d in recorded_runs() if "_t3_" in d.name or d.name.startswith(("T3_", "H2_"))][:12]
    if not runs:
        pytest.skip("the session 11 run folders are not on this machine")
    for d in runs:
        rec = json.loads((d / "record.json").read_text())
        if rec.get("outcome") != "completed":
            continue
        f = timeline.frame_check(timeline.load(d, rec.get("clock")))
        assert f["checked"] > 0 and f["differ"] == 0 and f["unpaired"] == 0 and f["bytes_sent"] == f["bytes_received"], d.name


# ---- B2: seconds beside every share ---------------------------------------------------------------------------------------------
def test_seconds_come_first_and_the_share_in_brackets():
    assert timeline.s_share(12.413, 0.3621) == "12.41 s (36.2%)" and timeline.s_share(0.04123, None) == "0.0412 s"
    assert [timeline.fmt_s(v) for v in (341.74, 12.413, 1.2345, 0.04123, None)] == ["341.7 s", "12.41 s", "1.234 s", "0.0412 s", "-"]


def test_the_table_has_seconds_per_state_the_sums_and_the_critical_compute_beside_the_sum():
    run = mk(("s0/0", 0, "m5", "mps", tp_step(0, 3, 2)), ("s0/1", 1, "gtx", "cuda", tp_step(0, 1, 4, me="s0/1", peer="s0/0")))
    reqs = [REQ(1, 0, 20 * MS)]
    part, crit = timeline.partition(run, reqs), timeline.critical_compute(run, reqs)
    tab = timeline.device_table(part, crit, timeline.frame_check(run))
    assert [r["device"] for r in tab["devices"]] == ["m5 mps", "gtx cuda:0"] and tab["window_s"] == pytest.approx(0.020)
    for r in tab["devices"]:
        assert sum(r["seconds"].values()) == pytest.approx(r["window_s"]) and r["seconds"]["compute"] == pytest.approx(0.005)
        assert r["share"]["compute"] == pytest.approx(0.25)
    assert tab["totals"]["seconds"]["compute"] == pytest.approx(0.010) and tab["totals"]["device_s"] == pytest.approx(0.040)
    assert tab["critical"]["critical_compute_s"] == pytest.approx(0.007) and tab["critical"]["share_of_window"] == pytest.approx(0.35)
    assert [r["on_path_s"] for r in tab["devices"]] == [pytest.approx(0.003), pytest.approx(0.004)]
    assert tab["frames"]["checked"] == 4 and tab["frames"]["ok"] and len(tab["links"]) == 2
    rows = timeline.table_text(tab)
    assert rows[0][:3] == ["device", "compute", "transfer"] and rows[1][1] == "0.0050 s (25.0%)" and rows[-1][1] == "0.0100 s (25.0%)"
    assert rows[-1][-1] == "0.0070 s (35.0%) of the window"
    words = timeline.critical_words(tab["critical"], tab["totals"]["seconds"]["compute"])
    assert words.startswith("Compute on the critical path: 0.0070 s (35.0%) of the window, beside 0.0100 s of compute summed over the devices")
    assert timeline.frames_words(tab["frames"]).startswith("Frames checked at both ends: 4, differ: 0.")
    assert timeline.device_table(None) is None


# ---- B5: the parts of one all-reduce --------------------------------------------------------------------------------------------
def test_the_parts_of_an_all_reduce_in_the_order_they_happen():
    from nocturne.engines.torch_tp import tpcost
    ev = [E("compute", 0, 3 * MS), E("compute", 3 * MS, 4 * MS, ch="y"), E("host_copy", 4 * MS, 5 * MS), E("send", 5 * MS, 6 * MS, "s0/1", 64, ch="g"),
          dict(E("allreduce_wait", 6 * MS, 16 * MS, "s0/1", 64, ch="g"), s0=10 * MS), E("host_copy", 16 * MS, 18 * MS),
          E("compute", 18 * MS, 20 * MS), E("host_copy", 20 * MS, 21 * MS), E("send", 21 * MS, 22 * MS, "s0/1", 64, ch="g"),
          E("allreduce_wait", 22 * MS, 25 * MS, "s0/1", 64, ch="g"), E("host_copy", 25 * MS, 26 * MS), E("compute", 26 * MS, 30 * MS)]
    one, two = tpcost.all_reduces(ev)
    assert one == {"compute": 3 * MS, "sync": MS, "copy_out": MS, "send": MS, "net_wait": 6 * MS, "peer_wait": 4 * MS, "copy_back": 2 * MS, "unsplit": 0.0}
    assert two["compute"] == 2 * MS and two["sync"] == 0 and two["net_wait"] == 3 * MS and two["unsplit"] == 3 * MS and two["copy_back"] == MS
    assert tpcost.quantile([1, 2, 3, 4, 5], 0.9) == pytest.approx(4.6) and tpcost.quantile([], 0.5) == 0.0


def test_tpcost_gives_a_table_per_group_and_leaves_a_pipeline_out(tmp_path):
    from nocturne.engines.torch_tp import tpcost
    run = mk(("s0/0", 0, "m5", "mps", tp_step(0, 3, 2)), ("s0/1", 1, "gtx", "cuda", tp_step(0, 1, 4, me="s0/1", peer="s0/0")),
             ("s1/0", 2, "air", "mps", [E("compute", 0, MS)]))
    data = tpcost.collect(run, [REQ(1, 0, 20 * MS)])
    assert list(data["groups"]) == ["s0"] and set(data["groups"]["s0"]["ranks"]) == {"s0/0", "s0/1"}
    c = data["groups"]["s0"]["ranks"]["s0/0"]["decode"]
    assert c["n"] == 2 and c["compute"]["median_ms"] == pytest.approx(2.5) and not c["has_sync"] and "sync" not in tpcost.shown_parts(c)
    md = tpcost.table_md(data, "RUN")
    assert "RUN, group s0, decode steps" in md and "| s0/0 | m5 mps | 2 |" in md and "recorded before session 14" in md
    assert "<svg" in tpcost.page(data, "RUN") and tpcost.table_md({"groups": {}}).startswith("No TP group")


# ---- B7: the floor of an all-reduce exchange ------------------------------------------------------------------------------------
def test_arfloor_stats_are_per_round_and_per_exchange():
    from nocturne.engines.torch_tp import arfloor
    s = arfloor.stats([56_000_000, 28_000_000, 84_000_000], 56)
    assert s["median_ms"] == 56.0 and s["per_exchange_us"] == 1000.0 and s["min_ms"] == 28.0 and s["max_ms"] == 84.0 and s["repeats"] == 3
    assert len(arfloor.frame(3584)) == 2 * 3584


def test_arfloor_exchanges_frames_of_one_hidden_state_over_a_real_link_and_times_both_ends():
    import threading
    from nocturne.engines.torch_tp import arfloor, transport
    from .test_session11_measure import tcp_pair
    a, b = tcp_pair()
    done = []

    def far():
        ns = []
        while True:
            kind, payload, *_ = b.recv()
            if kind == transport.KIND_SHUTDOWN:
                return
            plan = json.loads(bytes(payload).decode())
            if plan["do"] == "round":
                arfloor.exchange(b, arfloor.frame(plan["hidden"]), plan["hidden"], plan["count"])
                ns.append(1)
            else:
                done.append(len(ns))
                b.send(transport.KIND_PLAN, json.dumps(arfloor.stats([1000] * 3, plan["count"])).encode())
    t = threading.Thread(target=far, daemon=True)
    t.start()
    r = arfloor.ours(a, hidden=64, count=4, repeats=3)
    a.send(transport.KIND_SHUTDOWN)
    t.join(timeout=5)
    assert done == [arfloor.WARMUP + 3] and r["repeats"] == 3 and r["count"] == 4 and r["frame_bytes"] == transport.frame_bytes(128, 2)
    assert r["median_ms"] > 0 and r["far"]["repeats"] == 3


# ---- the review of part 1 (REVIEW_CODEX.md) ------------------------------------------------------------------------------------
def test_h6_a_partial_trace_is_flagged_and_its_untimed_request_is_left_out():
    """The reviewer's case: s0/0 computes 5 ms for request 1 (the coordinator timed it, 0 to 10 ms); s0/1 computes 20 ms
    for request 2, which has no span on the coordinator's rank and no stamp. Before: 25 ms critical in a 10 ms window,
    every flag clear."""
    a = [E("compute", 0, 5 * MS, req=1)]
    b = [E("compute", 0, 20 * MS, req=2)]
    c = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", a), ("s0/1", 1, "gtx", "cuda", b)), [REQ(1, 0, 10 * MS)])
    assert c["critical_compute_s"] == pytest.approx(0.005) and c["window_s"] == pytest.approx(0.010) and c["share_of_window"] == pytest.approx(0.5)
    assert c["untimed_requests"] == [2] and c["missing_ranks"] == {1: ["s0/1"], 2: ["s0/0"]} and not c["complete"] and not c["over_window"]
    assert c["compute_sum_s"] == pytest.approx(0.005) and c["per_rank_s"] == {"s0/0": pytest.approx(0.005), "s0/1": 0.0}     # the same requests everywhere
    assert [(r["req"], r["counted"]) for r in c["requests"]] == [(1, True), (2, False)]
    assert c["incomplete"] == ["1 request with compute spans and no time of their own (2): left out of the value", "2 requests with no span from some rank (1, 2)"]
    words = timeline.critical_words(c, 0.025)
    assert "The trace is not complete, so this is not the value of the whole run: 1 request with compute spans" in words
    part = timeline.partition(mk(("s0/0", 0, "m5", "mps", a), ("s0/1", 1, "gtx", "cuda", b)), [REQ(1, 0, 10 * MS)])
    tab = timeline.device_table(part, c, None)
    assert tab["critical"]["incomplete"] == c["incomplete"] and timeline.table_text(tab)[-1][-1].endswith("of the window, trace not complete")


def test_h6_the_bound_is_checked_on_the_value_itself():
    ev = [E("compute", 0, 30 * MS, req=1)]                       # 30 ms of compute, and a request list that says the request took 10 ms
    c = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", ev)), [REQ(1, 0, 10 * MS)])
    assert c["over_window"] and c["over_request"] == [1] and not c["complete"] and "the value is longer than the inference window" in c["incomplete"]
    none = timeline.critical_compute(mk(("s0/0", 5, "m5", "mps", ev)), None)        # no request list, no coordinator rank: nothing is timed
    assert none["untimed_requests"] == [1] and none["critical_compute_s"] == pytest.approx(0.030) and none["requests_in_flight_mean"] == 1.0
    assert none["incomplete"] == ["1 request with compute spans and no time of their own (1): no request is timed, the value is the plain sum"]
    ok = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", ev)), [REQ(1, 0, 40 * MS)])
    assert ok["complete"] and ok["incomplete"] == [] and "not complete" not in timeline.critical_words(ok, 0.03)


def test_h6_the_card_says_when_the_trace_is_not_complete():
    from nocturne.engines.torch_tp import card
    a, b = [E("compute", 0, 5 * MS, req=1)], [E("compute", 0, 20 * MS, req=2)]
    run, reqs = mk(("s0/0", 0, "m5", "mps", a), ("s0/1", 1, "gtx", "cuda", b)), [REQ(1, 0, 10 * MS)]
    tab = timeline.device_table(timeline.partition(run, reqs), timeline.critical_compute(run, reqs), timeline.frame_check(run))
    src = Path(card.__file__).read_text()
    assert "timeline.critical_words(c," in src                       # the card prints the sentence of critical_words
    assert "The trace is not complete" in timeline.critical_words(tab["critical"], tab["totals"]["seconds"]["compute"])


def test_m6_a_prefill_step_of_one_token_is_prefill():
    one = [E("compute", 0, MS, req=1, tokens=1, step=0)]            # a prompt of one token and one generated token: no decode step at all
    c = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", one)), [REQ(1, 0, 2 * MS, n_gen=1, prompt_n=1)])
    assert c["prefill_s"] == pytest.approx(0.001) and c["decode_s"] == 0.0 and c["decode_steps"] == 0 and c["critical_compute_s_per_token"] is None
    ev = [E("compute", 0, 4 * MS, req=1, tokens=4, step=0), E("compute", 4 * MS, 5 * MS, req=1, tokens=1, step=1),     # a prompt of 5 in chunks of 4 and 1
          E("compute", 5 * MS, 7 * MS, req=1, tokens=1, step=2), E("compute", 7 * MS, 9 * MS, req=1, tokens=1, step=3)]
    run = mk(("s0/0", 0, "m5", "mps", ev))
    c = timeline.critical_compute(run, [REQ(1, 0, 9 * MS, n_gen=3, prompt_n=5)])
    assert c["prefill_s"] == pytest.approx(0.005) and c["decode_steps"] == 2 and c["critical_compute_s_per_token"] == pytest.approx(0.002)
    assert [r["phase"] for r in timeline.breakdown(run, [REQ(1, 0, 9 * MS, n_gen=3, prompt_n=5)])] == ["prefill", "prefill", "decode", "decode"]
    iv = timeline.request_intervals(run, [REQ(1, 0, 9 * MS, n_gen=3, prompt_n=5)])[1]
    assert iv == {"prefill": (0.0, 5.0 * MS), "decode": (5.0 * MS, 9.0 * MS)}
    old = timeline.critical_compute(mk(("s0/0", 0, "m5", "mps", [{k: v for k, v in e.items() if k != "prefill"} for e in ev])), None)       # no request list: the token count decides, as before
    assert old["decode_steps"] == 3
    assert timeline.prefill_step_count([4, 1, 1, 1], 5) == 2 and timeline.prefill_step_count([1, 1], 4) is None and timeline.prefill_step_count([4, 4], 5) is None
    assert timeline.prefill_step_count([4, 1], None) is None


def test_m7_a_wait_with_no_bytes_or_another_request_at_the_far_end_is_not_ok():
    run = pair()
    assert timeline.frame_check(run)["ok"]
    run["ranks"][1]["events"][2]["req"] = 2                       # the first frame s0/1 read names request 2; s0/0 sent it for request 1
    f = timeline.frame_check(run)
    assert f["checked"] == 6 and f["differ"] == 0 and f["tags_differ"] == 1 and not f["ok"]
    assert f["links"]["s0/0 -> s0/1"]["first_differ"] == {"frame": 0, "channel": "g", "sent": 64, "received": 64, "req": 1, "req_received": 2, "slots": [0, 0]}
    assert "with another request or slot at the two ends: 1" in timeline.frames_words(f)
    run = pair()
    run["ranks"][1]["events"][2]["slot"] = 3
    assert timeline.frame_check(run)["tags_differ"] == 1
    run = pair()
    run["ranks"][0]["events"].append(E("recv_wait", 90 * MS, 91 * MS, "s0/1", 0, ch="g"))       # a wait that read something and recorded no bytes
    f = timeline.frame_check(run)
    assert f["no_bytes"] == 1 and not f["ok"] and "waits with no byte count: 1 (the check is not complete)" in timeline.frames_words(f)


def test_m7_the_frames_of_the_check_are_the_step_frames_the_transports_counted():
    f = timeline.frame_check(pair())
    counters = {"s0/0": {"s0/1": {"by_kind_sent": {"allreduce": 3}}, "ctl:s0/1": {"by_kind_sent": {"hello": 1, "plan": 1, "weights": 2, "clock": 17}}},
                "s0/1": {"s0/0": {"by_kind_sent": {"hello": 1, "allreduce": 3}}}}
    k = timeline.counters_check(counters, f)
    assert k == {"sent": 28, "in_scope": 6, "checked": 6, "out_of_scope": {"clock": 17, "hello": 2, "plan": 1, "weights": 2}, "ok": True}
    counters["s0/1"]["s0/0"]["by_kind_sent"]["allreduce"] = 4      # the transport sent a frame no span recorded
    assert timeline.counters_check(counters, f)["ok"] is False
    assert timeline.counters_check({"s0/0": {"s0/1": {"sent_frames": 3}}}, f) is None and timeline.counters_check(None, f) is None
    b4 = ROOT / "experiments" / "session14_trust" / "runs" / "B4_7b_tp2_tl_r1"
    if (b4 / "record.json").exists() and list(b4.glob("timeline_*.jsonl.gz")):
        rec = json.loads((b4 / "record.json").read_text())
        k = timeline.counters_check(rec["link_counters"], timeline.frame_check(timeline.load(b4, rec["clock"])))
        assert k["sent"] == 38091 and k["in_scope"] == k["checked"] == 38048 and sum(k["out_of_scope"].values()) == 43 and k["ok"]


def test_l4_a_skipped_warm_up_request_leaves_no_unpaired_frame():
    ev = [E("send", 0, 10, "s0/1", 64, req=0, ch="g")]            # one send of the warm-up request, never received
    run = mk(("s0/0", 0, "m5", "mps", ev), ("s0/1", 1, "gtx", "cuda", []))
    f = timeline.frame_check(run)
    assert f["unpaired"] == 1 and f["bytes_sent"] == 64 and not f["ok"]                      # the whole run check counts it, by design
    g = timeline.frame_check(run, skip_reqs={0})
    assert g["unpaired"] == 0 and g["bytes_sent"] == 0 and g["checked"] == 0 and g["ok"]


def test_l1_a_process_reads_the_clock_of_a_read_only_while_a_recorder_lives(tmp_path, monkeypatch):
    """The reviewer's case, in one interpreter: a recorder is made and dropped, then a link with no recorder reads a frame."""
    import gc
    from nocturne.engines.torch_tp import recorder, transport
    from .test_session11_measure import tcp_pair
    monkeypatch.setattr(recorder, "_live", 0)                    # whatever earlier tests of this process left behind
    monkeypatch.setattr(transport, "STAMP", None)
    one, two = recorder.Recorder("s0/0", 0, "m5", "cpu"), recorder.Recorder("s0/1", 1, "m5", "cpu")
    assert transport.STAMP is recorder._stamp
    one.write(tmp_path)
    one.close()                                                  # a second close of a written recorder counts nothing
    assert transport.STAMP is recorder._stamp and recorder._live == 1, "the other recorder of this process still records"
    del two
    gc.collect()                                                 # a recorder that was dropped, never written
    assert transport.STAMP is None and recorder._live == 0
    a, b = tcp_pair()
    try:
        a.send(transport.KIND_HEAD, aux0=1)
        b.recv()
        assert b.last_head_ns is None, "a link of a process that does not record reads no clock"
        rec = recorder.Recorder("s0/0", 0, "m5", "cpu")
        a.send(transport.KIND_HEAD, aux0=2)
        b.recv()
        assert b.last_head_ns is not None
        rec.close()
    finally:
        a.close()
        b.close()
    assert transport.STAMP is None


def test_m10_the_floor_counts_the_exchanges_of_a_recorded_decode_step_and_times_no_payload_being_made(monkeypatch):
    import threading
    from nocturne.engines.torch_tp import arfloor, transport
    from .test_hybrid import free_ports
    assert arfloor.COUNT == 57 and "default=COUNT" in Path(arfloor.__file__).read_text()
    run = ROOT / "experiments/session14_trust/runs/B4_7b_tp2_tl_r1"
    if list(run.glob("timeline_s0_0.jsonl*")):                   # the run the count comes from: one decode step of a rank of the group
        ev = timeline.load(run)["ranks"][0]["events"]
        steps = {}
        for e in ev:
            if e["kind"] == "allreduce_wait" and e["tokens"] == 1:
                steps[e["step"]] = steps.get(e["step"], 0) + 1
        assert steps and set(steps.values()) == {arfloor.COUNT}
    made = []
    frame = arfloor.frame
    monkeypatch.setattr(arfloor, "frame", lambda hidden: made.append(hidden) or frame(hidden))
    port = free_ports(1)[0]
    far = threading.Thread(target=arfloor.serve, args=("127.0.0.1", port), daemon=True)
    far.start()
    link = transport.Link(transport.connect("127.0.0.1", port, timeout_s=10.0))
    r = arfloor.ours(link, hidden=64, count=4, repeats=3)
    link.send(transport.KIND_SHUTDOWN)
    far.join(timeout=10)
    link.close()
    assert r["repeats"] == 3 == r["far"]["repeats"] and made == [64, 64], "one payload per side for all eight rounds: none is made in a timed round"


def test_m11_a_gloo_rank_refuses_every_interface_and_an_unnamed_interface_before_a_socket_is_opened(monkeypatch):
    import socket
    from nocturne.engines.torch_tp import arfloor

    def opened(*a, **k):
        raise AssertionError("a socket was opened")
    monkeypatch.setattr(socket, "socket", opened)
    for addr in ("0.0.0.0", "", None, "::", "0"):
        with pytest.raises(ValueError, match="refusing a gloo store on 0.0.0.0 or on no address"):
            arfloor.gloo_child(0, addr, 50078, 8, 1, 1, "float32", "lo0")
    with pytest.raises(ValueError, match="no interface name"):
        arfloor.gloo_child(0, "127.0.0.1", 50078, 8, 1, 1, "float32", None)
    with pytest.raises(ValueError, match="no interface name"):
        arfloor.gloo_child(1, "192.0.2.1", 50078, 8, 1, 1, "float32", None)
    assert "no --gloo-ifname" in arfloor.gloo(None, "192.0.2.1", 50078, 8, 1, 1, None)["skipped"]       # the remote half is skipped, nothing is sent
    assert arfloor.gloo_guard("127.0.0.1", "lo0") is None
