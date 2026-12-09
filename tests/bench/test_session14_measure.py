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
    seen, failed = 0, []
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
        assert sum(c["per_rank_s"].values()) == pytest.approx(c["sum_over_requests_s"]), d.name
    assert seen >= 100 and len(failed) <= 5, failed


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
