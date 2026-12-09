"""Session 11, the part that needs no torch: phases, the device state partition on synthetic time lines with known
answers, the config block and the workload file, the run card and the report across runs.
The figure tests need matplotlib (the repo's .venv has it); everything else runs in either Python."""
import csv
import hashlib
import html
import json
import re
import random
from pathlib import Path

import pytest

from nocturne.engines.torch_tp import card, palette, probe, recorder, report, runconfig, timeline

ROOT = Path(__file__).resolve().parents[2]


# ---- helpers: a run in memory, a run folder on disk --------------------------------------------------------------------------
def E(kind, t0, t1, peer=None, nbytes=0, step=0, req=1, tokens=1, slot=0, ch=None):
    return {"kind": kind, "t0": float(t0), "t1": float(t1), "step": step, "req": req, "peer": peer, "bytes": nbytes, "tokens": tokens,
            "slot": slot, "ch": ch}


def mk(*ranks):
    """ranks: (name, gid, host, device, events[, phases])."""
    return {"ranks": [{"meta": {"rank": r[0], "gid": r[1], "host": r[2], "device": r[3]}, "events": list(r[4]), "aligned": True,
                       "phases": list(r[5]) if len(r) > 5 else []} for r in ranks], "samples": []}


def REQ(req, t0, t1, first=None, warmup=False, n_gen=2, prompt_n=4):
    r = {"req": req, "rid": f"p{req}", "slot": 0, "t0_mono_ns": t0, "t1_mono_ns": t1, "first_token_mono_ns": first, "n_gen": n_gen,
         "prompt_n": prompt_n}
    if warmup:
        r["warmup"] = True
    return r


def ns_of(part, dev, key="window"):
    return part["per_device"][dev][key]["ns"]


def pp_bubble():
    """Two stages on two machines. a computes 0-100 and sends 100-110; b computes 130-230 and sends back 230-240."""
    a = [E("compute", 0, 100, tokens=5), E("send", 100, 110, "b", 64, tokens=5), E("recv_wait", 110, 250, "b", 16, tokens=5)]
    b = [E("recv_wait", 0, 130, "a", 64, tokens=5), E("compute", 130, 230, tokens=5), E("send", 230, 240, "a", 16, tokens=5)]
    return mk(("a", 0, "ha", "cpu", a), ("b", 1, "hb", "cpu", b)), [REQ(1, 0, 250)]


# ---- M2: the partition, with known answers -----------------------------------------------------------------------------------
def test_pure_pipeline_bubble_splits_each_wait_at_the_senders_send_start():
    run, reqs = pp_bubble()
    p = timeline.partition(run, reqs)
    assert p["exact"] and p["window"] == {"start_ns": 0, "end_ns": 250, "ms": 250 / 1e6} and p["unmatched_links"] == []
    assert ns_of(p, "ha cpu") == {"compute": 100, "transfer": 10, "net_wait": 20, "peer_wait": 120, "idle": 0}
    assert ns_of(p, "hb cpu") == {"compute": 100, "transfer": 10, "net_wait": 30, "peer_wait": 100, "idle": 10}
    a = p["per_device"]["ha cpu"]["window"]
    assert a["sum_ns"] == a["window_ns"] == 250 and a["utilization"] == pytest.approx(0.4)
    assert a["groups_ns"] == {"compute": 100, "communication": 30, "idle": 120}
    assert a["hidden_comm_ns"] == 0 and a["unsplit_wait_ns"] == 0
    assert p["per_device"]["hb cpu"]["window"]["groups_share"] == {"compute": pytest.approx(0.4), "communication": pytest.approx(0.16),
                                                                    "idle": pytest.approx(0.44)}


def test_tp_lockstep_a_wait_is_peer_wait_only_while_the_peer_has_not_started_to_send():
    a = [E("compute", 0, 50), E("send", 50, 55, "b", 32, ch="g"), E("allreduce_wait", 55, 70, "b", 32, ch="g"),
         E("compute", 70, 100), E("send", 100, 105, "b", 32, ch="g"), E("allreduce_wait", 105, 140, "b", 32, ch="g")]
    b = [E("compute", 0, 50), E("send", 50, 55, "a", 32, ch="g"), E("allreduce_wait", 55, 70, "a", 32, ch="g"),
         E("compute", 70, 130), E("send", 130, 135, "a", 32, ch="g"), E("allreduce_wait", 135, 140, "a", 32, ch="g")]
    p = timeline.partition(mk(("a", 0, "ha", "cpu", a), ("b", 1, "hb", "cpu", b)), [REQ(1, 0, 140)])
    assert p["exact"]
    assert ns_of(p, "ha cpu") == {"compute": 80, "transfer": 10, "net_wait": 25, "peer_wait": 25, "idle": 0}    # the slower peer makes a wait
    assert ns_of(p, "hb cpu") == {"compute": 110, "transfer": 10, "net_wait": 20, "peer_wait": 0, "idle": 0}    # the slower rank never waits for a peer


def test_async_send_under_compute_is_compute_and_is_reported_as_hidden_communication():
    a = [E("compute", 0, 100), E("tx_wait", 15, 20), E("tx_send", 20, 40, "b", 64), E("recv_wait", 100, 160, "b", 16)]
    b = [E("recv_wait", 0, 60, "a", 64), E("compute", 60, 150), E("send", 150, 155, "a", 16)]
    p = timeline.partition(mk(("a", 0, "ha", "cuda", a), ("b", 1, "hb", "cuda", b)), [REQ(1, 0, 160)])
    assert p["exact"] and p["async_send"] is True
    assert ns_of(p, "ha cuda:0") == {"compute": 100, "transfer": 0, "net_wait": 10, "peer_wait": 50, "idle": 0}
    assert p["per_device"]["ha cuda:0"]["window"]["hidden_comm_ns"] == 45         # computing 15-60 while its frame was copied, sent and in flight
    assert ns_of(p, "hb cuda:0") == {"compute": 90, "transfer": 5, "net_wait": 40, "peer_wait": 20, "idle": 5}
    assert p["per_device"]["hb cuda:0"]["window"]["hidden_comm_ns"] == 0


def test_a_frame_that_left_on_a_helper_thread_is_in_flight_from_its_own_send_start():
    """Codex finding 4: a large all-reduce frame leaves on a thread, behind the frame before it. Its span (tx_send) has the
    thread's own times; the handoff on the compute thread is a copy. The peer's wait is split where the frame really left."""
    a = [E("compute", 0, 50), E("host_copy", 50, 52), E("allreduce_wait", 52, 200, "b", 64, ch="g"), E("tx_send", 150, 170, "b", 64, ch="g")]
    b = [E("compute", 0, 60), E("send", 60, 64, "a", 64, ch="g"), E("allreduce_wait", 64, 180, "a", 64, ch="g"), E("compute", 180, 200)]
    run = mk(("a", 0, "ha", "cpu", a), ("b", 1, "hb", "cpu", b))
    fl = timeline.in_flight(run)
    assert fl["a -> b"]["frames"] == [[150, 180, 64, 1, 0]]                       # not from 50, the handoff
    p = timeline.partition(run, [REQ(1, 0, 200)])
    assert p["exact"] and p["async_send"] is False                                # the compute spans are synced: no --async-send note
    # Codex recheck 2: with --async-send and an inline copy no tx_wait span is written; the record says the mode
    assert timeline.partition(run, [REQ(1, 0, 200)], async_send=True)["async_send"] is True
    assert timeline.sent_in_background(run) is False and timeline.sent_in_background(run, True) is True
    assert timeline.overlap(run, [REQ(1, 0, 200)], timeline.in_flight(run), async_send=True)["async_send"] is True
    assert ns_of(p, "hb cpu") == {"compute": 80, "transfer": 4, "net_wait": 30, "peer_wait": 86, "idle": 0}
    assert ns_of(p, "ha cpu") == {"compute": 50, "transfer": 22, "net_wait": 120, "peer_wait": 8, "idle": 0}
    assert timeline.summary(timeline.breakdown(run, [REQ(1, 0, 200)]))["decode_bytes_total"] == 128      # the thread's frame is counted once


def test_cuda_and_cuda_0_are_one_device():
    """Codex finding 17: torch reads "cuda" as the first CUDA device."""
    a = [E("compute", 0, 10), E("send", 10, 12, "b", 8), E("compute", 12, 40), E("recv_wait", 40, 90, "b", 8)]
    b = [E("recv_wait", 0, 30, "a", 8), E("compute", 30, 80), E("send", 80, 84, "a", 8)]
    run = mk(("a", 0, "h", "cuda", a), ("b", 1, "h", "cuda:0", b))
    p = timeline.partition(run, [REQ(1, 0, 90)])
    assert list(p["per_device"]) == ["h cuda:0"] and p["per_device"]["h cuda:0"]["ranks"] == ["a", "b"] and p["exact"]
    assert list(timeline.overlap(run, [REQ(1, 0, 90)])["per_device"]) == ["h cuda:0"]
    assert runconfig.device_key("h", "cuda:1") == "h cuda:1" and runconfig.device_key("m5", "mps") == "m5 mps"


def test_two_ranks_on_one_device_are_one_device_the_union_of_their_spans():
    a = [E("compute", 0, 10), E("send", 10, 12, "b", 8), E("compute", 12, 40), E("recv_wait", 40, 90, "b", 8)]
    b = [E("recv_wait", 0, 30, "a", 8), E("compute", 30, 80), E("send", 80, 84, "a", 8)]
    p = timeline.partition(mk(("a", 0, "h", "cuda:0", a), ("b", 1, "h", "cuda:0", b)), [REQ(1, 0, 90)])
    d = p["per_device"]["h cuda:0"]
    assert list(p["per_device"]) == ["h cuda:0"] and d["ranks"] == ["a", "b"] and p["exact"]
    assert d["window"]["ns"] == {"compute": 78, "transfer": 6, "net_wait": 6, "peer_wait": 0, "idle": 0}     # 88 ns of rank compute, 78 of the device
    assert d["window"]["hidden_comm_ns"] == 18


def test_on_one_device_data_in_flight_wins_over_waiting_for_a_peer():
    # two ranks of one device wait for the same peer: the frame of rank a is on its way from 20, the frame of rank b from 80
    a = [E("recv_wait", 0, 100, "c", 8)]
    b = [E("recv_wait", 0, 100, "c", 16)]
    c = [E("compute", 0, 20), E("send", 20, 22, "a", 8), E("compute", 22, 80), E("send", 80, 82, "b", 16)]
    p = timeline.partition(mk(("c", 0, "hc", "cpu", c), ("a", 1, "h", "cuda:0", a), ("b", 2, "h", "cuda:0", b)), [REQ(1, 0, 100)])
    assert ns_of(p, "h cuda:0") == {"compute": 0, "transfer": 0, "net_wait": 80, "peer_wait": 20, "idle": 0}
    assert ns_of(p, "hc cpu") == {"compute": 78, "transfer": 4, "net_wait": 0, "peer_wait": 0, "idle": 18}


def test_priority_compute_then_transfer_then_the_two_waits_then_idle():
    ev = [E("compute", 0, 10), E("send", 5, 15, "b", 8), E("recv_wait", 12, 30, "b", 8), E("host_copy", 40, 44), E("other", 44, 50)]
    b = [E("recv_wait", 0, 15, "a", 8), E("send", 20, 21, "a", 8)]
    p = timeline.partition(mk(("a", 0, "ha", "cpu", ev), ("b", 1, "hb", "cpu", b)), [REQ(1, 0, 50)], intervals=True)
    iv = p["per_device"]["ha cpu"]["intervals"]
    assert iv == {"compute": [[0, 10]], "transfer": [[10, 15], [40, 44]], "peer_wait": [[15, 20]], "net_wait": [[20, 30]], "idle": [[30, 40], [44, 50]]}
    assert p["per_device"]["ha cpu"]["window"]["exact"]


def test_time_near_the_split_point_is_reported_with_the_clock_bound_of_the_pair():
    run, reqs = pp_bubble()
    clocks = {"b": {"start": {"rtt_ns": 6, "rounds": 16}, "end": {"rtt_ns": 10, "rounds": 16}}}
    p = timeline.partition(run, reqs, clocks)
    assert p["bounds_ns"] == {"a": 0, "b": 5.0}                       # half the larger round trip; the coordinator's rank has none
    assert p["per_device"]["ha cpu"]["window"]["near_split_ns"] == 10  # the split at 230, 5 ns each side
    assert p["per_device"]["hb cpu"]["window"]["near_split_ns"] == 10
    a, b = p["per_device"]["ha cpu"]["window"], p["per_device"]["hb cpu"]["window"]
    # Codex finding 8: the share is of the two waits, not of the window (a has 140 ns of wait, b has 130 ns)
    assert (a["wait_ns"], b["wait_ns"]) == (140, 130) and a["near_split_share_of_wait"] == pytest.approx(10 / 140)
    assert b["near_split_share_of_wait"] == pytest.approx(10 / 130)
    busy = timeline.partition(mk(("a", 0, "ha", "cpu", [E("compute", 0, 250, tokens=5)])), reqs)
    assert busy["per_device"]["ha cpu"]["window"]["near_split_share_of_wait"] is None          # no wait, no share
    assert timeline.partition(run, reqs)["per_device"]["ha cpu"]["window"]["near_split_ns"] == 0       # no measurement, no claim
    assert timeline.clock_bounds(run, {})["b"] is None


def test_a_link_whose_frames_do_not_match_gets_no_split_and_says_so():
    run, reqs = pp_bubble()
    run["ranks"][1]["events"].append(E("send", 241, 242, "a", 16, tokens=5))        # a send with no receive
    p = timeline.partition(run, reqs)
    assert p["unmatched_links"] == ["b -> a"] and p["exact"]
    a = p["per_device"]["ha cpu"]["window"]
    assert a["ns"]["peer_wait"] == 0 and a["ns"]["net_wait"] == 140 and a["unsplit_wait_ns"] == 140
    assert p["per_device"]["hb cpu"]["window"]["hidden_comm_ns"] is None            # its frames in flight are not known
    assert p["per_device"]["hb cpu"]["window"]["ns"]["peer_wait"] == 100            # the other direction still splits


def test_the_parts_add_up_exactly_with_fractional_times():
    run, reqs = pp_bubble()
    for i, rk in enumerate(run["ranks"]):
        for j, e in enumerate(rk["events"]):
            e["t0"] += 0.37 * (i + 1) + 0.11 * j
            e["t1"] += 0.49 * (i + 1) + 0.13 * j
    reqs[0]["t0_mono_ns"], reqs[0]["t1_mono_ns"] = 0.4, 250.6
    p = timeline.partition(run, reqs)
    for d in p["per_device"].values():
        for k in ("window", "prefill", "decode"):
            assert d[k]["sum_ns"] == d[k]["window_ns"] and d[k]["exact"] and isinstance(d[k]["sum_ns"], int)


def test_random_time_lines_every_instant_has_exactly_one_state():
    rng = random.Random(11)
    for trial in range(40):
        ranks = []
        for i, (host, dev) in enumerate((("h", "cuda:0"), ("h", "cuda:0"), ("g", "mps"))):
            ev = []
            for _ in range(rng.randint(5, 40)):
                a = rng.uniform(-50, 1050)
                kind = rng.choice(["compute", "compute", "host_copy", "send", "tx_send", "tx_wait", "recv_wait", "allreduce_wait", "other"])
                peer = rng.choice([n for n in "abc" if n != "abc"[i]]) if kind in ("send", "tx_send", "recv_wait", "allreduce_wait") else None
                ev.append(E(kind, a, a + rng.uniform(0, 120), peer, rng.choice([0, 8, 16]) if peer else 0, tokens=rng.choice([1, 7]),
                            req=rng.choice([1, 2]), step=rng.randint(0, 5)))
            ranks.append(("abc"[i], i, host, dev, ev))
        p = timeline.partition(mk(*ranks), [REQ(1, 0, 600), REQ(2, 300, 1000)], intervals=True)
        assert p["exact"], trial
        for d in p["per_device"].values():
            lists = [d["intervals"][s] for s in timeline.STATES]
            flat = sorted(x for l in lists for x in l)
            assert all(a[1] <= b[0] for a, b in zip(flat, flat[1:])), "two states at one instant"
            assert timeline.union(flat) == [[0, 1000]], "an instant with no state"
            for k in ("prefill", "decode"):
                assert d[k]["exact"]


def test_the_phase_partition_goes_by_time_and_keeps_the_compute_by_tag_beside_it():
    # the coordinator's rank: prefill 0-100, decode steps 100-200. Device b computes 50-150 on a span tagged prefill.
    a = [E("compute", 0, 100, tokens=4, step=0), E("compute", 100, 200, tokens=1, step=1)]
    b = [E("compute", 50, 150, tokens=4, step=0)]
    p = timeline.partition(mk(("a", 0, "ha", "cpu", a), ("b", 1, "hb", "cpu", b)), [REQ(1, 0, 200)])
    assert p["phase_window_ms"] == {"prefill": 100 / 1e6, "decode": 100 / 1e6}
    d = p["per_device"]["hb cpu"]
    assert d["prefill"]["ns"]["compute"] == 50 and d["prefill"]["ns"]["idle"] == 50 and d["prefill"]["window_ns"] == 100
    assert d["decode"]["ns"]["compute"] == 50 and d["decode"]["ns"]["idle"] == 50
    assert d["prefill"]["tagged_compute_ns"] == 100 and d["decode"]["tagged_compute_ns"] == 0
    assert d["prefill"]["exact"] and d["decode"]["exact"]


def test_a_warmup_request_is_outside_the_window_and_outside_every_summary():
    a = [E("compute", 0, 60, tokens=4, step=0, req=1), E("compute", 60, 90, tokens=1, step=1, req=1), E("send", 90, 100, "b", 64, step=1, req=1),
         E("compute", 100, 180, tokens=4, step=2, req=2), E("compute", 180, 250, tokens=1, step=3, req=2), E("send", 250, 260, "b", 32, step=3, req=2)]
    b = [E("recv_wait", 0, 100, "a", 64, req=1), E("recv_wait", 100, 260, "a", 32, req=2, step=1)]
    run = mk(("a", 0, "ha", "cpu", a), ("b", 1, "hb", "cpu", b))
    reqs = [REQ(1, 0, 100, warmup=True), REQ(2, 100, 260)]
    assert timeline.inference_window(run, reqs) == (100, 260) and timeline.warmup_reqs(reqs) == {1}
    p = timeline.partition(run, reqs)
    assert p["window"]["start_ns"] == 100 and ns_of(p, "ha cpu") == {"compute": 150, "transfer": 10, "net_wait": 0, "peer_wait": 0, "idle": 0}
    assert p["phase_window_ms"]["prefill"] == 80 / 1e6                              # the warm-up prefill is not in it
    rows = timeline.breakdown(run, reqs)
    assert [(r["warmup"], r["phase"]) for r in rows if r["rank"] == "a"] == [(True, "prefill"), (True, "decode"), (False, "prefill"), (False, "decode")]
    s = timeline.summary(rows)
    assert s["decode_steps"] == 1 and s["decode_bytes_total"] == 32                 # the warm-up has a decode step with 64 bytes of its own
    assert s["per_rank_ms_per_step"]["a"]["compute"] == pytest.approx(70 / 1e6)
    assert timeline.all_bytes(run) == {"a -> b": 96} and timeline.all_bytes(run, {1}) == {"a -> b": 32}
    link = timeline.overlap(run, reqs)["links"]["a -> b"]
    assert (link["frames"], link["warmup_frames"], link["sent"], link["received"]) == (1, 1, 2, 2)      # counted frames, and all frames for the match
    assert link["in_flight_ms_mean"] == pytest.approx(10 / 1e6)                     # the counted frame alone: 250 to 260
    ph = timeline.phases(run, reqs)
    assert [r["warmup"] for r in ph["requests"]] == [True, False] and ph["inference"]["start_ns"] == 100
    # a counted request that was handed in while the warm-up still ran: the warm-up prefill is still not prefill time
    early = timeline.partition(run, [REQ(1, 0, 100, warmup=True), REQ(2, 50, 260)])
    assert early["window"]["start_ns"] == 50 and early["phase_window_ms"]["prefill"] == 80 / 1e6
    assert early["per_device"]["ha cpu"]["prefill"]["tagged_compute_ns"] == 80


def test_subtract():
    assert timeline.subtract([[0, 10], [20, 30]], [[2, 4], [8, 22], [29, 40]]) == [[0, 2], [4, 8], [22, 29]]
    assert timeline.subtract([[0, 10]], []) == [[0, 10]] and timeline.subtract([], [[0, 1]]) == []
    assert timeline.subtract([[0, 10]], [[0, 10]]) == [] and timeline.subtract([[5, 6]], [[0, 5], [6, 9]]) == [[5, 6]]


# ---- M1: phases ----------------------------------------------------------------------------------------------------------------
def test_recorder_keeps_phases_in_the_header_and_a_file_without_them_still_loads(tmp_path, monkeypatch):
    r = recorder.Recorder("s0/0", 0, "h", "cpu")
    r.phase("connect", 100, 250, ranks=2)
    with recorder.phase_span(r, "load") as info:
        info["bytes"] = 7
    with pytest.raises(RuntimeError):
        with recorder.phase_span(r, "broken"):
            raise RuntimeError("x")
    assert [p[0] for p in r.phases] == ["connect", "load"] and r.phases[1][3] == {"bytes": 7} and r.phases[1][2] >= r.phases[1][1]
    r.write(tmp_path)
    run = timeline.load(tmp_path)
    assert [(p["name"], p["t0"], p["t1"], p["info"]) for p in run["ranks"][0]["phases"]][0] == ("connect", 100, 250, {"ranks": 2})
    # no recorder: nothing is read, not even the clock
    monkeypatch.setattr(recorder, "now_ns", lambda: (_ for _ in ()).throw(AssertionError("clock read")))
    with recorder.phase_span(None, "x") as info:
        info["a"] = 1
    old = tmp_path / "old"
    old.mkdir()
    import gzip
    with gzip.open(old / "timeline_s0_0.jsonl.gz", "wt") as f:          # a header from before session 11
        f.write(json.dumps({"rank": "s0/0", "gid": 0, "host": "h", "device": "cpu", "cols": list(recorder.COLS), "events": 0}) + "\n")
    assert timeline.load(old)["ranks"][0]["phases"] == []


def test_phases_give_setup_requests_inference_and_teardown_on_one_clock():
    a = [E("compute", 100, 180, tokens=4, step=0), E("compute", 180, 250, tokens=1, step=1)]
    cph = [{"name": "connect", "t0": 0, "t1": 10, "info": {}}, {"name": "clock_sync", "t0": 40, "t1": 45, "info": {"which": "start"}},
           {"name": "teardown", "t0": 300, "t1": 320, "info": {}}]
    bph = [{"name": "load", "t0": 12, "t1": 38, "info": {}}]
    run = mk(("a", 0, "ha", "cpu", a, cph), ("b", 1, "hb", "cpu", [], bph))
    ph = timeline.phases(run, [REQ(1, 100, 250)])
    assert ph["recorded"] and [(s["name"], s["rank"]) for s in ph["spans"]] == [("connect", "a"), ("load", "b"), ("clock_sync", "a"), ("teardown", "a")]
    assert ph["spans"][2]["which"] == "start" and ph["spans"][1]["ms"] == 26 / 1e6
    assert ph["setup"] == {"start_ns": 0, "end_ns": 100, "ms": 100 / 1e6}
    assert ph["inference"] == {"start_ns": 100, "end_ns": 250, "ms": 150 / 1e6} and ph["teardown"]["start_ns"] == 300
    assert ph["run"] == {"start_ns": 0, "end_ns": 320, "ms": 320 / 1e6}
    assert ph["post"] == {"start_ns": 250, "end_ns": 300, "ms": 50 / 1e6}          # from the last token to the teardown: labelled, not a gap
    assert sum(ph[k]["ms"] for k in ("setup", "inference", "post", "teardown")) == pytest.approx(ph["run"]["ms"])
    late = cph[:2] + [{"name": "results", "t0": 252, "t1": 270, "info": {}}, {"name": "clock_sync", "t0": 270, "t1": 280, "info": {"which": "end"}}]
    cut = timeline.phases(mk(("a", 0, "ha", "cpu", a, late)), [REQ(1, 100, 250)])       # a run that died before the teardown
    assert cut["teardown"] is None and cut["post"] == {"start_ns": 250, "end_ns": 280, "ms": 30 / 1e6}
    r = ph["requests"][0]
    assert r["prefill"] == {"start_ns": 100, "end_ns": 180, "ms": 80 / 1e6} and r["decode"]["end_ns"] == 250
    assert ph["setup"]["end_ns"] <= ph["inference"]["start_ns"] and ph["teardown"]["start_ns"] >= ph["inference"]["end_ns"]
    old = timeline.phases(mk(("a", 0, "ha", "cpu", a)), [REQ(1, 100, 250)])
    assert not old["recorded"] and old["setup"] is None and old["teardown"] is None and old["post"] is None and old["inference"]["ms"] == 150 / 1e6
    # a warm-up request is inside setup: setup ends where the inference window starts
    w = [E("compute", 50, 70, tokens=4, step=0, req=1), E("compute", 70, 90, tokens=1, step=1, req=1)]
    shifted = [dict(e, req=2, step=e["step"] + 2) for e in a]
    wph = cph + [{"name": "warmup", "t0": 50, "t1": 90, "info": {"n": 1}}, {"name": "ship", "t0": 20, "t1": 30, "info": {"to": "b", "rank": "b", "host": "hb"}}]
    ph = timeline.phases(mk(("a", 0, "ha", "cpu", w + shifted, wph), ("b", 1, "hb", "cpu", [], bph)), [REQ(1, 50, 90, warmup=True), REQ(2, 100, 250)])
    assert ph["setup"] == {"start_ns": 0, "end_ns": 100, "ms": 100 / 1e6} and ph["inference"]["start_ns"] == 100
    assert ph["requests"][0]["warmup"] and ph["requests"][0]["decode"]["end_ns"] <= ph["setup"]["end_ns"]
    ship = next(s for s in ph["spans"] if s["name"] == "ship")
    assert (ship["rank"], ship["host"], ship["to"]) == ("a", "ha", "b"), "a span belongs to the process that recorded it"


# ---- M3: probe helpers (the engine side is in test_session11_measure.py) -------------------------------------------------------
def test_probe_summaries():
    assert probe.summarize_rtts([5, 1, 9, 3]) == {"rtt_min_ns": 1, "rtt_median_ns": 5, "rounds": 4}
    pr = {"links": [{"a": "s0/0", "b": "s0/1", "ch": "c", "rtt_min_ns": 9, "rtt_median_ns": 10, "out": {"mb_per_s": 1.0}, "back": {"mb_per_s": 2.0}},
                    {"a": "s0/0", "b": "s0/1", "ch": "g", "rtt_min_ns": 7, "rtt_median_ns": 8, "out": {"mb_per_s": 30.0}, "back": {"mb_per_s": 40.0}},
                    {"a": "s0/0", "b": "s1/0", "ch": "c", "rtt_min_ns": 5, "rtt_median_ns": 6, "out": {"mb_per_s": 50.0}, "back": {"mb_per_s": 60.0}}], "mib": 8}
    d = probe.directed(pr)
    assert d["s0/0 -> s0/1"] == {"mb_per_s": 30.0, "rtt_min_ns": 7, "rtt_median_ns": 8, "ch": "g"}       # the data link, not the control link
    assert d["s0/1 -> s0/0"]["mb_per_s"] == 40.0 and d["s1/0 -> s0/0"]["mb_per_s"] == 60.0 and probe.directed(None) == {}
    assert runconfig.probe_summary(pr) == {"links": 3, "mib": 8, "mb_per_s_min": 1.0, "mb_per_s_max": 60.0, "rtt_min_ns_max": 9}
    assert runconfig.probe_summary(None) is None


# ---- M4, M5: workload file, config block, the guard ------------------------------------------------------------------------------
def P(name, stage, host, device="cuda", layers=(0, 2), group_size=1, group_rank=0, head=None, embed=None):
    return {"name": name, "stage": stage, "stage_name": f"s{stage}", "host": host, "device": device, "layers": list(layers),
            "group_size": group_size, "group_rank": group_rank, "head_rows": head, "embed_rows": embed}


def TP2(q=8, m=100):
    """A TP group of two; q of the 12 heads and m of the 150 MLP rows are on the first rank."""
    return [dict(P("a", 0, "ha", "cpu", group_size=2), q0=0, q1=q, m0=0, m1=m),
            dict(P("b", 0, "hb", "cpu", group_size=2, group_rank=1), q0=q, q1=12, m0=m, m1=150)]


def test_split_kind_names_the_five_splits():
    k = runconfig.split_kind
    assert k([P("a", 0, "m5")]) == "single" and k([]) == "unknown"
    assert k([P("a", 0, "m5"), P("b", 1, "gtx"), P("c", 2, "air")]) == "pp"
    assert k([P("a", 0, "gtx"), P("b", 1, "gtx"), P("c", 2, "pc")]) == "pp"                      # two neighbours on one device are still a pipeline
    assert k([P("a", 0, "gtx"), P("b", 1, "pc"), P("c", 2, "gtx"), P("d", 3, "pc")]) == "pp_interleaved"
    assert k([P("a", 0, "gtx", group_size=2), P("b", 0, "pc", group_size=2, group_rank=1)]) == "tp"
    assert k([P("a", 0, "gtx", group_size=2), P("b", 0, "pc", group_size=2, group_rank=1), P("c", 1, "air")]) == "hybrid"
    assert set(runconfig.SPLIT_WORDS) >= {"single", "pp", "pp_interleaved", "tp", "hybrid"}


JOB = [{"id": "p1", "kind": "long", "prompt": "Tell me about rivers.", "n": 3, "ignore_eos": True}]


def rec_of(run_id="A_r1", **over):
    rec = {"run_id": run_id, "date": "2026-12-02T10:00:00+0200", "outcome": "completed", "workload": {"id": runconfig.workload_id(JOB)},
           "model": {"key": "~/m/M.gguf", "sha256": {"M.gguf": "ab" * 32}},
           "planned": [P("a", 0, "ha", "cpu", embed=[0, 10]), P("b", 1, "hb", "cpu", (2, 4), head=[0, 10])],
           "args": {"subset": 8, "tokens": 32, "long": 3, "fixed": 96, "ship_weights": True, "network": "wifi"},
           "overlap": {"slots": 1, "prefill_chunk": 0, "tp_interleave": 1, "async_send": False},
           "shipping": {"ship_s": 1.5, "ranks": {"b": {"shipped_bytes": 0, "ship_s": 0.1}}}, "git": {"sha": "0123456789abcdef"},
           "reduce_dtype": "float32", "load_s": 3.0, "ranks": [{"name": "a", "load_s": 1.0}, {"name": "b", "load_s": 2.0}],
           "requests": [REQ(1, 0, 250, first=110)], "throughput": {"tokens_per_s": 10.0, "wall_s": 2.5},
           "prompts": [{"id": "p1", "kind": "long", "prompt_n": 4, "tokens": [1, 2, 3], "ms_per_step": 50.0}],
           "frames": {"bytes_per_step": 80.0}, "clock": {"a": {"host": "ha", "start": {"offset_mono_ns": 0, "rtt_ns": 0, "rounds": 0}},
                                                         "b": {"host": "hb", "start": {"offset_mono_ns": 0, "rtt_ns": 8, "rounds": 16, "at_mono_ns": 0},
                                                               "end": {"offset_mono_ns": 0, "rtt_ns": 6, "rounds": 16, "at_mono_ns": 5000},
                                                               "drift": {"ppm": 0.0}}}}
    rec.update(over)
    return rec


def test_config_block_says_what_the_run_is():
    c = runconfig.config_of(rec_of())
    assert c["model"] == {"key": "~/m/M.gguf", "sha256": "ab" * 32} and c["split"] == "pp" and c["network"] == "wifi" and c["git"].startswith("0123")
    assert [(s["rank"], s["host"], s["device"], s["layers"], s["head"], s["embed"]) for s in c["stages"]] == \
        [("a", "ha", "cpu", [0, 2], False, True), ("b", "hb", "cpu", [2, 4], True, False)]
    assert c["options"] == {"slots": 1, "prefill_chunk": 0, "tp_interleave": 1, "async_send": False} and c["warmup"] == 0
    assert c["workload"]["id"] == runconfig.workload_id(JOB) and c["workload"]["source"] == "record" and c["cache"] == "warm"
    assert c["link_probe"] is None and c["probe_mib"] is None
    assert [(s["head_rows"], s["embed_rows"]) for s in c["stages"]] == [(None, [0, 10]), ([0, 10], None)]
    cold = lambda sent: rec_of(args=dict(rec_of()["args"], cold_cache=True), shipping={"ranks": {"b": {"shipped_bytes": sent, "manifest_bytes": 7}}})
    assert runconfig.config_of(cold(7))["cache"] == "cold"
    assert runconfig.config_of(cold(5))["cache"] == "cold asked, not all sent"         # the flag alone does not make a run cold
    sent = rec_of(shipping={"ranks": {"b": {"shipped_bytes": 5}}})
    assert runconfig.config_of(sent)["cache"] == "partly or fully sent"
    assert runconfig.config_of(rec_of(args={"subset": 8, "ship_weights": False}))["cache"] == "not shipped"
    wl = rec_of(workload={"id": "ab" * 32, "sha256": "cd" * 32, "name": "w1", "file": "w.json", "prompts": 11}, warmup={"n": 2})
    assert runconfig.config_of(wl)["workload"] == {"id": "ab" * 32, "name": "w1", "file": "w.json", "file_sha256": "cd" * 32, "prompts": 11,
                                                   "source": "record"} and runconfig.config_of(wl)["warmup"] == 2
    probed = rec_of(link_probe={"mib": 8, "links": []}, args=dict(rec_of()["args"], link_probe=True, link_probe_mib=8, warmup=1))
    assert runconfig.config_of(probed)["probe_mib"] == 8 and runconfig.config_of(probed)["warmup"] == 1
    stored = {"split": "tp", "stages": []}
    assert runconfig.config_of(rec_of(config=stored))["split"] == "pp"                  # derived from the record, whatever block it stores
    assert runconfig.config_of({"config": stored}) is stored                            # only a record with no planned ranks keeps its block
    assert c["dtype"] == {"reduce": "float32", "activation": "bfloat16"} and c["stages"][0]["heads"] is None
    tp = runconfig.config_of(rec_of(planned=TP2(), args=dict(rec_of()["args"], dtype="float32"), git={"sha": "0123", "dirty": True},
                                    preflight={"hosts": {"ha": {"engine_sha256": "ee" * 32}, "hb": {"engine_sha256": "ee" * 32}}}))
    assert [(s["heads"], s["mlp_rows"]) for s in tp["stages"]] == [([0, 8], [0, 100]), ([8, 12], [100, 150])]
    assert tp["dtype"]["activation"] == "float32" and tp["git_dirty"] is True and tp["engine_sha256"] == ["ee" * 32]


def test_the_guard_names_what_differs_and_ignores_what_may_differ():
    base = runconfig.config_of(rec_of())
    same = runconfig.config_of(rec_of(run_id="A_r2", git={"sha": "ffff"}, args=dict(rec_of()["args"], network="wired"), date="x"))
    assert runconfig.guard_diff(base, same) == []
    d = lambda **over: runconfig.guard_diff(base, runconfig.config_of(rec_of(**over)))
    assert d(model={"key": "~/m/M.gguf", "sha256": {"M.gguf": "ee" * 32}}) == ["model"]
    assert d(workload={"id": "ff" * 32}) == ["workload"]
    assert d(args=dict(rec_of()["args"], tokens=16)) == []                              # the arguments do not name the work, the prompts do
    layout = "hosts, devices, layers and shares"
    assert d(planned=[P("a", 0, "ha", "cpu", group_size=2), P("b", 0, "hb", "cpu", (0, 2), group_size=2, group_rank=1)]) == ["split", layout]
    assert d(planned=[P("a", 0, "ha", "cpu"), P("b", 1, "hc", "cpu", (2, 4))]) == [layout]
    assert d(planned=[P("a", 0, "ha", "cpu", (0, 3)), P("b", 1, "hb", "cpu", (3, 4))]) == [layout]
    tp = lambda **over: runconfig.config_of(rec_of(**dict({"planned": TP2()}, **over)))
    assert runconfig.guard_diff(tp(), tp(planned=TP2(q=6))) == [layout]                 # another share of the heads is another experiment
    assert runconfig.guard_diff(tp(), tp(planned=TP2(m=90))) == [layout] and runconfig.guard_diff(tp(), tp(run_id="x")) == []
    assert d(args=dict(rec_of()["args"], dtype="float32")) == ["dtypes"] and d(reduce_dtype="bfloat16") == ["dtypes"]
    assert d(overlap={"slots": 3, "prefill_chunk": 0, "tp_interleave": 1, "async_send": True}) == ["options"]
    assert d(shipping={"ranks": {"b": {"shipped_bytes": 5}}}) == ["cache"]
    # Codex finding 2: the output head rows and the embedding rows of every rank are part of the layout
    assert d(planned=[P("a", 0, "ha", "cpu", embed=[0, 10], head=[0, 4]), P("b", 1, "hb", "cpu", (2, 4), head=[4, 10])]) == [layout]
    assert d(planned=[P("a", 0, "ha", "cpu", embed=[0, 6]), P("b", 1, "hb", "cpu", (2, 4), head=[0, 10], embed=[6, 10])]) == [layout]
    # Codex finding 11: a run with a link probe or with warm-up requests is not a repeat of a run without
    before = "link probe and warm-up"
    assert d(link_probe={"mib": 8, "links": []}) == [before] and d(warmup={"n": 1}) == [before]
    probe8 = runconfig.config_of(rec_of(link_probe={"mib": 8, "links": []}))
    assert runconfig.guard_diff(probe8, runconfig.config_of(rec_of(link_probe={"mib": 64, "links": []}))) == [before]
    # Codex finding 17: "cuda" and "cuda:0" are one device
    gpu = lambda dev: runconfig.config_of(rec_of(planned=[P("a", 0, "ha", dev, embed=[0, 10]), P("b", 1, "hb", "cpu", (2, 4), head=[0, 10])]))
    assert runconfig.guard_diff(gpu("cuda"), gpu("cuda:0")) == [] and runconfig.guard_diff(gpu("cuda:0"), gpu("cuda:1")) == [layout]
    assert len(runconfig.GUARD_NAMES) == len(runconfig.guard_key(base))
    assert runconfig.options_words(base["options"]) == "overlap options off"
    assert "3 requests in flight" in runconfig.options_words({"slots": 3, "async_send": True})


def test_the_workload_is_named_by_what_was_executed(tmp_path):
    """Codex finding 1: a prompt list of the dashboard keeps the default --subset arguments, and a workload file with the
    prompts of --subset is the same work. The id is made of the prompts in order, the tokens asked and the EOS policy."""
    wid = runconfig.workload_id
    a = [{"id": "e1", "kind": "eval", "prompt": "2+2?", "n": 8, "ignore_eos": False, "cap": 8, "category": "arith", "expected": "4"},
         {"id": "l1", "kind": "long", "prompt": "Tell.", "n": 16, "ignore_eos": True}]
    relabelled = [{"id": "x", "kind": "long", "prompt": "2+2?", "n": 8}, {"id": "y", "kind": "long", "prompt": "Tell.", "n": 16, "ignore_eos": True}]
    assert wid(a) == wid(relabelled) and len(wid(a)) == 64                              # ids, kinds and grading fields are labels
    assert wid(a) != wid(a[::-1]) and wid(a) != wid(a[:1])                              # the order and the number of prompts are the work
    for change in ({"prompt": "2+3?"}, {"n": 9}, {"ignore_eos": True}):
        assert wid([dict(a[0], **change), a[1]]) != wid(a)
    assert wid([{"ids": [1, 2, 3], "n": 4}]) != wid([{"ids": [1, 2, 4], "n": 4}]) != wid([{"prompt": "[1,2,4]", "n": 4}])
    # one record, three sources of the id: stored by the operator, the job file of the folder, the record alone
    args = {"subset": 8, "tokens": 32, "long": 3, "fixed": 96, "ship_weights": True}
    old = rec_of(args=args)
    old.pop("workload")
    one, nine = {"prompts": a[:1]}, {"prompts": a}
    c1, c9 = runconfig.config_of(old, one), runconfig.config_of(old, nine)
    assert c1["workload"]["id"] == wid(a[:1]) and c1["workload"]["source"] == "job file" and c1["workload"]["name"] == "1 prompt, 8 tokens asked"
    assert runconfig.guard_diff(c1, c9) == ["workload"], "the same arguments, another prompt list: another experiment"
    stored = runconfig.config_of(rec_of(args=args, workload={"id": wid(a)}), one)
    assert stored["workload"]["id"] == wid(a) and stored["workload"]["source"] == "record"      # the stored id wins over the job file
    alone = runconfig.config_of(old)
    assert alone["workload"]["source"] == runconfig.WORKLOAD_UNKNOWN and alone["workload"]["id"] == "not established:A_r1:2026-12-02T10:00:00+0200"
    assert runconfig.guard_diff(alone, c1) == ["workload"]                              # an id that is not established equals no full one
    # Codex recheck 1: two older records with the same labels and lengths are not known to be one workload
    assert runconfig.guard_diff(alone, runconfig.config_of(dict(old, run_id="A_r2"))) == ["workload"]
    assert runconfig.guard_diff(alone, runconfig.config_of(dict(old))) == []
    filed = lambda rid, sha: runconfig.config_of(dict(old, run_id=rid, workload={"file": "w.json", "sha256": sha}))
    assert filed("A_r1", "aa" * 32)["workload"]["source"] == "workload file hash" and filed("A_r1", "aa" * 32)["workload"]["id"] == "file:" + "aa" * 32
    assert runconfig.guard_diff(filed("A_r1", "aa" * 32), filed("A_r2", "aa" * 32)) == []            # one file, by its bytes
    assert runconfig.guard_diff(filed("A_r1", "aa" * 32), filed("A_r2", "bb" * 32)) == ["workload"]  # same labels and lengths, another file
    d = tmp_path / "R"
    d.mkdir()
    (d / "record.json").write_text(json.dumps(old))
    assert runconfig.load_run(d)[1]["workload"]["source"] == runconfig.WORKLOAD_UNKNOWN
    (d / "job.json").write_text(json.dumps(nine))
    assert runconfig.load_run(d)[1]["workload"]["id"] == wid(a)
    (d / "job.json").write_text("not json")
    assert runconfig.load_run(d)[1]["workload"]["id"].startswith("not established:")


def test_workload_file_is_checked_and_named_by_its_hash(tmp_path):
    good = {"schema": runconfig.WORKLOAD_SCHEMA, "name": "t", "prompts": [
        {"id": "e1", "kind": "eval", "prompt": "2+2?", "n": 8, "category": "arith", "expected": "4"},
        {"id": "l1", "kind": "long", "prompt": "Tell.", "n": 16, "ignore_eos": True}], "warmup": {"prompt": "Hi.", "n": 4}}
    f = tmp_path / "w.json"
    f.write_text(json.dumps(good))
    w = runconfig.load_workload(f)
    assert w["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest() and w["name"] == "t" and w["warmup"] == {"prompt": "Hi.", "n": 4}
    assert w["prompts"][0] == {"id": "e1", "kind": "eval", "prompt": "2+2?", "n": 8, "ignore_eos": False, "cap": 8, "category": "arith", "expected": "4"}
    assert w["prompts"][1] == {"id": "l1", "kind": "long", "prompt": "Tell.", "n": 16, "ignore_eos": True}
    assert runconfig.warmup_requests(2, w["warmup"]) == [{"id": "warmup_1", "kind": "warmup", "prompt": "Hi.", "n": 4, "ignore_eos": True},
                                                         {"id": "warmup_2", "kind": "warmup", "prompt": "Hi.", "n": 4, "ignore_eos": True}]
    assert runconfig.warmup_requests(1)[0]["prompt"] == runconfig.DEFAULT_WARMUP["prompt"]
    for bad, msg in ((dict(good, schema="x"), "schema"), (dict(good, prompts=[]), "no prompts"),
                     (dict(good, prompts=good["prompts"] + [good["prompts"][1]]), "its own id"),
                     (dict(good, prompts=[{"id": "e", "kind": "eval", "prompt": "x", "n": 4}]), "category and expected"),
                     (dict(good, prompts=[{"id": "e", "kind": "long", "prompt": "x", "n": 0}]), "n of at least 1"),
                     (dict(good, warmup={"prompt": "x", "n": 0}), "warmup"), (dict(good, warmup=[1]), "warmup"), ([1, 2], "schema")):
        f.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match=msg):
            runconfig.load_workload(f)


def test_workload_w1_is_the_l3_set_of_session_10_part_3():
    w = runconfig.load_workload(ROOT / "experiments" / "session11_measure" / "workload_w1.json")
    assert [(q["kind"], q["n"]) for q in w["prompts"]] == [("eval", 32)] * 8 + [("long", 96)] * 3
    ev = [json.loads(l) for l in (ROOT / "nocturne/bench/prompts/eval_set.jsonl").read_text().splitlines() if l.strip()][:8]
    lo = [r for r in (json.loads(l) for l in (ROOT / "nocturne/bench/prompts/eval_long.jsonl").read_text().splitlines() if l.strip()) if "id" in r][:3]
    assert [q["id"] for q in w["prompts"]] == [r["id"] for r in ev + lo] and [q["prompt"] for q in w["prompts"]] == [r["prompt"] for r in ev + lo]
    assert all(q["ignore_eos"] for q in w["prompts"][8:]) and not any(q["ignore_eos"] for q in w["prompts"][:8])
    assert w["warmup"]["n"] >= 1


# ---- palette: a color means one thing --------------------------------------------------------------------------------------------
def test_the_code_needs_no_python_3_12_syntax():
    """Review 2, finding 1. The project says Python 3.11. An f-string that reuses its own quote inside a replacement
    field, or holds a backslash there, parses only from 3.12. The check needs the 3.12 tokenizer."""
    import tokenize
    if not hasattr(tokenize, "FSTRING_START"):
        pytest.skip("needs the tokenizer of Python 3.12")
    bad = []
    root = Path(__file__).resolve().parents[2]
    for p in sorted(x for d in ("nocturne", "experiments/session11_measure") for x in (root / d).rglob("*.py")):
        stack = []
        with p.open("rb") as f:
            for tok in tokenize.tokenize(f.readline):
                if tok.type == tokenize.FSTRING_START:
                    q = tok.string.lstrip("rRbBfFuU")
                    if stack and q[0] == stack[-1]:
                        bad.append(f"{p.name}:{tok.start[0]}")
                    stack.append(q[0])
                elif tok.type == tokenize.FSTRING_END:
                    stack.pop()
                elif stack and tok.type == tokenize.STRING and (tok.string.lstrip("rRbBfFuU")[0] == stack[-1] or "\\" in tok.string):
                    bad.append(f"{p.name}:{tok.start[0]}")
    assert bad == []


def test_palette_has_one_color_per_state_and_no_color_with_two_meanings():
    assert palette.STATE_ORDER == timeline.STATES and set(palette.STATE_COLOR) == set(timeline.STATES) == set(palette.STATE_HATCH)
    assert tuple(palette.GROUP_ORDER) == tuple(timeline.GROUPS)
    for g, states in timeline.GROUPS.items():
        assert palette.GROUP_COLOR[g] in {palette.STATE_COLOR[s] for s in states}       # a group wears the color of one of its states
    colors = list(palette.STATE_COLOR.values()) + list(palette.PHASE_COLOR.values())
    assert len(set(colors)) == len(colors) and set(palette.PHASE_COLOR) == set(palette.PHASE_LABEL) >= {"setup", "post", "teardown"}
    # Codex finding 7: the state says that nothing was on its way yet, not what the sender did
    assert palette.STATE_LABEL["peer_wait"] == "wait, peer has not started to send" and "comput" not in palette.STATE_LABEL["peer_wait"]
    css = palette.css_vars()
    assert all(f"--state-{s.replace('_', '-')}: {c};" in css for s, c in palette.STATE_COLOR.items())


# ---- M6, M7: a run folder, its card, the report ----------------------------------------------------------------------------------
def write_run(d, run_id="A_r1", tok=10.0, scale=1.0, phases=True, **over):
    """A recorded run of two stages on two machines: the pipeline bubble of pp_bubble(), stretched by `scale`, with one
    prefill step and one decode step, written the way the engine writes it."""
    d = Path(d) / run_id
    T = lambda t: int(round(1000 + t * scale))
    tup = lambda kind, t0, t1, step, peer=None, nb=0, tokens=1: (kind, T(t0), T(t1), step, 1, peer, nb, tokens, 0, "p" if peer else None)
    a = recorder.Recorder("a", 0, "ha", "cpu")
    a.ev = [tup("compute", 0, 100, 0, tokens=4), tup("send", 100, 110, 0, "b", 64, 4), tup("recv_wait", 110, 250, 0, "b", 16, 4),
            tup("compute", 250, 300, 1), tup("send", 300, 304, 1, "b", 64), tup("recv_wait", 304, 400, 1, "b", 16)]
    b = recorder.Recorder("b", 1, "hb", "cpu")
    b.ev = [tup("recv_wait", 0, 130, 0, "a", 64, 4), tup("compute", 130, 230, 0, tokens=4), tup("send", 230, 240, 0, "a", 16, 4),
            tup("recv_wait", 240, 320, 1, "a", 64), tup("compute", 320, 380, 1), tup("send", 380, 390, 1, "a", 16)]
    if phases:
        a.phase("connect", 0, 400)
        a.phase("ship", 400, 900, to="b", bytes=0, slices=3, cached=True)
        a.phase("teardown", T(400) + 10, T(400) + 60)
        b.phase("load", 500, 800)
    a.write(d)
    b.write(d)
    rec = rec_of(run_id, requests=[REQ(1, T(0), T(400), first=T(250))], throughput={"tokens_per_s": tok, "wall_s": 0.4 * scale}, **over)
    (d / "record.json").write_text(json.dumps(rec))
    return d


def test_card_data_of_a_run_folder(tmp_path):
    d = write_run(tmp_path)
    data = card.collect(d)
    assert data["has_timeline"] and data["partition"]["exact"] and data["config"]["split"] == "pp"
    assert card.title_of(data) == "PP: pipeline, one stage after another  |  hosts: ha, hb  |  overlap options off"
    w = data["partition"]["per_device"]
    assert w["ha cpu"]["window"]["ns"] == {"compute": 150, "transfer": 14, "net_wait": 40, "peer_wait": 196, "idle": 0}
    assert w["hb cpu"]["window"]["window_ns"] == 400 and "intervals" not in w["ha cpu"] and set(data["draw"]["intervals"]) == {"ha cpu", "hb cpu"}
    links = {l["link"]: l for l in data["links"]}
    assert links["a -> b"]["bytes"] == 128 and links["a -> b"]["frames"] == 2 and links["b -> a"]["bytes"] == 32
    assert links["a -> b"]["in_flight_ms"] == pytest.approx((30 + 20) / 1e6) and links["a -> b"]["probe_mb_per_s"] is None and links["a -> b"]["matched"]
    cl = {r["rank"]: r for r in data["clocks"]}
    assert cl["b"]["bound_ms"] == pytest.approx(4 / 1e6) and cl["a"]["bound_ms"] == 0
    z = data["zoom"]
    assert (z["prefill"]["t0"], z["prefill"]["t1"], z["prefill"]["prompt_n"]) == (1000, 1250, 4) and z["decode"]["steps"] == 1
    ph = data["phases"]
    assert ph["recorded"] and ph["setup"]["end_ns"] == 1000 and ph["teardown"]["ms"] == 50 / 1e6
    assert [s["name"] for s in ph["spans"]] == ["connect", "ship", "load", "teardown"] and ph["spans"][1]["cached"] is True
    assert len(data["draw"]["flights"]) == 4 and data["stored_busy_share"] == {}
    json.dumps({k: v for k, v in data.items() if k != "draw"})          # the card's data is plain data


def test_links_table_counts_the_counted_requests_only():
    flights = {"a -> b": {"from": "a", "to": "b", "frames": [[0, 10, 100, 1, 0], [20, 30, 50, 2, 0], [25, 45, 50, 2, 0]],
                          "sends": [[0, 100, 1], [20, 50, 2], [25, 50, 2]]}}
    pr = {"links": [{"a": "a", "b": "b", "ch": "p", "rtt_min_ns": 2_000_000, "rtt_median_ns": 3_000_000, "out": {"mb_per_s": 40.0}, "back": {"mb_per_s": 30.0}}]}
    row = card.link_table(flights, {1}, pr, [])[0]
    assert (row["bytes"], row["frames"], row["in_flight_ms"]) == (100, 2, 25 / 1e6)                 # the union of the two intervals, not their sum
    assert row["in_flight_ms_mean"] == 15 / 1e6 and row["mb_per_s_in_flight"] == pytest.approx(100 / 1e6 / (25 / 1e9))
    assert row["probe_mb_per_s"] == 40.0 and row["probe_rtt_min_ms"] == 2.0 and row["matched"]
    bad = card.link_table(flights, set(), None, ["a -> b"])[0]
    assert bad["bytes"] == 200 and bad["in_flight_ms"] is None and bad["mb_per_s_in_flight"] is None and not bad["matched"]


def test_a_link_with_a_missing_receive_keeps_the_bytes_its_sender_recorded(tmp_path):
    """Codex finding 13: frames are matched send by receive, so a lost receive used to erase the sent bytes from the table."""
    a = [E("compute", 0, 10), E("send", 10, 12, "b", 64, ch="p"), E("compute", 12, 20), E("send", 20, 22, "b", 64, ch="p")]
    b = [E("recv_wait", 0, 14, "a", 64, ch="p")]                                   # the second receive was never recorded
    run = mk(("a", 0, "ha", "cpu", a), ("b", 1, "hb", "cpu", b))
    fl = timeline.in_flight(run)
    assert len(fl["a -> b"]["frames"]) == 1 and fl["a -> b"]["sends"] == [[10, 64, 1], [20, 64, 1]]
    row = card.link_table(fl, set(), None, timeline.mark_waits(run))[0]
    assert (row["bytes"], row["frames"], row["matched"], row["in_flight_ms"], row["mb_per_s_in_flight"]) == (128, 2, False, None, None)
    gone = mk(("a", 0, "ha", "cpu", a))                                             # the receiver's file is missing altogether
    row = card.link_table(timeline.in_flight(gone), set(), None, timeline.mark_waits(gone))[0]
    assert (row["bytes"], row["frames"], row["matched"]) == (128, 2, False)
    d = write_run(tmp_path, "U_r1")
    b = recorder.Recorder("b", 1, "hb", "cpu")
    b.ev = [("recv_wait", 1000, 1130, 0, 1, "a", 64, 4, 0, "p"), ("compute", 1130, 1230, 0, 1, None, 0, 4, 0, None), ("send", 1230, 1240, 0, 1, "a", 16, 4, 0, "p")]
    b.write(d)
    m = report.run_metrics(card.collect(d))
    assert m["bytes_run.a -> b"] == 128 and "mb_per_s_in_flight.a -> b" not in m       # the bytes stay, the timing is not known


def test_card_of_a_run_from_before_session_11_says_not_recorded(tmp_path):
    pytest.importorskip("matplotlib")
    old = rec_of("OLD_r1")
    for k in ("shipping", "throughput", "git"):
        old.pop(k)
    d = write_run(tmp_path, "OLD_r1", phases=False)
    (d / "record.json").write_text(json.dumps(dict(old, requests=[REQ(1, 1000, 1400, first=1250)])))
    out = tmp_path / "rebuilt"
    res = card.build(d, out)
    assert res["exact"] and sorted(p.name for p in out.iterdir()) == sorted(card.FILES)
    assert not (d / "run_card.html").exists(), "a card with --out leaves the run folder alone"
    page = (out / "run_card.html").read_text()
    assert "Setup and teardown spans: not recorded" in page and "PP: pipeline, one stage after another" in page
    assert page.count("data:image/png;base64,") == 4 and "http" not in page.split("<main>")[1]         # self contained
    assert card.main([str(d), "--out", str(out)]) == 0 and card.main([str(tmp_path / "nope"), "--out", str(out)]) == 1
    with pytest.raises(SystemExit):                                      # Codex finding 20: no place to write is an error, not the run folder
        card.main([str(d)])
    assert not (d / "run_card.html").exists()
    assert card.main([str(d), "--in-place"]) == 0 and (d / "run_card.html").exists()      # the operator's own way, said out loud
    bare = tmp_path / "bare"                                             # a record with no timeline files at all
    bare.mkdir()
    (bare / "record.json").write_text(json.dumps(rec_of("BARE")))
    assert card.build(bare, tmp_path / "bare_out")["has_timeline"] is False
    page = (tmp_path / "bare_out" / "run_card.html").read_text()
    assert "Device states: not recorded" in page
    # Codex finding 14: what the record itself holds is not lost with the timeline files
    data = card.collect(bare)
    assert data["phases"]["inference"] == {"start_ns": 0, "end_ns": 250, "ms": 250 / 1e6} and not data["phases"]["recorded"]
    assert {r["rank"]: r["bound_ms"] for r in data["clocks"]} == {"a": 0, "b": pytest.approx(4 / 1e6)}
    assert card.record_bounds({"x": {}, "y": {"start": {"rounds": 0, "rtt_ns": 0}}}) == {"x": None, "y": 0}      # no measurement, and the coordinator's own clock
    m = report.run_metrics(data)
    assert m["inference_s"] == pytest.approx(250 / 1e9) and m["clock_bound_ms"] == pytest.approx(4 / 1e6) and "util.window.ha cpu" not in m
    assert "prefill_ms_per_prompt_token" not in m, "request stamps start at the slot, step spans at the first step: not one metric"


def test_card_figures_draw_every_device_with_the_palette(tmp_path):
    pytest.importorskip("matplotlib")
    from matplotlib.colors import to_hex
    data = card.collect(write_run(tmp_path))
    plt = card._plt()
    fig, ax = plt.subplots()
    card.draw_device_rows(ax, data["draw"]["intervals"], {}, 1000, 1400, data["draw"]["flights"])
    used = {to_hex(c.get_facecolor()[0]) for c in ax.collections}
    assert used == set(palette.STATE_COLOR.values())                  # each of the five states has its own color, on both rows
    assert [t.get_text() for t in ax.get_yticklabels()] == ["ha cpu", "hb cpu"] and list(ax.get_yticks()) == [1, 0]    # the first stage on top
    assert ax.get_xlim() == (0.0, 400 / 1e6)
    plt.close(fig)
    fig = card.fig_run(data)                                          # Codex finding 18: a span after the last token is not setup
    faces = {to_hex(c.get_facecolor()[0]) for c in fig.axes[0].collections}
    assert palette.PHASE_COLOR["teardown"] in faces and palette.PHASE_COLOR["setup"] in faces and palette.PHASE_COLOR["post"] not in faces
    plt.close(fig)
    late = dict(data, phases=dict(data["phases"], spans=data["phases"]["spans"] + [
        {"name": "clock_sync", "rank": "a", "host": "ha", "start_ns": 1402, "end_ns": 1408, "ms": 6 / 1e6, "which": "end"}]))
    fig = card.fig_run(late)
    assert palette.PHASE_COLOR["post"] in {to_hex(c.get_facecolor()[0]) for c in fig.axes[0].collections}
    plt.close(fig)
    for f in (card.fig_run(data), card.fig_zoom(data, "prefill"), card.fig_zoom(data, "decode"), card.fig_states(data)):
        for ax in f.axes:
            if ax.axison:
                assert ax.get_xlabel(), "every axis has a title with its unit"
        plt.close(f)
    assert all(a.get_xlim() == f.axes[0].get_xlim() for f in [card.fig_states(data)] for a in f.axes)


def make_configs(tmp_path):
    for i, tok in enumerate((10.0, 12.0, 11.0)):
        write_run(tmp_path, f"A_r{i + 1}", tok=tok, scale=1.0 + 0.01 * i)
    for i, tok in enumerate((14.0, 13.0, 15.0)):
        write_run(tmp_path, f"B_r{i + 1}", tok=tok, scale=0.8 + 0.01 * i,
                  overlap={"slots": 3, "prefill_chunk": 0, "tp_interleave": 1, "async_send": True})
    return [("A", sorted(str(p) for p in tmp_path.glob("A_r*"))), ("B", sorted(str(p) for p in tmp_path.glob("B_r*")))]


def test_report_statistics_and_the_change_rule(tmp_path):
    groups = make_configs(tmp_path)
    cfgs = [report.load_config(n, d) for n, d in groups]
    a = cfgs[0]["metrics"]["tokens_per_s"]
    assert (a["n"], a["mean"], a["min"], a["max"]) == (3, 11.0, 10.0, 12.0) and a["sd"] == pytest.approx(1.0)
    assert cfgs[0]["representative"] == "A_r3" and cfgs[1]["representative"] == "B_r1"           # the median tokens per second
    assert sum(r["data"] is not None for r in cfgs[0]["runs"]) == 1
    rep = report.compare(cfgs, "A")
    row = {(r["config"], r["metric"]): r for r in rep["rows"]}
    t = row[("B", "tokens_per_s")]
    assert t["verdict"] == "higher" and t["baseline_mean"] == 11.0 and t["delta"] == pytest.approx(3.0) and t["delta_percent"] == pytest.approx(300 / 11)
    assert row[("A", "tokens_per_s")]["verdict"] == "baseline" and row[("B", "bytes_per_decode_step")]["verdict"] == "no clear change"
    assert row[("B", "inference_s")]["verdict"] == "lower" and row[("B", "decode_ms_per_step")]["unit"] == "ms"
    util = row[("A", "util.window.ha cpu")]
    assert util["unit"] == "% of window" and util["mean"] == pytest.approx(37.5, abs=0.2)
    for st in timeline.STATES:
        assert ("A", f"state.decode.hb cpu.{st}") in row and ("A", f"state.prefill.hb cpu.{st}") in row
    assert row[("A", "bytes_run.a -> b")]["mean"] == 128 and row[("A", "bytes_run.total")]["mean"] == 160
    assert row[("A", "prefill_ms_per_prompt_token")]["n"] == 3 and row[("A", "clock_bound_ms")]["mean"] == pytest.approx(4 / 1e6)
    assert row[("A", "shipped_bytes")]["mean"] == 0 and row[("A", "ship_s")]["mean"] == 1.5 and row[("A", "load_s.b")]["mean"] == 2.0
    # the rule itself
    s = lambda lo, hi, n=3: {"n": n, "min": lo, "max": hi}
    assert report.verdict(s(5, 6), s(1, 4)) == "higher" and report.verdict(s(1, 2), s(3, 4)) == "lower"
    assert report.verdict(s(1, 4), s(4, 6)) == "no clear change" and report.verdict(s(1, 9), s(4, 6)) == "no clear change"
    assert report.verdict(s(4, 6), s(1, 4)) == "no clear change"                       # ranges that touch overlap
    assert report.verdict(s(9, 9, 1), s(1, 2)) == "not enough runs" and report.verdict(s(9, 9), s(1, 1, 1)) == "not enough runs"
    assert report.verdict(None, s(1, 2)) == "not recorded"
    with pytest.raises(report.ReportError, match="baseline Z"):
        report.compare(cfgs, "Z")


def test_report_refuses_to_average_runs_of_different_experiments(tmp_path):
    make_configs(tmp_path)
    write_run(tmp_path, "A_r4", workload={"id": "ff" * 32})
    with pytest.raises(report.ReportError, match="A_r4 and A_r1 differ in workload"):
        report.load_config("A", [str(p) for p in tmp_path.glob("A_r*")])
    with pytest.raises(report.ReportError, match="differ in options"):
        report.load_config("mix", [str(tmp_path / "A_r1"), str(tmp_path / "B_r1")])
    out = tmp_path / "out"
    assert report.main(["--config", f"A={tmp_path}/A_r*", "--out", str(out)]) == 2 and not out.exists()
    failed = write_run(tmp_path, "C_r1", outcome="rank_failed")
    done = write_run(tmp_path, "C_r2")
    c = report.load_config("C", [str(failed), str(done)])
    assert [r["run_id"] for r in c["runs"]] == ["C_r2"] and c["left_out"] == [{"run_id": "C_r1", "outcome": "rank_failed"}]
    with pytest.raises(report.ReportError, match="no completed run"):
        report.load_config("C", [str(failed)])
    with pytest.raises(report.ReportError, match="no run folder"):
        report.load_config("C", [])
    # Codex recheck 1: two records from before the workload id, with no job file, are not averaged
    old = {"file": None}
    for rid in ("D_r1", "D_r2"):
        write_run(tmp_path, rid, workload=old)
    with pytest.raises(report.ReportError, match="D_r2 and D_r1 differ in workload.*The record of an older run does not say which prompts"):
        report.load_config("D", [str(tmp_path / "D_r1"), str(tmp_path / "D_r2")])
    alone = report.load_config("D", [str(tmp_path / "D_r1")])
    assert len(alone["runs"]) == 1 and any("does not say which prompts were executed" in n for n in alone["notes"])     # review 3: said on the page
    assert not any("which prompts" in n for n in report.load_config("A", [str(tmp_path / "A_r1")])["notes"])
    assert runconfig.workload_words(alone["config"]["workload"]).endswith("(which prompts were executed is not recorded)")
    assert "stored by the run" in runconfig.workload_words(runconfig.config_of(rec_of())["workload"])
    # a run named only by the hash of its workload file equals no run named by its prompts, and the refusal says so
    write_run(tmp_path, "E_r1")
    write_run(tmp_path, "E_r2", workload={"file": "w.json", "sha256": "cd" * 32})
    with pytest.raises(report.ReportError, match="E_r2 and E_r1 differ in workload.*named only by the hash of its workload file"):
        report.load_config("E", [str(tmp_path / "E_r1"), str(tmp_path / "E_r2")])
    assert "sha256 of the workload file cdcdcdcd" in runconfig.workload_words(runconfig.load_run(tmp_path / "E_r2")[1]["workload"])


def test_a_named_config_with_no_completed_run_is_dropped_and_named(tmp_path, capsys):
    """Codex recheck 6: one named config whose runs all failed stopped the report of the others."""
    pytest.importorskip("matplotlib")
    groups = make_configs(tmp_path)
    failed = str(write_run(tmp_path, "C_r1", outcome="rank_failed"))
    out = tmp_path / "out"
    rep = report.build(groups + [("C", [failed])], out, baseline="A", left_out=[{"run_id": "Z_r1", "outcome": None}])
    assert sorted(rep["configs"]) == ["A", "B"] and (out / "compare.html").exists()
    assert rep["left_out"] == [{"run_id": "Z_r1", "outcome": None}, {"run_id": "C_r1", "outcome": "rank_failed", "config": "C"}]
    assert "Left out, not completed: Z_r1 (no outcome recorded), config C: C_r1 (rank_failed)." in (out / "compare.html").read_text()
    with pytest.raises(report.ReportError, match="the baseline: config C: no completed run"):
        report.build(groups + [("C", [failed])], tmp_path / "out2", baseline="C")
    with pytest.raises(report.ReportError, match=r"no config has a completed run: config C: C_r1 \(rank_failed\)"):
        report.build([("C", [failed])], tmp_path / "out3")
    assert not (tmp_path / "out2").exists() and not (tmp_path / "out3").exists()
    # review 3: the command names the dropped config too
    capsys.readouterr()
    assert report.main(["--config", f"A={tmp_path}/A_r*", "--config", f"C={tmp_path}/C_r*", "--out", str(tmp_path / "out4")]) == 0
    assert "C: no completed run, left out (config C: C_r1 (rank_failed))" in capsys.readouterr().out


# ---- part 1b: work per token, and the three groups when the wait split cannot be read ------------------------------------------
def wide_clock(rtt=40):
    """The clocks of rec_of() with a round trip of `rtt` ns to rank b: a clock bound of rtt / 2 on every wait of the pair."""
    c = json.loads(json.dumps(rec_of()["clock"]))
    c["b"]["start"]["rtt_ns"] = rtt
    return c


def write_single(d, run_id="S_r1", compute=300):
    """One machine, no split: one rank that computes `compute` ns of a window of 400 ns and makes three tokens."""
    d = Path(d) / run_id
    a = recorder.Recorder("a", 0, "ha", "cpu")
    a.ev = [("compute", 1000, 1000 + compute, 0, 1, None, 0, 4, 0, None)]
    a.write(d)
    rec = rec_of(run_id, planned=[P("a", 0, "ha", "cpu", (0, 4), head=[0, 10], embed=[0, 10])], requests=[REQ(1, 1000, 1400, first=1250)],
                 ranks=[{"name": "a", "load_s": 1.0}], shipping=None, clock={"a": rec_of()["clock"]["a"]})
    (d / "record.json").write_text(json.dumps(rec))
    return d


def test_work_per_token_of_a_run_with_a_known_answer(tmp_path):
    """1b item 2. write_run: a window of 400 ns, three counted tokens, compute 150 ns on ha and 160 ns on hb."""
    data = card.collect(write_run(tmp_path))
    w = data["work"]
    assert w["tokens"] == 3 and w["devices"] == 2
    assert w["compute_s_per_token"] == {"ha cpu": pytest.approx(150e-9 / 3), "hb cpu": pytest.approx(160e-9 / 3)}
    assert w["compute_s_per_token_sum"] == pytest.approx(310e-9 / 3) and w["device_s_per_token"] == pytest.approx(2 * 400e-9 / 3)
    assert w["useful_share"] == pytest.approx(310 / 800) == pytest.approx((150 / 400 + 160 / 400) / 2)        # the mean of the compute shares
    assert w["split_bound_ns"] == {"ha cpu": 4, "hb cpu": 4}                       # the bound of the pair a, b: 0 + 8 / 2
    m = report.run_metrics(data)
    assert m["compute_s_per_token.ha cpu"] == pytest.approx(5e-8) and m["compute_s_per_token.sum"] == pytest.approx(310e-9 / 3)
    assert m["device_s_per_token"] == pytest.approx(800e-9 / 3) and m["useful_share"] == pytest.approx(38.75) and m["split_bound_ms.hb cpu"] == 4e-6
    assert (report.unit_of("compute_s_per_token.sum"), report.unit_of("device_s_per_token"), report.unit_of("useful_share")) == ("s", "s", "% of device time")
    page = card.work_html(data)
    assert "work per token" in page and "Counted tokens: 3" in page and "38.8%" in page and "<b>all 2 devices</b>" in page
    # the record's own token count wins over the prompt list; no tokens or no device states: no numbers
    data["throughput"] = {"tokens": 6}
    assert card.work_per_token(data)["compute_s_per_token_sum"] == pytest.approx(310e-9 / 6)
    assert card.work_per_token(dict(data, throughput=None, prompts=[])) is None and card.work_per_token(dict(data, partition=None)) is None
    old = card.collect(write_run(tmp_path, "N_r1"))
    for f in (tmp_path / "N_r1").glob("timeline_*"):
        f.unlink()
    assert card.collect(tmp_path / "N_r1")["work"] is None and "compute_s_per_token.sum" not in report.run_metrics(card.collect(tmp_path / "N_r1"))
    assert old["work"] is not None


def test_efficiency_against_one_machine_needs_a_single_baseline(tmp_path):
    """1b item 2: one machine computes 300 ns for three tokens; the pair pays 2 x 400 ns of device time for three tokens."""
    groups = make_configs(tmp_path)
    for i in (1, 2):
        write_single(tmp_path, f"S_r{i}", compute=300 + 60 * (i - 1))                       # 300 and 360 ns: a mean of 330
    single = ("S", sorted(str(p) for p in tmp_path.glob("S_r*")))
    cfgs = [report.load_config(n, d) for n, d in [single] + groups]
    assert cfgs[0]["config"]["split"] == "single" and cfgs[0]["metrics"]["compute_s_per_token.sum"]["mean"] == pytest.approx(330e-9 / 3)
    rows = {(r["config"], r["metric"]): r for r in report.compare(cfgs, "S")["rows"]}
    a = rows[("A", "efficiency_vs_single")]
    dev_s = [r["metrics"]["device_s_per_token"] for r in cfgs[1]["runs"]]
    assert a["n"] == 3 and a["unit"] == "ratio" and a["max"] == pytest.approx(330e-9 / 3 / min(dev_s)) and a["min"] == pytest.approx(330e-9 / 3 / max(dev_s))
    assert dev_s[0] == pytest.approx(800e-9 / 3) and a["max"] == pytest.approx(330 / 800)
    s = rows[("S", "efficiency_vs_single")]
    assert s["verdict"] == "baseline" and s["min"] == pytest.approx(330 / 400) and s["max"] == pytest.approx(330 / 400)      # one device, one window
    cfgs = [report.load_config(n, d) for n, d in [single] + groups]
    assert not any(r["metric"] == "efficiency_vs_single" for r in report.compare(cfgs, "A")["rows"])          # the baseline is a pair: no such number
    assert not any(r["metric"] == "efficiency_vs_single" for r in report.compare(cfgs, None)["rows"])


def test_a_wait_split_that_cannot_be_read_gives_one_wait(tmp_path):
    """1b item 3: with more than 20 percent of the two waits within one clock bound of their split point, the two
    waits are one segment and the communication and idle groups are ranges. Compute and transfer stay."""
    assert timeline.SPLIT_LIMIT == 0.20
    assert timeline.split_reliable({"near_split_share_of_wait": 0.20}) and not timeline.split_reliable({"near_split_share_of_wait": 0.2001})
    assert timeline.split_reliable({"near_split_share_of_wait": None}) and timeline.split_reliable({})          # no wait, nothing to split
    good, bad = card.collect(write_run(tmp_path, "A_r1")), card.collect(write_run(tmp_path, "U_r1", clock=wide_clock(40)))
    ga, ba = good["partition"]["per_device"]["ha cpu"]["window"], bad["partition"]["per_device"]["ha cpu"]["window"]
    assert ga["near_split_share_of_wait"] == pytest.approx(16 / 236) and ba["near_split_share_of_wait"] == pytest.approx(80 / 236)
    assert ba["ns"] == ga["ns"] and timeline.split_reliable(ga) and not timeline.split_reliable(ba)             # the states are the same; only the reading differs
    assert timeline.pair_bound_ns(bad["partition"], "ha cpu") == 20 and timeline.pair_bound_ns(good["partition"], "hb cpu") == 4
    assert [(k, round(s * 400)) for k, s, _, _ in card.bar_segments(ga)] == [("compute", 150), ("transfer", 14), ("net_wait", 40), ("peer_wait", 196), ("idle", 0)]
    seg = card.bar_segments(ba)
    assert [(k, round(s * 400)) for k, s, _, _ in seg] == [("compute", 150), ("transfer", 14), ("wait", 236), ("idle", 0)]
    assert seg[2][2:] == (palette.WAIT_COLOR, palette.WAIT_HATCH) and seg[0][2] == palette.STATE_COLOR["compute"]
    assert palette.WAIT_COLOR not in list(palette.STATE_COLOR.values()) + list(palette.PHASE_COLOR.values())
    no_s = lambda r: {k: v for k, v in r.items() if k != "ns"}              # a row of the report before session 14: a mean of shares, no seconds
    assert card.totals_text(no_s(ga)) == ("compute 38%  transfer 4%  wait 59%  idle 0%", "wait: 10% data in flight, 49% peer has not started to send")
    assert card.totals_text(dict(no_s(ba), bound_ms=1.5)) == ("compute 38%  transfer 4%  wait 59%  idle 0%", "wait: network or peer, not separable (clock bound 1.50 ms)")
    big = dict(ga, ns={k: v * 1e8 for k, v in ga["ns"].items()})            # session 14: seconds first, the share in brackets
    assert card.totals_text(big) == ("compute 15.00 s (38%)  transfer 1.400 s (4%)  wait 23.60 s (59%)  idle 0.0000 s (0%)",
                                     "wait: 4.000 s (10%) data in flight, 19.60 s (49%) peer has not started to send")
    assert "comm." not in " ".join(card.totals_text(ga) + card.totals_text(ba))
    tiny = dict(ba, share=dict(ba["share"], net_wait=0.002, peer_wait=0.002))
    assert card.totals_text(tiny)[1] == "" and card.totals_text(dict(tiny, share=dict(tiny["share"], peer_wait=0.003)))[1].startswith("wait: network or peer")
    scale = lambda r: dict(r, ns={k: v * 1e8 for k, v in r["ns"].items()}, groups_ns={k: v * 1e8 for k, v in r["groups_ns"].items()})
    assert card.group_cells(scale(ga)) == ["5.400 s (13.5%)", "19.60 s (49.0%)", "split kept"]          # session 14: seconds first
    assert card.group_cells(scale(ba), 20) == ["1.400 s to 25.00 s (3.5 to 62.5%)", "0.0000 s to 23.60 s (0.0 to 59.0%)",
                                               "<b>not separable</b> at a clock bound of 0.00 ms"]
    assert "not separable" in card.partition_html(bad) and "not separable" not in card.partition_html(good) and "split kept" in card.partition_html(good)
    # the report: one run of three is enough to stop reading the split of the config
    for i in (2, 3):
        write_run(tmp_path, f"U_r{i}", tok=10.0 + i)
        write_run(tmp_path, f"A_r{i}", tok=10.0 + i)
    u, a = (report.load_config(n, sorted(str(p) for p in tmp_path.glob(f"{n}_r*"))) for n in ("U", "A"))
    near = u["metrics"]["near_split_share_of_wait.window.ha cpu"]
    assert near["max"] > 20 > near["mean"] and not report.split_reliable(u, "window", "ha cpu") and report.split_reliable(a, "window", "ha cpu")
    assert report.split_reliable(a, "window", "no such device")
    rows = {(r["config"], r["metric"]): r["split_reliable"] for r in report.compare([a, u], "A")["rows"]}
    for dev in ("ha cpu", "hb cpu"):
        for k in (f"group.window.{dev}.communication", f"group.window.{dev}.idle", f"state.window.{dev}.net_wait", f"state.window.{dev}.peer_wait"):
            assert (rows[("A", k)], rows[("U", k)]) == ("yes", "no"), k
        for k in (f"group.window.{dev}.compute", f"state.window.{dev}.compute", f"state.window.{dev}.transfer", f"state.window.{dev}.idle", f"util.window.{dev}"):
            assert rows[("U", k)] == "" == rows[("A", k)], k                       # compute and transfer do not depend on the split
    assert rows[("U", "tokens_per_s")] == "" and report.COLS[-1] == "split_reliable"
    assert report.group_range(a, "group.window.ha cpu.communication") is None and report.group_range(u, "group.window.ha cpu.compute") is None
    assert report.group_range(u, "group.window.ha cpu.communication").startswith("3.5 to 62.5 ") and report.group_range(u, "group.window.ha cpu.idle").startswith("0.0 to 59.0 ")
    ms = report.mean_states(u)["ha cpu"]["window"]
    assert ms["split_reliable"] is False and ms["bound_ms"] == pytest.approx(20e-6) and report.mean_states(a)["ha cpu"]["window"]["split_reliable"] is True
    pytest.importorskip("matplotlib")
    plt = card._plt()
    rgb = lambda c: tuple(round(x, 3) for x in __import__("matplotlib").colors.to_rgb(c))
    wait_bars = lambda fig: sum(rgb(p.get_facecolor()) == rgb(palette.WAIT_COLOR) for ax in fig.axes for p in ax.patches)
    legend = lambda fig: [t.get_text() for t in fig.legends[0].get_texts()]
    fig = report.fig_states([a, u])
    assert wait_bars(fig) == 2 and legend(fig)[-1] == palette.WAIT_LABEL                              # the two devices of U, not those of A
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert "wait: network or peer, not separable (clock bound 0.00 ms)" in texts and not any("comm." in t for t in texts)
    assert sum(t.startswith("compute ") and "transfer" in t and "wait" in t and "idle" in t for t in texts) == 4
    plt.close(fig)
    fig = report.fig_states([a])
    assert wait_bars(fig) == 0 and len(legend(fig)) == 5
    plt.close(fig)
    fig = card.fig_states(bad)
    assert wait_bars(fig) > 0 and legend(fig)[-1] == palette.WAIT_LABEL + ": up to 0.00 ms"
    plt.close(fig)
    fig = card.fig_states(good)
    assert wait_bars(fig) == 0 and len(legend(fig)) == 5
    plt.close(fig)
    out = tmp_path / "out"
    report.build([("A", [str(p) for p in tmp_path.glob("A_r*")]), ("U", [str(p) for p in tmp_path.glob("U_r*")])], out, baseline="A")
    page = (out / "compare.html").read_text()
    assert "the two waits are not separable at this clock bound, n=3" in page and "split_reliable" in (out / "report.csv").read_text().splitlines()[0]


def test_the_run_figure_has_its_rank_rows_in_stage_order(tmp_path):
    """1b item 4: the rows followed the order in which the ranks wrote their spans (s0, s2, s1 on a card)."""
    pytest.importorskip("matplotlib")
    data = card.collect(write_run(tmp_path))
    data["phases"]["spans"] = sorted(data["phases"]["spans"], key=lambda s: s["rank"], reverse=True)       # b before a
    plt = card._plt()
    fig = card.fig_run(data)
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()][:2] == ["a (ha)", "b (hb)"]
    plt.close(fig)


def test_the_record_says_whether_the_run_sent_in_the_background(tmp_path):
    """Codex recheck 2: with --async-send and the copy made inline (MPS, CPU) no tx_wait span is written, so the spans
    do not show the mode. The record does, and the card and the summary take it from there."""
    d = write_run(tmp_path, "B_r1", overlap={"slots": 3, "prefill_chunk": 0, "tp_interleave": 1, "async_send": True})
    assert card.collect(d)["partition"]["async_send"] is True
    assert card.collect(write_run(tmp_path, "A_r1"))["partition"]["async_send"] is False
    rec = json.loads((d / "record.json").read_text())
    s = timeline.build(d, rec["clock"], rec["requests"], async_send=True)
    assert s["partition"]["async_send"] is True and s["overlap"]["async_send"] is True
    assert timeline.build(d, rec["clock"], rec["requests"])["partition"]["async_send"] is False
    page = lambda: re.search(r'"async_send":(true|false)', (d / "timeline.html").read_text()).group(1)
    assert page() == "false" and timeline.main([str(d)]) == 0 and page() == "true"       # the command reads the mode from the record


def test_the_representative_run_is_found_by_its_folder(tmp_path):
    """Codex recheck 5: two sessions may reuse a run id. Looked up by the id, the figure took the first run of that id,
    whose data had been dropped, and said the time lines were not recorded."""
    write_run(tmp_path / "s1", "A_r1", tok=12.0)
    write_run(tmp_path / "s2", "A_r1", tok=10.0, date="2026-12-03T10:00:00+0200")
    c = report.load_config("A", [str(tmp_path / "s1" / "A_r1"), str(tmp_path / "s2" / "A_r1")])
    assert c["representative_dir"] == str(tmp_path / "s2" / "A_r1")              # the lower of the two middle ones
    assert c["representative"] == f"A_r1 ({tmp_path / 's2' / 'A_r1'})"           # review 3: a reused id is told apart in text too
    assert report.load_config("A", [str(tmp_path / "s1" / "A_r1")])["representative"] == "A_r1"
    assert [bool(r["data"]) for r in c["runs"]] == [False, True]
    pytest.importorskip("matplotlib")
    plt = card._plt()
    fig = report.fig_timeline([c])
    assert [ax.axison for ax in fig.axes] == [True] and not any(card.NR in t.get_text() for ax in fig.axes for t in ax.texts)
    plt.close(fig)


def test_a_run_folder_counts_once(tmp_path):
    """Codex finding 3: the same folder under one config name twice gave n = 2 and a verdict from one observation."""
    import shutil
    make_configs(tmp_path)
    a1, b = str(tmp_path / "A_r1"), sorted(str(p) for p in tmp_path.glob("B_r*"))
    m = report.merge_groups([("A", [a1]), ("A", [a1, str(tmp_path / "x" / ".." / "A_r1")]), ("B", b)])
    assert m == {"A": [a1], "B": b}
    cfgs = [report.load_config(n, d) for n, d in m.items()]
    rows = {(r["config"], r["metric"]): r for r in report.compare(cfgs, "A")["rows"]}
    assert rows[("A", "tokens_per_s")]["n"] == 1 and rows[("B", "tokens_per_s")]["verdict"] == "not enough runs"
    with pytest.raises(report.ReportError, match="is in config A and in config B"):
        report.merge_groups([("A", [a1]), ("B", b + [a1])])
    shutil.copytree(a1, tmp_path / "A_copy")                                 # a copied folder is the same run under another path
    with pytest.raises(report.ReportError, match="hold the same run"):
        report.load_config("A", [a1, str(tmp_path / "A_copy")])
    out = tmp_path / "out"
    assert report.main(["--config", f"A={tmp_path}/A_r1", "--config", f"B={tmp_path}/B_r*", "--config", f"B={tmp_path}/A_r1", "--out", str(out)]) == 2
    assert not out.exists()


def test_group_runs_puts_the_runs_of_one_experiment_in_one_config(tmp_path):
    make_configs(tmp_path)
    write_run(tmp_path, "F_r1", args=dict(rec_of()["args"], dtype="float32"))       # the same placement in float32 is a config of its own
    write_run(tmp_path, "G_r1", outcome="rank_failed")                              # Codex finding 21: a failed run joins no config
    assert report.left_words({"run_id": "X_r1", "outcome": None}) == "X_r1 (no outcome recorded)" and report.left_words({"run_id": "G_r1", "outcome": "rank_failed"}) == "G_r1 (rank_failed)"
    left = []
    got = report.group_runs(sorted(str(p) for p in tmp_path.iterdir()), left)
    assert [(n, [Path(d).name for d in ds]) for n, ds in got] == [("A", ["A_r1", "A_r2", "A_r3"]), ("B", ["B_r1", "B_r2", "B_r3"]), ("F", ["F_r1"])]
    assert left == [{"run_id": "G_r1", "outcome": "rank_failed"}]
    with pytest.raises(report.ReportError, match="differ in dtypes"):
        report.load_config("mix", [str(tmp_path / "A_r1"), str(tmp_path / "F_r1")])


def test_report_notes_say_what_the_numbers_do_not(tmp_path):
    pre = lambda h: {"hosts": {"ha": {"engine_sha256": h * 32}, "hb": {"engine_sha256": h * 32}}}
    write_run(tmp_path, "N_r1", preflight=pre("aa"), warmup={"n": 1, "s": 2.5})
    write_run(tmp_path, "N_r2", preflight=pre("bb"), git={"sha": "0123456789abcdef", "dirty": True}, args=dict(rec_of()["args"], network="wired"),
              warmup={"n": 1, "s": 3.5})
    c = report.load_config("N", sorted(str(p) for p in tmp_path.glob("N_r*")))
    notes = " | ".join(c["notes"])
    assert "network labels differ between the runs: wifi, wired" in notes
    assert "engine code differs between the runs: aaaaaaaa at git 0123456; bbbbbbbb at git 0123456" in notes
    assert "run from a tree with uncommitted changes: N_r2" in notes and "could not be matched" not in notes
    assert c["metrics"]["warmup_s"]["mean"] == 3.0 and report.unit_of("warmup_s") == "s"
    same = report.load_config("A", [str(write_run(tmp_path, "A_r1", preflight=pre("aa"))), str(write_run(tmp_path, "A_r2", preflight=pre("aa")))])
    assert same["notes"] == []
    d = write_run(tmp_path, "U_r1")                                    # one frame less received than sent: the link cannot be matched
    b = recorder.Recorder("b", 1, "hb", "cpu")
    b.ev = [("recv_wait", 1000, 1130, 0, 1, "a", 64, 4, 0, "p"), ("compute", 1130, 1230, 0, 1, None, 0, 4, 0, None), ("send", 1230, 1240, 0, 1, "a", 16, 4, 0, "p")]
    b.write(d)
    u = report.load_config("U", [str(d)])
    assert any("U_r1: frames of" in n and "could not be matched" in n for n in u["notes"])


def test_report_files_agree_with_each_other(tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "out"
    with pytest.raises(SystemExit):                                     # no runs yet: the glob matches nothing
        report.main(["--config", f"A={tmp_path}/A_r*", "--out", str(out)])
    make_configs(tmp_path)
    assert report.main(["--config", f"A={tmp_path}/A_r*", "--config", f"B={tmp_path}/B_r*", "--baseline", "A", "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["compare.html", "compare_states.png", "compare_timeline.png", "report.csv", "report.json"]
    rep = json.loads((out / "report.json").read_text())
    rows = list(csv.DictReader((out / "report.csv").open()))
    page = (out / "compare.html").read_text()
    assert len(rows) == len(rep["rows"]) > 100 and rep["rule"] == report.RULE and html.escape(report.RULE) in page
    for r, j in zip(rows, rep["rows"]):
        assert [r[c] for c in report.COLS] == [report.fmt(j[c]) for c in report.COLS]                 # the csv is the json
        assert "<tr>" + "".join(f"<td>{html.escape(r[c])}</td>" for c in report.COLS) + "</tr>" in page  # and the page shows the same cells
    by = {(r["config"], r["metric"]): r for r in rows}
    assert float(by[("A", "tokens_per_s")]["mean"]) == 11.0 and by[("B", "tokens_per_s")]["verdict"] == "higher"
    assert "11.00 ± 1.00" in page and "(10.00 to 12.00, n=3)" in page and "B: higher" in page and "<b>(baseline)</b>" in page
    assert rep["configs"]["A"]["representative"] == "A_r3" and rep["configs"]["B"]["runs"] == ["B_r1", "B_r2", "B_r3"]
    assert rep["left_out"] == [] and "Left out, not completed" not in page
    assert float(by[("A", "post_s")]["mean"]) > 0 and by[("A", "post_s")]["unit"] == "s"
    assert by[("A", "near_split_share_of_wait.window.ha cpu")]["unit"] == "% of the two waits"
    rep2 = report.build([("A", [str(tmp_path / "A_r1")])], tmp_path / "out2", left_out=[{"run_id": "Z_r1", "outcome": "rank_failed"}])
    assert rep2["left_out"][0]["run_id"] == "Z_r1" and "Left out, not completed: Z_r1 (rank_failed)" in (tmp_path / "out2" / "compare.html").read_text()
    assert not list(tmp_path.glob("[AB]_r*/*.html")), "the report writes nothing into a run folder"


def test_compare_timelines_share_one_time_scale(tmp_path):
    pytest.importorskip("matplotlib")
    cfgs = [report.load_config(n, d) for n, d in make_configs(tmp_path)]
    plt = card._plt()
    fig = report.fig_timeline(cfgs)
    panels = [ax for ax in fig.axes if ax.axison]
    assert len(panels) == 2 and panels[0].get_xlim() == panels[1].get_xlim() and panels[-1].get_xlabel()
    zooms = [next(r for r in c["runs"] if r["data"])["data"]["zoom"]["decode"] for c in cfgs]
    widths = [z["t1"] - z["t0"] for z in zooms]
    assert widths[0] > widths[1] and panels[1].get_xlim() == (0.0, widths[0] / 1e6)           # the longest zoom sets the scale of every panel
    assert panels[0].get_title(loc="left").startswith("A:  PP: pipeline") and "3 requests in flight" in panels[1].get_title(loc="left")
    plt.close(fig)
    fig = report.fig_states(cfgs)
    assert [ax.get_xlim() for ax in fig.axes] == [(0.0, 100.0)] * 2
    assert fig.axes[0].get_title(loc="left") == "A:  PP: pipeline, one stage after another\nmean of 3 runs"     # the split is in the title
    plt.close(fig)
    # Codex finding 19: a run without timeline files gives no device states, and the title must not count it
    for f in (tmp_path / "A_r2").glob("timeline_*"):
        f.unlink()
    (tmp_path / "A_r3" / "record.json").write_text(json.dumps(rec_of("A_r3", outcome="rank_failed")))
    part = report.load_config("A", sorted(str(p) for p in tmp_path.glob("A_r*")))
    assert len(part["runs"]) == 2 and report.states_n(part) == 1
    fig = report.fig_states([part])
    assert fig.axes[0].get_title(loc="left").endswith("device states of 1 of the 2 runs (the others recorded none)")
    plt.close(fig)
    m = report.mean_states(cfgs[0])
    assert set(m) == {"ha cpu", "hb cpu"} and sum(m["ha cpu"]["window"]["share"].values()) == pytest.approx(1.0)
