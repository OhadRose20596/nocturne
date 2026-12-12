"""Session 11, the engine side: phase spans, the link probe, warm-up requests, the cold cache and the device state
partition on runs the engine recorded. The rule under test everywhere: a measurement flag changes no token, no logit
and no frame or byte of the inference. Loopback in threads with a tiny random Qwen2 (fp32, CPU)."""
import threading
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")

from nocturne.bench.runner import Runner  # noqa: E402
from nocturne.engines.torch_tp import coordinate, hybrid, hybrid_run, operate, probe, recorder, runconfig, timeline, transport  # noqa: E402
from nocturne.engines.torch_tp.config import load_config  # noqa: E402
from nocturne.engines.torch_tp.plan import Dims, Placement, RankIn, StageIn, needed_peers, plan  # noqa: E402

from .test_hybrid import free_ports  # noqa: E402
from .test_session10_coordinator import cuda_pair_yaml, write  # noqa: E402
from .test_session10_overlap import PROMPTS, _FakeLink, boot, hybrid_tp_first, pp3, same, tp3, write_tiny  # noqa: E402
from .test_session10_timeline import tcp_pair  # noqa: E402

DATA = ("allreduce", "token", "hidden", "head")
OV_OFF = {"on": False, "prefill_chunk": 0, "tp_interleave": 1}


@pytest.fixture(scope="module")
def tiny4(tmp_path_factory):
    return write_tiny(tmp_path_factory.mktemp("s11") / "t4")


def pp3_two_hosts(p):
    """The pipeline of pp3 with the middle stage on another host name: two devices, one of them with two ranks."""
    return Placement("m", (StageIn("s0", (0, 1), (RankIn("h", "cpu", p[0]),), embed=True), StageIn("s1", (1, 3), (RankIn("g", "cpu", p[1]),)),
                           StageIn("s2", (3, 4), (RankIn("h", "cpu", p[2]),), lm_head=True)), max_seq_len=64, granule=16)


def tp3_two_hosts(p):
    return Placement("m", (StageIn("s0", (0, 4), (RankIn("h", "cpu", p[0]), RankIn("g", "cpu", p[1]), RankIn("g", "cpu", p[2])),
                                   embed=True, lm_head=True),), max_seq_len=64, granule=16)


def go(model, make, tmp=None, n=5, prompts=PROMPTS[:3], warm=0, **kw):
    """One run: the warm-up requests when asked, then the counted requests, one at a time."""
    if tmp is not None:
        kw.update(timeline=True, run_dir=str(tmp))
    specs, co, th = boot(model, make(free_ports(8)), **kw)
    try:
        wu = None
        if warm:
            wu = coordinate.run_warmup(co, runconfig.warmup_requests(warm, {"prompt": "x", "n": 3}), [[9, 4, 77]] * warm, OV_OFF, recorder.phase_span)
        m0 = co.metrics()
        out = [co.generate(list(p), n, ignore_eos=True, first_logits=True, rid=f"p{i}") for i, p in enumerate(prompts)]
        m1 = co.metrics()
    finally:
        co.shutdown()
    for t in th:
        t.join(timeout=10)
    return {"specs": specs, "co": co, "out": out, "m0": m0, "m1": m1, "warm": wu}


def sent(m, kinds=DATA):
    """{(rank, link): {kind: frames sent}} for the given kinds, from a metrics snapshot."""
    return {(r, l): {k: c["by_kind_sent"].get(k, 0) for k in kinds} for r, x in m["ranks"].items() for l, c in x["links"].items()}


def delta(m1, m0, key):
    """What every data link carried between two snapshots. A control link is left out: it carries the metrics replies,
    JSON whose length follows the digits of the counters."""
    return {(r, l): c[key] - m0["ranks"][r]["links"][l][key] for r, x in m1["ranks"].items() for l, c in x["links"].items()
            if not l.startswith("ctl")}


# ---- M3: the link probe ------------------------------------------------------------------------------------------------------
def test_probe_over_a_real_link_measures_round_trips_and_both_directions():
    a, b = tcp_pair()
    t = threading.Thread(target=probe.serve, args=(b, [], {}), daemon=True)
    t.start()
    r = probe.active(a, mib=1)
    small = probe.active(a, mib=0)
    with pytest.raises(ValueError, match="0 to 1024"):
        probe.active(a, mib=probe.MAX_MIB + 1)
    a.send(transport.KIND_PROBE, aux0=probe.OP_DONE)
    t.join(5)
    assert not t.is_alive()
    wire = transport.frame_bytes(probe.CHUNK)
    assert r["rounds"] == probe.PINGS and 0 < r["rtt_min_ns"] <= r["rtt_median_ns"]
    assert r["out"]["bytes"] == r["back"]["bytes"] == wire and r["out"]["mb_per_s"] > 0 and r["back"]["mb_per_s"] > 0
    assert "out" not in small and small["rounds"] == probe.PINGS
    ca, cb = a.counters.snapshot(), b.counters.snapshot()
    assert set(ca["by_kind_sent"]) == set(cb["by_kind_sent"]) == {"probe"}
    assert ca["decode"].get("sent_frames", 0) == 0 and ca["step_frames"] == 0 and ca["allreduce_frames"] == 0     # no inference counter moves
    a.close()
    b.close()


def test_a_rank_in_the_probe_refuses_anything_else():
    a, b = tcp_pair()
    err = []

    def serve():
        try:
            probe.serve(b, [], {})
        except RuntimeError as e:
            err.append(str(e))
    t = threading.Thread(target=serve, daemon=True)
    t.start()
    a.send(transport.KIND_PROBE, aux0=probe.OP_BULK_REQ, aux1=probe.MAX_MIB + 1)
    t.join(5)
    assert err and "asked for" in err[0]
    a.close()
    b.close()


@pytest.mark.parametrize("make,n", [(pp3, 3), (tp3, 3), (hybrid_tp_first, 5)])
def test_link_list_names_every_link_of_the_run_once(tiny4, make, n):
    specs = plan(Dims.of(load_config(tiny4)), make(free_ports(8)))
    ll = probe.link_list(specs)
    assert [(a.gid, b.gid) for a, b, ch in ll if ch == recorder.CH_CTL] == [(0, g) for g in range(1, n)]
    data = [(a.gid, b.gid) for a, b, ch in ll if ch != recorder.CH_CTL]
    want = {(min(s.gid, g), max(s.gid, g)) for s in specs for g in needed_peers(s, specs)}
    assert sorted(data) == sorted(want) and all(a < b for a, b in data)


@pytest.mark.parametrize("make", [pp3, tp3, hybrid_tp_first])
def test_link_probe_changes_no_token_logit_frame_or_byte_of_the_inference(tiny4, make):
    off = go(tiny4, make)
    on = go(tiny4, make, link_probe_mib=1)
    same(off["out"], on["out"])
    assert off["co"].link_probe is None and not any(v["probe"] for v in sent(off["m1"], ("probe",)).values())
    pr = on["co"].link_probe
    assert pr["mib"] == 1 and pr["pings"] == probe.PINGS and pr["probe_s"] > 0
    assert [(l["a"], l["b"], l["ch"]) for l in pr["links"]] == [(a.name, b.name, ch) for a, b, ch in probe.link_list(on["specs"])]
    assert all(l["rounds"] == probe.PINGS and l["out"]["mb_per_s"] > 0 and l["back"]["mb_per_s"] > 0 for l in pr["links"])
    assert set(probe.directed(pr)) >= {f"{a.name} -> {b.name}" for a, b, _ in probe.link_list(on["specs"])}
    # the data frames of the whole run, per link and kind, and the decode counters
    assert sent(on["m1"]) == sent(off["m1"])
    assert hybrid.data_frames(on["m1"]) == hybrid.data_frames(off["m1"])
    f_on, f_off = hybrid.decode_frames(on["m1"]), hybrid.decode_frames(off["m1"])
    assert (f_on["sent_frames"], f_on["sent_bytes"]) == (f_off["sent_frames"], f_off["sent_bytes"]) and f_on["per_link"] == f_off["per_link"]
    # every probe frame is before the first counter snapshot, so the counted requests moved the same bytes
    assert sent(on["m0"], ("probe",)) == sent(on["m1"], ("probe",)) and sum(v["probe"] for v in sent(on["m1"], ("probe",)).values()) > 0
    for key in ("sent_bytes", "sent_frames", "recv_bytes"):
        assert delta(on["m1"], on["m0"], key) == delta(off["m1"], off["m0"], key), key


# ---- M1: phase spans -----------------------------------------------------------------------------------------------------------
def test_a_recorded_run_has_its_setup_and_teardown_outside_the_inference_window(tiny4, tmp_path):
    r = go(tiny4, hybrid_tp_first, tmp_path, link_probe_mib=1, warm=1)
    co, c = r["co"], r["specs"][0].name
    clocks = co.clock_record()
    ph = timeline.phases(timeline.load(tmp_path, clocks), co.requests)
    names = {(s["rank"], s["name"]) for s in ph["spans"]}
    assert {(c, "connect"), (c, "link_probe"), (c, "load"), (c, "wait_ready"), (c, "clock_sync"), (c, "warmup"), (c, "teardown")} <= names
    for s in r["specs"][1:]:
        assert {(s.name, "link_probe"), (s.name, "load"), (s.name, "ready")} <= names
    assert [s["which"] for s in ph["spans"] if s["name"] == "clock_sync"] == ["start", "end"]
    win, slack = ph["inference"], 2_000_000            # a rank's times are on the coordinator clock to within the round trip
    assert win["start_ns"] == co.requests[1]["t0_mono_ns"] and win["end_ns"] == co.requests[-1]["t1_mono_ns"]
    for s in ph["spans"]:
        late = s["name"] == "teardown" or (s["name"] == "clock_sync" and s["which"] == "end")
        if late:
            assert s["start_ns"] >= win["end_ns"], s
        else:
            assert s["end_ns"] <= win["start_ns"] + (0 if s["rank"] == c else slack), s
    assert ph["setup"]["end_ns"] == win["start_ns"] and ph["requests"][0]["warmup"] and not ph["requests"][1]["warmup"]
    assert ph["setup"]["start_ns"] < ph["requests"][0]["prefill"]["start_ns"] and ph["requests"][0]["decode"]["end_ns"] <= ph["setup"]["end_ns"]
    assert ph["run"]["start_ns"] <= ph["setup"]["start_ns"] and ph["run"]["end_ns"] >= ph["teardown"]["end_ns"]
    probe_span = next(s for s in ph["spans"] if (s["rank"], s["name"]) == (c, "link_probe"))
    assert probe_span["ms"] / 1000 == pytest.approx(co.link_probe["probe_s"], rel=0.2, abs=0.01)


def test_ship_spans_belong_to_the_coordinator_and_name_their_target(tiny4, tmp_path):
    """Shipped weights with a timeline: the coordinator records one ship span per rank, the rank its receive span."""
    pl = pp3_two_hosts(free_ports(8))
    specs = plan(Dims.of(load_config(tiny4)), pl)
    cache, th = tmp_path / "cache", []
    for s in specs[1:]:
        t = threading.Thread(target=hybrid.rank_main, args=(["127.0.0.1"], s.port, None, "cpu"),
                             kwargs={"log": lambda *a: None, "run_dir": str(tmp_path), "cache_dir": str(cache)}, daemon=True)
        t.start()
        th.append(t)
    co = hybrid.Coordinator(specs, str(tiny4), {"h": "127.0.0.1", "g": "127.0.0.1"}, ["127.0.0.1"], pl.max_seq_len, pl.reduce_dtype, pl.prefill_max,
                            device="cpu", log=lambda *a: None, dtype="float32", ship_weights=True, cache_dir=str(cache), timeline=True, run_dir=str(tmp_path))
    try:
        co.generate(list(PROMPTS[0]), 3, ignore_eos=True, rid="p0")
    finally:
        co.shutdown()
    for t in th:
        t.join(timeout=10)
    ph = timeline.phases(timeline.load(tmp_path, co.clock_record()), co.requests)
    c, others = specs[0].name, {s.name for s in specs[1:]}
    ships = [s for s in ph["spans"] if s["name"] == "ship"]
    assert {s["to"] for s in ships} == others and all(s["rank"] == c and s["host"] == "h" and s["bytes"] > 0 for s in ships)
    assert {s["rank"] for s in ph["spans"] if s["name"] == "receive_slices"} == others
    assert all(s["end_ns"] <= ph["inference"]["start_ns"] for s in ships)


def test_without_a_timeline_no_phase_is_recorded_and_no_file_is_written(tiny4, tmp_path):
    r = go(tiny4, pp3, link_probe_mib=1, warm=1)
    assert r["co"].rank.rec is None and not list(tmp_path.iterdir())
    assert r["warm"]["n"] == 1 and r["co"].requests[0]["warmup"] is True


# ---- M4: warm-up, workload, cold cache -------------------------------------------------------------------------------------------
def test_warmup_requests_are_recorded_marked_and_in_no_number(tiny4, tmp_path):
    plain = go(tiny4, pp3)
    r = go(tiny4, pp3, tmp_path, warm=2)
    same(plain["out"], r["out"])
    co = r["co"]
    assert (r["warm"]["n"], r["warm"]["tokens"], r["warm"]["requests"]) == (2, 6, ["warmup_1", "warmup_2"])
    assert [q.get("warmup", False) for q in co.requests] == [True, True, False, False, False]
    assert [q["rid"] for q in co.requests] == ["warmup_1", "warmup_2", "p0", "p1", "p2"]
    clocks = co.clock_record()
    run = timeline.load(tmp_path, clocks)
    rows = timeline.breakdown(run, co.requests)
    s = timeline.summary(rows)
    f0, f1 = hybrid.decode_frames(r["m0"]), hybrid.decode_frames(r["m1"])
    assert s["decode_steps"] == r["m1"]["decode_steps"] - r["m0"]["decode_steps"] == 3 * 4
    assert s["decode_bytes_total"] == f1["sent_bytes"] - f0["sent_bytes"]             # the recorder against the Link counters
    assert sum(1 for x in rows if x["warmup"] and x["rank"] == "s0/0") == 2 * 3      # each: one prefill step, two decode steps
    assert delta(r["m1"], r["m0"], "sent_bytes") == delta(plain["m1"], plain["m0"], "sent_bytes")
    p = timeline.partition(run, co.requests, clocks)
    assert p["exact"] and p["window"]["start_ns"] == co.requests[2]["t0_mono_ns"]
    ov = timeline.overlap(run, co.requests)
    assert ov["window_ms"] == pytest.approx(sum(q["t1_mono_ns"] - q["t0_mono_ns"] for q in co.requests[2:]) / 1e6)
    summ = timeline.build(tmp_path, clocks, co.requests, {"run_id": "t"})
    assert summ["decode_steps"] == 12 and summ["partition"]["exact"] and summ["phases"]["recorded"]
    assert sum(summ["all_bytes"].values()) == sum(timeline.all_bytes(run, {1, 2}).values()) < sum(timeline.all_bytes(run).values())


def test_hybrid_run_refuses_flag_mixes_before_it_starts_anything(tmp_path, capsys):
    base = ["--placement", "x.yaml", "--run-id", "t"]
    for extra, msg in ((["--cold-cache", "--no-ship-weights"], "--cold-cache makes its own cache folder"),
                       (["--cold-cache", "--ship-weights", "--cache-dir", "/c"], "--cold-cache makes its own cache folder"),
                       (["--warmup", "-1"], "--warmup must be 0 or more"), (["--link-probe-mib", "2000"], "--link-probe-mib 0 to 1024"),
                       (["--workload", str(tmp_path / "none.json")], "--workload:")):
        with pytest.raises(SystemExit):
            hybrid_run.main(base + extra)
        assert msg in capsys.readouterr().err


def test_cold_cache_gives_the_ranks_a_folder_of_this_run_and_removes_only_that(tmp_path):
    pl, peers = write(tmp_path, cuda_pair_yaml("gtx"))
    op = operate.Operator(pl, peers, tmp_path / "run", tag="E1_cold_r1", ship_weights=True, cold_cache=True, runner=Runner(dry_run=True, echo=False))
    import re
    name = op.cold_dir.rsplit("/", 1)[-1]
    assert re.fullmatch(r"E1_cold_r1\.[0-9a-f]{8}", name) and op.cold_dir == f"~/.nocturne/cache_cold/{name}"
    for s in op.slots[1:]:
        argv = op.rank_argv(s)
        assert argv[argv.index("--cache-dir") + 1] == op.cold_dir and "--model" not in argv
    res = op.remove_cold_cache()
    assert set(res) == {"gtx", "pc"} and all(v == {"bytes": None, "removed": False} for v in res.values())      # a dry run removes nothing
    cmds = [c["cmd"] for c in op.commands() if "rm -rf" in c["cmd"]]
    assert len(cmds) == 2 and all("rm -rf -- " in c and f"/.nocturne/cache_cold/{name};" in c for c in cmds)
    assert not any(f"cache_cold/{name}/" in c or "cache_cold;" in c or "cache_cold " in c or "cache_cold/E1_cold_r1;" in c for c in cmds)
    # Codex finding 5: a second invocation with the same run id (another session folder, another operator) has its own folder
    twin = operate.Operator(pl, peers, tmp_path / "other" / "run", tag="E1_cold_r1", ship_weights=True, cold_cache=True, runner=Runner(dry_run=True, echo=False))
    assert twin.cold_dir != op.cold_dir and twin.cold_dir.startswith("~/.nocturne/cache_cold/E1_cold_r1.")
    twin.remove_cold_cache()
    assert not any(name in c["cmd"] for c in twin.commands()), "an operator removes only the folder it made"
    op.cold_dir = "~/.nocturne/cache_cold"                 # whatever the field holds, only a folder one level below the root is removed
    assert op.remove_cold_cache() == {}
    op.cold_dir = "~/.nocturne/cache_cold/../x"
    assert op.remove_cold_cache() == {}
    op.cold_dir = "~/.nocturne/cache_cold/E9_other_r1.0a1b2c3d"       # the folder of another run
    assert op.remove_cold_cache() == {}
    op.cold_dir = f"~/elsewhere/{name}"                             # the right name, outside the cold root
    assert op.remove_cold_cache() == {}
    op.cold_dir = f"~/.nocturne/cache_cold/{name}"
    assert set(op.remove_cold_cache()) == {"gtx", "pc"}
    warm = operate.Operator(pl, peers, tmp_path / "run", tag="E1_warm_r1", ship_weights=True, cache_dir="/c", runner=Runner(dry_run=True, echo=False))
    assert warm.remove_cold_cache() == {} and not [c for c in warm.commands() if "rm -rf" in c["cmd"]]
    assert warm.rank_argv(warm.slots[1])[warm.rank_argv(warm.slots[1]).index("--cache-dir") + 1] == "/c"
    assert operate.COLD_ROOT == "~/.nocturne/cache_cold"


# ---- M2: the partition of recorded runs ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("make,kw", [(pp3_two_hosts, {}), (tp3_two_hosts, {}), (hybrid_tp_first, {}),
                                     (pp3_two_hosts, {"async_send": True}), (tp3_two_hosts, {"async_send": True})])
def test_partition_of_a_recorded_run_adds_up_to_the_window_exactly(tiny4, tmp_path, make, kw, monkeypatch):
    monkeypatch.setenv("NOCTURNE_ASYNC_COPY", "thread")
    r = go(tiny4, make, tmp_path, **kw)
    co = r["co"]
    clocks = co.clock_record()
    run = timeline.load(tmp_path, clocks)
    p = timeline.partition(run, co.requests, clocks, intervals=True)
    assert p["exact"] and p["unmatched_links"] == [] and p["async_send"] is bool(kw)
    assert p["window"]["start_ns"] == co.requests[0]["t0_mono_ns"] and p["window"]["end_ns"] == co.requests[-1]["t1_mono_ns"]
    want = ["h cpu"] if make is hybrid_tp_first else ["h cpu", "g cpu"]
    assert list(p["per_device"]) == want
    for name, d in p["per_device"].items():
        for k in ("window", "prefill", "decode"):
            row = d[k]
            assert row["sum_ns"] == row["window_ns"] and abs(row["sum_ns"] - row["window_ns"]) < 1000, (name, k)       # to the ns, so to the microsecond
            assert sum(row["groups_ns"].values()) == row["window_ns"] and row["ns"]["compute"] > 0
            assert row["hidden_comm_ns"] is not None and 0 <= row["hidden_comm_ns"] <= row["ns"]["compute"]
        flat = sorted(x for s in timeline.STATES for x in d["intervals"][s])
        assert all(a[1] <= b[0] for a, b in zip(flat, flat[1:])) and timeline.union(flat) == [[p["window"]["start_ns"], p["window"]["end_ns"]]]
        assert d["prefill"]["tagged_compute_ns"] + d["decode"]["tagged_compute_ns"] <= d["window"]["ns"]["compute"] + 0
    if not kw:
        # one rank alone on a device, sends on the compute thread: its compute state is its compute spans, clipped to the window
        solo = next(rk for rk in run["ranks"] if rk["meta"]["rank"] == ("s1/0" if make is pp3_two_hosts else "s0/0"))
        dev = f"{solo['meta']['host']} {solo['meta']['device']}"
        if len(p["per_device"][dev]["ranks"]) == 1:
            w0, w1 = p["window"]["start_ns"], p["window"]["end_ns"]
            own = sum(max(0, min(round(e["t1"]), w1) - max(round(e["t0"]), w0)) for e in solo["events"] if e["kind"] == "compute")
            assert p["per_device"][dev]["window"]["ns"]["compute"] == own
    bounds = p["bounds_ns"]
    assert bounds[r["specs"][0].name] == 0 and all(b > 0 for n, b in bounds.items() if n != r["specs"][0].name)


# ---- fixes after the Codex review of part 1 (REVIEW_CODEX.md) ------------------------------------------------------------------
def test_a_frame_on_a_helper_thread_records_its_own_send_time(monkeypatch):
    """Finding 4. The second frame of a pair waits on its thread for the first one. Its span must start when its bytes
    start to leave, not at the handoff on the compute thread, and it must carry the request it belongs to."""
    monkeypatch.setattr(transport, "SMALL_FRAME", 8)
    link = _FakeLink(slow=0.15)
    rec = recorder.Recorder("s0/0", 0, "h", "cpu")
    comm = hybrid.GroupComm(0, 2, {1: link}, "cpu", rec=rec, names={1: "s0/1"})
    comm.ctx = [rec.begin(7, 4, 0), rec.begin(8, 1, 1)]
    a, b = torch.full((4, 8), 1.0), torch.full((1, 8), 2.0)
    ta = comm.send_partial(a, 0)
    tb = comm.send_partial(b, 1)
    handed = recorder.now_ns()
    for t in ta[2] + tb[2]:
        t.join(timeout=5)
    ev = [dict(zip(recorder.COLS, e)) for e in rec.ev]
    tx = sorted((e for e in ev if e["kind"] == "tx_send"), key=lambda e: e["t0_ns"])
    assert [e["kind"] for e in ev if e["kind"] in ("send", "tx_send")] == ["tx_send", "tx_send"], "no send span at the handoff"
    assert [(e["req"], e["tokens"], e["slot"], e["peer"], e["ch"]) for e in tx] == [(7, 4, 0, "s0/1", recorder.CH_GROUP), (8, 1, 1, "s0/1", recorder.CH_GROUP)]
    assert [e["bytes"] for e in tx] == [transport.frame_bytes(a.numel() * 4, 2), transport.frame_bytes(b.numel() * 4, 2)]
    assert tx[0]["t1_ns"] - tx[0]["t0_ns"] >= 0.14e9                     # the slow first frame
    assert tx[1]["t0_ns"] >= tx[0]["t1_ns"] and tx[1]["t0_ns"] - handed >= 0.1e9, "the second frame left after the first, long after its handoff"
    lap = [e for e in ev if e["kind"] != "tx_send"]
    assert [e["kind"] for e in lap] == ["compute", "compute", "host_copy", "host_copy"] * 2 and all(e["bytes"] == 0 for e in lap)
    assert [e["ch"] for e in lap if e["kind"] == "compute"] == [None, recorder.CH_SYNC] * 2      # session 14: the wait for the device has its own mark
    assert max(e["t1_ns"] for e in lap) <= handed                        # the compute thread went on at once
    # a frame that fits goes inline and keeps its send span on the compute thread
    monkeypatch.setattr(transport, "SMALL_FRAME", 1 << 20)
    rec2 = recorder.Recorder("s0/0", 0, "h", "cpu")
    comm2 = hybrid.GroupComm(0, 2, {1: _FakeLink()}, "cpu", rec=rec2, names={1: "s0/1"})
    comm2.send_partial(b)
    assert [e[0] for e in rec2.ev] == ["compute", "compute", "host_copy", "send"] and rec2.ev[1][9] == recorder.CH_SYNC
    assert rec2.ev[3][6] == transport.frame_bytes(b.numel() * 4, 2)


def test_a_recorded_run_whose_all_reduce_frames_leave_on_helper_threads(tiny4, tmp_path, monkeypatch):
    """Finding 4, end to end. With SMALL_FRAME at 8 bytes every all-reduce frame of a real TP run leaves on a helper
    thread. The tokens, logits and bytes are those of the plain run. Every such frame is a tx_send span of its sender,
    matched with its receive, and the partition is exact. The loopback series never reaches this path on a Mac."""
    (tmp_path / "plain").mkdir()
    (tmp_path / "thread").mkdir()
    plain = go(tiny4, tp3_two_hosts, tmp_path / "plain")
    monkeypatch.setattr(transport, "SMALL_FRAME", 8)
    r = go(tiny4, tp3_two_hosts, tmp_path / "thread")
    same(plain["out"], r["out"])
    assert delta(r["m1"], r["m0"], "sent_bytes") == delta(plain["m1"], plain["m0"], "sent_bytes")
    co = r["co"]
    clocks = co.clock_record()
    run = timeline.load(tmp_path / "thread", clocks)
    group = [e for rk in run["ranks"] for e in rk["events"] if e.get("ch") == recorder.CH_GROUP]
    kinds = {k: sum(1 for e in group if e["kind"] == k) for k in ("send", "tx_send", "allreduce_wait")}
    assert kinds["send"] == 0 and kinds["tx_send"] == kinds["allreduce_wait"] > 0, kinds
    assert sum(e["bytes"] for e in group if e["kind"] == "tx_send") == sum(e["bytes"] for e in group if e["kind"] == "allreduce_wait")
    old = timeline.load(tmp_path / "plain", plain["co"].clock_record())
    inline = [e for rk in old["ranks"] for e in rk["events"] if e.get("ch") == recorder.CH_GROUP and e["kind"] in ("send", "tx_send")]
    assert {e["kind"] for e in inline} == {"send"} and len(inline) == kinds["tx_send"]
    assert sorted(e["bytes"] for e in inline) == sorted(e["bytes"] for e in group if e["kind"] == "tx_send")
    flights = timeline.in_flight(run)
    assert all(l["sent"] == l["received"] and l["bytes_match"] for l in flights.values())
    p = timeline.partition(run, co.requests, clocks, flights)
    assert p["exact"] and p["unmatched_links"] == [] and p["async_send"] is False
    for d in p["per_device"].values():
        assert all(d[k]["sum_ns"] == d[k]["window_ns"] for k in ("window", "prefill", "decode"))


def test_lap_to_ends_a_wait_where_the_reader_thread_had_the_frame(monkeypatch):
    """Finding 6. The scheduler takes a head frame from a queue, later than the reader thread took it off the socket."""
    now = [1000]
    monkeypatch.setattr(recorder, "now_ns", lambda: now[0])
    r = recorder.Recorder("s0/0", 0, "h", "cpu")
    r.begin(3, 1, 2)
    now[0] = 1500
    r.lap_to("recv_wait", 1200, "s1/0", 40, recorder.CH_CTL)             # complete at 1200, taken at 1500
    assert r.ev[-1] == ("recv_wait", 1000, 1200, 0, 3, "s1/0", 40, 1, 2, recorder.CH_CTL, None) and r.t == 1200     # no read start: another thread read it
    r.lap_to("recv_wait", 1100, "s2/0", 40, recorder.CH_CTL)             # this one was complete before the cursor: no waiting
    assert r.ev[-1][:3] == ("recv_wait", 1100, 1100) and r.t == 1200
    r.lap_to("recv_wait", 9999, "s1/0", 40, recorder.CH_CTL)             # a stamp from the future is cut at now
    assert r.ev[-1][:3] == ("recv_wait", 1200, 1500) and r.t == 1500
    r.lap("other")
    assert r.ev[-1][:3] == ("other", 1500, 1500) and r.ctx() == (0, 3, 1, 2)


def test_the_head_reader_stamps_the_frame_when_it_is_off_the_socket():
    import time
    a, b = tcp_pair()
    spec = type("S", (), {"name": "s1/0"})()
    reader = hybrid.HeadReader({b.sock: (spec, b)}, lambda *x: True, stamp=True)
    try:
        before = recorder.now_ns()
        a.send(transport.KIND_HEAD, aux0=5, aux1=6)
        time.sleep(0.2)                                                  # the scheduler is busy with a step meanwhile
        sp, nbytes, frame, t_read, t_head = reader.q.get(timeout=5)
        taken = recorder.now_ns()
    finally:
        reader.stop()
        a.close()
        b.close()
    assert sp is spec and nbytes == b.last_recv and frame[0] == transport.KIND_HEAD and frame[4:] == (5, 6)
    assert before <= t_read and taken - t_read >= 0.15e9, "the stamp is the socket time, not the time the scheduler took the frame"
    a, b = tcp_pair()
    quiet = hybrid.HeadReader({b.sock: (spec, b)}, lambda *x: True)      # no recorder: no clock is read
    try:
        a.send(transport.KIND_HEAD, aux0=5, aux1=6)
        assert quiet.q.get(timeout=5)[3] == 0
    finally:
        quiet.stop()
        a.close()
        b.close()


@pytest.mark.parametrize("slots", [2, 3])
def test_head_waits_of_a_run_with_slots_end_before_the_next_span_of_their_request(tiny4, tmp_path, slots):
    """Finding 6 on a real run: every head frame is matched, and no wait for a head frame ends after the scheduler took it."""
    specs, co, th = boot(tiny4, pp3(free_ports(8)), slots=slots, timeline=True, run_dir=str(tmp_path))
    try:
        co.generate_many([{"ids": list(p), "max_tokens": 5, "ignore_eos": True, "rid": f"p{i}", "first_logits": True} for i, p in enumerate(PROMPTS[:4])],
                         tp_interleave=1)
    finally:
        co.shutdown()
    for t in th:
        t.join(timeout=10)
    run = timeline.load(tmp_path, co.clock_record())
    fl = timeline.in_flight(run)
    assert all(l["sent"] == l["received"] and l["bytes_match"] for l in fl.values())
    part = timeline.partition(run, co.requests, co.clock_record())
    assert part["exact"] and part["unmatched_links"] == []
    waits = [e for e in run["ranks"][0]["events"] if e["kind"] == "recv_wait" and e["ch"] == recorder.CH_CTL]
    assert waits and all(e["t1"] >= e["t0"] for e in waits)
    assert all(e["r0_at"] <= e["t1"] and e["t0"] <= e["r0"] <= e["t1"] for e in waits), "the reader gives every head frame the start of its read (M9)"
    ends = sorted(e["t1"] for e in waits)
    assert ends == [e["t1"] for e in waits], "the reader's stamps keep the order of the socket"


def test_the_scheduler_ends_a_head_wait_at_the_readers_stamp(tiny4, tmp_path, monkeypatch):
    """Finding 6, the use: the wait for a head frame ends at the stamp the reader thread gave it, not when the scheduler
    took it from the queue. The reader here gives every frame the stamp 12345."""
    class Stamped(hybrid.HeadReader):
        def __init__(self, links, decode, stamp=False):
            assert stamp is True, "with a recorder the scheduler asks the reader for the read time"
            super().__init__(links, decode, stamp)             # no head frame can come before the first step is sent
            put = self.q.put
            self.q.put = lambda item, *a, **k: put((item[0], item[1], item[2], 12345 if item[0] is not None else 0, item[4]), *a, **k)
    monkeypatch.setattr(hybrid, "HeadReader", Stamped)
    specs, co, th = boot(tiny4, pp3(free_ports(8)), slots=2, timeline=True, run_dir=str(tmp_path))
    try:
        out = co.generate_many([{"ids": list(p), "max_tokens": 4, "ignore_eos": True, "rid": f"p{i}"} for i, p in enumerate(PROMPTS[:2])])
        waits = [e for e in co.rank.rec.ev if e[0] == "recv_wait" and e[9] == recorder.CH_CTL]
    finally:
        co.shutdown()
    for t in th:
        t.join(timeout=10)
    assert len(waits) == 2 * 4 and all(len(o["tokens"]) == 4 for o in out)
    assert {(e[1], e[2]) for e in waits} == {(12345, 12345)}, "the end of the wait is the reader's stamp"


def test_the_probe_gives_up_on_a_silent_far_end_and_puts_the_time_limit_back():
    """Finding 16. A data link has no time limit of its own; a far end that never answers must not hold the run for good."""
    a, b = tcp_pair()
    a.sock.settimeout(None)
    with pytest.raises(RuntimeError, match="no answer from the far end of a link in 0 s"):
        probe.active(a, mib=0, timeout_s=0.3)                          # nobody serves b
    assert a.sock.gettimeout() is None, "the link has the time limit it had before the probe"
    a.sock.settimeout(77.0)
    with pytest.raises(RuntimeError, match="no answer"):
        probe.active(a, mib=0, timeout_s=0.2)
    assert a.sock.gettimeout() == 77.0
    a.close()
    b.close()
    a, b = tcp_pair()
    with pytest.raises(RuntimeError, match="no frame on any link in 0 s"):
        probe.serve(b, [], {}, timeout_s=0.2, idle_s=0.3)                # nothing arrives at all
    assert b.sock.gettimeout() is None
    a.sock.sendall(transport.HEADER.pack(64, transport.KIND_PROBE, 0, 0, probe.OP_PING, 0))     # a header, and then silence
    with pytest.raises(RuntimeError, match="silent for 0 s in the middle of a frame"):
        probe.serve(b, [], {}, timeout_s=0.3, idle_s=5.0)
    assert b.sock.gettimeout() is None
    a.close()
    b.close()


def test_a_rank_that_sends_no_probe_result_is_named(monkeypatch):
    """Review 2, finding 6. The coordinator waits on a control link for the result of a link between two other ranks.
    A time limit there must end as a link probe failure that names the two ranks, not as a bare TimeoutError."""
    rank = lambda gid, name: type("S", (), {"gid": gid, "name": name, "host": "h"})()
    s1, s2 = rank(1, "s1/0"), rank(2, "s2/0")
    monkeypatch.setattr(probe, "link_list", lambda specs: [(s1, s2, recorder.CH_PIPE)])
    a, b = tcp_pair()
    a.sock.settimeout(0.3)                                              # the control link's own limit; nobody answers on b
    with pytest.raises(RuntimeError, match="link probe: s1/0 sent no result for its link to s2/0"):
        probe.run_all([], {1: a}, {}, mib=0)
    b.sock.settimeout(2.0)
    assert b.recv()[4] == probe.OP_CMD and b.recv()[4] == probe.OP_DONE, "the rank is asked, and released when the probe fails"
    a.close()
    b.close()


def test_the_warmup_takes_the_first_logits_and_says_what_it_did_not_exercise(tiny4, monkeypatch):
    """Finding 10. The counted requests return the logits of their first step, so the warm-up does too. After the counted
    requests the record names what they did and the warm-up did not: more requests in flight, steps as pairs, a prefill
    in chunks. A run whose counted requests never did more than the warm-up gets no note (one rank with two slots)."""
    gaps = coordinate.warmup_gaps
    assert gaps({"max_chunks": 1}, {}, 1) == []
    assert gaps({"schedule": {"max_in_flight": 1}}, {"max_in_flight": 3}, 1) == ["at most 1 requests were in flight in the warm-up, 3 in the counted requests"]
    assert gaps({"schedule": {"max_in_flight": 1}}, {"max_in_flight": 1, "pair_steps": 0}, 1) == []          # the counted requests did no more
    assert gaps({"schedule": {"max_in_flight": 2, "pair_steps": 0}}, {"max_in_flight": 2, "pair_steps": 8}, 1) == \
        ["no warm-up step ran as a pair, the counted requests ran steps as pairs"]
    assert gaps({"schedule": {"max_in_flight": 2, "pair_steps": 6}}, {"max_in_flight": 2, "pair_steps": 8}, 1) == []
    assert gaps({"max_chunks": 1}, {}, 4) == ["no warm-up prefill was in chunks, a counted prefill had 4"]
    assert gaps({"max_chunks": 2}, {}, 4) == []
    wu = runconfig.warmup_requests(1, {"prompt": "x", "n": 3})
    seen = []
    specs, co, th = boot(tiny4, pp3(free_ports(8)), slots=2)
    try:
        many = co.generate_many
        monkeypatch.setattr(co, "generate_many", lambda reqs, **kw: (seen.append([r.get("first_logits") for r in reqs]), many(reqs, **kw))[1])
        ov = {"on": True, "slots": 2, "prefill_chunk": 0, "tp_interleave": 1}
        one = coordinate.run_warmup(co, wu, [[9, 4, 77]], ov, recorder.phase_span)
        two = coordinate.run_warmup(co, wu * 2, [[9, 4, 77]] * 2, ov, recorder.phase_span)
    finally:
        co.shutdown()
    for t in th:
        t.join(timeout=10)
    assert seen == [[True], [True, True]]
    assert one["schedule"]["max_in_flight"] == 1 and one["max_chunks"] == 1 and "not_exercised" not in one      # the notes come after the counted requests
    assert gaps(one, {"max_in_flight": 2}, 1) == ["at most 1 requests were in flight in the warm-up, 2 in the counted requests"]
    assert two["schedule"]["max_in_flight"] == 2 and two["tokens"] == 6 and gaps(two, {"max_in_flight": 2}, 1) == []
    specs, co, th = boot(tiny4, pp3(free_ports(8)))
    try:
        gen = co.generate
        monkeypatch.setattr(co, "generate", lambda *a, **kw: (seen.append(kw.get("first_logits")), gen(*a, **kw))[1])
        plain = coordinate.run_warmup(co, wu, [[9, 4, 77]], OV_OFF, recorder.phase_span)
    finally:
        co.shutdown()
    for t in th:
        t.join(timeout=10)
    assert seen[-1] is True and "schedule" not in plain and plain["max_chunks"] == 1


def test_the_operator_lines_for_a_run_with_no_decode_step_and_for_its_own_prompts():
    """Findings 12 and 15. A run whose outputs are one token each has no bytes per decode step: the log line must still
    be written. The Transformers check runs the prompts the job executed, with their EOS policy."""
    assert hybrid_run.timeline_line({"decode_bytes_per_step": None}, {"bytes_per_step": None}) == \
        "[run] timeline: no decode step, so no bytes per decode step by the recorder, None by the link counters"
    assert hybrid_run.timeline_line({"decode_bytes_per_step": 7192.4}, {"bytes_per_step": 7192.0}).startswith("[run] timeline: 7192 bytes per decode step")
    out = [{"id": "mine_1", "kind": "eval", "tokens": [1]}, {"id": "mine_2", "kind": "long", "tokens": [1, 2]}]
    meta = {"mine_1": {"id": "mine_1", "kind": "eval", "prompt": "2+2?", "ignore_eos": True},
            "mine_2": {"id": "mine_2", "kind": "long", "prompt": "Tell.", "ignore_eos": False}, "unused": {"prompt": "x"}}
    got = hybrid_run.executed_prompts(out, meta)
    assert got == {"mine_1": meta["mine_1"], "mine_2": meta["mine_2"]}                 # ids that are in no built-in file, and their own EOS policy
    built = hybrid_run.executed_prompts([{"id": q["id"], "kind": q["kind"]} for q in hybrid_run.load_prompts(1, 8, 1, 8)])
    assert [(q["kind"], q["ignore_eos"], bool(q["prompt"])) for q in built.values()] == [("eval", False, True), ("long", True, True)]
    with pytest.raises(KeyError):
        hybrid_run.executed_prompts(out)                                               # the old lookup: the ids are not in the built-in files


def test_the_transformers_reference_keeps_an_end_token_that_wins():
    """Codex recheck 3: the engine keeps an EOS token that wins the argmax and goes on (ignore_eos). `generate` with
    min_new_tokens takes EOS out of the scores, so equal logits gave another token. The reference is the plain argmax."""
    calls = []

    class Model:
        def __call__(self, input_ids, past_key_values, use_cache):
            calls.append((input_ids.tolist(), past_key_values, use_cache))
            return types.SimpleNamespace(logits=torch.tensor([[[9.0, 0.0, 0.0], [1.0, 5.0, 2.0]]]), past_key_values=len(calls))

    assert hybrid_run.greedy_reference(Model(), [7, 8], 3, "cpu") == [1, 1, 1]         # token 1 is EOS here: kept, and decoding goes on
    assert calls == [([[7, 8]], None, True), ([[1]], 1, True), ([[1]], 2, True)]       # the last token and the cache go back in
    assert hybrid_run.greedy_reference(Model(), [7], 0, "cpu") == []

    class Tie:
        def __call__(self, input_ids, past_key_values, use_cache):
            return types.SimpleNamespace(logits=torch.tensor([[[2.0, 5.0, 5.0, 5.0]]]), past_key_values=None)

    assert hybrid_run.greedy_reference(Tie(), [7], 2, "cpu") == [1, 1]                 # of equal scores the lowest id, the engine's rule
