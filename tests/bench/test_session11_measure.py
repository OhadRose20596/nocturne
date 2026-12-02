"""Session 11, the engine side: phase spans, the link probe, warm-up requests, the cold cache and the device state
partition on runs the engine recorded. The rule under test everywhere: a measurement flag changes no token, no logit
and no frame or byte of the inference. Loopback in threads with a tiny random Qwen2 (fp32, CPU)."""
import threading

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")

from nocturne.bench.runner import Runner  # noqa: E402
from nocturne.engines.torch_tp import coordinate, hybrid, hybrid_run, operate, probe, recorder, runconfig, timeline, transport  # noqa: E402
from nocturne.engines.torch_tp.config import load_config  # noqa: E402
from nocturne.engines.torch_tp.plan import Dims, Placement, RankIn, StageIn, needed_peers, plan  # noqa: E402

from .test_hybrid import free_ports  # noqa: E402
from .test_session10_coordinator import cuda_pair_yaml, write  # noqa: E402
from .test_session10_overlap import PROMPTS, boot, hybrid_tp_first, pp3, same, tp3, write_tiny  # noqa: E402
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
    for s in op.slots[1:]:
        argv = op.rank_argv(s)
        assert argv[argv.index("--cache-dir") + 1] == "~/.nocturne/cache_cold/E1_cold_r1" and "--model" not in argv
    res = op.remove_cold_cache()
    assert set(res) == {"gtx", "pc"} and all(v == {"bytes": None, "removed": False} for v in res.values())      # a dry run removes nothing
    cmds = [c["cmd"] for c in op.commands() if "rm -rf" in c["cmd"]]
    assert len(cmds) == 2 and all("rm -rf -- " in c and "/.nocturne/cache_cold/E1_cold_r1;" in c for c in cmds)
    assert not any("cache_cold/E1_cold_r1/" in c or "cache_cold;" in c or "cache_cold " in c for c in cmds)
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
