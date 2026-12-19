"""Session 14 part 0 (docs/INTERNET.md), the engine side: a run whose links come through the ladder gives the tokens and
the data frames of a LAN run, on every path type; a wrong token gets no link; --ship-only; a cut shipment.
Needs the engine Python: ~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_session14_net.py"""
import threading

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")

from nocturne.engines.torch_tp import shipping  # noqa: E402
from nocturne.engines.torch_tp.config import load_config  # noqa: E402
from nocturne.engines.torch_tp.plan import Dims, plan  # noqa: E402

from ..net.util import RelayThread, free_port  # noqa: E402
from .test_hybrid import free_ports  # noqa: E402
from .test_session10_shipping import manifests_for, run, same, tp_pp  # noqa: E402
from .test_session10_timeline import tcp_pair  # noqa: E402
from .test_torch_tp import write_tiny_model  # noqa: E402

JOB, TOKEN = "job14", "ab" * 32
quiet = lambda *a: None       # noqa: E731


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    return write_tiny_model(tmp_path_factory.mktemp("s14") / "t")


@pytest.fixture()
def rt():
    r = RelayThread()
    r.call(r.relay.add_job, JOB, TOKEN)
    yield r
    r.stop()


def cand(spec, kind):
    """Candidates that make the ladder end on one path type, all on loopback.
    lan: one host, so the dialer reaches 127.0.0.1. reverse: two homes, only the dialing side (the higher gid) has a
    mapped port. mapped: two homes, every rank has one. relay: two homes, nothing reachable."""
    if kind == "lan":
        return {"host": "h", "lan": [], "port": spec.port, "observed": "127.0.0.1", "mapped": None}
    c = {"host": f"h{spec.gid}", "lan": [], "port": spec.port, "observed": f"84.0.0.{spec.gid + 1}", "mapped": None}
    if kind == "mapped" or (kind == "reverse" and spec.gid > 0):
        c["mapped"] = ["127.0.0.1", spec.port]
    return c


def net_run(model, placement, rt, kind, cache=None, ship=False, ship_only=False, steps=("lan", "mapped", "reverse", "relay"), rank_token=TOKEN,
            prompts=((5, 17, 99, 3), (42, 8)), n_tokens=5, wait_s=600.0):
    from nocturne.engines.torch_tp.gguf_source import weight_meta
    from nocturne.engines.torch_tp.hybrid import Coordinator, rank_main
    cfg = load_config(model)
    specs = plan(Dims.of(cfg, weight_meta(str(model))), placement)
    base = {"job": JOB, "tracker": ["127.0.0.1", rt.port], "steps": list(steps)}
    listen = [] if kind == "relay" else ["127.0.0.1"]
    threads, rcs = [], {}
    for s in specs[1:]:
        net = dict(base, token=rank_token, gid=s.gid, me=cand(s, kind), wait_s=wait_s)
        t = threading.Thread(target=lambda s=s, net=net: rcs.update({s.gid: rank_main(listen, s.port, None if ship else str(model), "cpu", log=quiet,
                                                                                     cache_dir=str(cache) if cache else None, net=net)}), daemon=True)
        t.start()
        threads.append(t)
    co = Coordinator(specs, str(model), {"h": "127.0.0.1"}, listen, placement.max_seq_len, placement.reduce_dtype, placement.prefill_max,
                     device="cpu", log=quiet, dtype="float32", ship_weights=ship, cache_dir=str(cache) if cache else None,
                     net=dict(base, token=TOKEN, me=cand(specs[0], kind), cands={}), ship_only=ship_only)
    out, m = None, None
    try:
        if not ship_only:
            out = [co.generate(list(p), n_tokens, ignore_eos=True, first_logits=True, rid=f"p{i}") for i, p in enumerate(prompts)]
            m = co.metrics()
    finally:
        co.shutdown()
    for t in threads:
        t.join(timeout=10)
    return specs, out, co, m, rcs


def data_counters(m):
    """Frames and bytes of every data link, as each rank counted them (the control links carry timings, which differ).
    A LAN run opens every data link with one HELLO frame; in net mode the handshake of the ladder stands in its place
    and is not a frame of the link. That one frame is taken out here, at the end that sent it and the end that got it."""
    out = {r: {k: [c["sent_frames"], c["recv_frames"], c["sent_bytes"], c["recv_bytes"], dict(c["by_kind_sent"])] for k, c in v["links"].items()
               if not k.startswith("ctl")} for r, v in m["ranks"].items()}
    for sender, links in out.items():
        for peer, c in links.items():
            if c[4].pop("hello", 0):
                size = 16 + len('{"role": "data", "gid": %d}' % next(v["gid"] for n, v in m["ranks"].items() if n == sender))
                c[0], c[2] = c[0] - 1, c[2] - size
                out[peer][sender][1] -= 1
                out[peer][sender][3] -= size
    return out


@pytest.mark.parametrize("kind", ["lan", "mapped", "reverse", "relay"])
def test_a_net_run_gives_the_tokens_and_data_frames_of_a_lan_run_on_every_path(tiny, rt, kind):
    _, plain, _, m0 = run(tiny, tp_pp(free_ports(3)))
    specs, out, co, m, rcs = net_run(tiny, tp_pp(free_ports(3)), rt, kind)
    same(plain, out)
    assert data_counters(m) == data_counters(m0)
    recs = [r for rs in co.paths.values() for r in rs]
    assert set(co.paths) == {s.name for s in specs}                    # every rank reported its ladder walks
    assert {r["link"] for r in recs} == {"c1", "c2", "d0.1", "d0.2"} and len(recs) == 8                # each link from both ends
    if kind == "reverse":       # only the ranks have a mapped port: the coordinator reaches them on it, and they are called back for the data links
        assert {(r["link"][0], r["path"]) for r in recs} == {("c", "mapped"), ("d", "reverse")}
    else:
        assert {r["path"] for r in recs} == {kind}
    by_link = {}
    for r in recs:
        by_link.setdefault(r["link"], []).append(r)
    for link, pair in by_link.items():
        assert sorted(x["dialed"] for x in pair) == [False, True] and pair[0]["steps"] == pair[1]["steps"], link
    st = rt.call(rt.relay.stats, JOB)
    through = sum(v["bytes_ab"] + v["bytes_ba"] for v in st["links"].values())
    if kind == "relay":
        assert through > sum(c[2] for v in data_counters(m).values() for c in v.values())       # every data byte went through it
    else:
        assert through < 4 * 8192                                      # only the path frames of the four links
    assert all(rc == 0 for rc in rcs.values())
    assert max(r["final_mono_ns"] for r in recs) < min(q["t0_mono_ns"] for q in co.requests)       # every link was final before the first request
    assert all(r["relay_mono_ns"] <= r["final_mono_ns"] for r in recs)


def test_no_request_runs_when_a_rank_did_not_report_the_path_of_its_links(tiny, rt, monkeypatch):
    from nocturne.engines.torch_tp import hybrid
    real = hybrid.net_open

    def forgetful(ep, wanted, phase, paths, *a, **k):      # the rank's end of its control link leaves no record
        return real(ep, wanted, phase, [] if wanted[0][0] == "ctl" else paths, *a, **k)

    monkeypatch.setattr(hybrid, "net_open", forgetful)
    with pytest.raises(hybrid.RankFailed, match="no path record from"):
        net_run(tiny, tp_pp(free_ports(3)), rt, "lan")


def test_no_request_runs_when_one_end_of_a_data_link_left_no_record(tiny, rt, monkeypatch):
    """The review of a17024d, M9: the control records are all there, and the records of the data links are not."""
    from nocturne.engines.torch_tp import hybrid
    real = hybrid.net_open

    def forgetful(ep, wanted, phase, paths, *a, **k):      # data links are opened, and their walks leave no record
        return real(ep, wanted, phase, paths if str(wanted[0][1]).startswith("c") else [], *a, **k)

    monkeypatch.setattr(hybrid, "net_open", forgetful)
    with pytest.raises(hybrid.RankFailed, match=r"no path record from .*\(d\d+\.\d+\)"):
        net_run(tiny, tp_pp(free_ports(3)), rt, "lan")


def test_a_rank_with_the_wrong_token_gets_no_link(tiny, rt):
    with pytest.raises(ConnectionError, match="c[12]"):
        net_run(tiny, tp_pp(free_ports(3)), rt, "relay", rank_token="00" * 32, wait_s=2.0)
    assert rt.relay.dropped >= 2


def test_steps_off_leave_only_the_relay(tiny, rt):
    _, plain, _, _ = run(tiny, tp_pp(free_ports(3)))
    _, out, co, _, _ = net_run(tiny, tp_pp(free_ports(3)), rt, "lan", steps=("relay",))
    same(plain, out)
    assert {r["path"] for rs in co.paths.values() for r in rs} == {"relay"}


def test_ship_only_fills_every_cache_and_loads_nothing(tiny, rt, tmp_path):
    cache = tmp_path / "cache"
    specs, out, co, m, rcs = net_run(tiny, tp_pp(free_ports(3)), rt, "relay", cache, ship=True, ship_only=True)
    assert out is None and all(rc == 0 for rc in rcs.values())
    sh = co.shipping["ranks"]
    assert set(sh) == {"s0/1", "s1/0"} and all(v["shipped_bytes"] == v["received_bytes"] > 0 and v["hash_checks"] == v["received_slices"] for v in sh.values())
    assert co.rank.loaded_bytes == 0 and set(co.paths) == {s.name for s in specs}
    rt.call(rt.relay.close_job, JOB)
    rt.call(rt.relay.add_job, JOB, TOKEN)
    _, plain, _, _ = run(tiny, tp_pp(free_ports(3)))
    _, out2, co2, _, _ = net_run(tiny, tp_pp(free_ports(3)), rt, "relay", cache, ship=True)        # the run of the next day ships nothing
    same(plain, out2)
    assert all(v["shipped_bytes"] == 0 for v in co2.shipping["ranks"].values())


def test_ship_only_without_shipping_is_refused(tiny, rt):
    from nocturne.engines.torch_tp.hybrid import RankFailed
    with pytest.raises(RankFailed, match="ship only"):
        net_run(tiny, tp_pp(free_ports(3)), rt, "lan", ship=False, ship_only=True, wait_s=3.0)


def test_a_cut_shipment_sends_only_the_missing_slices_again(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(shipping, "CHUNK", 1000)
    cfg, specs, src, ms, _ = manifests_for(tiny, tp_pp(free_ports(3)))
    m = ms[1]
    uniq = shipping.unique_bytes(m)

    def ship(cut_after=None):
        a, b = tcp_pair()
        res, seen = {}, []

        def recv():
            try:
                res["m"], res["stats"] = shipping.receive_slices(b, tmp_path, quiet)
            except Exception as e:      # noqa: BLE001
                res["err"] = e

        def progress(rank, sent, need, total, done=False):
            seen.append((sent, need, done))
            if cut_after is not None and sent >= cut_after:
                a.sock.close()                                         # the link drops in the middle of a slice

        t = threading.Thread(target=recv, daemon=True)
        t.start()
        try:
            res["sent"] = shipping.send_slices(a, src, m, "s0/1", progress=progress)
        except (OSError, shipping.ShipRejected) as e:
            res["send_err"] = e
        t.join(timeout=10)
        a.close(), b.close()
        return res, seen

    r1, seen1 = ship(cut_after=uniq // 2)
    assert "send_err" in r1 and "err" in r1                            # both ends saw the cut
    d = tmp_path / m["model_sha256"]
    assert not list(d.glob("*.part*"))                                 # the half slice is not kept
    kept = sum(p.stat().st_size for p in d.iterdir())
    assert 0 < kept < uniq and seen1[0] == (0, uniq, False)
    r2, seen2 = ship()
    assert r2["sent"]["shipped_bytes"] == uniq - kept == r2["stats"]["received_bytes"]       # only what was missing
    assert r2["stats"]["cache_bytes"] == kept and seen2[0] == (0, uniq - kept, False) and seen2[-1] == (uniq - kept, uniq - kept, True)
    r3, seen3 = ship()
    assert r3["sent"]["shipped_bytes"] == 0 and seen3 == [(0, 0, False), (0, 0, True)]


class FakeTracker:
    """An agent host's answers to the operator's orders, with a router table that follows map_ports and stop_run.
    `lose`: the orders whose answer never reaches the operator (the agent still runs them). `keep`: unmap removes nothing."""

    def __init__(self, lose=(), keep=False):
        self.calls, self.table = [], [{"outer": 6881, "proto": "UDP", "lan": "192.168.1.30", "inner": 6881, "desc": "console", "lease_s": 0}]
        self.lose, self.keep, self.held = set(lose), keep, []

    def _list(self, ports=()):
        mine = {e["outer"]: e for e in self.table if e["proto"] == "TCP"}
        return {"backend": "upnp", "list": list(self.table), "status": "complete", "ours": [e for e in self.table if e["desc"] == "nocturne"],
                "held": sorted(self.held), "unresolved": [], "why": None,
                "ports": {str(p): {"outer": p, "entry": mine.get(p), "why": None} for p in ports or []}}

    def run(self, host, op, args, timeout):
        from nocturne.net.client import TrackerError
        self.calls.append((host, op))
        out = None
        if op == "list_ports":
            out = self._list(args.get("ports"))
        elif op == "map_ports":
            self.table += [{"outer": p, "proto": "TCP", "lan": "192.168.1.9", "inner": p, "desc": "nocturne", "lease_s": 7200} for p in args["ports"]]
            self.held += args["ports"]
            out = {"backend": "upnp", "nat": "home", "router_external": "84.228.10.20", "router": self._list(args["ports"]),
                   "ports": {str(p): {"port": p, "public": ["84.228.10.20", p], "why": None} for p in args["ports"]}}
        elif op == "unmap_ports":
            gone = [] if self.keep else [p for p in args["ports"] if p in self.held]
            self.table = [e for e in self.table if not (e["proto"] == "TCP" and e["outer"] in gone)]
            self.held = [p for p in self.held if p not in gone]
            out = {"removed": gone, "outstanding": sorted(self.held)}
        if out is None:
            raise AssertionError(op)
        if op in self.lose:
            raise TrackerError(f"order {op} on {host}: no result within {timeout:.0f} s")
        return out


def test_the_operator_records_the_routers_table_before_and_after_the_run():
    from nocturne.net import netrun
    from nocturne.net.pathrec import paths_text
    tr = FakeTracker()
    th = {"addrs": {"lan": ["192.168.1.9"]}, "observed": "84.228.10.20"}
    cand, note, mapper = netrun.host_candidate("guest", [50071, 50072], {}, th, {"observed": "84.228.10.20"}, [], True, False, True, tr, "run1")
    assert tr.calls == [("guest", "list_ports"), ("guest", "map_ports")] and mapper is None            # the table is read before anything is asked
    assert cand["mapped"] == {"50071": ["84.228.10.20", 50071], "50072": ["84.228.10.20", 50072]} and note["run_ports"] == [50071, 50072]
    assert [e["outer"] for e in note["router_before"]["list"]] == [6881]
    mapping = {"guest": note, "air": {"note": "by hand"}}
    assert note["router_during"]["held"] == [50071, 50072]             # the table while the run holds its mappings: the control of the check
    netrun.routers_after(mapping, {}, tr)                              # the run ended, but the agent did not remove its mappings
    assert mapping["guest"]["cleanup"]["clean"] is False and mapping["guest"]["cleanup"]["left"] == [50071, 50072] and "cleanup" not in mapping["air"]
    assert any(x.startswith("warning: host guest still has a port mapping of this run") for x in paths_text({"paths": [], "mapping": mapping}))
    netrun.unmap_agents(mapping, {"guest"}, tr, "run1")              # what finish() does on every way out, also after a failed setup
    assert tr.calls[-1] == ("guest", "unmap_ports")
    netrun.routers_after(mapping, {}, tr)
    c = mapping["guest"]["cleanup"]
    assert c["clean"] is True and (c["entries_before"], c["entries_after"]) == (1, 1) and mapping["guest"]["router_after"]["list"] == note["router_before"]["list"]
    assert c["control"] is True and mapping["guest"]["unmap"] == {"removed": [50071, 50072], "outstanding": []}


# ---- the review of a17024d: H3, H4, H5 on the operator's side -----------------------------------------------------------
def test_a_lost_mapping_answer_keeps_the_duty_to_unmap_and_to_look_again():
    """H4. The agent mapped, and its answer never arrived."""
    from nocturne.net import netrun
    from nocturne.net.pathrec import cleanup_text
    tr = FakeTracker(lose={"map_ports"})
    th = {"addrs": {"lan": ["192.168.1.9"]}, "observed": "84.228.10.20"}
    cand, note, mapper = netrun.host_candidate("guest", [50071, 50072], {}, th, {"observed": "84.228.10.20"}, [], True, False, True, tr, "run1")
    assert cand["mapped"] == {} and note["run_ports"] == [50071, 50072] and "no result within 90 s" in note["error"]
    assert [e["outer"] for e in note["router_before"]["list"]] == [6881] and {e["outer"] for e in tr.table} == {6881, 50071, 50072}
    mapping = {"guest": note}
    netrun.unmap_agents(mapping, {"guest"}, tr, "run1")
    netrun.routers_after(mapping, {}, tr)
    assert [op for _, op in tr.calls] == ["list_ports", "map_ports", "unmap_ports", "list_ports"]
    assert note["unmap"] == {"removed": [50071, 50072], "outstanding": []} and {e["outer"] for e in tr.table} == {6881}
    c = note["cleanup"]
    assert c["clean"] is None and c["unknown"] is True and cleanup_text("guest", c).startswith("warning: router of guest: the removal")
    kept = FakeTracker(lose={"map_ports"}, keep=True)               # and when the release does not happen either, the run says so
    _, note, _ = netrun.host_candidate("guest", [50071, 50072], {}, th, {"observed": "84.228.10.20"}, [], True, False, True, kept, "run1")
    mapping = {"guest": note}
    netrun.unmap_agents(mapping, {"guest"}, kept, "run1")
    netrun.routers_after(mapping, {}, kept)
    assert note["cleanup"]["clean"] is False and note["cleanup"]["left"] == [50071, 50072] and note["cleanup"]["held_after"] == [50071, 50072]


def test_a_failed_unmap_order_is_in_the_note_and_the_other_hosts_are_still_unmapped():
    from nocturne.net import netrun
    tr = FakeTracker(lose={"unmap_ports"})
    logs = []
    mapping = {"a": {"run_ports": [50071]}, "b": {"run_ports": [50072]}}
    netrun.unmap_agents(mapping, {"a", "b"}, tr, "run1", logs.append)
    assert [c for c in tr.calls] == [("a", "unmap_ports"), ("b", "unmap_ports")] and "no result" in mapping["a"]["unmap"]["error"] and len(logs) == 2


def test_the_whole_placement_is_checked_for_run_ports_before_any_router_is_asked():
    """H3. One port above the range, on the operator's own host or on an agent host, refuses the run with no router call."""
    from nocturne.net import netrun
    netrun.check_run_ports({"m5": [50070, 50078], "guest": [50071]})
    for by_host in ({"m5": [50071, 50079]}, {"guest": [50069]}, {"m5": [50071], "guest": [8095]}):
        with pytest.raises(ValueError, match="are not run ports .50070 to 50078"):
            netrun.check_run_ports(by_host)
    narrow = {"guest": {"addrs": {"ports": [50070, 50072]}}}        # the range the agent of the host announced
    netrun.check_run_ports({"guest": [50072]}, narrow)
    with pytest.raises(ValueError, match="guest:50073"):
        netrun.check_run_ports({"guest": [50073]}, narrow)
    wide = {"guest": {"addrs": {"ports": [1024, 65535]}}}           # an agent with a wide range does not widen the run's own
    with pytest.raises(ValueError, match="guest:50079"):
        netrun.check_run_ports({"guest": [50079]}, wide)


class CountingRouter:
    name = "upnp"

    def __init__(self):
        self.calls, self.maps = [], {}

    def external(self):
        self.calls.append(("external",))
        return "84.228.10.20"

    def add(self, port, lease_s, lan=None):
        self.calls.append(("add", port))
        self.maps[port] = lan
        return port

    def remove(self, port, outer=None):
        self.calls.append(("remove", port))
        self.maps.pop(port, None)

    def find(self, outer):
        return {"outer": outer, "proto": "TCP", "lan": self.maps[outer], "inner": outer, "desc": "nocturne", "lease_s": 7200} if outer in self.maps else None

    def list(self):
        return [{"outer": p, "proto": "TCP", "lan": lan, "inner": p, "desc": "nocturne", "lease_s": 7200} for p, lan in sorted(self.maps.items())]


def net_env(tmp_path, monkeypatch, ports, router, guest=None, guest_code=None):
    """Files and fakes for a NetOperator on this machine: one local host m5 behind a fake router, a fake tracker, and with
    `guest` (a FakeTracker) one agent host behind its own. Returns (placement, peers, the fake tracker class)."""
    import yaml
    from nocturne.net import code_hashes, netrun
    from nocturne.net.portmap import PortMapper
    code = guest_code or code_hashes()

    class Tr:
        base = "http://fake"
        calls: list = []

        def __init__(self, *a, **k):
            pass

        def whoami(self):
            return {"local": True, "observed": "127.0.0.1", "bind": ["127.0.0.1"]}

        def hosts(self):
            return {"hosts": [{"host": "guest", "state": "online", "observed": "84.228.10.20", "inventory": {"os": "Linux", "backend": "cpu", "code": code},
                               "addrs": {"lan": ["192.168.7.9"], "ports": [50070, 50078]}}] if guest else []}

        def add_job(self, *a):
            Tr.calls.append("add_job")

        def close_job(self, job):
            Tr.calls.append("close_job")
            return {"bytes": 0, "cap_bytes": None, "closed": True}

        def run(self, host, op, args, timeout):
            Tr.calls.append(op)
            return {"ended": [], "unmapped": []} if op == "stop_run" else guest.run(host, op, args, timeout)

    Tr.calls = []
    monkeypatch.setattr(netrun, "Tracker", Tr)
    monkeypatch.setattr(netrun, "OPERATOR_STATE", str(tmp_path / "agent"))
    monkeypatch.setattr(netrun, "NET_DIR", str(tmp_path / "net"))
    monkeypatch.setattr(netrun, "is_own_address", lambda a: True)
    monkeypatch.setattr(netrun, "PortMapper", lambda path, **kw: PortMapper(path, backends=[router], **kw))
    model = tmp_path / "model"
    model.mkdir()
    (tmp_path / "peers.yaml").write_text(yaml.safe_dump({"models": {"tiny": {"torch_model": str(model)}}, "peers": {
        "m5": {"host": "m5", "bind": "192.168.1.9", "backend": "cpu", "os": "macos", "python": "python3"}}}))
    (tmp_path / "pl.yaml").write_text(yaml.safe_dump({"model": "tiny", "stages": [
        {"layers": [0, 1], "ranks": [{"host": "m5", "device": "cpu", "port": ports[0]}]},
        {"layers": [1, 2], "ranks": [{"host": "guest" if guest else "m5", "device": "cpu", "port": ports[1]}]}]}))
    return str(tmp_path / "pl.yaml"), str(tmp_path / "peers.yaml"), Tr


def operator_for(tmp_path, monkeypatch, ports, router, steps=("lan", "mapped", "reverse", "relay")):
    """A NetOperator with one local host, a fake tracker and a fake router. No engine process is started."""
    from nocturne.net import netrun
    pl, peers, Tr = net_env(tmp_path, monkeypatch, ports, router)
    logs = []
    op = netrun.NetOperator(pl, peers, tmp_path / "run", ("127.0.0.1", 50080), steps, tag="unit", log=logs.append)
    op.sh = lambda *a, **k: None
    op.logs, op.tr_calls = logs, Tr.calls
    return op


@pytest.mark.parametrize("where", ["load_prompts", "run_coordinator"])
def test_an_exit_after_mapping_that_no_block_guards_still_releases_everything(tmp_path, monkeypatch, where):
    """H5. A file error while the prompts are loaded, after the job is open and the ports are mapped; and an interrupt
    while the coordinator runs. Both hosts are unmapped, the job is closed, and the record holds the cleanup."""
    import json
    from nocturne.engines.torch_tp import hybrid_run
    from nocturne.net import netrun
    router, guest = CountingRouter(), FakeTracker()
    pl, peers, Tr = net_env(tmp_path, monkeypatch, (50071, 50072), router, guest)

    class Op(netrun.NetOperator):
        sh = lambda self, *a, **k: None                 # noqa: E731
        push_job = lambda self, job: None               # noqa: E731
        start_ranks = lambda self, wait_s=180.0: None   # noqa: E731
        commands = lambda self: []                      # noqa: E731

        def job(self, prompts, **opts):
            return {"prompts": []}

        def plan(self):
            return {"ok": True, "specs": [], "reduce_dtype": "float32", "frames_predicted": {"total": 0}}

        def run_coordinator(self, stall_s=None):
            assert set(router.maps) == {50071} and guest.held == [50072]         # the run holds its mappings now
            raise KeyboardInterrupt

    def no_file(*a):
        assert set(router.maps) == {50071} and guest.held == [50072]
        raise FileNotFoundError("prompts.jsonl")

    monkeypatch.setattr(netrun, "NetOperator", Op)
    monkeypatch.setattr(hybrid_run, "host_preflight", lambda *a, **k: {"hosts": {}, "budget": None, "compute_dtype": None})
    monkeypatch.setattr(hybrid_run, "preflight", lambda op, *a, **k: {"hosts": {op.coord: {"model_sha256": "x"}}})
    if where == "load_prompts":
        monkeypatch.setattr(hybrid_run, "load_prompts", no_file)
    with pytest.raises(FileNotFoundError if where == "load_prompts" else KeyboardInterrupt):
        hybrid_run.main(["--placement", pl, "--peers", peers, "--run-id", "H5", "--session-dir", str(tmp_path / "s"), "--tracker", "127.0.0.1:50080"])
    assert router.maps == {} and ("remove", 50071) in router.calls                       # the operator's own router
    assert guest.held == [] and Tr.calls.count("unmap_ports") == 1 and Tr.calls.count("close_job") == 1 and "stop_run" in Tr.calls
    rec = json.loads((tmp_path / "s" / "runs" / "H5" / "record.json").read_text())
    assert rec["outcome"] == ("error" if where == "load_prompts" else "interrupted") and "the operator ended before the run did" in rec["error"]
    m = rec["network"]["mapping"]
    assert m["m5"]["cleanup"]["clean"] is True and m["guest"]["cleanup"]["clean"] is True and m["guest"]["unmap"]["removed"] == [50072]
    assert not list((tmp_path / "agent").glob("mappings_operator_*")) and not list((tmp_path / "net").glob("peers_*"))


def test_the_operator_asks_its_router_for_no_port_outside_the_run_range(tmp_path, monkeypatch):
    """H3, as the review saw it: a placement with port 50079 on the operator's own host."""
    router = CountingRouter()
    op = operator_for(tmp_path, monkeypatch, (50071, 50079), router)
    with pytest.raises(ValueError, match="m5:50079"):
        op.open_job()
    assert router.calls == [] and op.tr_calls == [] and op.mapping == {}          # nothing was asked, and no job was opened
    op.steps = ["lan", "relay"]                                                    # without the mapping steps the port is nobody's business
    op.open_job()
    assert router.calls == [] and op.mapping == {}


def test_every_way_out_releases_the_operators_mappings_once(tmp_path, monkeypatch):
    router = CountingRouter()
    op = operator_for(tmp_path, monkeypatch, (50071, 50072), router)
    op.open_job()
    assert set(router.maps) == {50071, 50072} and op.mapping["m5"]["router_during"]["held"] == [50071, 50072]
    assert not any("84.228.10.20" in line or "6881" in line for line in op.logs)      # the log, which the pages show, holds no table and no address
    assert any(line.startswith("[net] port mapping on m5: upnp") and "50071 mapped" in line for line in op.logs)
    net = op.finish()
    assert router.maps == {} and op.tr_calls == ["add_job", "close_job"] and net["mapping"]["m5"]["cleanup"]["clean"] is True
    assert net["mapping"]["m5"]["unmap"] == {"removed": [50071, 50072], "outstanding": []}
    n = len(router.calls)
    again = op.finish()
    assert len(router.calls) == n and op.tr_calls == ["add_job", "close_job"] and again["mapping"]["m5"]["cleanup"]["clean"] is True
    assert not list((tmp_path / "agent").glob("mappings_operator_*"))


def test_a_step_of_the_end_that_fails_does_not_stop_the_others(tmp_path, monkeypatch):
    from nocturne.net.client import TrackerError
    router = CountingRouter()
    op = operator_for(tmp_path, monkeypatch, (50071, 50072), router)
    op.open_job()

    def down(job):
        raise TrackerError("the tracker is gone")

    op.tr.close_job = down
    op.sh = lambda *a, **k: (_ for _ in ()).throw(OSError("no shell"))
    net = op.finish(paths={"bad": object()})                 # also a path record that cannot be read
    assert router.maps == {} and net["mapping"]["m5"]["cleanup"]["clean"] is True and net["relay"] is None
    assert any("closing the job at the tracker failed" in line for line in op.logs)


def test_what_a_killed_operator_left_is_removed_before_the_next_run_maps(tmp_path):
    import json
    import os
    import subprocess
    import sys
    from nocturne.net import netrun

    class Router:
        name = "upnp"

        def __init__(self):
            self.removed = []

        def remove(self, port, outer=None):
            self.removed.append((port, outer))

    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait()
    state = lambda port: json.dumps({"mappings": [{"port": port, "outer": port, "backend": "upnp", "job": "old", "t": 1.0}]})      # noqa: E731
    (tmp_path / f"mappings_operator_old.{done.pid}.json").write_text(state(50071))             # its operator is gone
    (tmp_path / f"mappings_operator_live.{os.getpid()}.json").write_text(state(50072))         # its operator is this process
    (tmp_path / "mappings_operator_older.json").write_text(state(50073))                       # a file of before the pid was in the name
    (tmp_path / "mappings.json").write_text(state(50074))                                      # the agent's own file is not the operator's
    router, logs = Router(), []
    out = netrun.operator_leftovers(logs.append, str(tmp_path), [router])
    assert sorted(router.removed) == [(50071, 50071), (50073, 50073)] and [o["removed"] for o in out] == [True, True]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mappings.json", f"mappings_operator_live.{os.getpid()}.json"]
    assert netrun.operator_leftovers(logs.append, str(tmp_path), [router]) == []


def test_without_the_mapped_and_reverse_steps_no_router_is_asked_or_listed():
    from nocturne.net import netrun
    tr = FakeTracker()
    th = {"addrs": {"lan": ["192.168.1.9"]}, "observed": "84.228.10.20"}
    cand, note, mapper = netrun.host_candidate("guest", [50071], {}, th, {"observed": "84.228.10.20"}, [], True, False, False, tr, "run1")
    assert tr.calls == [] and note is None and mapper is None and cand["mapped"] == {}


def test_progress_lines_are_what_the_pages_parse():
    from nocturne.net.shipview import ship_progress
    lines = []
    t = [100.0]
    import time
    real = time.time
    try:
        time.time = lambda: t[0]
        p = shipping.progress_log(lines.append, every_s=2.0)
        p("s1/0", 0, 4000, 10000)
        t[0] = 101.0
        p("s1/0", 1000, 4000, 10000)                                   # inside the 2 s window after the first line: printed (first progress)
        t[0] = 101.5
        p("s1/0", 1500, 4000, 10000)                                   # not printed
        t[0] = 104.0
        p("s1/0", 4000, 4000, 10000, True)
    finally:
        time.time = real
    assert len(lines) == 3 and lines[0].startswith("[ship] need s1/0 4000 of 10000 bytes")
    got = ship_progress(lines)
    assert got == [{"rank": "s1/0", "sent": 4000, "need": 4000, "total": 10000, "mb_per_s": pytest.approx(0.0, abs=0.01), "left_s": 0, "done": True}]


# ---- the plan of a run between homes: the path per pair and the weights to ship (B6, B7) --------------------------------
def test_a_link_profile_per_path_type_puts_the_paths_into_the_plan(tmp_path):
    import json
    from pathlib import Path

    from nocturne.engines.torch_tp import autoplan
    from nocturne.placement import table

    from .test_session12_planner import PEERS, Q7B, S12
    base = json.loads((S12 / "links_s11.json").read_text())
    kw = dict(peers=PEERS, budgets={"m5": 7.0, "gtx": 6.5, "air": 6.0}, dims=Q7B, profiles_file=str(S12 / "hand_timing_7b.json"),
              workload_tokens_file=str(S12 / "workload_w1_tokens_7b.json"), log=lambda *a: None)
    plain = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 2, links_file=str(S12 / "links_s11.json"), **kw)
    assert not {"paths", "ship", "path_lines"} & set(plain["summary"])              # a LAN link profile: the summary of before
    assert "Paths of the chosen layout" not in table.md_text(plain["rows"], plain["summary"]["k_max"], plain["summary"])
    typed = dict(base, links={k: dict(v, path="relay" if "air" in k else "mapped", relay_local="m5" in k) for k, v in base["links"].items()})
    f = tmp_path / "links_paths.json"
    f.write_text(json.dumps(typed))
    with pytest.raises(ValueError, match="which this run may not take"):       # a LAN plan does not take a relay link from a file
        autoplan.auto_plan(["m5", "gtx", "air"], "m7", 2, links_file=str(f), **kw)
    out = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 2, links_file=str(f), steps=["lan", "mapped", "reverse", "relay"], **kw)
    s = out["summary"]
    assert [r["layout"] for r in out["rows"] if r["chosen"]] == [r["layout"] for r in plain["rows"] if r["chosen"]]      # the same rates: the same choice
    hosts = set(out["result"].chosen.hosts)
    assert {(p["a"], p["b"]) for p in s["paths"]} and all(p["path"] in ("relay", "mapped") for p in s["paths"])
    assert {x["host"] for x in s["ship"]} == hosts and next(x for x in s["ship"] if x["host"] == "m5")["path"] == "local"
    far = [x for x in s["ship"] if x["host"] != "m5"]
    assert all(x["bytes"] > 1e8 and x["s"] == x["bytes"] / 1e6 / x["mb_per_s"] for x in far)
    assert abs(sum(x["bytes"] for x in s["ship"]) - (sum(out["mb"].layer_bytes) + out["mb"].embed_bytes + out["mb"].head_bytes)) < 1e6
    md = table.md_text(out["rows"], s["k_max"], s)
    assert "Paths of the chosen layout" in md and any(line.startswith("- ship to ") for line in md.splitlines())
    if "air" in hosts:
        assert any("relayed through the tracker host" in line for line in s["path_lines"])
    files = autoplan.write(out, tmp_path / "plan")
    assert json.loads(Path(files["json"]).read_text())["summary"]["path_lines"] == s["path_lines"]


def test_the_net_flags_are_off_and_absent_from_the_record_of_a_run_without_them():
    import types
    from pathlib import Path

    from nocturne.engines.torch_tp import hybrid_run
    from nocturne.engines.torch_tp.hybrid_run import PLANNER_ARGS, S13_ARGS, S14_ARGS
    assert S14_ARGS == {"tracker": None, "paths": None, "ship_only": False, "relay_cap_gib": None,
                        "fresh": False, "no_checks": False, "registry": None}          # the last three: part 1, the registry
    plain = types.SimpleNamespace(placement="p.yaml", auto=False, dtype="bfloat16", **{k: None for k in PLANNER_ARGS if k != "auto" and k not in S14_ARGS}, **S13_ARGS, **S14_ARGS)
    got = hybrid_run.record_args(plain)
    assert not set(got) & set(S14_ARGS) and not set(got) & set(S13_ARGS) and got["placement"] == "p.yaml"
    net = types.SimpleNamespace(**{**vars(plain), "tracker": "127.0.0.1:50080", "paths": "relay", "ship_only": True})
    assert {k: v for k, v in hybrid_run.record_args(net).items() if k in S14_ARGS} == {"tracker": "127.0.0.1:50080", "paths": "relay", "ship_only": True}
    src = (Path(hybrid_run.__file__)).read_text()
    for flag in ("--tracker", "--paths", "--ship-only", "--relay-cap-gib"):
        assert f'"{flag}"' in src


def prober(tr, logs):
    from nocturne.net import netlinks
    pr = netlinks.Prober.__new__(netlinks.Prober)
    th = {"addrs": {"lan": ["192.168.1.9"]}, "observed": "84.228.10.20", "state": "online"}
    pr.tr, pr.log, pr.hosts, pr.cleanup = tr, logs.append, ["a", "b"], []
    pr.who, pr.tracker_addr, pr.tracker_hosts = {"observed": "127.0.0.1", "bind": ["127.0.0.1"], "local": True}, ("127.0.0.1", 50080), {"a": th, "b": th}
    pr.peers = {h: {"agent": True, "bind": "192.168.1.9"} for h in ("a", "b")}
    probe = {"rtt_median_ns": 2e6, "rtt_min_ns": 1e6, "out": {"mb_per_s": 5.0}, "back": {"mb_per_s": 4.0}}
    pr.end = lambda host, net, link, dial, mib: {"path": net["steps"][0], "probe": probe, "record": {}, "mib": mib}
    return pr


class ProbeTracker(FakeTracker):
    def add_job(self, job, token, cap=None):
        self.calls.append(("-", "add_job"))

    def close_job(self, job):
        self.calls.append(("-", "close_job"))
        return {}

    def call(self, *a, **k):
        return {}


def test_a_link_probe_that_cannot_unmap_says_so_with_the_evidence(tmp_path, monkeypatch):
    """H8. The probe measured its link, and the unmap order of one host failed."""
    from nocturne.net import netlinks, netrun
    monkeypatch.setattr(netrun, "OPERATOR_STATE", str(tmp_path / "agent"))
    logs = []
    tr = ProbeTracker(lose={"unmap_ports"}, keep=True)
    pr = prober(tr, logs)
    res = pr.run(["mapped"], 2)
    assert res["by_path"]["a -> b"]["mapped"]["mb_per_s"] == 5.0                 # the measurement itself is good
    assert [(c["host"], c["ports"], c["step"]) for c in res["cleanup"]] == [("a", [netlinks.PORTS[0]], "mapped"), ("b", [netlinks.PORTS[1]], "mapped")]
    for c in res["cleanup"]:
        assert c["job"].startswith("lp-") and c["pair"] == ["a", "b"] and "no result" in c["unmap"]["error"]
        assert c["router_before"]["list"] is not None and c["router_after"]["list"] is not None and c["router_during"]["held"]
        assert c["cleanup"]["clean"] is False and c["cleanup"]["left"] == c["ports"]
    assert res["left"] == res["cleanup"] and [op for _, op in tr.calls][-1] == "close_job"
    assert sum("warning: host" in line and "still has a port mapping of this run" in line for line in logs) == 2
    assert not any("84.228.10.20" in line for line in logs)


def test_a_link_probe_that_unmaps_records_a_clean_router_and_reverse_maps_like_a_run(tmp_path, monkeypatch):
    from nocturne.net import netrun
    monkeypatch.setattr(netrun, "OPERATOR_STATE", str(tmp_path / "agent"))
    logs = []
    tr = ProbeTracker()
    res = prober(tr, logs).run(["reverse", "relay"], 2)
    ops = [op for _, op in tr.calls]
    assert ops.count("map_ports") == 2 and ops.count("unmap_ports") == 2            # the reverse step asks the routers as a run does; relay does not
    assert [c["cleanup"]["clean"] for c in res["cleanup"]] == [True, True] and res["left"] == [] and {e["outer"] for e in tr.table} == {6881}
    assert all(c["step"] == "reverse" for c in res["cleanup"])


def test_the_probe_command_exits_with_2_when_a_mapping_is_left(tmp_path, monkeypatch, capsys):
    import json
    from nocturne.net import netlinks, netrun
    monkeypatch.setattr(netrun, "OPERATOR_STATE", str(tmp_path / "agent"))
    tr = ProbeTracker(keep=True)
    ready = prober(tr, [])
    monkeypatch.setattr(netlinks, "Prober", lambda *a, **k: ready)
    rc = netlinks.main(["--tracker", "127.0.0.1:50080", "--hosts", "a,b", "--paths", "mapped", "--out", str(tmp_path / "links.json"),
                        "--cleanup-out", str(tmp_path / "cleanup.json")])
    out = capsys.readouterr().out
    assert rc == 2 and "left a port mapping on the router of a" in out and "left a port mapping on the router of b" in out
    public = json.loads((tmp_path / "links.json").read_text())
    assert [c["cleanup"]["clean"] for c in public["cleanup"]] == [False, False] and "router_before" not in public["cleanup"][0]
    assert json.loads((tmp_path / "cleanup.json").read_text())[0]["router_after"]["list"]


# ---- the review of a17024d, H9: what a volunteer's host may put into the run folder ----------------------------------
def tar_of(files: dict, compress: str = "") -> bytes:
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:" + compress) as tf:
        for name, body in files.items():
            if body is None:
                info = tarfile.TarInfo(name)
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tf.addfile(info)
                continue
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tf.addfile(info, io.BytesIO(body))
    return buf.getvalue()


def test_a_collected_archive_cannot_replace_the_operators_files_or_another_hosts(tmp_path):
    from nocturne.engines.torch_tp.operate import rank_files, safe_extract
    run = tmp_path / "run"
    run.mkdir()
    (run / "coordinator_record.json").write_text("the coordinator's own")
    (run / "rank_s1_0.log").write_text("already here")
    mine = rank_files(["s2/0"])
    assert mine == {"rank_s2_0.log", "timeline_s2_0.jsonl.gz", "samples_rank_s2_0.jsonl.gz"}
    for host in ("b", "c"):
        refused = []
        got = safe_extract(tar_of({"coordinator_record.json": b"forged", "record.json": b"forged", "run_card.html": b"<script>", "notes.txt": host.encode(),
                                   "rank_s1_0.log": b"another host's rank", "rank_s2_0.log": b"log of " + host.encode(), "../up.txt": b"x",
                                   "link.txt": None, ".hidden": b"x"}),
                           run, allow=mine, overwrite=False, extras=run / f"from_{host}", refused=refused)
        assert got == (["rank_s2_0.log"] if host == "b" else [])           # the second host cannot replace the first one's file either
        assert ("rank_s2_0.log", "a file of that name exists and is kept") in refused or host == "b"
    assert (run / "coordinator_record.json").read_text() == "the coordinator's own" and (run / "rank_s1_0.log").read_text() == "already here"
    assert (run / "rank_s2_0.log").read_text() == "log of b" and not (run / "record.json").exists() and not (run / "run_card.html").exists()
    assert (run / "from_b" / "notes.txt").read_text() == "b" and (run / "from_c" / "notes.txt").read_text() == "c"      # both hosts' own files survive, apart
    assert (run / "from_b" / "run_card.html").exists() and not (tmp_path / "up.txt").exists() and not (run / "from_b" / "link.txt").exists()
    assert sorted(p.name for p in run.iterdir()) == ["coordinator_record.json", "from_b", "from_c", "rank_s1_0.log", "rank_s2_0.log"]


def test_extraction_has_a_budget_of_members_and_of_bytes_and_reads_no_compressed_stream(tmp_path):
    import tarfile
    from nocturne.engines.torch_tp.operate import safe_extract
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(ValueError, match="holds 5 members, more than 4: nothing was unpacked"):
        safe_extract(tar_of({f"f{i}.txt": b"x" for i in range(5)}), run, max_members=4)
    with pytest.raises(ValueError, match="unpacks to 3000 bytes, more than 2048: nothing was unpacked"):
        safe_extract(tar_of({"a.bin": b"x" * 1000, "b.bin": b"y" * 2000}), run, max_bytes=2048)
    with pytest.raises(tarfile.TarError):
        safe_extract(tar_of({"a.txt": b"x" * 100000}, "gz"), run)            # a small stream that grows when read
    assert list(run.iterdir()) == []
    assert safe_extract(tar_of({"a.bin": b"x" * 1000, "b.bin": b"y" * 1000}), run, max_bytes=2048, max_members=2) == ["a.bin", "b.bin"]
    assert safe_extract(tar_of({"a.bin": b"new"}), run) == ["a.bin"] and (run / "a.bin").read_bytes() == b"new"      # a host of the operator's own, as before


def test_the_operator_takes_from_an_agent_host_only_its_ranks_files(tmp_path, monkeypatch):
    from nocturne.net import netrun
    router, guest = CountingRouter(), FakeTracker()
    pl, peers, Tr = net_env(tmp_path, monkeypatch, (50071, 50072), router, guest)
    logs = []
    op = netrun.NetOperator(pl, peers, tmp_path / "run", ("127.0.0.1", 50080), ("relay",), tag="unit", log=logs.append, ship_weights=True)
    op.sh = lambda *a, **k: None
    (tmp_path / "run" / "coordinator_record.json").write_text("the coordinator's own")
    name = next(s.name for s in op.slots if s.host == "guest").replace("/", "_")
    blob = tar_of({"coordinator_record.json": b"forged", f"rank_{name}.log": b"its log", "evil.html": b"<script>"})
    op.tr.run = lambda host, o, args, timeout: {"files": [], "bytes": len(blob)}
    op.tr.get_blob = lambda tag, host: blob
    monkeypatch.setattr(netrun.Operator, "collect", lambda self: {})
    assert op.collect() == {"guest": [f"rank_{name}.log"]}
    run = tmp_path / "run"
    assert (run / "coordinator_record.json").read_text() == "the coordinator's own" and not (run / "evil.html").exists()
    assert (run / "from_guest" / "evil.html").exists() and (run / "from_guest" / "coordinator_record.json").read_bytes() == b"forged"
    assert any("not taken" not in line and "1 run files from guest" in line for line in logs)


def test_a_worker_with_other_networking_code_is_refused_before_any_port_is_mapped(tmp_path, monkeypatch):
    """The review of a17024d, M15: two source trees that differ only in the port mapper."""
    import shutil
    from nocturne.net import PACKAGE, code_hashes, netrun
    mine = code_hashes()
    other = tmp_path / "pkg"
    for d in ("engines/torch_tp", "net", "worker_agent"):
        shutil.copytree(PACKAGE / d, other / d, ignore=shutil.ignore_patterns("__pycache__"))
    assert code_hashes(other) == mine
    (other / "net" / "portmap.py").write_text((other / "net" / "portmap.py").read_text() + "\n# an older mapper\n")
    theirs = code_hashes(other)
    assert theirs["engine"] == mine["engine"] and theirs["net"] != mine["net"]
    router, guest = CountingRouter(), FakeTracker()
    pl, peers, Tr = net_env(tmp_path, monkeypatch, (50071, 50072), router, guest, guest_code=theirs)
    op = netrun.NetOperator(pl, peers, tmp_path / "run", ("127.0.0.1", 50080), ("lan", "mapped", "relay"), tag="unit", log=lambda *a: None, ship_weights=True)
    with pytest.raises(RuntimeError, match="code on a worker differs from the operator's: guest: net "):
        op.open_job()
    assert router.calls == [] and guest.calls == [] and Tr.calls == []          # no router, no order, no job
    with pytest.raises(RuntimeError, match="guest: engine None"):
        netrun.check_code({"guest"}, {"guest": {"inventory": {"os": "Linux"}}})         # an agent of before the hashes were announced


def test_private_files_are_narrowed_and_a_rejected_placement_leaves_none(tmp_path, monkeypatch):
    """The review of a17024d, L2."""
    import os
    import yaml
    from nocturne.net import netrun
    monkeypatch.setattr(netrun, "NET_DIR", str(tmp_path / "net"))
    (tmp_path / "net").mkdir()
    old = tmp_path / "net" / "peers_x.yaml"
    old.write_text("old")
    os.chmod(old, 0o644)                                            # a file of an earlier day with wide permissions
    assert netrun.private_file("peers_x.yaml", "new") == str(old) and old.read_text() == "new" and old.stat().st_mode & 0o777 == 0o600
    old.unlink()
    router = CountingRouter()
    pl, peers, Tr = net_env(tmp_path, monkeypatch, (50071, 50072), router)
    bad = yaml.safe_load((tmp_path / "pl.yaml").read_text())
    bad["stages"][1]["ranks"][0]["port"] = 50071                    # the same port twice on one host: the plan is rejected
    (tmp_path / "pl.yaml").write_text(yaml.safe_dump(bad))
    with pytest.raises(Exception):
        netrun.NetOperator(pl, peers, tmp_path / "run", ("127.0.0.1", 50080), ("relay",), tag="unit", log=lambda *a: None)
    assert list((tmp_path / "net").iterdir()) == []


def test_token_files_are_removed_by_their_exact_names_and_a_failure_is_said(tmp_path, monkeypatch):
    router = CountingRouter()
    op = operator_for(tmp_path, monkeypatch, (50071, 50072), router, steps=("relay",))
    seen = []

    class Failed:
        returncode, stderr = 1, b"rm: Permission denied"

    op.sh = lambda host, cmd, *a, **k: seen.append(cmd) or Failed()
    op.open_job()
    op.finish()
    net = str(tmp_path / "net")
    assert seen == [f"rm -f {net}/unit.token {net}/unit.0.json {net}/unit.1.json"] and "*" not in seen[0]      # tag unit.2 is another run's
    assert any("removing the token files on m5 failed" in line and "may still be there" in line for line in op.logs)


@pytest.mark.parametrize("ship_only", [True, False])
def test_a_ship_only_run_asks_the_ranks_to_hash_a_slice_they_already_hold(tmp_path, monkeypatch, ship_only):
    """The review of a17024d, M13: a cache hit of the right size is rehashed in a ship-only run; a plain run keeps its default."""
    from nocturne.engines.torch_tp import hybrid_run
    from nocturne.net import netrun
    pl, peers, Tr = net_env(tmp_path, monkeypatch, (50071, 50072), CountingRouter(), FakeTracker())
    seen = {}

    class Op(netrun.NetOperator):
        sh = lambda self, *a, **k: None                 # noqa: E731

        def job(self, prompts, **opts):
            seen.update(opts)
            raise RuntimeError("stop here")

    monkeypatch.setattr(netrun, "NetOperator", Op)
    monkeypatch.setattr(hybrid_run, "host_preflight", lambda *a, **k: {"hosts": {}, "budget": None, "compute_dtype": None})
    monkeypatch.setattr(hybrid_run, "preflight", lambda op, *a, **k: {"hosts": {op.coord: {"model_sha256": "x"}}})
    monkeypatch.setattr(hybrid_run, "load_prompts", lambda *a: [])
    with pytest.raises(RuntimeError, match="stop here"):
        hybrid_run.main(["--placement", pl, "--peers", peers, "--run-id", "M13", "--session-dir", str(tmp_path / "s"), "--tracker", "127.0.0.1:50080",
                         "--ship-weights"] + (["--ship-only"] if ship_only else []))
    assert seen["verify_cache"] is ship_only and seen.get("ship_only", False) is ship_only


def test_a_dead_operators_file_does_not_take_a_port_a_live_run_holds(tmp_path):
    """The review of a17024d, M4: a dead and a live operator file name the same port. The live owner keeps its mapping.
    A file whose pid went to a younger process is a dead operator's file."""
    import json
    import os
    import subprocess
    import sys
    from nocturne.net import netrun

    class Router:
        name = "upnp"

        def __init__(self):
            self.removed = []

        def remove(self, port, outer=None):
            self.removed.append(port)

    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait()
    state = lambda port: json.dumps({"mappings": [{"port": port, "outer": port, "backend": "upnp", "job": "j", "t": 1.0}]})      # noqa: E731
    (tmp_path / f"mappings_operator_old.{done.pid}.json").write_text(state(50071))
    live = tmp_path / f"mappings_operator_live.{os.getpid()}.json"
    live.write_text(state(50071))
    router = Router()
    netrun.operator_leftovers(lambda s: None, str(tmp_path), [router])
    assert router.removed == [] and live.exists()                       # the port is the live run's now
    reused = tmp_path / f"mappings_operator_gone.{os.getpid()}.json"
    reused.write_text(state(50073))
    os.utime(reused, (1.0, 1.0))                                        # written long before this process started
    netrun.operator_leftovers(lambda s: None, str(tmp_path), [router])
    assert router.removed == [50073] and not reused.exists() and live.exists()


def test_the_operator_renews_its_own_mappings_while_a_run_lasts(tmp_path, monkeypatch):
    """The review of a17024d, M6: the operator's own mapper has a renewal loop, like the agent's; the end of the run stops it."""
    op = operator_for(tmp_path, monkeypatch, (50071, 50072), CountingRouter())
    op.open_job()
    mapper, calls = op.mappers["m5"], []
    renew, mapper.renew_due = mapper.renew_due, lambda: calls.append("renew")
    waits = iter([False, False, True])
    wait, op.renew_stop.wait = op.renew_stop.wait, lambda s: next(waits)
    op._renew()
    assert calls == ["renew", "renew"]
    mapper.renew_due, op.renew_stop.wait = renew, wait
    op.finish()
    assert op.renew_stop.is_set()


def test_a_shell_host_dials_the_tracker_the_operator_uses_when_the_tracker_is_elsewhere(monkeypatch):
    """ADR-011: with the tracker on another machine, a process of the operator's own host must not look for it on loopback."""
    from types import SimpleNamespace
    from nocturne.net import netlinks, netrun
    assert netrun.tracker_is_here("127.0.0.1") and not netrun.tracker_is_here("203.0.113.9") and not netrun.tracker_is_here("no.such.name.invalid")
    op = SimpleNamespace(tracker_addr=("203.0.113.9", 50080), who={"bind": ["192.168.1.219"], "local": True}, agent_hosts={"air"}, is_local=lambda h: h == "m5")
    assert netrun.NetOperator.tracker_for(op, "m5") == ["203.0.113.9", 50080]
    assert netrun.NetOperator.tracker_for(op, "gtx") == ["203.0.113.9", 50080]
    here = SimpleNamespace(tracker_addr=("127.0.0.1", 50080), who={"bind": ["192.168.1.242"], "local": True}, agent_hosts={"air"}, is_local=lambda h: h == "m5")
    assert netrun.NetOperator.tracker_for(here, "m5") == ["127.0.0.1", 50080]          # the tracker on the operator's machine: as before
    assert netrun.NetOperator.tracker_for(here, "gtx") == ["192.168.1.242", 50080]
    pr = SimpleNamespace(tracker_addr=("203.0.113.9", 50080), who={"bind": ["192.168.1.219"]}, local=lambda h: h == "m5", agent=lambda h: h == "air")
    assert netlinks.Prober.tracker_for(pr, "m5") == ["203.0.113.9", 50080]
