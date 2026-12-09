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
    """An agent host's answers to the operator's orders, with a router table that follows map_ports and stop_run."""

    def __init__(self):
        self.calls, self.table = [], [{"outer": 6881, "proto": "UDP", "lan": "192.168.1.30", "inner": 6881, "desc": "console", "lease_s": 0}]

    def run(self, host, op, args, timeout):
        self.calls.append((host, op))
        if op == "list_ports":
            return {"backend": "upnp", "list": list(self.table), "ours": [e for e in self.table if e["desc"] == "nocturne"], "held": [], "why": None}
        if op == "map_ports":
            self.table += [{"outer": p, "proto": "TCP", "lan": "192.168.1.9", "inner": p, "desc": "nocturne", "lease_s": 7200} for p in args["ports"]]
            return {"backend": "upnp", "nat": "home", "router_external": "84.228.10.20",
                    "ports": {str(p): {"port": p, "public": ["84.228.10.20", p], "why": None} for p in args["ports"]}}
        if op == "unmap_ports":
            self.table = [e for e in self.table if not (e["desc"] == "nocturne" and e["outer"] in args["ports"])]
            return {"removed": args["ports"]}
        raise AssertionError(op)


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
    netrun.routers_after(mapping, {}, tr)                              # the run ended, but the agent did not remove its mappings
    assert mapping["guest"]["cleanup"]["clean"] is False and mapping["guest"]["cleanup"]["left"] == [50071, 50072] and "cleanup" not in mapping["air"]
    assert any(x.startswith("warning: host guest still has a port mapping of this run") for x in paths_text({"paths": [], "mapping": mapping}))
    netrun.unmap_agents(mapping, {"guest"}, tr, "run1")              # what finish() does on every way out, also after a failed setup
    assert tr.calls[-1] == ("guest", "unmap_ports")
    netrun.routers_after(mapping, {}, tr)
    c = mapping["guest"]["cleanup"]
    assert c["clean"] is True and (c["entries_before"], c["entries_after"]) == (1, 1) and mapping["guest"]["router_after"]["list"] == note["router_before"]["list"]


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
    out = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 2, links_file=str(f), **kw)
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
    assert S14_ARGS == {"tracker": None, "paths": None, "ship_only": False, "relay_cap_gib": None}
    plain = types.SimpleNamespace(placement="p.yaml", auto=False, dtype="bfloat16", **{k: None for k in PLANNER_ARGS if k != "auto"}, **S13_ARGS, **S14_ARGS)
    got = hybrid_run.record_args(plain)
    assert not set(got) & set(S14_ARGS) and not set(got) & set(S13_ARGS) and got["placement"] == "p.yaml"
    net = types.SimpleNamespace(**{**vars(plain), "tracker": "127.0.0.1:50080", "paths": "relay", "ship_only": True})
    assert {k: v for k, v in hybrid_run.record_args(net).items() if k in S14_ARGS} == {"tracker": "127.0.0.1:50080", "paths": "relay", "ship_only": True}
    src = (Path(hybrid_run.__file__)).read_text()
    for flag in ("--tracker", "--paths", "--ship-only", "--relay-cap-gib"):
        assert f'"{flag}"' in src
