"""The tracker mode of the dashboard (docs/DASHBOARD.md section 13) against a tracker on loopback with announced hosts.
Run: .venv/bin/python -m pytest tests/dashboard/test_tracker_mode.py"""
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from nocturne.dashboard import jobs, planner, regview, runs, trackerview
from nocturne.dashboard.server import App, serve
from nocturne.dashboard.store import Store
from nocturne.dashboard.trackerview import TrackerView
from nocturne.net.client import Tracker

from ..tracker.util import TrackerThread

KEY = "cd" * 32
MINE = {"engine": "e1", "net": "n1", "compute": "c1"}
PEERS = ("peers:\n  m5: {host: m5.local, ssh: null, bind: 192.168.1.5, backend: metal, mem_gb: 24}\n"
         "  gtx: {host: gtx.local, ssh: gtx, bind: 192.168.1.7, backend: cuda, mem_gb: 8}\n")


def announce(tr, host, code=None, lan="192.168.1.9", **inv):
    return tr.announce({"host": host, "agent_version": 1, "addrs": {"lan": [lan]},
                        "inventory": dict({"os": "Linux", "backend": "cuda", "gpu_gb": 6, "hostname": host + "-pc", "code": code or MINE}, **inv)})


class NotOperator:
    """A tracker client of a machine the tracker does not count as its operator."""
    def __init__(self, tr):
        self.tr = tr

    def call(self, method, path, **kw):
        out = self.tr.call(method, path, **kw)
        return dict(out, local=False) if path == "/api/whoami" else out


@pytest.fixture()
def tt(tmp_path):
    t = TrackerThread(tmp_path, gone_s=30.0)
    yield t
    t.stop()


@pytest.fixture()
def env(tt, tmp_path):
    peers = tmp_path / "peers.yaml"
    peers.write_text(PEERS)
    tr = Tracker("127.0.0.1", tt.port, key=KEY)
    announce(tr, "lior")
    announce(tr, "lior2", code=dict(MINE, net="other"), lan="192.168.1.10")
    view = TrackerView(("127.0.0.1", tt.port), str(peers), str(tmp_path / "copy.sqlite"), own_code=MINE)
    yield {"tt": tt, "tr": tr, "peers": str(peers), "view": view, "tmp": tmp_path}
    tr.close()


def call(url, data=None):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"X-Nocturne-Dashboard": "1", "Content-Type": "application/json"} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


# ---- pure -----------------------------------------------------------------------------------------------------------
def test_the_three_hashes_of_a_host_are_named_one_by_one():
    assert trackerview.code_state(MINE, dict(MINE))["text"] == "equal"
    off = trackerview.code_state(MINE, dict(MINE, net="x", compute="y"))
    assert off["engine"] is True and off["net"] is False and off["text"] == "differs: net, compute"
    part = trackerview.code_state(MINE, {"engine": "e1"})
    assert part["net"] is None and part["text"] == "equal (net, compute not announced)"
    assert trackerview.code_state(MINE, None)["text"] == "not announced"


def test_a_home_is_named_by_its_hosts_and_never_by_an_address():
    home = {"m5": "tracker-lan", "air": "tracker-lan", "lior": "84.0.0.9", "lior2": "84.0.0.9", "pc": "31.0.0.2", "ghost": None}
    got = trackerview.home_labels(home, "m5")
    assert got["air"] == {"label": "the operator's home", "with": ["m5"], "known": True}
    assert got["lior"]["label"] == "another home (1)" and got["lior"]["with"] == ["lior2"] and got["pc"]["label"] == "another home (2)"
    assert got["ghost"] == {"label": "not known", "with": [], "known": False}
    assert "84.0.0.9" not in json.dumps(got) and "31.0.0.2" not in json.dumps(got)
    assert trackerview.home_labels({"a": "tracker-lan"}, "m5")["a"]["label"] == "the tracker's home"


def test_the_merged_list_keeps_a_peers_entry_and_adds_the_hosts_of_the_tracker():
    peers = {"peers": {"m5": {"ssh": None}, "gtx": {"ssh": "gtx", "backend": "cuda"}, "lior": {"agent": True, "mem_gb": 5}}}
    hosts = [{"host": "gtx", "inventory": {"backend": "cpu"}, "addrs": {"lan": ["10.0.0.1"]}},
             {"host": "lior", "inventory": {"backend": "cuda", "gpu_gb": 6, "os": "Linux"}, "addrs": {"lan": ["10.0.0.2"]}},
             {"host": "new", "inventory": {"backend": "metal", "ram_gb": 16, "os": "Darwin"}, "addrs": {}}]
    got = trackerview.merged(peers, hosts)["peers"]
    assert got["gtx"] == {"ssh": "gtx", "backend": "cuda"}                     # written by hand: stays, reached over ssh
    assert got["lior"]["agent"] and got["lior"]["mem_gb"] == 5 and got["lior"]["bind"] == "10.0.0.2" and "ssh" not in got["lior"]
    assert got["new"]["agent"] and got["new"]["backend"] == "metal" and got["new"]["os"] == "macos" and got["new"]["mem_gb"] == 16
    assert [trackerview.reach_of(got[n]) for n in ("m5", "gtx", "lior")] == ["this machine", "ssh on the LAN", "agent"]


def test_a_pair_row_gives_the_path_a_run_takes_now_and_what_else_was_measured():
    now = 2000.0
    by = {"m5 -> lior": {"relay": {"path": "relay", "rtt_ms": 40.0, "mb_per_s": 2.0, "t": now - 60, "time": now - 60},
                         "reverse": {"path": "reverse", "rtt_ms": 12.0, "mb_per_s": 9.0, "t": now - 30, "time": now - 30}},
          "lior -> m5": {"reverse": {"path": "reverse", "rtt_ms": 12.0, "mb_per_s": 4.0, "t": now - 30, "time": now - 30}}}
    rows = trackerview.pair_rows(["lior", "m5", "pc"], by, lambda a, b: False, now)
    assert len(rows) == 1 and rows[0]["a"] == "lior" and rows[0]["b"] == "m5" and rows[0]["path"] == "reverse"
    assert rows[0]["out_mb_per_s"] == 4.0 and rows[0]["back_mb_per_s"] == 9.0 and rows[0]["measured"] == ["reverse", "relay"]
    assert rows[0]["one_home"] is False and rows[0]["age_s"] == pytest.approx(30.0)
    assert rows[0]["paths"] == ["reverse", "reverse"] and rows[0]["ages"] == [pytest.approx(30.0), pytest.approx(30.0)]
    # review of part 7, L1: 99 MB/s there on the LAN and 1 MB/s back through the relay is not one LAN row
    by = {"m5 -> lior": {"lan": {"path": "lan", "rtt_ms": 2.0, "mb_per_s": 99.0, "t": now - 30, "time": now - 30}},
          "lior -> m5": {"relay": {"path": "relay", "rtt_ms": 40.0, "mb_per_s": 1.0, "t": now - 600, "time": now - 600}}}
    row = trackerview.pair_rows(["lior", "m5"], by, lambda a, b: True, now)[0]
    assert row["path"] == "mixed" and row["paths"] == ["relay", "lan"] and (row["out_mb_per_s"], row["back_mb_per_s"]) == (1.0, 99.0)
    assert row["ages"] == [pytest.approx(600.0), pytest.approx(30.0)] and row["age_s"] == pytest.approx(600.0)      # the older of the two
    js = (Path(trackerview.__file__).parent / "static" / "app.js").read_text()
    assert 'x.path === "mixed" ? `there: ${PATH_NAME[x.paths[0]]' in js and "back ${ageOf(x.ages[1])" in js


def test_the_phase_of_a_net_mode_run_is_read_from_the_last_marker_of_its_log():
    log = ["10:00:00 [map] m5: asking the router", "10:00:01 [ship] manifests of 2 ranks", "10:00:03 [net] link c1 s0/0 to s1/0: reverse",
           "10:00:04 [ship] need s1/0 4000000 bytes", "10:00:05 [ship] progress s1/0 10 of 100"]
    seen = [jobs.phase_of(log[:i]) for i in range(len(log) + 1)]
    assert seen[0] == "starting" and seen[1] == "opening ports" and seen[2] == "hashing the weights" and seen[3] == "connecting the hosts"
    assert seen[5] == "shipping weights"
    assert jobs.phase_of(log + ["10:00:09 [hybrid] all 2 ranks ready"]) == "ranks ready"
    assert jobs.phase_of(log + ["10:00:09 [hybrid] all 2 ranks ready", "10:00:10 [run] a: 12 tokens"]) == "generating"
    assert jobs.phase_of(["plain line"]) == "starting"


def test_the_live_panel_reads_the_log_in_the_folder_the_operator_runs_in(tmp_path, monkeypatch):
    other = tmp_path / "other_checkout"
    d = other / "experiments" / "dashboard" / "runs" / "R9"
    d.mkdir(parents=True)
    (d / "coordinator.log").write_text("10:00:00 [net] listening\n10:00:02 [run] a: 7 tokens\n")
    row = {"pid": 4242, "run_id": "R9", "session_dir": "experiments/dashboard", "subset": 1, "long": 0, "prompts_file": None, "placement": "p.yaml",
           "elapsed_s": 3.0, "cmd": "python -m nocturne.engines.torch_tp.hybrid_run --tracker 127.0.0.1:50080"}
    monkeypatch.setattr(jobs, "active_runs", lambda: [dict(row)])
    got = jobs.live(None, cwd_of=lambda pid: other if pid == 4242 else None)[0]
    assert got["prompts_done"] == 1 and got["tokens_done"] == 7 and got["phase"] == "generating" and got["net"] is True
    blind = jobs.live(None, cwd_of=lambda pid: None)[0]         # the folder of the process is not known: the page's own checkout, no log there
    assert blind["prompts_done"] == 0 and blind["phase"] == "starting"


# ---- the tracker view against a tracker on loopback ---------------------------------------------------------------
def test_one_list_of_the_hosts_of_peers_yaml_and_of_the_tracker(env):
    view = env["view"]
    data = view.peers()
    assert sorted(data["peers"]) == ["gtx", "lior", "lior2", "m5"] and data["peers"]["lior"]["agent"] and not data["peers"]["gtx"].get("agent")
    rows = view.rows(data)["hosts"]
    assert rows["lior"]["reach"] == "agent" and rows["lior"]["on_tracker"] and rows["lior"]["state"] == "online" and rows["lior"]["silent_s"] < 5
    assert rows["lior"]["code"]["text"] == "equal" and rows["lior2"]["code"]["text"] == "differs: net"
    assert rows["gtx"]["reach"] == "ssh on the LAN" and rows["gtx"]["on_tracker"] is False and rows["gtx"]["state"] is None and rows["gtx"]["code"] is None
    assert rows["m5"]["reach"] == "this machine" and rows["m5"]["code"]["text"] == "this machine"
    # on loopback the tracker sees every host at its own address: one home, the operator's
    assert rows["lior"]["home"] == {"label": "the operator's home", "with": ["m5", "lior2"], "known": True} and rows["gtx"]["home"]["known"] is False
    st = view.status()
    assert st["ok"] and st["read_only"] is False and st["why_read_only"] is None and st["registry"].endswith("copy.sqlite")
    j = view.join()
    assert j["line"] == f"curl -fsSL http://127.0.0.1:{env['tt'].port}/join | bash" and j["leave"].endswith("bash -s -- --leave")
    assert [h["host"] for h in j["hosts"]] == ["lior", "lior2"] and j["hosts"][0]["state"] == "online"


def test_the_pairs_of_the_list_come_from_the_link_rows_of_the_tracker(env):
    reg, now = env["tt"].st.reg, time.time()
    reg.put_link("m5", "lior", {"rtt_ms": 23.0, "mb_per_s": 4.1, "time": now - 60}, path="reverse")     # m5 is no host of the tracker's registry
    reg.put_link("lior", "m5", {"rtt_ms": 23.0, "mb_per_s": 9.8, "time": now - 60}, path="reverse")
    reg.put_link("m5", "lior", {"rtt_ms": 61.0, "mb_per_s": 1.2, "time": now - 60}, path="relay")
    view = env["view"]
    pairs = view.rows(view.peers())["pairs"]
    assert [(x["a"], x["b"], x["path"], x["out_mb_per_s"], x["back_mb_per_s"], x["measured"]) for x in pairs] == [("lior", "m5", "reverse", 9.8, 4.1, ["reverse", "relay"])]


def test_a_host_that_announces_later_appears_by_itself_and_a_silent_one_is_gone(tmp_path):
    t = TrackerThread(tmp_path, gone_s=0.6)
    try:
        peers = tmp_path / "peers.yaml"
        peers.write_text(PEERS)
        tr = Tracker("127.0.0.1", t.port, key=KEY)
        view = TrackerView(("127.0.0.1", t.port), str(peers), str(tmp_path / "copy.sqlite"), own_code=MINE)
        assert sorted(view.peers()["peers"]) == ["gtx", "m5"]
        announce(tr, "guest")
        view.snapshot(force=True)
        assert "guest" in view.peers()["peers"] and view.agent_probe("guest")["ok"] is True
        time.sleep(1.0)
        view.snapshot(force=True)
        gone = view.agent_probe("guest")
        assert gone["ok"] is False and gone["detail"].startswith("agent gone, last sign")
        assert view.agent_probe("nobody")["detail"] == "no agent of that name has announced to the tracker"
        tr.close()
    finally:
        t.stop()


def test_without_the_operator_key_the_page_is_read_only_and_says_why(env, monkeypatch):
    tr = Tracker("127.0.0.1", env["tt"].port)
    view = TrackerView(("127.0.0.1", env["tt"].port), env["peers"], str(env["tmp"] / "copy2.sqlite"), client=NotOperator(tr), own_code=MINE)
    view.has_key = False
    st = view.status()
    assert st["ok"] and st["read_only"] is True and "holds no operator key" in st["why_read_only"]
    assert sorted(view.peers()["peers"]) == ["gtx", "lior", "lior2", "m5"]                      # it still reads
    with pytest.raises(jobs.JobError, match="lior: behind an agent, and this page is read only"):
        planner.via_tracker(["m5", "lior"], view)
    assert planner.via_tracker(["m5", "gtx"], view) == ["--registry", view.registry]            # no agent host: the plan needs no order
    en = regview.Enroller(env["peers"], None, background=False, view=view)
    monkeypatch.setattr(en, "active_runs", lambda: [], raising=False)
    with pytest.raises(jobs.JobError, match="lior is behind an agent, and this page is read only"):
        en.start("lior")
    view.has_key = True
    assert "did not accept the operator key" in view.status()["why_read_only"]
    tr.close()


def test_a_tracker_that_is_off_keeps_the_last_list_and_says_so(env):
    view = env["view"]
    assert len(view.snapshot(force=True)["hosts"]) == 2
    env["tt"].stop()
    s = view.snapshot(force=True)
    assert s["ok"] is False and s["error"] and [h["host"] for h in s["hosts"]] == ["lior", "lior2"]
    st = view.status()
    assert st["read_only"] is True and st["why_read_only"] == "the tracker does not answer"
    with pytest.raises(jobs.JobError, match="lior: behind an agent, and this page is read only: the tracker does not answer"):
        planner.via_tracker(["m5", "lior"], view)
    assert view.agent_probe("lior") == {"ts": pytest.approx(time.time(), abs=5), "peer": "lior", "ok": False, "ms": None,
                                                                              "detail": "the tracker does not answer"}


def test_a_plan_and_a_run_go_through_the_tracker_only_when_a_host_is_behind_an_agent(env):
    view = env["view"]
    assert planner.via_tracker(["m5", "gtx"], view) == ["--registry", view.registry]
    assert planner.via_tracker(["m5", "lior"], view) == ["--registry", view.registry, "--tracker", f"127.0.0.1:{env['tt'].port}"]
    assert planner.via_tracker(["m5", "lior"], None) == []


def test_join_now_and_benchmark_of_an_agent_host_are_orders_through_the_tracker(env, monkeypatch):
    view, seen = env["view"], []

    class Proc:
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            pass

    en = regview.Enroller(env["peers"], None, background=False, view=view)
    monkeypatch.setattr(en, "active_runs", lambda: [], raising=False)
    monkeypatch.setattr(en, "popen", lambda argv, **kw: seen.append(argv) or Proc(), raising=False)
    monkeypatch.setattr(en, "log", env["tmp"] / "enroll.log", raising=False)
    at = f"127.0.0.1:{env['tt'].port}"
    en.start("lior")
    assert seen[-1][2:] == ["-m", "nocturne.registry", "--registry", view.registry, "enroll", "--peers", env["peers"], "lior", "--tracker", at]
    en.proc = None
    en.start("lior", bench=True)
    assert seen[-1][4:] == ["--registry", view.registry, "bench", "--peers", env["peers"], "lior", "--budget-s", "0.0", "--tracker", at]
    en.proc = None
    en.start("gtx")                                              # over ssh, and its links to the agent hosts through the tracker
    assert seen[-1][-3:] == ["gtx", "--tracker", at]
    en.proc = None
    with pytest.raises(jobs.JobError, match="no such peer"):
        en.start("nobody")


# ---- the page's API in tracker mode ---------------------------------------------------------------------------------
def test_the_api_of_the_page_in_tracker_mode(env):
    app = App(Store(env["tmp"] / "s.sqlite"), env["peers"], probe_interval=0, view=env["view"])
    app.index = runs.RunIndex(env["tmp"] / "no_experiments")
    srv, url = serve(app, port=0)
    try:
        url = url.rstrip("/")
        code, t = call(url + "/api/tracker")
        assert code == 200 and t["tracker"]["ok"] and t["tracker"]["read_only"] is False
        code, d = call(url + "/api/peers")
        by = {r["name"]: r for r in d["peers"]}
        assert sorted(by) == ["gtx", "lior", "lior2", "m5"] and d["tracker"]["tracker"] == f"127.0.0.1:{env['tt'].port}"
        assert by["m5"]["operator"] and not by["lior"]["operator"] and by["lior"]["agent"] and not by["gtx"]["agent"]
        assert by["lior"]["status"]["ok"] is True and by["lior"]["status"]["detail"].startswith("agent online")
        assert by["lior"]["tracker"]["code"]["text"] == "equal" and by["lior2"]["tracker"]["code"]["net"] is False
        assert by["gtx"]["tracker"]["on_tracker"] is False and by["gtx"]["tracker"]["reach"] == "ssh on the LAN"
        assert "observed" not in json.dumps(d)                                        # the address the tracker saw a host at stays off the page
        code, j = call(url + "/api/join")
        assert j["tracker"]["line"].endswith("/join | bash") and [h["host"] for h in j["tracker"]["hosts"]] == ["lior", "lior2"]
        code, m = call(url + "/api/models")
        ms = {x["name"]: x for x in m["machines"]}
        assert ms["lior"]["agent"] and ms["lior"]["reachable"] and ms["lior"]["reach"] == "agent" and ms["m5"]["operator"] and m["tracker"]["ok"]
        code, reg = call(url + "/api/registry")
        assert reg["exists"] and reg["source"] == "the tracker's registry" and sorted(reg["hosts"]) == ["gtx", "lior", "lior2", "m5"]
        code, c = call(url + "/api/peers/check", {"peer": "lior2"})
        assert code == 200 and c["ok"] and c["agent"] and c["engine_matches"] is True and c["all_match"] is False and c["code"]["text"] == "differs: net"
        code, c = call(url + "/api/peers/check", {"peer": "lior"})
        assert c["all_match"] is True
        announce(env["tr"], "guest")                                                  # a host that joins while the page is open
        time.sleep(trackerview.SNAP_S + 0.2)
        code, j = call(url + "/api/join")
        assert "guest" in [h["host"] for h in j["tracker"]["hosts"]]
        code, d = call(url + "/api/peers")
        assert "guest" in [r["name"] for r in d["peers"]]
    finally:
        srv.shutdown()


def test_without_a_tracker_the_page_answers_as_before(tmp_path):
    peers = tmp_path / "peers.yaml"
    peers.write_text(PEERS)
    app = App(Store(tmp_path / "s.sqlite"), str(peers), probe_interval=0)
    app.index = runs.RunIndex(tmp_path / "no_experiments")
    srv, url = serve(app, port=0)
    try:
        url = url.rstrip("/")
        assert call(url + "/api/tracker")[1] == {"tracker": None}
        d = call(url + "/api/peers")[1]
        assert d["tracker"] is None and d["pairs"] == [] and sorted(r["name"] for r in d["peers"]) == ["gtx", "m5"]
        assert call(url + "/api/join")[1]["tracker"] is None and call(url + "/api/models")[1]["tracker"] is None
    finally:
        srv.shutdown()


# ---- net mode runs in the run index ---------------------------------------------------------------------------------
def net_record(run_id="AW_1"):
    return {"run_id": run_id, "date": "2026-12-16T10:00:00+0200", "outcome": "completed", "model": {"key": "~/m/M-Q8_0.gguf"},
            "planned": [{"name": "s0/0", "stage": 0, "host": "m5", "device": "mps", "group_size": 1}, {"name": "s1/0", "stage": 1, "host": "air", "device": "mps", "group_size": 1}],
            "prompts": [{"id": "a", "tokens": [1, 2, 3], "ms_per_step": 50.0}],
            "network": {"tracker": "84.0.0.9:50080", "steps": ["lan", "mapped", "reverse", "relay"], "agent_hosts": ["air"],
                        "candidates": {"air": {"observed": "31.0.0.2", "lan": ["192.168.1.20"]}},
                        "mapping": {"m5": {"run_ports": [50070], "backend": "upnp", "nat": "nat", "router_external": "84.0.0.9", "ports": {"50070": ["84.0.0.9", 50070]},
                                           "router_before": {"backend": "upnp", "status": "complete", "why": None, "list": [], "ours": [], "held": []},
                                           "router_during": {"backend": "upnp", "status": "complete", "why": None, "ours": [{"outer": 50070}], "held": [],
                                                             "list": [{"outer": 50070, "proto": "TCP", "lan": "192.168.1.5", "inner": 50070}]},
                                           "router_after": {"backend": "upnp", "status": "complete", "why": None, "list": [], "ours": [], "held": []},
                                           "unmap": {"removed": [50070], "outstanding": []}, "cleanup": {"clean": True, "left": [], "mapped": [50070], "why": None}},
                                    "air": {"run_ports": [50071], "backend": None, "nat": "unknown", "ports": {"50071": "no mapping: the router at 192.168.1.1 did not answer"},
                                            "router_before": {"backend": None, "status": "unavailable", "why": "the router at 192.168.1.1 did not answer", "list": None, "ours": None, "held": []},
                                            "cleanup": {"clean": None, "left": [], "mapped": [], "why": "the router at 192.168.1.1 did not answer"}}},
                        "paths": [{"link": "c1", "kind": "control", "ranks": ["s0/0", "s1/0"], "hosts": ["m5", "air"], "path": "reverse", "dialed_by": "air", "total_s": 0.2,
                                   "relay_bytes": 0, "moved": False, "ends": 2,
                                   "steps": [{"step": "lan", "ok": False, "s": 0.0, "why": "not in the same home"}, {"step": "reverse", "ok": True, "s": 0.06, "addr": ["84.0.0.9", 50070]}]},
                                  {"link": "d0.1", "kind": "data", "ranks": ["s0/0", "s1/0"], "hosts": ["m5", "air"], "path": "mapped", "dialed_by": "air", "total_s": 0.3,
                                   "relay_bytes": 0, "moved": False, "ends": 2, "steps": [{"step": "mapped", "ok": True, "s": 0.1, "addr": ["84.0.0.9", 50070]}]}],
                        "relay": {"bytes": 1523, "cap_bytes": 1 << 30, "closed": "ended"}, "relayed_links": 0,
                        "final": {"first_request_mono_ns": 20, "last_final_mono_ns": 10, "last_link": "d0.1", "gap_s": 4.5, "before_first_request": True,
                                  "links_without_moment": [], "links_with_one_end": [], "rule": "a link takes its final path inside the connect phase"}}}


def test_the_network_part_of_a_run_gives_paths_routers_and_the_final_path_check_with_no_address():
    n = runs.network_of(net_record())
    assert [(p["link"], p["path"], p["path_words"]) for p in n["paths"]] == [("c1", "reverse", "direct, dialed from the other side"), ("d0.1", "mapped", "direct, through a mapped port")]
    assert n["path_counts"] == {"reverse": 1, "mapped": 1} and n["agent_hosts"] == ["air"]
    assert n["paths"][0]["steps"] == [{"step": "lan", "ok": False, "why": "not in the same home", "s": 0.0}, {"step": "reverse", "ok": True, "why": None, "s": 0.06}]
    r = {x["host"]: x for x in n["routers"]}
    assert r["m5"]["before"] == {"backend": "upnp", "status": "complete", "why": None, "entries": 0, "ours": 0, "held": []}
    assert r["m5"]["during"]["entries"] == 1 and r["m5"]["during"]["ours"] == 1 and r["m5"]["after"]["ours"] == 0
    assert r["m5"]["clean"] is True and r["m5"]["removed"] == [50070] and r["m5"]["ports"] == {"50070": "mapped"}
    assert r["air"]["before"]["status"] == "unavailable" and r["air"]["during"] is None and r["air"]["clean"] is None
    assert r["air"]["ports"] == {"50071": "no mapping: the router at (address) did not answer"}
    assert n["final"]["before_first_request"] is True and n["final"]["gap_s"] == 4.5 and n["final"]["last_link"] == "d0.1"
    assert n["relay"] == {"bytes": 1523, "cap_bytes": 1 << 30, "closed": "ended", "links": 0}
    assert not re.search(r"\d+\.\d+\.\d+\.\d+", json.dumps(n))
    assert runs.network_of({"run_id": "x"}) is None
    s = runs.summarize(net_record(), session="sess")
    assert s["net"] is True and runs.brief(s)["path_counts"] == {"reverse": 1, "mapped": 1} and "network" not in runs.brief(s)
    lan = runs.summarize({"run_id": "L", "planned": []}, session="sess")
    assert lan["net"] is False and lan["network"] is None and runs.brief(lan)["path_counts"] is None


def test_a_run_with_no_record_in_its_folder_is_read_from_the_masked_copy_of_its_session(tmp_path):
    exp = tmp_path / "experiments"
    for name in ("AW_1", "AW_2", "AW_3", "OWN"):
        (exp / "sess" / "runs" / name).mkdir(parents=True)
    (exp / "sess" / "runs" / "AW_1" / "run_card.html").write_text("<p>card</p>")
    copies = exp / "sess" / "away" / "records"
    copies.mkdir(parents=True)
    (copies / "AW_1.record.json").write_text(json.dumps(net_record("AW_1")))
    (copies / "AW_2.record.json").write_text(json.dumps(net_record("OTHER")))        # a copy under the wrong name is not that run
    (copies / "GONE.record.json").write_text(json.dumps(net_record("GONE")))         # a copy with no run folder is not a run
    own = dict(net_record("OWN"), outcome="rank_failed")
    (exp / "sess" / "runs" / "OWN" / "record.json").write_text(json.dumps(own))
    (copies / "OWN.record.json").write_text(json.dumps(net_record("OWN")))           # a folder with its own record keeps it
    ix = runs.RunIndex(exp)
    got = {s["run_id"]: s for s in ix.all()}
    assert sorted(got) == ["AW_1", "OWN"]
    assert got["AW_1"]["record_from"] == "masked copy" and got["AW_1"]["has_log"] is False and got["AW_1"]["has_card"] and got["AW_1"]["net"]
    assert got["OWN"]["record_from"] == "run folder" and got["OWN"]["outcome"] == "rank_failed"
    assert ix.record_file(ix.run_dir("sess", "AW_1")) == copies / "AW_1.record.json" and ix.record_file(ix.run_dir("sess", "AW_3")) is None
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers: {}\n")
    app = App(Store(tmp_path / "s.sqlite"), str(peers), probe_interval=0)
    app.index = ix
    assert app.get("/api/runs/sess/AW_1", {})["network"]["final"]["before_first_request"] is True
    lanes = app.lanes("sess", "AW_1", None)
    assert lanes == {"error": "This run was recorded without a timeline."}           # the record was read; the folder holds no timeline file
    assert app.lanes("sess", "AW_3", None) == (404, {"error": "no such run"})
    code, body = app.compare(["sess/AW_1", "sess/OWN"])
    assert code == 400 and "masked copy" in body["error"]


def test_the_away_runs_of_part_5_are_in_the_index_with_their_paths():
    exp = Path(__file__).resolve().parents[2] / "experiments"
    if not (exp / "session14_trust" / "away" / "records").is_dir():
        pytest.skip("the away records are not in this checkout")
    ix = runs.RunIndex(exp)
    aw = {s["run_id"]: s for s in ix.all() if s["session"] == "session14_trust" and s["run_id"].startswith("AW_net_")}
    assert len(aw) == 16 and all(s["net"] and s["record_from"] == "masked copy" for s in aw.values())
    assert all(s["network"]["final"]["before_first_request"] is True for s in aw.values())
    assert {k for s in aw.values() for k in s["network"]["path_counts"]} == {"lan", "mapped", "relay", "reverse"}
    assert aw["AW_net_pp2_15b_relay_r1"]["network"]["path_counts"] == {"relay": 2}
    text = json.dumps(list(aw.values()))
    assert not re.search(r"\b\d{1,3}(\.\d{1,3}){3}\b", text) and "PUBLIC_ADDR" not in text


# ---- the page script: what it asks the server and the renderer for (the actions themselves were checked in a browser) ----
def test_the_page_script_opens_two_ticked_runs_on_one_time_axis_with_the_one_renderer():
    js = (Path(runs.__file__).parent / "static" / "app.js").read_text()
    assert '"Open on one time axis"' in js and "disabled: picked.size !== 2" in js and 'location.hash = "#/pair/"' in js
    assert 'page === "pair" && parts.length >= 5' in js and "await pagePair(fresh, parts[1], parts[2], parts[3], parts[4])" in js
    pair = js[js.index("async function pagePair"):js.index("// ---- router")]
    assert "Lanes.mount(p.box, p.d.lanes, { domain: dom, view: dom, endLabel:" in pair and "onView: v => sync(v, p)" in pair
    assert "dom = [0, Math.max(...ends())]" in pair and "/lanes" in pair and "axis-track" in pair and "axis-thumb" in pair
    assert not re.search(r"#[0-9a-fA-F]{6}\b|rgba?\(", pair), "the view holds no color of its own"
    css = (Path(runs.__file__).parent / "static" / "app.css").read_text()
    rule = css[css.index(".axis-thumb"):].split("}")[0]
    assert "var(--accent)" in rule and not re.search(r"#[0-9a-fA-F]{3,6}\b", rule)


def test_the_page_script_shows_tracker_mode_and_never_the_address_the_tracker_saw_a_host_at():
    js = (Path(runs.__file__).parent / "static" / "app.js").read_text()
    for text in ('"/api/tracker"', "trackerNote(tk)", "Read only for hosts behind an agent. ", "Join through the tracker", "copyBtn(tk.line)", "paintAgents(n.tracker)", '"Links between the hosts"',
                 '"Agent online"', '"Check code"', "networkCard(r.network)", 'shipped: ["", "Weights shipped"]', "through the tracker"):
        assert text in js, text
    assert "observed" not in js and "why_read_only" in js
