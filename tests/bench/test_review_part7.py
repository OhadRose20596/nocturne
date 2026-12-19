"""The findings of the review of session 14 part 7 that sit in the planner (experiments/session14_trust/REVIEW_DASHBOARD.md).
Run: ~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_review_part7.py"""
import time

import pytest

torch = pytest.importorskip("torch")

from nocturne.engines.torch_tp import regplan  # noqa: E402
from nocturne.registry.store import Registry  # noqa: E402
from tests.bench.test_session14_registry import KEY, QUIET, SHAPE, kinds_profile  # noqa: E402


def contradicting():
    """A profile whose one layer time is eight times its slope (the gtx record of 32B Q6_K, D1b 5)."""
    p = kinds_profile(SHAPE, 0.05)
    p["kinds"][0]["raw_ms"] = {"decode_1": 8 * p["kinds"][0]["decode_ms"], "decode_3": 10 * p["kinds"][0]["decode_ms"]}
    return p


# ---- H6: a profile measured for a plan is held to the rule of the stored records before the plan uses it ------------------
def test_h6_a_measurement_that_contradicts_itself_is_measured_once_more_and_the_second_is_used(tmp_path):
    reg, calls, said = Registry(str(tmp_path / "r.sqlite")), [], []
    good = kinds_profile(SHAPE, 0.15)

    def measure(h, again=False):
        calls.append(again)
        return dict(good) if again else contradicting()

    raw, _, src = regplan.registry_profiles(reg, ["gtx"], {"gtx": "cuda"}, SHAPE, "m7", time.time(), True, measure, said.append)
    assert calls == [False, True]                                       # the second time without the cache
    assert raw["gtx"]["kinds"][0]["decode_ms"] == good["kinds"][0]["decode_ms"] and src["gtx"]["source"] == "fresh"
    assert "a first measurement contradicted itself (kind 1: one layer took" in src["gtx"]["why"] and "measured again" in src["gtx"]["why"]
    assert any("contradicts itself" in s and "measuring once more, without the cache" in s for s in said)
    rows = [r for r in reg.history("gtx") if r["kind"] == "profile"]
    assert sorted(r["valid"] for r in rows) == [False, True]            # the failed measurement is kept, not valid, with its reason
    assert [r["note"] for r in rows if not r["valid"]][0].startswith("not valid, the profile contradicts itself")
    assert reg.host_profiles("gtx")[(KEY, "default")]["kinds"][0]["decode_ms"] == good["kinds"][0]["decode_ms"]


def test_h6_two_measurements_that_contradict_themselves_end_the_plan_and_price_nothing(tmp_path):
    reg, calls = Registry(str(tmp_path / "r.sqlite")), []

    def measure(h, again=False):
        calls.append(again)
        return contradicting()

    with pytest.raises(RuntimeError, match="host gtx: two measurements of its profile contradict themselves.*one layer took"):
        regplan.registry_profiles(reg, ["gtx"], {"gtx": "cuda"}, SHAPE, "m7", time.time(), True, measure, QUIET)
    assert calls == [False, True]
    rows = [r for r in reg.history("gtx") if r["kind"] == "profile"]
    assert [r["valid"] for r in rows] == [False, False] and reg.host_profiles("gtx") == {}      # both kept as history, neither is ever read


def test_h6_a_fresh_plan_holds_every_measured_mode_to_the_same_rule():
    good, said = kinds_profile(SHAPE, 0.15), []
    dflt, alt = ("bfloat16", None), ("float32", True)
    again = []

    def once_more(h):
        again.append(h)
        return dict(good) if h == "air" else {dflt: dict(good), alt: dict(good)}

    got, refused = regplan.valid_measured({"m5": dict(good), "air": contradicting(), "cpu1": {dflt: dict(good), alt: contradicting()},
                                           "cpu2": {dflt: contradicting(), alt: dict(good)}}, {"cpu1": [dflt, alt], "cpu2": [dflt, alt]}, once_more, said.append)
    assert again == ["air", "cpu2"]                                     # a host whose default mode contradicts itself is measured again
    assert got["m5"] == good and got["air"] == good and set(got["cpu2"]) == {dflt, alt}
    assert set(got["cpu1"]) == {dflt}                                   # another mode that contradicts itself is left out of the search
    assert "the profile of the mode float32 resident contradicts itself" in refused["cpu1"][0] and "is not used" in refused["cpu1"][0]
    assert "m5" not in refused and "measured again" in refused["air"][0] and "measured again" in refused["cpu2"][0]
    with pytest.raises(RuntimeError, match="host air: two measurements"):
        regplan.valid_measured({"air": contradicting()}, {}, lambda h: contradicting(), QUIET)
    with pytest.raises(RuntimeError, match="host cpu2: two measurements"):
        regplan.valid_measured({"cpu2": {dflt: contradicting()}}, {"cpu2": [dflt]}, lambda h: {dflt: contradicting()}, QUIET)


# ---- H5: the command of a run from a plan resolves a candidate that is known only to the tracker ----------------------------
def test_h5_the_hosts_of_the_run_command_resolve_through_the_trackers_peer_merge(tmp_path, monkeypatch):
    from nocturne.dashboard import jobs, planner
    from nocturne.engines.torch_tp.launch import load_peers
    from nocturne.net.netrun import merged_peers
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers:\n  m5: {ssh: null, backend: metal, mem_gb: 24, python: /usr/bin/true, bind: 192.168.1.2}\n")
    monkeypatch.setattr(jobs, "SESSION_DIR", tmp_path / "experiments" / "dashboard")
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs")
    request = {"hosts": ["m5", "alice"], "model": "/models/M-Q8_0.gguf", "k": 1, "requester": "m5", "budgets": {"m5": 16.0, "alice": 6.0},
               "max_seq_len": 2048, "allow_extra_hosts": False}
    monkeypatch.setattr(planner, "read", lambda plan_id: {"request": request, "links": str(tmp_path / "links.json"),
                                                          "placement": {"file": str(tmp_path / "p.yaml"), "name": "auto_M_single_1m_k1", "hosts": ["m5"]}})

    class View:
        text, registry = "192.168.1.9:50080", str(tmp_path / "copy.sqlite")
        peers = lambda self: {"peers": {"m5": {"ssh": None, "python": "/usr/bin/true"}, "alice": {"agent": True}}}     # noqa: E731
        can_order = lambda self: True                                                                                  # noqa: E731

    argv = jobs.build({"plan": "0" * 12, "mode": "custom", "prompts": ["hello"], "max_tokens": 8}, str(peers), now=0, view=View())["argv"]
    hosts = argv[argv.index("--hosts") + 1].split(",")
    assert "--tracker" in argv and hosts == ["m5", "alice"]
    at_tracker = {"alice": {"host": "alice", "state": "online", "inventory": {"hostname": "alice-pc", "backend": "cuda", "gpu_gb": 8}, "addrs": {"lan": ["192.168.7.5"]}}}
    merged = merged_peers(load_peers(str(peers)), set(hosts), at_tracker)         # what hybrid_run does with --tracker and --hosts before it plans
    assert [h for h in hosts if h not in merged["peers"]] == [] and merged["peers"]["alice"]["agent"] is True
    with pytest.raises(ValueError, match="alice is not in peers.yaml and has not announced"):      # without the tracker's list the same hosts do not resolve
        merged_peers(load_peers(str(peers)), set(hosts), {})


# ---- M5: what an agent wrote on an order of this plan is read by this plan, also inside the copy's gap between reads -----
class Far:
    """The read routes of a tracker over a registry file."""
    def __init__(self, reg):
        self.reg = reg

    def call(self, method, path, params=None, **kw):
        assert method == "GET", (method, path)
        if path == "/api/registry/state":
            return {"hosts": [{"host": h} for h in self.reg.names()], "generation": self.reg.generation()}
        return {"rows": self.reg.history(path.rsplit("/", 1)[1], min(params["limit"], 500), params.get("before"))}


def test_m5_a_link_an_agent_wrote_on_this_plans_order_is_read_inside_the_gap_of_the_copy(tmp_path):
    from nocturne.registry.mirror import Mirror
    from tests.bench.test_session14_registry import AGENT_PEERS, LINKS, stand_ins
    far = Far(Registry(str(tmp_path / "tracker.sqlite")))
    far.reg.put_host({"host": "gtx", "hostname": "far", "observed": "192.168.1.30"}, source="agent")
    old = time.time() - 7 * 3600
    for a, b in (("m5", "gtx"), ("gtx", "m5")):
        far.reg.put_link(a, b, {"rtt_ms": 30.0, "mb_per_s": 2.0, "time": old}, path="relay")      # old: the pair is probed again
    copy = Mirror(str(tmp_path / "copy.sqlite"), ("127.0.0.1", 50080), client=far, gap_s=3600.0)   # no second read by itself in this test
    copy.ask.add("m5")
    assert copy.get_links(["m5", "gtx"], by_path=True)["m5 -> gtx"]["relay"]["mb_per_s"] == 2.0

    def probe(a, b):                                                # the agents write the tracker's registry, not the copy
        for x, y in ((a, b), (b, a)):
            far.reg.put_link(x, y, {"rtt_ms": 31.0, "mb_per_s": 2.5, "time": time.time()}, path="relay", source="agent@192.168.1.30")
        return {"by_path": {f"{a} -> {b}": {"relay": {}}}, "failed": {}}

    out = regplan.request_checks(["m5", "gtx"], AGENT_PEERS, copy, "m5", ["relay"], QUIET, **dict(stand_ins(copy)[1], probe=probe))
    assert out["pairs"]["m5 - gtx"]["probed"] is True
    links, src = regplan.registry_links(copy, ["m5", "gtx"], AGENT_PEERS, ["relay"], time.time(), out)
    assert links["m5 -> gtx"]["mb_per_s"] == 2.5 and links["gtx -> m5"]["mb_per_s"] == 2.5 and not src["m5 -> gtx"]["stale"] and LINKS
    plain = Registry(str(tmp_path / "plain.sqlite"))
    regplan.read_again(plain)                                       # a plain file: nothing to read again
