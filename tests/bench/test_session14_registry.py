"""Session 14 part 1, the engine side of the registry (docs/PLANNER.md section 13): the compute code hash, the identity
gate, the checks at request time with stand-in hosts, the estimate in a plan, the observation of a run.
Run: <engine python> -m pytest tests/bench/test_session14_registry.py"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nocturne.engines.torch_tp import autoplan, card, hybrid_run, quant, regplan  # noqa: E402
from nocturne.engines.torch_tp import profile as prof  # noqa: E402
from nocturne.placement import table  # noqa: E402
from nocturne.registry import catalog, compute_hash, estimate, freshness  # noqa: E402
from nocturne.registry.store import Registry  # noqa: E402

from .test_hybrid import Q7B, Q15B  # noqa: E402
from .test_session12_planner import PEERS, S12  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
QUIET = lambda *a: None  # noqa: E731
SHAPE = prof.shape_of(Q7B)
KEY = prof.shape_key(SHAPE)
HAND = json.loads((S12 / "hand_timing_7b.json").read_text())["hosts"]
LINKS = json.loads((S12 / "links_s11.json").read_text())["links"]
PLAN = dict(peers=PEERS, budgets={"m5": 7.0, "gtx": 6.5, "air": 6.0}, dims=Q7B, workload_tokens_file=str(S12 / "workload_w1_tokens_7b.json"), log=QUIET)


def filled(tmp_path, links=LINKS, path_of=lambda k: "lan", profiles=HAND) -> Registry:
    """A registry with the numbers of the session 11 files."""
    reg = Registry(str(tmp_path / "r.sqlite"))
    for h, p in profiles.items():
        reg.put_profile(h, KEY, "default", dict(p, time=time.time() - 3600))
    for k, v in links.items():
        a, b = (x.strip() for x in k.split("->"))
        reg.put_link(a, b, dict({x: y for x, y in v.items() if x != "path"}, time=time.time() - 600), path=path_of(k))
    return reg


# ---- the compute code hash ---------------------------------------------------------------------------------------------------
def test_the_compute_files_are_exactly_what_the_benchmark_loads():
    """A benchmark of a tiny shape in a fresh process: the engine files it loaded are the files the compute hash covers.
    A file the benchmark starts to use must join COMPUTE_FILES; one it no longer uses must leave."""
    shape = {"arch": "qwen2", "hidden": 512, "intermediate": 1024, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "head_dim": 128, "vocab": 512,
             "tied": False, "qkv_bias": True, "qk_norm": False, "dtype": "float32", "embed_qtype": None, "head_qtype": "Q8_0",
             "kinds": [{"qtypes": None, "layers": [0]}, {"qtypes": {r: "Q4_K" for r in prof.ROLES}, "layers": [1]}]}
    code = ("import json, sys; from nocturne.engines.torch_tp import profile; "
            f"p = profile.bench(json.loads({json.dumps(json.dumps(shape))}), 'cpu', repeats=1, contend=False); "
            "print('LOADED ' + json.dumps(sorted(m.rsplit('.', 1)[1] + '.py' for m in sys.modules if m.startswith('nocturne.engines.torch_tp.'))));"
            "print('PROFILE ' + json.dumps({k: p[k] for k in ('compute_sha256', 'engine_sha256', 'torch', 'device', 'host')}))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    loaded = json.loads(next(l for l in r.stdout.splitlines() if l.startswith("LOADED "))[7:])
    assert loaded == sorted(freshness.COMPUTE_FILES)
    p = json.loads(next(l for l in r.stdout.splitlines() if l.startswith("PROFILE "))[8:])
    assert p["compute_sha256"] == compute_hash() and len(p["engine_sha256"]) == 64 and p["torch"] == torch.__version__ and p["device"] == "cpu"


def test_the_compute_hash_moves_with_a_compute_file_and_with_no_other(tmp_path):
    for f in (ROOT / "nocturne" / "engines" / "torch_tp").glob("*.py"):
        (tmp_path / f.name).write_bytes(f.read_bytes())
    base = compute_hash(tmp_path)
    assert base == compute_hash() and len(base) == 64
    for name in ("hybrid.py", "transport.py", "autoplan.py", "regplan.py", "timeline.py"):
        (tmp_path / name).write_text((tmp_path / name).read_text() + "\n# changed\n")
    assert compute_hash(tmp_path) == base                       # the run path and the planner do not make a profile stale
    for name in freshness.COMPUTE_FILES:
        old = (tmp_path / name).read_text()
        (tmp_path / name).write_text(old + "\n# changed\n")
        assert compute_hash(tmp_path) != base, name
        (tmp_path / name).write_text(old)
    assert compute_hash(tmp_path) == base


def test_the_bits_per_weight_of_the_catalog_are_the_block_sizes_of_the_engine():
    for t, (weights, nbytes) in quant.BLOCK.items():
        assert catalog.BITS[t] == pytest.approx(nbytes * 8 / weights), t
    assert set(prof.SUMMARY_TYPES) <= set(quant.BLOCK) and catalog.ROLES == prof.ROLES


# ---- the identity gate -------------------------------------------------------------------------------------------------------
def same_plan(a: dict, b: dict) -> None:
    k = a["summary"]["k_max"]
    assert table.csv_text(a["rows"], k).encode() == table.csv_text(b["rows"], k).encode()
    assert json.dumps(a["rows"], sort_keys=True, default=str) == json.dumps(b["rows"], sort_keys=True, default=str)
    assert a["result"].chosen is not None and autoplan.placement_text(a).encode() == autoplan.placement_text(b).encode()
    assert autoplan.prediction_of(a) == autoplan.prediction_of(b)
    for key in ("reason", "k", "n_min", "paths", "path_lines", "ship"):
        assert a["summary"].get(key) == b["summary"].get(key), key


@pytest.mark.parametrize("k", [1, 3])
def test_the_registry_and_the_files_give_the_same_table_and_choice_on_a_lan(tmp_path, k):
    files = autoplan.auto_plan(["m5", "gtx", "air"], "m7", k, profiles_file=str(S12 / "hand_timing_7b.json"), links_file=str(S12 / "links_s11.json"), **PLAN)
    reg = filled(tmp_path)
    got = autoplan.auto_plan(["m5", "gtx", "air"], "m7", k, registry=reg.path, checks=False, **PLAN)
    same_plan(files, got)
    assert "sources" not in files["summary"] and "sources" not in files["profile"]          # a plan from files is the plan of before
    src = got["summary"]["sources"]
    assert {h: s["source"] for h, s in src["hosts"].items()} == {"m5": "registry", "gtx": "registry", "air": "registry"}
    assert all(s["path"] == "lan" and not s["stale"] for s in src["links"].values()) and len(src["links"]) == 6
    assert got["profile"]["sources"] == src and len(got["summary"]["source_lines"]) == 6
    assert "m5: profile from the registry, 60 minutes old; stale: the compute code changed" in got["summary"]["source_lines"][0]
    md = table.md_text(got["rows"], got["summary"]["k_max"], got["summary"])
    assert "Where the numbers come from" in md and "m5 - gtx: lan link from the registry, 10 minutes old" in md and "—" not in md


AGENT_PEERS = {"models": PEERS["models"],
               "peers": dict(PEERS["peers"], gtx={"host": "far", "agent": True, "backend": "cuda", "mem_gb": 8.0, "python": "python3", "bind": "10.9.0.2", "os": "linux"})}


def test_the_identity_gate_holds_for_a_host_behind_an_agent(tmp_path):
    """gtx is reached through its agent: its links were measured through the relay, m5 and air share a LAN."""
    path_of = lambda k: "relay" if "gtx" in k else "lan"  # noqa: E731
    links = {k: dict(v, path=path_of(k)) for k, v in LINKS.items()}
    lf = tmp_path / "links.json"
    lf.write_text(json.dumps({"links": links, "source": "a file of netlinks --out"}))
    plan = dict(PLAN, peers=AGENT_PEERS)
    files = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, profiles_file=str(S12 / "hand_timing_7b.json"), links_file=str(lf), **plan)
    reg = filled(tmp_path, links, path_of)
    got = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, registry=reg.path, checks=False, steps=["lan", "relay"], **plan)
    same_plan(files, got)
    assert got["summary"]["path_lines"] and {s["path"] for s in got["summary"]["sources"]["links"].values()} == {"lan", "relay"}
    assert any("m5 - gtx: relay link from the registry" in x for x in got["summary"]["source_lines"])


def test_the_planner_reads_the_path_the_run_takes(tmp_path):
    reg = filled(tmp_path)
    for a, b in (("m5", "gtx"), ("gtx", "m5")):
        reg.put_link(a, b, {"rtt_ms": 30.0, "mb_per_s": 2.0, "time": time.time()}, path="relay")
        reg.put_link(a, b, {"rtt_ms": 12.0, "mb_per_s": 9.0, "time": time.time()}, path="mapped")
    pick = lambda steps: regplan.registry_links(reg, ["m5", "gtx"], PEERS, steps, time.time())  # noqa: E731
    lan, src = pick(["lan"])
    assert src["m5 -> gtx"]["path"] == "lan" and "path" not in lan["m5 -> gtx"]              # a LAN plan: numbers alone, as a LAN link file
    assert pick(["mapped", "reverse", "relay"])[1]["m5 -> gtx"]["path"] == "mapped"           # the first direct path that was measured
    relay, src = pick(["relay"])
    assert src["m5 -> gtx"]["path"] == "relay" and relay["m5 -> gtx"]["rtt_ms"] == 30.0 and relay["m5 -> gtx"]["path"] == "relay"
    with pytest.raises(RuntimeError, match=r"no link record on the paths reverse for m5 -> gtx, gtx -> m5.*enroll"):
        pick(["reverse"])


def test_files_win_over_the_registry_and_fresh_never_opens_it(tmp_path):
    reg = filled(tmp_path, profiles={h: dict(p, decode_ms=p["decode_ms"] * 3) for h, p in HAND.items()})
    out = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, registry=reg.path, checks=False, profiles_file=str(S12 / "hand_timing_7b.json"), **PLAN)
    assert out["profile"]["hosts"]["gtx"]["decode_ms"] == 3.0 and out["summary"]["sources"]["hosts"]["gtx"]["source"] == "file"
    assert {s["source"] for s in out["summary"]["sources"]["links"].values()} == {"registry"}
    assert any(x.startswith("gtx: profile from the file") for x in out["summary"]["source_lines"])


# ---- the checks at request time, with stand-in hosts --------------------------------------------------------------------------
def stand_ins(reg, down=(), battery=(), rtt=None, slow: float = 0.0):
    calls = {"light": [], "ping": [], "probe": []}

    def light(h):
        calls["light"].append(h)
        time.sleep(slow)
        if h in down:
            raise TimeoutError("no answer")
        return {"state": {"power": "battery" if h in battery else "ac"}, "ram": {"available_bytes": 9 << 30}}

    def ping(a, b, port):
        calls["ping"].append((a, b, port))
        time.sleep(slow)
        return (rtt or {}).get((a, b), LINKS[f"{a} -> {b}"]["rtt_ms"])

    def probe(a, b):
        calls["probe"].append((a, b))
        for x, y in ((a, b), (b, a)):
            reg.put_link(x, y, {"rtt_ms": 99.0, "mb_per_s": 1.0, "time": time.time()}, path="lan", source="request")

    return calls, {"light": light, "ping": ping, "probe": probe}


def test_the_checks_run_in_parallel_and_keep_links_that_did_not_move(tmp_path):
    reg = filled(tmp_path)
    calls, io = stand_ins(reg, slow=0.3)
    t0 = time.time()
    out = regplan.request_checks(["m5", "gtx", "air"], PEERS, reg, "m5", log=QUIET, **io)
    assert time.time() - t0 < 1.2                                # three probes and three round trips of 0.3 s each, not 1.8 s
    assert sorted(calls["light"]) == ["air", "gtx", "m5"] and len(calls["ping"]) == 3 and calls["probe"] == []
    assert len({p for _, _, p in calls["ping"]}) == 3 and all(50070 <= p <= 50078 for _, _, p in calls["ping"])
    assert all(r["reachable"] and r["power"] == "ac" and r["free_bytes"] == 9 << 30 for r in out["hosts"].values())
    assert {k: (v["action"], v["probed"]) for k, v in out["pairs"].items()} == {"m5 - gtx": ("keep", False), "m5 - air": ("keep", False), "gtx - air": ("keep", False)}
    assert out["check_s"] <= out["s"] < 1.2


def test_a_pair_is_probed_again_when_its_round_trip_moved_or_its_record_is_old(tmp_path):
    reg = filled(tmp_path)
    reg.put_link("gtx", "air", dict(LINKS["gtx -> air"], time=time.time() - 7 * 3600), path="lan")
    base = LINKS["m5 -> gtx"]["rtt_ms"]
    calls, io = stand_ins(reg, rtt={("m5", "gtx"): base * 1.6})
    out = regplan.request_checks(["m5", "gtx", "air"], PEERS, reg, "m5", log=QUIET, **io)
    assert calls["probe"] == [("m5", "gtx"), ("gtx", "air")]
    assert "moved by 60 percent" in out["pairs"]["m5 - gtx"]["why"] and out["pairs"]["gtx - air"]["why"] == "older than 6 hours"
    assert out["pairs"]["m5 - air"] == {"rtt_ms": LINKS["m5 -> air"]["rtt_ms"], "action": "keep", "why": None, "probed": False}
    links, src = regplan.registry_links(reg, ["m5", "gtx", "air"], PEERS, ["lan"], time.time())
    assert links["gtx -> m5"]["rtt_ms"] == 99.0 and src["gtx -> m5"]["row"] == "request" and src["air -> gtx"]["stale"] == []


def test_a_host_that_does_not_answer_is_left_out_and_a_requester_that_does_not_ends_the_plan(tmp_path):
    reg = filled(tmp_path)
    calls, io = stand_ins(reg, down={"air"}, battery={"gtx"})
    plan = dict(PLAN, budgets={"m5": 12.0, "gtx": 6.5, "air": 6.0})
    out = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, registry=reg.path, check_io=io, **plan)
    assert out["rows"][0]["chosen"] and out["rows"][0]["hosts"] == ["m5", "gtx"] and all("air" not in r["hosts"] for r in out["rows"])
    notes = " ".join(out["summary"]["notes"])
    assert "Left out, no answer at request time: air (TimeoutError: no answer)." in notes and "On battery: gtx." in notes
    assert [p for p in calls["ping"] if "air" in p] == [] and set(out["summary"]["sources"]["hosts"]) == {"m5", "gtx"}
    checks = out["summary"]["registry"]["checks"]
    assert checks["hosts"]["air"]["reachable"] is False and checks["s"] < 5 and out["summary"]["registry"]["fresh"] is False
    _, io = stand_ins(reg, down={"m5"})
    with pytest.raises(RuntimeError, match="the requester m5 does not answer"):
        autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, registry=reg.path, check_io=io, **plan)


CPU_PEERS = {"models": PEERS["models"], "peers": dict(PEERS["peers"], air={"host": "s", "ssh": "surface", "backend": "cpu", "mem_gb": 16, "python": "/py", "bind": "10.0.0.4"})}


def test_the_budget_of_a_cpu_host_is_its_free_ram_now_and_never_a_registry_value(tmp_path):
    reg = filled(tmp_path)
    _, io = stand_ins(reg)
    plan = dict(PLAN, peers=CPU_PEERS, budgets={"m5": 7.0, "gtx": 6.5})
    out = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 1, registry=reg.path, check_io=io, modes=False, **plan)
    from nocturne.placement.budget import shared_ram_budget
    want = shared_ram_budget(9 << 30, 0.8, 2.0)
    assert out["summary"]["budget_notes"]["air"] == "measured now: " + want["text"] and out["summary"]["hosts"]["air"] == want["budget_gb"]
    assert out["summary"]["budget_notes"]["gtx"] == "given on the command line"
    dry = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 1, registry=reg.path, checks=False, modes=False, **plan)       # no check: the entry of peers.yaml
    assert "measured now" not in dry["summary"]["budget_notes"]["air"]


# ---- a shape the host has no record for ---------------------------------------------------------------------------------------
def kinds_profile(shape: dict, ns_per_weight: float, **more) -> dict:
    ks = [{"layers": k["layers"], "qtypes": k["qtypes"], "decode_ms": sum(estimate.kind_weights(shape, k).values()) * ns_per_weight / 1e6,
           "prefill_ms": 0.05} for k in shape["kinds"]]
    return dict({"kinds": ks, "head_ms": 5.0, "embed_ms": 0.1, "step_ms": 0.4, "contention": 1.0, "time": time.time() - 60, "device": "mps"}, **more)


def test_a_missing_shape_is_estimated_and_a_host_with_nothing_is_measured_now(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    other = prof.shape_of(Q15B)
    reg.put_shape(prof.shape_key(other), other, models=["m15"])
    reg.put_profile("m5", prof.shape_key(other), "default", kinds_profile(other, 0.02))
    measured = []

    def measure(h):
        measured.append(h)
        return kinds_profile(SHAPE, 0.05, cache={"used": False})

    raw, by_mode, src = regplan.registry_profiles(reg, ["m5", "gtx"], {"m5": "mps", "gtx": "cuda"}, SHAPE, "m7", time.time(), True, measure, QUIET)
    want = sum(estimate.kind_weights(SHAPE, SHAPE["kinds"][0]).values()) * 0.02 / 1e6
    assert raw["m5"]["source"] == "estimated" and raw["m5"]["kinds"][0]["decode_ms"] == pytest.approx(want)
    assert src["m5"]["source"] == "estimated" and src["m5"]["confidence"] == "estimated, low confidence" and src["m5"]["gate"]["n"] == 0
    assert src["m5"]["basis"] == ["the host's profiles of 1 other shape"] and by_mode == {}
    assert measured == ["gtx"] and src["gtx"]["source"] == "fresh" and "no record and no estimate" in src["gtx"]["why"]
    kept = reg.host_profiles("gtx")[(KEY, "default")]
    assert kept["_source"] == "request" and "cache" not in kept and (KEY, "default") not in reg.host_profiles("m5")     # an estimate is never stored
    assert reg.shapes(raw=True)[KEY]["models"] == ["m7"]                     # the new shape joins the catalog: every host is asked for it
    lines = freshness.source_lines({"hosts": src, "links": {}})
    assert lines == ["m5: estimated, low confidence, from the host's profiles of 1 other shape",
                     "gtx: profile measured now (no record and no estimate: the host has no device summary and no profile of another shape)"]
    with pytest.raises(RuntimeError, match="python -m nocturne.registry enroll air"):
        regplan.registry_profiles(reg, ["air"], {"air": "mps"}, SHAPE, "m7", time.time(), True, None, QUIET)


def test_a_plan_with_an_estimate_says_so_in_its_table(tmp_path):
    reg = filled(tmp_path, profiles={h: p for h, p in HAND.items() if h != "air"})
    other = prof.shape_of(Q15B)
    reg.put_shape(prof.shape_key(other), other)
    reg.put_profile("air", prof.shape_key(other), "default", kinds_profile(other, 0.03))
    out = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, registry=reg.path, checks=False, **PLAN)
    assert out["summary"]["sources"]["hosts"]["air"]["source"] == "estimated" and out["profile"]["hosts"]["air"]["source"] == "estimated"
    assert out["profile"]["hosts"]["air"]["estimate"]["basis"] == ["the host's profiles of 1 other shape"]
    assert "air: estimated, low confidence, from the host's profiles of 1 other shape" in table.md_text(out["rows"], 4, out["summary"])


def test_a_cpu_host_gets_every_mode_the_registry_holds(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    reg.put_profile("s", KEY, "default", kinds_profile(SHAPE, 0.3))
    reg.put_profile("s", KEY, "float32+chunked", kinds_profile(SHAPE, 0.2))
    raw, by_mode, src = regplan.registry_profiles(reg, ["s"], {"s": "cpu"}, SHAPE, "m7", time.time(), True, None, QUIET)
    assert set(by_mode["s"]) == {("bfloat16", None), ("float32", None)} and raw["s"] is by_mode["s"][("bfloat16", None)]
    _, none, _ = regplan.registry_profiles(reg, ["s"], {"s": "cpu"}, SHAPE, "m7", time.time(), False, None, QUIET)
    assert none == {}


# ---- what --fresh and a run write back ----------------------------------------------------------------------------------------
def test_fresh_writes_what_it_measured_and_a_registry_that_cannot_be_written_is_said(tmp_path):
    path = str(tmp_path / "r.sqlite")
    autoplan._keep_fresh(path, {"m5": kinds_profile(SHAPE, 0.02, cache={"used": True})}, {}, SHAPE, "m7", QUIET, links={"m5 -> gtx": {"rtt_ms": 4.0, "mb_per_s": 20.0}})
    reg = Registry(path)
    got = reg.host_profiles("m5")[(KEY, "default")]
    assert got["_source"] == "fresh" and "cache" not in got and reg.shapes(raw=True)[KEY]["models"] == ["m7"]
    assert reg.get_links(["m5", "gtx"], by_path=True)["m5 -> gtx"]["lan"]["_source"] == "fresh"
    said = []
    (tmp_path / "a_file").write_text("x")
    autoplan._keep_fresh(str(tmp_path / "a_file" / "r.sqlite"), {"m5": kinds_profile(SHAPE, 0.02)}, {}, SHAPE, "m7", said.append)
    assert len(said) == 1 and "the registry was not written" in said[0]


PLANNED = [{"name": "s0/0", "stage": 0, "host": "m5", "device": "mps", "layers": [0, 10], "m0": 0, "m1": 6000},
           {"name": "s0/1", "stage": 0, "host": "gtx", "device": "cuda", "layers": [0, 10], "m0": 6000, "m1": 18944},
           {"name": "s1/0", "stage": 1, "host": "m5", "device": "mps", "layers": [10, 28], "m0": 0, "m1": 18944}]
PER_RANK = {"s0/0": {"compute": 12.0, "host_copy": 1.0, "decode_steps": 100}, "s0/1": {"compute": 30.0, "host_copy": 2.0, "decode_steps": 100},
            "s1/0": {"compute": 72.0, "host_copy": 0.5, "decode_steps": 100}}


def test_the_observation_of_a_run_is_compute_per_layer_and_share():
    obs = regplan.observation(PLANNED, PER_RANK)
    share = 6000 / 18944
    assert obs["m5"]["ranks"][0]["share"] == pytest.approx(share) and obs["m5"]["ranks"][0]["ms_per_layer"] == pytest.approx(12.0 / 10 / share)
    assert obs["m5"]["ranks"][1]["ms_per_layer"] == pytest.approx(4.0) and obs["gtx"]["ms_per_layer"] == pytest.approx(30.0 / 10 / (1 - share))
    assert obs["m5"]["ms_per_layer"] == pytest.approx((12.0 + 72.0) / (10 * share + 18))
    assert regplan.observation(PLANNED, {"s0/0": PER_RANK["s0/0"]}).keys() == {"m5"}


def test_a_run_writes_its_observation_only_where_a_registry_exists(tmp_path, monkeypatch):
    rec = {"run_id": "R1", "date": "2026-12-09", "planned": PLANNED, "timeline": {"per_rank_ms_per_step": PER_RANK}, "model": {"key": "m7"},
           "profile": {"shape_key": KEY}, "throughput": {"tokens": 100}}
    monkeypatch.setattr("nocturne.registry.store.DEFAULT_PATH", str(tmp_path / "none.sqlite"))
    assert regplan.write_observation(rec) is None and not (tmp_path / "none.sqlite").exists()        # a run does not create a registry
    path = str(tmp_path / "r.sqlite")
    wrote = regplan.write_observation(rec, path)
    assert wrote["shape_key"] == KEY and set(wrote["hosts"]) == {"m5", "gtx"}
    reg = Registry(path)
    got = reg.observations("m5", KEY)
    assert len(got) == 1 and got[0]["_key"] == f"{KEY}|R1" and got[0]["tokens"] == 100 and got[0]["model"] == "m7"
    assert reg.host_profiles("m5") == {}                                                             # an observation is not a profile
    assert regplan.write_observation(dict(rec, timeline={"error": "x"}), path) is None
    assert regplan.write_observation({k: v for k, v in rec.items() if k != "profile"}, path)["shape_key"] == "model:m7"


# ---- the command line and the record ------------------------------------------------------------------------------------------
def test_the_new_options_are_off_by_default_and_stay_out_of_a_record_that_does_not_use_them():
    ap = argparse.ArgumentParser()
    autoplan.add_arguments(ap)
    a = ap.parse_args([])
    assert a.fresh is False and a.no_checks is False and a.registry is None
    a.auto = True
    assert not {"fresh", "no_checks", "registry"} & set(hybrid_run.record_args(a))
    b = ap.parse_args(["--fresh", "--registry", "/x/r.sqlite"])
    b.auto = True
    assert hybrid_run.record_args(b)["fresh"] is True and hybrid_run.record_args(b)["registry"] == "/x/r.sqlite"


def test_the_peers_of_a_plan_with_a_host_behind_an_agent(tmp_path, monkeypatch):
    import yaml
    pf = tmp_path / "peers.yaml"
    pf.write_text(yaml.safe_dump(PEERS))
    a = argparse.Namespace(peers=str(pf), no_checks=False, registry=str(tmp_path / "r.sqlite"))
    assert autoplan.plan_peers(a, ["m5", "gtx"], None) == (str(pf), [], False)
    with pytest.raises(ValueError, match="give --tracker HOST:PORT"):
        autoplan.plan_peers(a, ["m5", "pc"], None)
    Registry(a.registry).put_host({"host": "pc", "hostname": "far", "backend": "cuda", "gpu_gb": 12, "os": "Linux"})
    monkeypatch.setattr("nocturne.net.netrun.private_file", lambda name, text: (tmp_path / name).write_text(text) and str(tmp_path / name))
    a.no_checks = True
    path, behind, made = autoplan.plan_peers(a, ["m5", "pc"], None)
    merged = yaml.safe_load(Path(path).read_text())
    assert behind == ["pc"] and made and merged["peers"]["pc"]["agent"] is True and merged["peers"]["pc"]["mem_gb"] == 12 and "ssh" not in merged["peers"]["pc"]


def test_the_run_card_says_where_the_numbers_came_from():
    src = {"hosts": {"m5": {"source": "registry", "age_s": 7200, "stale": []}, "air": {"source": "estimated", "confidence": "estimated", "basis": ["the device summary"]}},
           "links": {"m5 -> air": {"source": "registry", "path": "lan", "age_s": 300, "stale": []}}}
    html = card.prediction_html({"prediction": [["workload tokens per second", 1.0, 1.1, -9.0]], "prediction_info": {"form": "PP", "hosts": ["m5", "air"], "k": 1},
                                 "sources": freshness.source_lines(src)})
    assert "<li>m5: profile from the registry, 2 hours old</li>" in html and "<li>air: estimated, from the device summary</li>" in html
    assert "<li>m5 - air: lan link from the registry, 5 minutes old</li>" in html
    assert "Where the planner" not in card.prediction_html({"prediction": [["x", 1.0, 1.0, 0.0]], "prediction_info": {}})


# ---- B6: one layer as a TP rank at a share -------------------------------------------------------------------------------------
TINY = {"arch": "qwen2", "hidden": 512, "intermediate": 2048, "n_layers": 2, "n_heads": 8, "n_kv_heads": 2, "head_dim": 128, "vocab": 512,
        "tied": False, "qkv_bias": True, "qk_norm": False, "dtype": "float32", "embed_qtype": None, "head_qtype": None,
        "kinds": [{"qtypes": None, "layers": [0]}, {"qtypes": {r: "Q4_K" for r in prof.ROLES}, "layers": [1]}]}


def test_a_share_is_cut_where_the_engine_planner_may_cut():
    dense, k4 = TINY["kinds"]
    assert prof.share_slice(TINY, dense, 1.0) == {"share": 1.0, "heads": 8, "kv_heads": 2, "mlp_rows": 2048, "weights_share": 1.0}
    half = prof.share_slice(TINY, dense, 0.5)
    assert (half["heads"], half["kv_heads"], half["mlp_rows"]) == (4, 1, 1024) and half["weights_share"] == 0.5
    third = prof.share_slice(TINY, dense, 0.33)
    assert (third["heads"], third["kv_heads"], third["mlp_rows"]) == (3, 1, 640)            # 2048 * 0.33 in granules of 128
    assert third["weights_share"] > 0.33 - 0.03                                              # the KV heads follow the query heads
    q = prof.share_slice(TINY, k4, 0.33)                                                     # K quants: blocks of 256 columns
    assert q["heads"] % 2 == 0 and q["mlp_rows"] % 256 == 0 and (q["heads"], q["mlp_rows"]) == (2, 768)
    tiny = prof.share_slice(TINY, k4, 0.01)
    assert (tiny["heads"], tiny["mlp_rows"]) == (2, 256)                                     # never less than one unit of each


def test_the_share_factor_is_one_where_the_time_falls_with_the_share():
    rows = prof.share_factors([{"share": 1.0, "weights_share": 1.0, "decode_ms": 10.0}, {"share": 0.5, "weights_share": 0.5, "decode_ms": 5.0},
                               {"share": 0.33, "weights_share": 0.25, "decode_ms": 5.0}])
    assert [r["factor"] for r in rows] == [1.0, 1.0, 2.0]
    assert prof.share_factors([{"share": 0.5, "weights_share": 0.5, "decode_ms": 5.0}])[0]["factor"] is None       # no share 1 row
    s = {"types": {"BF16": {"shares": rows}}}
    assert estimate.share_factor(s, "BF16", 0.3) == 2.0 and estimate.share_factor(s, "BF16", 0.6) == 1.0
    assert estimate.share_factor(s, "Q4_K") is None and estimate.share_factor(None) is None


def test_a_rank_at_a_share_holds_the_slice_and_runs_the_layer_code_of_a_tp_rank():
    for kind in TINY["kinds"]:
        cut = prof.share_slice(TINY, kind, 0.5)
        m = prof.build(TINY, kind, "cpu", 64, 0.5)
        layer = m.layers[0]
        assert (layer.nh, layer.nkv) == (cut["heads"], cut["kv_heads"]) and layer.wg.shape[0] == cut["mlp_rows"]
        assert (m.shard.q0, m.shard.q1, m.shard.m0, m.shard.m1) == (0, cut["heads"], 0, cut["mlp_rows"])
        h = torch.randn(1, TINY["hidden"])
        red = prof._LocalReduce("cpu")
        from nocturne.engines.torch_tp.model import Comm
        a, b = m.layers_forward(h, 3, red, 0), m.layers_forward(h, 3, Comm(), 0)
        assert torch.equal(a, b) and len(red.zero) == 1                                      # the local all-reduce adds zeros


def test_bench_with_shares_adds_rows_and_without_them_the_profile_is_as_before():
    plain = prof.bench(TINY, "cpu", repeats=1, contend=False)
    assert "shares" not in plain
    p = prof.bench(TINY, "cpu", repeats=1, contend=False, shares=[0.5])
    assert set(p) - set(plain) == {"shares"} and [k["layers"] for k in p["shares"]] == [[0], [1]]
    for kind in p["shares"]:
        assert [r["share"] for r in kind["rows"]] == [1.0, 0.5] and kind["rows"][0]["factor"] == 1.0
        assert all(r["decode_ms"] > 0 and "compute_ms" in r and "compute_factor" in r for r in kind["rows"])


def test_the_summary_carries_the_share_factor_per_type_and_the_estimate_ignores_it(monkeypatch):
    monkeypatch.setattr(prof, "SUMMARY_REFS", ({"hidden": 256, "intermediate": 512, "n_heads": 2, "n_kv_heads": 2},
                                               {"hidden": 512, "intermediate": 1024, "n_heads": 4, "n_kv_heads": 2}))
    monkeypatch.setattr(prof, "REPEATS", 1)
    s = prof.summary("cpu", "float32", repeats=1, types=("BF16", "Q4_K"), shares=(1.0, 0.5))
    for name in ("BF16", "Q4_K"):
        rows = s["types"][name]["shares"]
        assert [r["share"] for r in rows] == [1.0, 0.5] and rows[0]["factor"] == 1.0 and "compute_ms" not in rows[0]
    none = prof.summary("cpu", "float32", repeats=1, types=("BF16",), shares=())
    assert "shares" not in none["types"]["BF16"]
    a, b = dict(s), json.loads(json.dumps(s))
    for t in b["types"].values():
        t.pop("shares")
    shape = prof.shape_of(Q7B)
    assert estimate.estimate(shape, a)["kinds"] == estimate.estimate(shape, b)["kinds"]
