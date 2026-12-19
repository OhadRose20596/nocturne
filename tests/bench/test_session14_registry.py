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
    fs = files["summary"]["sources"]                 # M1: a plan from two files says what each entry is; the table and the choice are as before
    assert all(v["source"] == "file" and v["legacy"] and v["unverified"] for v in fs["hosts"].values()) and files["profile"]["sources"] == fs
    assert all(v["legacy"] and "the path" in v["unverified"] for v in fs["links"].values())
    assert any("a hand entry" in l and "not verified" in l for l in files["summary"]["source_lines"])
    assert "registry" not in files["summary"]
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
    files = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, profiles_file=str(S12 / "hand_timing_7b.json"), links_file=str(lf),
                               steps=["lan", "relay"], **plan)
    with pytest.raises(ValueError, match=r"measured on the path relay, which this run may not take \(its paths: lan\)"):      # M1
        autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, profiles_file=str(S12 / "hand_timing_7b.json"), links_file=str(lf), **plan)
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
    assert "Left out, no answer at request time: air (TimeoutError: no answer; no answer in 8 s, and its last answer is older than 60 s)." in notes and "On battery: gtx." in notes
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
    return dict({"kinds": ks, "head_ms": 5.0, "embed_ms": 0.1, "step_ms": 0.4, "contention": 1.0, "time": time.time() - 60, "device": "mps",
                 "compute_sha256": compute_hash()}, **more)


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
    reg.put_profile("s", KEY, "default", kinds_profile(SHAPE, 0.3, device="cpu"))
    reg.put_profile("s", KEY, "float32+chunked", kinds_profile(SHAPE, 0.2, device="cpu"))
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


# ---- the review of part 1 (REVIEW_CODEX.md): a record is read only when it is a record of this run -----------------------------
INV = {"host": "m5", "hostname": "M5-Mac", "device": "mps", "torch": "2.14.1", "torch_threads": 8, "hardware": "Apple M5"}


def enrolled(shape: dict, ns: float, mode: tuple = ("bfloat16", None), threads=None, **more) -> dict:
    """A profile as the fixed test writes it: every identity field, the shape key of its mode shape."""
    ms = prof.mode_shape(shape, mode[0] if mode[0] != "bfloat16" else None, mode[1], threads)
    return kinds_profile(shape, ns, **dict({"host": "M5-Mac", "torch": "2.14.1", "torch_threads": 8, "hardware": "Apple M5",
                                             "shape_key": prof.shape_key(ms)}, **more))


def one(reg, device="mps", shape=SHAPE, measure=None, peers=None, host="m5", now=None):
    raw, by_mode, src = regplan.registry_profiles(reg, [host], {host: device}, shape, "m7", now or time.time(), True, measure, QUIET, peers=peers)
    return raw[host], by_mode.get(host), src[host]


def test_h1_a_record_of_another_device_shape_or_machine_is_never_read(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    reg.put_host(INV)
    reg.put_profile("m5", KEY, "default", enrolled(SHAPE, 0.02))
    raw, _, src = one(reg)
    assert src == {"source": "registry", "age_s": pytest.approx(60, abs=5), "stale": [], "row": "agent", "mode": "default", "unverified": []}
    assert freshness.source_lines({"hosts": {"m5": src}}) == ["m5: profile from the registry, 60 s old"]
    cases = [({"device": "cpu"}, "measured on cpu, the run uses mps"),
             ({"shape_key": "qwen2_h1536_other"}, "measured for another shape (qwen2_h1536_other)"),
             ({"host": "Other-Mac"}, "measured on the machine Other-Mac, the host is the machine M5-Mac")]
    for change, why in cases:
        r2 = Registry(str(tmp_path / f"{len(why)}.sqlite"))
        r2.put_host(INV)
        r2._put("profile", "m5", f"{KEY}|default", enrolled(SHAPE, 0.02, **change), "agent")       # as a store of before the machine check held it
        with pytest.raises(RuntimeError, match="no record for the shape .* on mps and nothing to estimate it from"):
            one(r2)
        seen = []
        raw, _, src = one(r2, measure=lambda h: seen.append(h) or enrolled(SHAPE, 0.05, cache={"used": False}))
        assert seen == ["m5"] and src["source"] == "fresh" and src["not_used"] == [f"the default record ({why})"], why
        assert raw["kinds"][0]["decode_ms"] == pytest.approx(enrolled(SHAPE, 0.05)["kinds"][0]["decode_ms"])
        assert f"not used: the default record ({why})" in freshness.source_lines({"hosts": {"m5": src}})[0]


def test_h1_what_a_record_does_not_say_is_surfaced_and_the_record_is_still_read(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    reg.put_profile("m5", KEY, "default", kinds_profile(SHAPE, 0.02))                  # a legacy record: a device and a hash, nothing else; no inventory
    raw, _, src = one(reg)
    assert src["source"] == "registry" and src["stale"] == [] and src["unverified"] == ["the shape", "the machine", "torch"]
    assert freshness.source_lines({"hosts": {"m5": src}}) == ["m5: profile from the registry, 60 s old; not verified: the shape, the machine, torch"]


def test_h1_enrollment_runs_on_the_configured_device_with_its_threads(tmp_path):
    from nocturne.registry import enroll
    reg = Registry(str(tmp_path / "r.sqlite"))
    reg.put_shape(KEY, SHAPE, models=["m7"])
    calls = []

    def run(peer, module, args, mark, timeout):
        calls.append((module, list(args)))
        if module.endswith("hostside"):
            return {"hostname": "GTX-PC", "device": "cuda:0", "backend": "cuda", "torch": "2.14.1", "torch_threads": 16, "gpu_gb": 8.0, "ram_gb": 32.0,
                    "device_kinds": ["cuda", "cpu"]}
        if args[0] == "summary":
            return {"host": "GTX-PC", "device": "cpu", "types": {}, "time": time.time(), "compute_sha256": compute_hash(), "torch": "2.14.1"}
        shape = json.loads(args[args.index("--shape") + 1])
        return enrolled(SHAPE, 0.3, host="GTX-PC", device="cpu", torch_threads=shape.get("threads"), shape_key=prof.shape_key(shape))

    peer = {"host": "gtx", "ssh": "x", "backend": "cpu", "threads": 4, "python": "/py"}
    out = enroll.enroll_shell(reg, "gtx", peer, QUIET, run=run, contend=False)
    devs = [a[a.index("--device") + 1] for m, a in calls if "--device" in a]
    assert devs and set(devs) == {"cpu"} and out["summary_s"] is not None                     # never the cuda of the inventory
    shapes = [json.loads(a[a.index("--shape") + 1]) for m, a in calls if "--shape" in a]
    n = len(catalog.modes_for(SHAPE, "cpu"))
    assert len(shapes) == n and all(sh["threads"] == 4 for sh in shapes)                      # every cpu mode, each with the thread count of the entry
    assert reg.wanted("gtx", compute_hash(), device="cpu", threads=4)["items"] == []
    assert len(reg.wanted("gtx", compute_hash(), device="cpu", threads=2)["items"]) == n      # another thread count: every record is owed again
    assert [i["mode"] for i in reg.wanted("gtx", compute_hash())["items"]] == ["default"]      # the default device of the inventory has nothing yet
    peers = {"peers": {"gtx": peer}}
    raw, by_mode, src = one(reg, "cpu", peers=peers, host="gtx")
    assert src["source"] == "registry" and src["unverified"] == [] and len(by_mode) == n
    with pytest.raises(RuntimeError, match="measured with 4 threads, the run uses 2"):
        one(reg, "cpu", peers={"peers": {"gtx": dict(peer, threads=2)}}, host="gtx")


def test_h1_the_inventory_names_every_device_kind_and_the_machine_as_a_profile_does(monkeypatch):
    import socket
    from nocturne.net import hostside
    monkeypatch.setattr(socket, "gethostname", lambda: "Some-Host.local")
    inv = hostside.inventory()
    assert inv["hostname"] == "Some-Host" and inv["torch_threads"] == torch.get_num_threads()
    assert inv["device"].split(":")[0] == inv["device_kinds"][0] and inv["device_kinds"][-1] == "cpu"
    src = (ROOT / "nocturne" / "net" / "hostside.py").read_text()
    assert 'torch.xpu.is_available()' in src and '"xpu", "xpu"' in src


def test_h2_an_estimate_rests_only_on_fresh_records_of_this_device(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    reg.put_host(INV)
    sizes = [dict(SHAPE, hidden=h, kinds=[{"qtypes": None, "layers": [0]}], embed_qtype=None, head_qtype=None) for h in (512, 1024, 1536, 2048)]
    plain = dict(SHAPE, kinds=[{"qtypes": None, "layers": list(range(SHAPE["n_layers"]))}], embed_qtype=None, head_qtype=None)
    for sh in sizes:
        reg.put_shape(prof.shape_key(sh), sh)
        reg.put_profile("m5", prof.shape_key(sh), "default", enrolled(sh, 0.02, device="cpu", time=1.0, torch="1.0", compute_sha256="0" * 64))
    with pytest.raises(RuntimeError) as e:
        one(reg, shape=plain)
    said = str(e.value)
    assert "nothing to estimate it from" in said and "left out" in said and said.count("measured on cpu, the run uses mps") == 4
    assert "the compute code changed" in said and "torch changed (1.0 to 2.14.1)" in said and "older than 30 days" in said
    for sh in sizes:                                                # the same four, measured now on this device: the gate has four samples
        reg.put_profile("m5", prof.shape_key(sh), "default", enrolled(sh, 0.02))
    raw, _, src = one(reg, shape=plain)
    assert src["source"] == "estimated" and src["gate"]["n"] == 4 and src["gate"]["ok"] and src["stale"] == [] and "left_out" not in src
    reg.put_profile("m5", prof.shape_key(sizes[0]), "default", enrolled(sizes[0], 0.2, torch="2.13.0"))     # one of them goes stale: it leaves both sets
    raw, _, src = one(reg, shape=plain)
    assert src["gate"]["n"] == 3 and list(src["left_out"]) == [prof.shape_key(sizes[0])] and src["left_out"][prof.shape_key(sizes[0])] == ["torch changed (2.13.0 to 2.14.1)"]
    assert "left out of the estimate: " + prof.shape_key(sizes[0]) in freshness.source_lines({"hosts": {"m5": src}})[0]


def test_h2_a_device_summary_of_another_device_gives_no_estimate(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    reg.put_host(INV)
    reg.put_device_summary("m5", {"host": "M5-Mac", "device": "cuda:0", "torch": "2.14.1", "compute_sha256": compute_hash(), "time": time.time(), "types": {}})
    with pytest.raises(RuntimeError, match=r"left out: the device summary \(measured on cuda, the run uses mps"):
        one(reg)


def test_h3_the_source_is_the_record_of_the_mode_that_won(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    inv = dict(INV, host="s", hostname="Surface", device="cpu")
    reg.put_host(inv)
    cpu = dict(host="Surface", device="cpu")
    reg.put_profile("s", KEY, "default", enrolled(SHAPE, 0.3, **cpu))
    reg.put_profile("s", KEY, "float32+chunked", enrolled(SHAPE, 0.01, ("float32", None), torch="2.13.0", compute_sha256="0" * 64, **cpu))
    raw, by_mode, src = one(reg, "cpu", host="s")
    assert set(by_mode) == {("bfloat16", None)}                    # a stale record of another mode does not compete with a fresh default
    assert src["not_used"] == ["the float32+chunked record (stale: the compute code changed; torch changed (2.13.0 to 2.14.1))"] and src["stale"] == []
    reg.put_profile("s", KEY, "float32+chunked", enrolled(SHAPE, 0.01, ("float32", None), time=time.time() - 7200, **cpu))      # fresh, two hours old
    peers = {"models": PEERS["models"], "peers": {"s": {"host": "s", "backend": "cpu", "mem_gb": 128, "python": sys.executable, "bind": "127.0.0.1"}}}
    out = autoplan.auto_plan(["s"], "m7", 1, registry=reg.path, checks=False, **dict(PLAN, peers=peers, budgets={"s": 100.0}))
    assert out["summary"]["modes"]["s"]["chosen"] == ["float32", None]
    got = out["summary"]["sources"]["hosts"]["s"]
    assert got["mode"] == "float32+chunked" and got["age_s"] == pytest.approx(7200, abs=10) and got["stale"] == []
    assert out["summary"]["source_lines"] == ["s: profile in the mode float32+chunked from the registry, 2 hours old"]
    assert set(got["modes"]) == {"default", "float32+chunked"}
    reg.put_profile("s", KEY, "default", enrolled(SHAPE, 0.3, torch="2.13.0", **cpu))        # the default is stale: every mode competes, the line names the winner
    reg.put_profile("s", KEY, "float32+chunked", enrolled(SHAPE, 0.01, ("float32", None), time=time.time() - 40 * 86400, **cpu))
    out = autoplan.auto_plan(["s"], "m7", 1, registry=reg.path, checks=False, **dict(PLAN, peers=peers, budgets={"s": 100.0}))
    assert out["summary"]["source_lines"] == ["s: profile in the mode float32+chunked from the registry, 40 days old; stale: older than 30 days"]


def test_m3_a_cache_hit_is_not_measured_now(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    day_old = enrolled(SHAPE, 0.05, time=time.time() - 86400, cache={"used": True, "path": "/home/x/.nocturne/profile/m5/k.json"})
    raw, _, src = one(reg, measure=lambda h: day_old)
    assert src["source"] == "cache" and src["age_s"] == pytest.approx(86400, abs=10) and src["file"].endswith("k.json")
    line = freshness.source_lines({"hosts": {"m5": src}})[0]
    assert line.startswith("m5: profile from the cache file of this machine, 24 hours old (no record and no estimate") and "measured now" not in line
    assert regplan.measured_source(enrolled(SHAPE, 0.05, cache={"used": False}), time.time())["source"] == "fresh"
    assert reg.host_profiles("m5")[(KEY, "default")]["time"] == day_old["time"]             # the registry keeps the time of the measurement


def test_m2_m16_a_new_shape_joins_the_catalog_before_anything_is_asked_and_no_checks_measures_nothing(tmp_path):
    reg = Registry(str(tmp_path / "r.sqlite"))
    asked = []

    def measure(h):
        asked.append(sorted(reg.shapes()))
        raise RuntimeError("the agent of m5 gave no profile")

    with pytest.raises(RuntimeError, match="gave no profile"):
        one(reg, measure=measure)
    assert asked == [[KEY]] and KEY in reg.shapes()                 # the order of an agent is built from the catalog: the shape is there, also after the failure
    peers = {"models": PEERS["models"], "peers": {"far": {"host": "far", "agent": True, "backend": "cuda", "mem_gb": 12.0, "python": "python3", "bind": "10.9.0.2"},
                                                  "m5": PEERS["peers"]["m5"]}}
    called = []
    import nocturne.engines.torch_tp.autoplan as ap
    orig = ap.measure_profiles
    ap.measure_profiles = lambda *a, **k: called.append(a) or {}
    try:
        for hosts in (["m5"], ["m5", "far"]):
            with pytest.raises(RuntimeError, match=r"no record for the shape .*python -m nocturne.registry enroll"):
                autoplan.auto_plan(hosts, "m7", 1, registry=str(tmp_path / "empty.sqlite"), checks=False, **dict(PLAN, peers=peers, budgets={"m5": 20.0, "far": 10.0}))
    finally:
        ap.measure_profiles = orig
    assert called == []


def test_h4_the_plan_reads_the_path_the_pair_may_take_now(tmp_path):
    reg = filled(tmp_path)                                          # LAN rows for every pair, 10 minutes old
    for a, b in (("m5", "gtx"), ("gtx", "m5"), ("air", "gtx"), ("gtx", "air")):
        reg.put_link(a, b, {"rtt_ms": 30.0, "mb_per_s": 2.0, "time": time.time() - 300}, path="relay")
    steps = ["lan", "relay"]
    links, src = regplan.registry_links(reg, ["m5", "gtx", "air"], PEERS, steps, time.time())
    assert {s["path"] for s in src.values()} == {"lan"}             # three LAN hosts of peers.yaml: one home
    reg.put_host({"host": "gtx", "hostname": "far", "observed": "93.184.216.34"}, source="agent")     # gtx left: it announces from another home
    links, src = regplan.registry_links(reg, ["m5", "gtx", "air"], AGENT_PEERS, steps, time.time())
    assert {k: s["path"] for k, s in src.items() if "gtx" in k} == {k: "relay" for k in src if "gtx" in k} and src["m5 -> air"]["path"] == "lan"
    assert links["m5 -> gtx"]["mb_per_s"] == 2.0 and src["m5 -> gtx"]["note"] == "not on lan: the two hosts are not in one home now"
    assert "m5 - gtx: relay link from the registry, 5 minutes old; not on lan: the two hosts are not in one home now" in freshness.source_lines({"links": src})
    with pytest.raises(RuntimeError, match="no link record on the paths lan for m5 -> gtx"):
        regplan.registry_links(reg, ["m5", "gtx"], AGENT_PEERS, ["lan"], time.time())
    reg.put_host({"host": "gtx", "hostname": "far", "observed": "192.168.1.30"}, source="agent")      # back in the tracker's home
    assert regplan.registry_links(reg, ["m5", "gtx"], AGENT_PEERS, steps, time.time())[1]["m5 -> gtx"]["path"] == "lan"
    assert regplan.homes(["m5", "gtx", "pc"], AGENT_PEERS, reg) == {"m5": "tracker-lan", "gtx": "tracker-lan", "pc": "tracker-lan"}


def test_h4_a_probe_that_fails_on_a_path_is_kept_and_that_path_is_not_read(tmp_path):
    reg = filled(tmp_path)
    reg.put_host({"host": "gtx", "hostname": "far", "observed": "192.168.1.30"}, source="agent")
    for a, b in (("m5", "gtx"), ("gtx", "m5")):
        reg.put_link(a, b, dict(LINKS[f"{a} -> {b}"], time=time.time() - 7 * 3600), path="lan")        # old: the pair is probed again
        reg.put_link(a, b, {"rtt_ms": 30.0, "mb_per_s": 2.0, "time": time.time() - 7 * 3600}, path="relay")
    calls, io = stand_ins(reg)

    def probe(a, b):                                                # the prober of an agent pair: lan gave no link, relay did
        calls["probe"].append((a, b))
        for x, y in ((a, b), (b, a)):
            reg.put_link(x, y, {"rtt_ms": 31.0, "mb_per_s": 2.5, "time": time.time()}, path="relay", source="request")
        return {"by_path": {f"{a} -> {b}": {"relay": {}}}, "failed": {(a, b, "lan"): "timed out"}}

    out = regplan.request_checks(["m5", "gtx"], AGENT_PEERS, reg, "m5", ["lan", "relay"], QUIET, **dict(io, probe=probe))
    row = out["pairs"]["m5 - gtx"]
    assert calls["probe"] == [("m5", "gtx")] and row["probed"] is True and row["failed"] == {"lan": "timed out"}
    links, src = regplan.registry_links(reg, ["m5", "gtx"], AGENT_PEERS, ["lan", "relay"], time.time(), out)
    assert src["m5 -> gtx"]["path"] == "relay" and links["gtx -> m5"]["mb_per_s"] == 2.5 and src["m5 -> gtx"]["note"] == "not on lan: a probe just now gave no link"
    nothing = lambda a, b: {"by_path": {}, "failed": {(a, b, "lan"): "timed out", (a, b, "relay"): "the relay did not pair"}}  # noqa: E731
    reg2 = filled(tmp_path / "x") if (tmp_path / "x").mkdir() is None else None
    reg2.put_host({"host": "gtx", "hostname": "far", "observed": "192.168.1.30"}, source="agent")
    reg2.put_link("m5", "gtx", dict(LINKS["m5 -> gtx"], time=time.time() - 7 * 3600), path="lan")
    out = regplan.request_checks(["m5", "gtx"], AGENT_PEERS, reg2, "m5", ["lan", "relay"], QUIET, **dict(stand_ins(reg2)[1], probe=nothing))
    row = out["pairs"]["m5 - gtx"]
    assert row["probed"] is False and "no path gave a link: lan: timed out; relay: the relay did not pair" == row["error"]
    assert "Links probed again" not in " ".join(__import__("nocturne.registry.checks", fromlist=["notes"]).notes(out["hosts"], out["pairs"]))
    with pytest.raises(RuntimeError, match="no link record on the paths lan,relay for m5 -> gtx, gtx -> m5"):
        regplan.registry_links(reg2, ["m5", "gtx"], AGENT_PEERS, ["lan", "relay"], time.time(), out)


def test_m1_a_file_wins_and_is_held_to_the_identity_rule_and_to_the_paths_of_the_run(tmp_path):
    now = time.time()
    ok = regplan.file_profile_source(enrolled(SHAPE, 1.0), "f.json", "m5", "mps", SHAPE, now, INV, {})
    assert ok["source"] == "file" and ok["stale"] == [] and ok["unverified"] == [] and 50 < ok["age_s"] < 70 and "legacy" not in ok
    old = regplan.file_profile_source(enrolled(SHAPE, 1.0, compute_sha256="0" * 64, time=now - 40 * 86400), "f.json", "m5", "mps", SHAPE, now, None, {})
    assert old["stale"] == ["the compute code changed", "older than 30 days"] and old["unverified"] == ["the machine", "torch"]
    for device, entry, why in (("cuda:0", enrolled(SHAPE, 1.0), "measured on mps, the run uses cuda"),
                               ("mps", enrolled(prof.shape_of(Q15B), 1.0), "measured for another shape"),
                               ("mps", enrolled(SHAPE, 1.0, host="Other-Mac"), "measured on the machine Other-Mac")):
        with pytest.raises(ValueError, match=f"the profile of m5 in the file f.json is not a profile of this run \\({why}"):
            regplan.file_profile_source(entry, "f.json", "m5", device, SHAPE, now, INV, {})
    hand = regplan.file_profile_source(HAND["m5"], "f.json", "m5", "mps", SHAPE, now, INV, {})
    assert hand["legacy"] and hand["unverified"] and hand["stale"] == []
    links = {"m5 -> gtx": {"rtt_ms": 1.0, "mb_per_s": 100.0, "path": "relay", "time": now - 60}, "gtx -> m5": {"rtt_ms": 1.0, "mb_per_s": 100.0}}
    src = regplan.file_link_sources(links, "l.json", ["lan", "relay"], now)
    assert src["m5 -> gtx"]["path"] == "relay" and src["m5 -> gtx"]["stale"] == [] and "legacy" not in src["m5 -> gtx"]
    assert src["gtx -> m5"]["legacy"] and src["gtx -> m5"]["unverified"] == ["the path", "the time it was measured"]
    with pytest.raises(ValueError, match="the link m5 -> gtx in the file l.json was measured on the path relay, which this run may not take"):
        regplan.file_link_sources(links, "l.json", ["lan"], now)
    lines = freshness.source_lines({"hosts": {"m5": old, "gtx": hand}, "links": src})
    assert lines[0].startswith("m5: profile from the file f.json, 40 days old; stale: the compute code changed; older than 30 days; not verified: the machine, torch")
    assert lines[1].startswith("gtx: profile from the file f.json, a hand entry; not verified:")
    assert "m5 -> gtx: relay link from the file l.json" in lines[2] and "from before the paths; not verified: the path" in lines[3]
    (tmp_path / "p.json").write_text(json.dumps({"hosts": {h: enrolled(SHAPE, 1.0, device="cpu") for h in ("m5", "gtx", "air")}}))
    with pytest.raises(ValueError, match="the profile of m5 in the file .*p.json is not a profile of this run"):      # a plan with both files has no registry
        autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, profiles_file=str(tmp_path / "p.json"), links_file=str(S12 / "links_s11.json"), **PLAN)


# ---- part 7, D1b 1: the home rule when the operator is not on the tracker host (ADR-011) --------------------------------------
AWAY_PEERS = {"models": PEERS["models"],
              "peers": {"m5": dict(PEERS["peers"]["m5"], bind="10.100.102.201"),
                        "air": {"host": "Mac", "agent": True, "backend": "metal", "mem_gb": 16, "python": "python3", "bind": "192.168.1.219"},
                        "lior": {"host": "far", "agent": True, "backend": "cuda", "mem_gb": 8.0, "python": "python3", "bind": "10.100.102.7", "os": "linux"},
                        "gtx": dict(PEERS["peers"]["gtx"], bind="192.168.1.168")}}
AT_LIORS = {"observed": "84.0.0.9", "local": True}                 # what the tracker answers the operator at /api/whoami
ON_THE_TRACKER_HOST = {"observed": "127.0.0.1", "local": True}


def away_registry(tmp_path) -> Registry:
    reg = Registry(str(tmp_path / "away.sqlite"))
    reg.put_host({"host": "air", "hostname": "Mac", "observed": "127.0.0.1"}, source="agent")      # the tracker's own machine
    reg.put_host({"host": "lior", "hostname": "far", "observed": "84.0.0.9"}, source="agent")      # the home the operator is in today
    return reg


def test_d1b1_a_host_of_peers_yaml_is_in_the_operators_home_which_is_where_the_tracker_saw_the_operator(tmp_path):
    """The away day: the tracker is the Air at Ohad's home, the M5 operates from Lior's home. The old rule put the M5 in
    the tracker's home: a LAN path was planned for the M5 and the Air (two homes) and refused for the M5 and Lior's laptop
    (one LAN). VERIFY_INTERNET.md 11.5 item 3; VERIFY_DASHBOARD.md row 24."""
    reg, hosts = away_registry(tmp_path), ["m5", "air", "lior", "gtx"]
    here = dict(who=AT_LIORS, own_lan=["10.100.102.201"])
    assert regplan.homes(hosts, AWAY_PEERS, reg, **here) == {"m5": "84.0.0.9", "air": "tracker-lan", "lior": "84.0.0.9", "gtx": None}
    ok = regplan.lan_ok(hosts, AWAY_PEERS, reg, **here)
    assert ok("m5", "lior") and ok("lior", "m5") and not ok("m5", "air") and not ok("air", "lior")
    assert not ok("m5", "gtx") and not ok("gtx", "gtx")              # an ssh host whose address is not on the operator's network now: no home known
    home = regplan.homes(hosts, AWAY_PEERS, reg, who=ON_THE_TRACKER_HOST, own_lan=["192.168.1.242"])    # the layout before ADR-011
    assert home == {"m5": "tracker-lan", "air": "tracker-lan", "lior": "84.0.0.9", "gtx": "tracker-lan"}
    assert regplan.homes(hosts, AWAY_PEERS, reg)["m5"] == "tracker-lan"   # a plan with no tracker: as before
    assert regplan.home_groups({"m5": "84.0.0.9", "air": "tracker-lan", "lior": "84.0.0.9", "gtx": None}) == "m5, lior | air | not known: gtx"


def test_d1b1_the_plan_takes_the_lan_link_inside_the_operators_home_and_the_relay_to_the_tracker_host(tmp_path):
    reg, now = away_registry(tmp_path), time.time()
    for a, b in (("m5", "air"), ("air", "m5"), ("m5", "lior"), ("lior", "m5")):
        reg.put_link(a, b, {"rtt_ms": 2.0, "mb_per_s": 40.0, "time": now - 300}, path="lan")
        reg.put_link(a, b, {"rtt_ms": 30.0, "mb_per_s": 2.0, "time": now - 300}, path="relay")
    for a, b in (("air", "lior"), ("lior", "air")):
        reg.put_link(a, b, {"rtt_ms": 31.0, "mb_per_s": 2.0, "time": now - 300}, path="relay")
    links, src = regplan.registry_links(reg, ["m5", "air", "lior"], AWAY_PEERS, ["lan", "relay"], now, who=AT_LIORS, own_lan=["10.100.102.201"])
    assert {k: s["path"] for k, s in src.items()} == {"m5 -> air": "relay", "air -> m5": "relay", "m5 -> lior": "lan", "lior -> m5": "lan",
                                                      "air -> lior": "relay", "lior -> air": "relay"}
    assert src["m5 -> air"]["note"] == "not on lan: the two hosts are not in one home now" and links["m5 -> lior"]["mb_per_s"] == 40.0
    old = regplan.registry_links(reg, ["m5", "air", "lior"], AWAY_PEERS, ["lan", "relay"], now)[1]          # no tracker given: the old reading
    assert old["m5 -> air"]["path"] == "lan" and old["m5 -> lior"]["path"] == "relay"


def test_d1b1_the_checks_at_request_time_pick_the_link_of_the_same_rule(tmp_path):
    reg, now = away_registry(tmp_path), time.time()
    for a, b in (("m5", "lior"), ("lior", "m5")):
        reg.put_link(a, b, {"rtt_ms": 2.0, "mb_per_s": 40.0, "time": now - 300}, path="lan")
        reg.put_link(a, b, {"rtt_ms": 30.0, "mb_per_s": 2.0, "time": now - 7 * 3600}, path="relay")       # the relay record is old: it must not decide
    calls, io = stand_ins(reg)
    out = regplan.request_checks(["m5", "lior"], AWAY_PEERS, reg, "m5", ["lan", "relay"], QUIET, who=AT_LIORS, own_lan=["10.100.102.201"], **io)
    assert out["pairs"]["m5 - lior"]["action"] == "keep" and calls["probe"] == []
    assert out["homes"] == "m5, lior"


# ---- part 7, D1b 2: the limit of a light probe, and the answer kept for 60 s ----------------------------------------------------
def test_d1b2_a_probe_gets_a_limit_a_wsl2_host_meets():
    """A WSL2 host answers in 3.5 to 4.2 s. The limit was 3 s: 5 of 11 plans of part 2 found no group, and Lior's laptop was left out in part 5."""
    from nocturne.registry import checks
    seen = {}

    class FakeTracker:
        def __init__(self, host, port, timeout=None):
            seen["http"] = timeout

        def run(self, name, op, args, timeout_s=None, ttl_s=None):
            seen.update(order=(name, op, args), limit=timeout_s, ttl=ttl_s)
            return {"state": {"power": "ac"}, "ram": {"available_bytes": 1}}

    import nocturne.net.client as client
    real, client.Tracker = client.Tracker, FakeTracker
    try:
        got = {}
        io = {"ping": lambda a, b, port: 1.0, "probe": lambda a, b: None}

        class NoRows:                                               # a registry with nothing kept
            def probe(self, h): return None
            def put_probe(self, h, body, source=None): got[h] = (body, source)
            def get_links(self, hosts, by_path=False): return {}
            def hosts(self): return {}
        out = regplan.request_checks(["lior"], AWAY_PEERS, NoRows(), "lior", log=QUIET, tracker=("127.0.0.1", 1), who=AT_LIORS, links=False, **io)
    finally:
        client.Tracker = real
    assert checks.PROBE_LIMIT_S >= 2 * 4.2 - 0.5 and seen["limit"] == seen["ttl"] == checks.PROBE_LIMIT_S and seen["order"] == ("lior", "host_probe", {"light": True})
    assert out["hosts"]["lior"]["reachable"] and out["hosts"]["lior"]["decided"].startswith("answered in ") and out["hosts"]["lior"]["decided"].endswith(f"(limit {checks.PROBE_LIMIT_S:.0f} s)")
    assert got["lior"][1] == "request"                               # the answer is kept for the next plan


def test_d1b2_the_last_good_answer_of_a_host_is_kept_for_60_s_and_the_plan_says_which_decided(tmp_path):
    from nocturne.registry import checks
    reg, lines = filled(tmp_path), []
    reg.put_probe("gtx", {"state": {"power": "ac"}, "ram": {"available_bytes": 5 << 30}}, source="request", t=time.time() - 23)
    reg.put_probe("air", {"state": {"power": "battery"}, "ram": {"available_bytes": 7 << 30}}, source="request", t=time.time() - 61)
    calls, io = stand_ins(reg, down=("air",))
    out = regplan.request_checks(["m5", "gtx", "air"], PEERS, reg, "m5", log=lines.append, **io)
    assert sorted(calls["light"]) == ["air", "m5"]                   # gtx answered 23 s ago: not asked again
    h = out["hosts"]
    assert h["gtx"]["reachable"] and h["gtx"]["free_bytes"] == 5 << 30 and h["gtx"]["decided"] == "the answer of 23 s ago is kept (an answer is kept for 60 s)"
    assert h["m5"]["decided"].startswith("answered in 0.0 s (limit ")
    assert not h["air"]["reachable"] and h["air"]["decided"] == f"no answer in {checks.PROBE_LIMIT_S:.0f} s, and its last answer is older than 60 s"
    assert [l for l in lines if l.startswith("[plan] gtx: ")] == ["[plan] gtx: the answer of 23 s ago is kept (an answer is kept for 60 s)"]
    notes = " ".join(checks.notes(out["hosts"], out["pairs"]))
    assert "Left out, no answer at request time: air (TimeoutError: no answer; no answer in 8 s, and its last answer is older than 60 s)." in notes
    assert "Not probed again, the answer of the last 60 s is kept: gtx (23 s old)." in notes
    calls2, io2 = stand_ins(reg)
    regplan.request_checks(["m5", "gtx"], PEERS, reg, "m5", log=QUIET, **io2)
    assert calls2["light"] == ["m5"]                                 # this machine answers at once and is always asked; gtx is still kept
    calls3, io3 = stand_ins(reg)
    regplan.request_checks(["m5", "gtx"], PEERS, reg, "m5", log=QUIET, keep_s=0.0, **io3)
    assert sorted(calls3["light"]) == ["gtx", "m5"]


# ---- part 7, D1b 3: a plan from another machine than the tracker reads the tracker's registry -----------------------------------
class TrackerApi:
    """What the tracker answers on its registry API, from its own file (tests/tracker/test_mirror.py runs the real one)."""
    def __init__(self, reg):
        self.reg = reg

    def call(self, method, path, params=None, json=None, **kw):
        if path == "/api/registry/state":
            return {"hosts": [{"host": h} for h in self.reg.names()]}
        if path.startswith("/api/registry/history/"):
            return {"rows": self.reg.history(path.rsplit("/", 1)[1], params["limit"])}
        raise AssertionError(f"{method} {path}")


def test_d1b3_a_plan_on_another_machine_reads_the_profiles_and_links_of_the_trackers_registry(tmp_path, monkeypatch):
    """ADR-011: the operator is not on the tracker host, so its own registry file is not the tracker's. The plan had no
    record of a host behind an agent and asked for --profiles and --links files. VERIFY_DASHBOARD.md row 23."""
    from nocturne.registry import mirror
    path_of = lambda k: "relay" if "gtx" in k else "lan"  # noqa: E731
    links = {k: dict(v, path=path_of(k)) for k, v in LINKS.items()}
    lf = tmp_path / "links.json"
    lf.write_text(json.dumps({"links": links, "source": "a file of netlinks --out"}))
    plan = dict(PLAN, peers=AGENT_PEERS)
    files = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, profiles_file=str(S12 / "hand_timing_7b.json"), links_file=str(lf),
                               steps=["lan", "relay"], **plan)
    there = filled(tmp_path, links, path_of)                         # the registry file of the tracker, on the tracker host
    monkeypatch.setattr(mirror, "tracker_is_here", lambda addr: False)
    monkeypatch.setattr(mirror.Mirror, "client", lambda self: TrackerApi(there))
    here = dict(who={"observed": "84.0.0.9", "local": True}, own_lan=["10.0.0.9"])
    got = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, registry=str(tmp_path / "copy.sqlite"), checks=False, steps=["lan", "relay"],
                             tracker=("84.0.0.1", 50080), check_io=here, **plan)
    same_plan(files, got)
    assert {s["path"] for s in got["summary"]["sources"]["links"].values()} == {"lan", "relay"}
    assert mirror.is_copy(str(tmp_path / "copy.sqlite"))


# ---- part 7, D1b 4: the link probe of --fresh listens on a run port of the far host --------------------------------------------
def test_d1b4_the_link_probe_of_a_fresh_plan_uses_a_port_of_the_run_range():
    """It listened on 50068. gtx opens 50070 to 50079 only, so --fresh could not finish with gtx (VERIFY.md 25 item 1)."""
    from nocturne.engines.torch_tp import linkprofile
    from nocturne.net.portmap import RUN_PORTS
    from nocturne.registry import enroll
    seen = []

    def pair(a, b, peers, port, mib, log):
        seen.append(port)
        return {"rtt_median_ns": 1e6, "rtt_min_ns": 9e5, "out": {"mb_per_s": 10.0}, "back": {"mb_per_s": 10.0}}

    linkprofile.measure(["m5", "gtx"], PEERS, log=QUIET, pair=pair)
    assert seen and RUN_PORTS[0] <= seen[0] <= RUN_PORTS[1] and linkprofile.PORT == enroll.LINK_PORT
    assert linkprofile.measure_pair.__defaults__[0] == linkprofile.PORT
    assert f"--port {linkprofile.PORT}" in linkprofile.__doc__ and "50068" not in linkprofile.__doc__


# ---- part 7, D1b 5: the planner does not read a profile that contradicts itself -------------------------------------------------
def test_d1b5_the_planner_measures_again_where_the_record_contradicts_itself(tmp_path):
    """gtx held 32B Q6_K at 50.9 ms per layer; its own one layer time was 406.7 ms, and by hand the layer took 137 and 145."""
    reg, measured = Registry(str(tmp_path / "r.sqlite")), []
    bad = kinds_profile(SHAPE, 0.05)
    bad["kinds"][0]["raw_ms"] = {"decode_1": 8 * bad["kinds"][0]["decode_ms"], "decode_3": 10 * bad["kinds"][0]["decode_ms"]}
    reg._put("profile", "gtx", f"{KEY}|default", bad, "enroll")      # a valid row, written before the check existed

    def measure(h):
        measured.append(h)
        return kinds_profile(SHAPE, 0.15)

    raw, _, src = regplan.registry_profiles(reg, ["gtx"], {"gtx": "cuda"}, SHAPE, "m7", time.time(), True, measure, QUIET)
    assert measured == ["gtx"] and src["gtx"]["source"] == "fresh" and raw["gtx"]["kinds"][0]["decode_ms"] == pytest.approx(3 * bad["kinds"][0]["decode_ms"])
    with pytest.raises(RuntimeError, match="gtx has no record for the shape"):               # --no-checks: nothing is measured, the bad row is not a record
        regplan.registry_profiles(Registry(str(tmp_path / "r.sqlite")), ["gtx"], {"gtx": "cuda"}, prof.shape_of(Q15B), "m15", time.time(), True, None, QUIET)


# ---- what the mutation check of part 7 left alive in the home rule (experiments/session14_trust/VERIFY_DASHBOARD.md) -------
def test_the_home_rule_reads_one_network_as_a_24_and_takes_only_addresses_this_machine_holds(tmp_path):
    reg = away_registry(tmp_path)
    peers = {"models": PEERS["models"], "peers": dict(AWAY_PEERS["peers"], gtx=dict(PEERS["peers"]["gtx"], bind="10.100.7.9"),
                                                      pc=dict(PEERS["peers"]["gtx"], host="pc.local", ssh="pc", bind="172.16.5.5"))}
    here = dict(who=AT_LIORS, own_lan=["10.100.102.201"])
    home = regplan.homes(["m5", "gtx", "pc"], peers, reg, **here)
    assert home == {"m5": "84.0.0.9", "gtx": None, "pc": None}          # 10.100.7.9 is in the operator's /8 and /16, not in its network
    ok = regplan.lan_ok(["m5", "gtx", "pc"], peers, reg, **here)
    assert not ok("gtx", "pc") and not ok("pc", "gtx")                   # two hosts of no known home: no LAN path between them
    # the operator's own addresses are read from the peers file: the bind of an entry of this machine, and only one it can listen on now
    far = {"models": PEERS["models"], "peers": {"m5": dict(PEERS["peers"]["m5"], bind="203.0.113.5"),
                                                "gtx": dict(PEERS["peers"]["gtx"], bind="203.0.113.9")}}
    assert regplan.homes(["m5", "gtx"], far, reg, who=AT_LIORS) == {"m5": "84.0.0.9", "gtx": None}      # this machine does not hold 203.0.113.5


def test_the_address_of_an_ssh_host_is_never_taken_for_the_operators_own(tmp_path):
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("203.0.113.1", 9))                                    # no packet is sent: this asks which address a route would use
        mine = s.getsockname()[0]
    except OSError:
        pytest.skip("this machine has no network address now")
    finally:
        s.close()
    if mine.startswith("127."):
        pytest.skip("this machine has no network address now")
    near = mine.rsplit(".", 1)[0] + (".9" if not mine.endswith(".9") else ".8")
    peers = {"models": PEERS["models"], "peers": {"m5": {k: v for k, v in PEERS["peers"]["m5"].items() if k != "bind"},
                                                  "gtx": dict(PEERS["peers"]["gtx"], bind=mine),           # an entry that names this machine's address by mistake
                                                  "pc": dict(PEERS["peers"]["gtx"], host="pc.local", ssh="pc", bind=near)}}
    home = regplan.homes(["m5", "gtx", "pc"], peers, away_registry(tmp_path), who=AT_LIORS)
    assert home == {"m5": "84.0.0.9", "gtx": None, "pc": None}
