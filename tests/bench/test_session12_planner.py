"""Session 12, the engine side of the partition planner: the model bytes against the engine planner, every candidate
through plan.plan, the compute profile and its cache, the link profile, plan --auto on files, the run record and the
run card. Needs the engine Python (torch). The pure parts are tests/placement/test_planner.py."""
import json
import random
import socket
import threading
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from nocturne.engines.torch_tp import autoplan, card, hybrid_run, linkprofile, runconfig, transport  # noqa: E402
from nocturne.engines.torch_tp import profile as prof  # noqa: E402
from nocturne.engines.torch_tp.plan import Dims, PlanError, QuantInfo, placement_from_dict, plan  # noqa: E402
from nocturne.placement.cost import Constants, HostProfile, Link, Shape, Stage, World  # noqa: E402
from nocturne.placement.search import GB, MORE_HOSTS, Host, Options, placement_of, search, stage_bytes  # noqa: E402

from .test_hybrid import Q7B, Q15B, free_ports  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
S12 = ROOT / "experiments" / "session12_planner"
Q4 = QuantInfo(*[tuple(["Q4_K"] * 28)] * 7, embed="Q4_K", head="Q6_K")
Q7B_Q4 = Dims(hidden=3584, intermediate=18944, n_layers=28, n_heads=28, n_kv_heads=4, vocab=152064, tied=False, quant=Q4)
PEERS = {"models": {"m7": {"torch_model": "~/models/none"}},
         "peers": {"m5": {"host": "x", "ssh": None, "backend": "metal", "mem_gb": 24, "metal_working_set_gb": 18.2, "python": "/py", "bind": "127.0.0.1"},
                   "gtx": {"host": "g", "ssh": "gtx", "backend": "cuda", "mem_gb": 8.0, "python": "/py", "bind": "10.0.0.2"},
                   "air": {"host": "a", "ssh": "air", "backend": "metal", "mem_gb": 16, "metal_working_set_gb": 12.1, "python": "/py", "bind": "10.0.0.3"}}}


def world(speeds: dict, dims: Dims, rtt=7.0, mb=20.0, const=Constants()) -> World:
    return World({h: HostProfile(h, c, c / 50) for h, c in speeds.items()}, {(a, b): Link(rtt, mb) for a in speeds for b in speeds if a != b},
                 Shape(dims.n_layers, dims.hidden), const)


# ---- the model bytes and the memory check ---------------------------------------------------------------------------------
@pytest.mark.parametrize("dims", [Q7B, Q15B, Q7B_Q4], ids=["7b-bf16", "1.5b-bf16-tied", "7b-q4k"])
@pytest.mark.parametrize("k", [1, 3])
def test_the_byte_model_of_the_search_agrees_with_the_engine_planner_for_one_rank(dims, k):
    opt = Options(k=k)
    mb = autoplan.model_bytes("m", dims, opt)
    one = {"model": "m", "max_seq_len": opt.max_seq_len, "prefill_max": opt.prefill_max, "granule": opt.granule,
           "stages": [{"name": "s0", "layers": [0, dims.n_layers], "embed": True, "lm_head": True, "ranks": [{"host": "h", "device": "cuda", "port": 1}]}]}
    planned = plan(dims, placement_from_dict(one), check_budget=False, kv_slots=k)[0].planned["total"]
    assert stage_bytes(mb, 0, dims.n_layers, True, True, k) == pytest.approx(planned, rel=0.002)
    assert mb.n_layers == dims.n_layers and mb.tied == dims.tied and mb.head_unit == (2 if dims.quant else 1)


def test_the_verifier_is_the_engine_planner_with_k_kv_slots():
    opt = Options(k=1)
    mb = autoplan.model_bytes("m7", Q7B, opt)
    hs = [Host("m5", "mps", 7.0), Host("gtx", "cuda", 6.5), Host("air", "mps", 6.0)]
    res = search(hs, "m5", mb, world({"m5": 4.8, "gtx": 3.0, "air": 6.5}, Q7B), opt, verify=autoplan.verifier(Q7B))
    v = autoplan.verifier(Q7B)
    ok = v(res.chosen.stages, res.chosen.placement, 1)
    assert ok["ok"] and set(ok["hosts"]) == {"m5", "gtx", "air"} and ok["bytes_per_step"] == res.chosen.bytes_per_token
    assert all(t["total"] <= t["budget"] for t in ok["hosts"].values())
    many = v(res.chosen.stages, res.chosen.placement, 40)                    # forty KV caches do not fit
    assert not many["ok"] and "over budget" in many["error"]


@pytest.mark.parametrize("seed", range(8))
def test_every_feasible_candidate_passes_the_engine_planner(seed):
    rnd = random.Random(seed)
    dims = rnd.choice([Q7B, Q7B_Q4, Q15B])
    names = ["m5", "gtx", "air", "pc"][:rnd.randint(2, 4)]
    hs = [Host(n, rnd.choice(["mps", "cuda"]), round(rnd.uniform(1.5, 9.0), 1)) for n in names]
    k = rnd.randint(1, 3)
    opt = Options(k=k, k_max=4)
    w = world({n: rnd.uniform(1.0, 8.0) for n in names}, dims, rtt=rnd.uniform(0.5, 12.0))
    res = search(hs, "m5", autoplan.model_bytes("m", dims, opt), w, opt, workload=[(40, 6), (60, 30)] if seed % 2 else None,
                 verify=autoplan.verifier(dims))
    feas = [c for c in res.candidates if c.feasible]
    for c in feas:
        specs = plan(dims, placement_from_dict(c.placement), kv_slots=c.k)       # raises PlanError when it does not fit
        assert specs[0].host == "m5" and specs[0].embed_rows is not None
        for kk, r in enumerate(c.rates, 1):
            if r is None:
                with pytest.raises(PlanError):
                    plan(dims, placement_from_dict(c.placement), kv_slots=kk)
    if res.chosen is not None:
        assert res.chosen in feas and res.chosen.n_hosts == res.n_min and "m5" in res.chosen.hosts
        assert all(c.note == MORE_HOSTS for c in feas if c.n_hosts > res.n_min)
        assert not any(c.feasible and c.n_hosts < res.n_min for c in res.candidates)
    else:
        assert not feas


def test_the_search_finds_the_split_of_the_codex_review_that_the_engine_accepts():
    # 1.5B on the M5 (1.32 GB) and gtx (2.40 GB): the engine takes a TP group of 4 and 8 heads at 1.3156 and 2.3954 GB.
    # The byte model of the search charged the small rank a whole workspace and a second KV head, and found nothing.
    opt = Options(k=1)
    hs = [Host("m5", "mps", 1.32), Host("gtx", "cuda", 2.40)]
    res = search(hs, "m5", autoplan.model_bytes("m15", Q15B, opt), world({"m5": 1.0, "gtx": 1.0}, Q15B), opt, None, autoplan.verifier(Q15B))
    assert res.chosen is not None and res.chosen.form == "TP" and res.n_min == 2
    assert [r["weight"] for r in res.chosen.placement["stages"][0]["ranks"]] == [4, 8]
    assert res.chosen.memory_gb["m5"][0] == pytest.approx(1.31557, abs=1e-4) and res.chosen.memory_gb["gtx"][0] == pytest.approx(2.39536, abs=1e-4)
    # one rank on MPS below the heap of 1 GiB: the engine counts the heap only for a tensor of 10 MiB or more
    tiny = search([Host("m5", "mps", 0.5)], "m5", autoplan.model_bytes("t", TINY, opt), world({"m5": 1.0}, TINY), opt, None, autoplan.verifier(TINY))
    assert tiny.chosen is not None and tiny.chosen.form == "single" and tiny.chosen.memory_gb["m5"][0] == pytest.approx(0.21433, abs=1e-4)
    big = autoplan.model_bytes("m15", Q15B, opt)
    assert big.rank_bytes(0, 28, True, True, 1, (12,), ("mps",))[0] == pytest.approx(stage_bytes(big, 0, 28, True, True, 1), rel=1e-9)
    # the bytes the search places cuts with are the bytes the memory check counts: per host, for every K, with and without pairs
    from nocturne.engines.torch_tp.plan import PROCESS_OVERHEAD
    for k, pair in ((1, False), (3, False), (3, True)):
        mb = autoplan.model_bytes("m7", Q7B, Options(k=k), pair)
        hs = {"m5": Host("m5", "mps", 99.0), "gtx": Host("gtx", "cuda", 99.0), "air": Host("air", "mps", 99.0)}
        st = [Stage(("m5",), (0, 9), embed=True), Stage(("gtx", "air"), (9, 28), (16 / 28, 12 / 28), head=True)]
        v = autoplan.verifier(Q7B, pair)(st, placement_of(st, hs, mb, Options(k=k)), k)
        own = {"m5": mb.rank_bytes(0, 9, True, False, k, (28,), ("mps",))[0]}
        own["gtx"], own["air"] = mb.rank_bytes(9, 28, False, True, k, (16, 12), ("cuda", "mps"))
        assert v["ok"] and {h: own[h] + PROCESS_OVERHEAD[hs[h].device] for h in own} == {h: x["total"] for h, x in v["hosts"].items()}, (k, pair)


@pytest.mark.parametrize("seed", range(10))
def test_whatever_the_engine_planner_accepts_on_two_hosts_the_search_finds(seed):
    """The other direction of the property test above: every pipeline cut and every TP share of two hosts goes to
    the engine planner. When it accepts one, the search must choose something; when it accepts none, nothing."""
    rnd = random.Random(1000 + seed)
    dims, opt = Q15B, Options(k=1)
    hs = {"m5": Host("m5", "mps", round(rnd.uniform(0.9, 2.9), 3)), "gtx": Host("gtx", "cuda", round(rnd.uniform(0.9, 2.9), 3))}
    mb, verify = autoplan.model_bytes("m15", dims, opt), autoplan.verifier(dims)
    layouts = [[Stage(("m5",), (0, c), embed=True), Stage(("gtx",), (c, dims.n_layers), head=True)] for c in range(1, dims.n_layers)]
    layouts += [[Stage(("m5", "gtx"), (0, dims.n_layers), (h / dims.n_heads, 1 - h / dims.n_heads), True, True)] for h in range(1, dims.n_heads)]
    accepted = [st for st in layouts if verify(st, placement_of(st, hs, mb, opt), 1)["ok"]]
    res = search(list(hs.values()), "m5", mb, world({"m5": rnd.uniform(1, 4), "gtx": rnd.uniform(1, 4)}, dims), opt, None, verify)
    assert (res.chosen is not None) == bool(accepted), (hs, len(accepted), res.reason)
    if accepted and not any(len(st) == 2 for st in accepted):                # only a TP group fits: the search has one, and the engine takes it
        assert res.chosen.form == "TP" and verify(res.chosen.stages, res.chosen.placement, 1)["ok"]


def test_the_session_11_setup_gives_the_hand_made_pipeline():
    out = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, peers=PEERS, budgets={"m5": 7.0, "gtx": 6.5, "air": 6.0}, dims=Q7B,
                             profiles_file=str(S12 / "hand_timing_7b.json"), links_file=str(S12 / "links_s11.json"),
                             workload_tokens_file=str(S12 / "workload_w1_tokens_7b.json"), log=lambda *a: None)
    res, rows = out["result"], out["rows"]
    assert res.n_min == 3 and res.k == 3 and rows[0]["chosen"] and rows[0]["form"] == "PP"
    assert rows[0]["layout"] == "m5 0-10 | gtx 10-22 | air 22-28"            # P3 of session 11: 10, 12 and 6 layers
    assert rows[0]["bytes_per_token"] == 14384 and rows[0]["workload"]["tokens"] == 320
    forms = [r["form"] for r in rows if r["feasible"]]
    assert {"PP", "interleaved", "hybrid", "TP"} <= set(forms)
    assert all(r["note"].startswith("not chosen") for r in rows[1:] if r["feasible"])
    assert out["summary"]["objective"] == "workload rate" and out["summary"]["constants"]["constants"]["tp_fixed_ms"] > 0
    two = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 3, peers=PEERS, budgets={"m5": 12.0, "gtx": 6.5, "air": 6.0}, dims=Q7B,
                             profiles_file=str(S12 / "hand_timing_7b.json"), links_file=str(S12 / "links_s11.json"),
                             workload_tokens_file=str(S12 / "workload_w1_tokens_7b.json"), log=lambda *a: None)
    assert two["result"].n_min == 2 and two["rows"][0]["hosts"] == ["m5", "gtx"]          # the M5 and the better partner
    assert any(r["n_hosts"] == 3 and r["note"] == MORE_HOSTS for r in two["rows"])


def test_the_files_of_a_plan_and_the_prediction_of_the_record(tmp_path):
    out = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 2, peers=PEERS, budgets={"m5": 7.0, "gtx": 6.5, "air": 6.0}, dims=Q7B,
                             profiles_file=str(S12 / "hand_timing_7b.json"), links_file=str(S12 / "links_s11.json"),
                             workload_tokens_file=str(S12 / "workload_w1_tokens_7b.json"), log=lambda *a: None)
    files = autoplan.write(out, tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {"plan_table.json", "plan_table.csv", "plan_table.md", "placement_auto.yaml"}
    import yaml
    y = yaml.safe_load((tmp_path / "placement_auto.yaml").read_text())
    specs = plan(Q7B, placement_from_dict(y), kv_slots=2)
    assert [s.host for s in specs] == ["m5", "gtx", "air"] and y["coordinator"] == {"host": "m5"} and y["host_budget_gb"]["gtx"] == 6.5
    j = json.loads((tmp_path / "plan_table.json").read_text())
    assert j["rows"][0]["chosen"] and j["summary"]["k"] == 2 and j["profile"]["hosts"]["gtx"]["decode_ms"] == 3.0
    assert files["placement_sha256"] and "—" not in (tmp_path / "plan_table.md").read_text()
    p = autoplan.prediction_of(out)
    assert p["k"] == 2 and p["n_min"] == 3 and p["allow_extra_hosts"] is False and set(p["busy_ms"]) == {"m5", "gtx", "air"}
    assert p["tau1_ms"] > 0 and p["rate"]["2"] > p["rate"]["1"] and p["workload"]["tokens_per_s"] > 0 and p["constants"]["source"]
    assert autoplan.parse_budgets("m5=7.0, gtx=6.5") == {"m5": 7.0, "gtx": 6.5} and autoplan.parse_budgets(None) == {}
    extra = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 2, peers=PEERS, budgets={"m5": 12.0, "gtx": 6.5, "air": 6.0}, dims=Q7B,
                               allow_extra_hosts=True, profiles_file=str(S12 / "hand_timing_7b.json"), links_file=str(S12 / "links_s11.json"),
                               workload_tokens_file=str(S12 / "workload_w1_tokens_7b.json"), log=lambda *a: None)
    assert autoplan.prediction_of(extra)["allow_extra_hosts"] is True and "--allow-extra-hosts was on" in extra["summary"]["reason"]
    assert not any(r["note"] == MORE_HOSTS for r in extra["rows"])
    assert out["world"].shape.first_logits_bytes == Q7B.vocab * 2             # a run asks the head for the first logits, bf16
    assert out["summary"]["workload"]["lengths_sha256"] == runconfig.lengths_sha256(json.loads((S12 / "workload_w1_tokens_7b.json").read_text())["requests"])
    # a plan that chooses nothing leaves no placement of an earlier plan in the folder (the Codex review, low 1)
    none = autoplan.auto_plan(["m5", "gtx", "air"], "m7", 2, peers=PEERS, budgets={"m5": 2.0, "gtx": 2.0, "air": 2.0}, dims=Q7B,
                              profiles_file=str(S12 / "hand_timing_7b.json"), links_file=str(S12 / "links_s11.json"),
                              workload_tokens_file=str(S12 / "workload_w1_tokens_7b.json"), log=lambda *a: None)
    again = autoplan.write(none, tmp_path)
    assert none["result"].chosen is None and "placement" not in again and not (tmp_path / "placement_auto.yaml").exists()
    assert json.loads((tmp_path / "plan_table.json").read_text())["summary"]["n_min"] is None


def test_a_workload_the_coordinator_would_refuse_is_refused_by_the_plan(tmp_path):
    def plan_for(requests, k=1, **kw):
        f = tmp_path / "tokens.json"
        f.write_text(json.dumps({"requests": requests}))
        return autoplan.auto_plan(["m5"], "m7", k, peers=PEERS, budgets={"m5": 4.0}, dims=TINY, profiles_file=str(S12 / "hand_timing_7b.json"),
                                  workload_tokens_file=str(f), log=lambda *a: None, **kw)
    assert plan_for([[256, 1]])["result"].chosen is not None
    with pytest.raises(ValueError, match="request 2 of the workload has a prompt of 257 tokens.*prefill_max"):
        plan_for([[10, 1], [257, 1]])
    with pytest.raises(ValueError, match="request 1 of the workload has 200 prompt tokens and asks for 3900"):
        plan_for([[200, 3900]])
    assert plan_for([[200, 3896]])["result"].chosen is not None               # 4096 in all: the engine takes it
    with pytest.raises(ValueError, match="--k must be 1 to 256"):
        plan_for([[10, 1]], k=257)
    with pytest.raises(ValueError, match="--k must be 1 to 256"):
        plan_for([[10, 1]], k=0)
    autoplan.check_workload([(256, 4)], [3840], 256, 4096)
    with pytest.raises(ValueError, match="asks for 3841"):                    # the request counts, not the answer that came
        autoplan.check_workload([(256, 4)], [3841], 256, 4096)


def test_the_help_of_the_command_line_needs_no_torch():
    import subprocess
    import sys
    code = ("import sys; sys.modules['torch'] = None\n"
            "from nocturne.engines.torch_tp.__main__ import main\n"
            "main(['plan', '--help'])")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0 and "--allow-extra-hosts" in r.stdout and "--workload-tokens" in r.stdout, r.stderr[-400:]
    assert autoplan.add_arguments is __import__("nocturne.engines.torch_tp.autoargs", fromlist=["x"]).add_arguments


def test_auto_plan_refuses_unknown_hosts_and_a_requester_outside_them():
    with pytest.raises(ValueError, match="unknown or repeated"):
        autoplan.auto_plan(["m5", "zz"], "m7", 1, peers=PEERS, dims=Q7B)
    with pytest.raises(ValueError, match="requester"):
        autoplan.auto_plan(["m5", "gtx"], "m7", 1, peers=PEERS, dims=Q7B, requester="air")


def test_dims_survive_json_and_the_workload_is_estimated_without_a_tokenizer():
    for d in (Q7B, Q7B_Q4):
        assert autoplan.dims_from_json(json.loads(json.dumps(autoplan.dims_to_json(d)))) == d
    reqs, how = autoplan.workload_tokens([{"prompt": "x" * 400, "n": 32, "ignore_eos": False, "expected": "936"},
                                          {"prompt": "y" * 40, "n": 96, "ignore_eos": True}])
    assert reqs == [(130, 4), (40, 96)] and "estimated" in how


# ---- the compute profile ----------------------------------------------------------------------------------------------------
TINY = Dims(hidden=64, intermediate=128, n_layers=3, n_heads=4, n_kv_heads=2, vocab=256, tied=False)


def test_the_shape_key_names_what_decides_the_time_of_a_layer():
    a, b = prof.shape_of(Q7B), prof.shape_of(Q7B_Q4)
    assert prof.shape_key(a) != prof.shape_key(b) and prof.shape_key(a).startswith("qwen2_h3584_i18944_q28_bf16_")
    assert "q4_k" in prof.shape_key(b) and len(b["kinds"]) == 1 and b["kinds"][0]["layers"] == list(range(28))
    fewer = prof.shape_of(Dims(hidden=3584, intermediate=18944, n_layers=12, n_heads=28, n_kv_heads=4, vocab=152064, tied=False))
    assert prof.shape_key(fewer) == prof.shape_key(a)                       # the number of layers does not change the time of a layer
    mixed = QuantInfo(*[tuple(["Q4_K"] * 14 + ["Q6_K"] * 14)] * 7, embed="Q4_K", head="Q6_K")
    m = prof.shape_of(Dims(hidden=3584, intermediate=18944, n_layers=28, n_heads=28, n_kv_heads=4, vocab=152064, tied=False, quant=mixed))
    assert [k["layers"] for k in m["kinds"]] == [list(range(14)), list(range(14, 28))]
    p = {"kinds": [{"layers": list(range(14)), "decode_ms": 1.0}, {"layers": list(range(14, 28)), "decode_ms": 2.0}]}
    assert prof.per_layer(p, "decode_ms", 28) == tuple([1.0] * 14 + [2.0] * 14)
    with pytest.raises(ValueError):
        prof.per_layer({"kinds": [{"layers": [0], "decode_ms": 1.0}, {"layers": [1], "decode_ms": 2.0}]}, "decode_ms", 3)
    assert prof.per_layer({"kinds": [{"layers": list(range(28)), "decode_ms": 1.5}]}, "decode_ms", 40) == (1.5,) * 40      # one kind serves any layer count
    other = QuantInfo(*[tuple(["Q4_K"] * 4 + ["Q6_K"] * 24)] * 7, embed="Q4_K", head="Q6_K")
    o = prof.shape_of(Dims(hidden=3584, intermediate=18944, n_layers=28, n_heads=28, n_kv_heads=4, vocab=152064, tied=False, quant=other))
    assert prof.shape_key(o) != prof.shape_key(m)                           # the same kinds on other layers: another cache file


def test_a_cached_profile_is_measured_again_when_old_or_when_the_engine_or_torch_changed():
    now = 1_000_000.0
    p = {"time": now - 3600, "engine_sha256": "e1", "torch": "2.1", "device": "mps", "head_ms": 2.0, "embed_ms": 0.1, "step_ms": 0.3,
         "kinds": [{"layers": [0], "decode_ms": 1.0, "prefill_ms": 0.1}]}
    # a file that parses and lacks a number the planner reads is not a cache hit (the Codex review, finding 12)
    for broken in (dict(p, kinds=[{}]), dict(p, kinds=[{"layers": [0], "decode_ms": 1.0}]), dict(p, kinds=[{"layers": [0], "decode_ms": "1", "prefill_ms": 0.1}]),
                   dict(p, kinds=[{"layers": [], "decode_ms": 1.0, "prefill_ms": 0.1}]), dict(p, kinds=[{"layers": [0], "decode_ms": 0.0, "prefill_ms": 0.1}]),
                   dict(p, head_ms=None), {k: v for k, v in p.items() if k != "step_ms"}, dict(p, embed_ms=float("nan")), dict(p, kinds="x")):
        assert prof.stale(broken, "e1", "2.1", now) == "the cached profile is not complete", broken
    mixed = QuantInfo(*[tuple(["Q4_K"] * 2 + ["Q6_K"] * 1)] * 7, embed="Q4_K", head="Q6_K")
    shape = prof.shape_of(Dims(hidden=64, intermediate=128, n_layers=3, n_heads=4, n_kv_heads=2, vocab=256, tied=False, quant=mixed))
    two = dict(p, kinds=[{"layers": [0, 1], "decode_ms": 1.0, "prefill_ms": 0.1}, {"layers": [2], "decode_ms": 2.0, "prefill_ms": 0.2}])
    assert prof.stale(two, "e1", "2.1", now, shape=shape) is None and prof.complete(two, shape)
    assert prof.stale(dict(two, kinds=two["kinds"][:1]), "e1", "2.1", now, shape=shape) == "the cached profile is not complete"       # layer 2 has no time
    assert prof.stale(p, "e1", "2.1", now) is None and prof.stale(p, "e1", "2.1", now, device="mps") is None
    assert prof.stale(p, "e1", "2.1", now, device="cuda") == "the device changed"
    assert prof.stale({"time": now, "engine_sha256": "e1", "torch": "2.1"}, "e1", "2.1", now) == "the cached profile is not complete"
    assert prof.stale(None, "e1", "2.1", now) == "no cached profile"
    assert prof.stale(dict(p, time=now - 8 * 86400), "e1", "2.1", now) == "older than 7 days"
    assert prof.stale(dict(p, time=now - 6.9 * 86400), "e1", "2.1", now) is None
    assert prof.stale(p, "e2", "2.1", now) == "the engine files changed"
    assert prof.stale(p, "e1", "2.2", now) == "torch changed"


def test_the_cache_is_read_written_and_passed_by_with_reprofile(tmp_path):
    shape, calls = prof.shape_of(TINY), []

    def run(peer, python, shp, device):
        calls.append(peer["name"])
        return {"time": time.time(), "engine_sha256": "e1", "torch": "2.1", "device": device, "head_ms": 2.0, "embed_ms": 0.1, "step_ms": 0.3,
                "kinds": [{"layers": [0, 1, 2], "decode_ms": float(len(calls)), "prefill_ms": 0.1}]}

    kw = dict(root=str(tmp_path), run=run, log=lambda *a: None)
    first = prof.cached("air", {"ssh": "x"}, "/py", shape, "mps", "e1", "2.1", **kw)
    assert calls == ["air"] and first["cache"]["used"] is False and first["cache"]["why"] == "no cached profile"
    path = Path(prof.cache_path("air", shape, str(tmp_path)))
    assert path.exists() and path.parent.name == "air" and path.name == prof.shape_key(shape) + ".json"
    again = prof.cached("air", {"ssh": "x"}, "/py", shape, "mps", "e1", "2.1", **kw)
    assert calls == ["air"] and again["cache"]["used"] is True and again["kinds"][0]["decode_ms"] == 1.0
    forced = prof.cached("air", {"ssh": "x"}, "/py", shape, "mps", "e1", "2.1", reprofile=True, **kw)
    assert calls == ["air", "air"] and forced["cache"]["why"] == "--reprofile" and forced["kinds"][0]["decode_ms"] == 2.0
    changed = prof.cached("air", {"ssh": "x"}, "/py", shape, "mps", "e2", "2.1", **kw)
    assert len(calls) == 3 and changed["cache"]["why"] == "the engine files changed"
    prof.cached("gtx", {"ssh": "y"}, "/py", shape, "cuda", "e1", "2.1", **kw)
    assert calls[-1] == "gtx" and (tmp_path / "gtx").is_dir()               # one folder per host
    n = len(calls)
    moved = prof.cached("air", {"ssh": "x"}, "/py", shape, "cuda", "e2", "2.1", **kw)
    assert len(calls) == n + 1 and moved["cache"]["why"] == "the device changed"
    path.write_text('{"time": 1, "kinds": [')                                # a file cut short by a crash
    fixed = prof.cached("air", {"ssh": "x"}, "/py", shape, "cuda", "e2", "2.1", **kw)
    assert len(calls) == n + 2 and fixed["cache"]["why"] == "the cached file cannot be read" and json.loads(path.read_text())["kinds"]
    path.write_text("not json")
    assert prof.cached("air", {"ssh": "x"}, "/py", shape, "cuda", "e2", "2.1", reprofile=True, **kw)["cache"]["why"] == "--reprofile"
    assert [f.name for f in path.parent.iterdir()] == [path.name]           # written through a temporary file that is gone
    j = json.loads(path.read_text())
    path.write_text(json.dumps(dict(j, kinds=[{}])))                         # parses, and holds no time
    n = len(calls)
    again = prof.cached("air", {"ssh": "x"}, "/py", shape, "cuda", "e2", "2.1", **kw)
    assert len(calls) == n + 1 and again["cache"]["why"] == "the cached profile is not complete"


@pytest.mark.parametrize("quant", [None, "Q8_0", "Q4_K"])
def test_the_benchmark_runs_the_engines_layer_on_random_weights(quant):
    q = QuantInfo(*[tuple([quant] * 3)] * 7, embed=quant, head=quant) if quant else None
    d = Dims(hidden=256, intermediate=512, n_layers=3, n_heads=4, n_kv_heads=2, vocab=512, tied=False, quant=q)
    shape = prof.shape_of(d)
    r = prof.bench(shape, "cpu", repeats=3, contend=False)
    k = r["kinds"][0]
    assert r["device"] == "cpu" and r["torch"] == torch.__version__ and r["shape_key"] == prof.shape_key(shape) and r["contention"] is None
    assert k["decode_ms"] > 0 and k["prefill_ms"] >= 0 and r["head_ms"] > 0 and r["embed_ms"] > 0 and r["step_ms"] >= 0
    assert k["raw_ms"]["decode_3"] > k["raw_ms"]["decode_1"] and k["raw_ms"]["prefill_1"] > k["raw_ms"]["decode_1"] * 0.5
    assert r["engine_sha256"] == hybrid_run.engine_hash_local() and r["kv_len"] == 256 and r["prefill_tokens"] == 64
    w = prof._weight(64, 512, quant, torch.bfloat16, "cpu")
    assert bool(torch.isfinite((w.weight(torch.float32) if quant else w.float())).all())            # random blocks give finite weights
    hp = autoplan.host_profile("h", r, 3)
    assert hp.decode_ms == (k["decode_ms"],) * 3 and hp.contention == 1.0 and hp.head_ms == r["head_ms"]


def test_two_processes_at_once_give_a_contention_factor():
    r = prof.bench(prof.shape_of(TINY), "cpu", repeats=2, contend=True, contend_s=0.4)
    assert r["contention"] is not None and 0.2 < r["contention"] < 5.0 and len(r["together_ms"]) == 2 and r["alone_ms"] > 0


def test_a_hand_profile_is_read_as_one_number_per_host():
    hp = autoplan.host_profile("m5", {"decode_ms": 4.8, "prefill_ms": 0.06, "head_ms": 7.0}, 28)
    assert hp.decode_ms == 4.8 and hp.prefill_ms == 0.06 and hp.head_ms == 7.0 and hp.step_ms == 0.0 and hp.contention == 1.0
    assert autoplan.links_of({"m5 -> gtx": {"rtt_ms": 7.0, "mb_per_s": 20.0}}) == {("m5", "gtx"): Link(7.0, 20.0)}


# ---- the link profile -------------------------------------------------------------------------------------------------------
def test_the_link_profile_measures_both_directions_over_a_real_socket_and_leaves_no_listener():
    port = free_ports(1)[0]
    rc = []
    t = threading.Thread(target=lambda: rc.append(linkprofile.listen_main("127.0.0.1", port, accept_s=10.0)), daemon=True)
    t.start()
    res = linkprofile.probe_main("127.0.0.1", port, mib=1)
    t.join(10)
    assert not t.is_alive() and rc == [0]                                  # the listener ends after its one connection
    d = linkprofile.directed("a", "b", res)
    assert set(d) == {("a", "b"), ("b", "a")} and d[("a", "b")]["rtt_ms"] == d[("b", "a")]["rtt_ms"] == res["rtt_median_ns"] / 1e6
    assert d[("a", "b")]["mb_per_s"] == res["out"]["mb_per_s"] and d[("b", "a")]["mb_per_s"] == res["back"]["mb_per_s"]
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", port), timeout=1)


def test_the_listener_refuses_every_address_and_ends_when_nobody_connects():
    for every in ("0.0.0.0", "0", "0x0", "", "::", "0.0.0.0:1"):
        assert transport.is_wildcard(every)
        with pytest.raises(ValueError, match="0.0.0.0"):
            linkprofile.listen_main(every, free_ports(1)[0])
    assert not transport.is_wildcard("127.0.0.1") and not transport.is_wildcard("10.0.0.7") and not transport.is_wildcard("gtx.local")
    with pytest.raises(ValueError, match="bind address"):
        linkprofile.measure_pair("m5", "x", {"peers": {"m5": {"bind": "127.0.0.1"}, "x": {"bind": "0"}}})
    t0 = time.time()
    assert linkprofile.listen_main("127.0.0.1", free_ports(1)[0], accept_s=0.3) == 1 and time.time() - t0 < 5
    with pytest.raises(ValueError, match="bind address"):
        linkprofile.measure_pair("m5", "x", {"peers": {"m5": {"bind": "127.0.0.1"}, "x": {"bind": "0.0.0.0"}}})


def test_the_listening_socket_is_closed_on_every_way_out(monkeypatch):
    closed = []

    class Srv:
        def settimeout(self, s):
            pass

        def accept(self):
            raise TimeoutError

        def close(self):
            closed.append(True)

    monkeypatch.setattr(transport, "listen", lambda bind, port: Srv())
    assert linkprofile.listen_main("127.0.0.1", 1, accept_s=0.1) == 1 and closed == [True]


def test_a_listener_that_says_nothing_is_stopped_and_named(monkeypatch):
    import sys
    from nocturne.engines.torch_tp import operate
    monkeypatch.setattr(operate, "shell_argv", lambda peer, cmd: [sys.executable, "-c", "import time; time.sleep(30)"])
    t0 = time.time()
    with pytest.raises(RuntimeError, match="did not start in 1 s"):
        linkprofile.measure_pair("a", "b", {"peers": {"a": {"bind": "127.0.0.1"}, "b": {"bind": "127.0.0.1"}}}, start_s=1.0)
    assert time.time() - t0 < 10


def test_the_memory_check_counts_the_work_space_of_a_pair():
    from nocturne.placement.cost import Stage
    from nocturne.placement.search import placement_of
    opt = Options(k=2)
    hs = {"m5": Host("m5", "mps", 16.0), "air": Host("air", "mps", 16.0)}
    y = placement_of([Stage(("m5", "air"), (0, 28), (0.5, 0.5), embed=True, head=True)], hs, autoplan.model_bytes("m7", Q7B, opt), opt)
    one, two = autoplan.verifier(Q7B)(None, y, 2), autoplan.verifier(Q7B, pair=True)(None, y, 2)
    assert one["ok"] and two["ok"] and all(two["hosts"][h]["total"] > one["hosts"][h]["total"] for h in ("m5", "air"))
    assert autoplan.verifier(Q7B, pair=True)(None, y, 1)["hosts"] == autoplan.verifier(Q7B)(None, y, 1)["hosts"]      # one request: no pair


def test_every_pair_is_probed_once_and_gives_two_directed_links():
    seen = []

    def pair(a, b, peers, port, mib, log):
        seen.append((a, b))
        return {"rtt_min_ns": 5_000_000, "rtt_median_ns": 6_000_000 + 1_000_000 * len(seen), "rounds": 16, "out": {"mb_per_s": 20.0}, "back": {"mb_per_s": 30.0}}

    out = linkprofile.measure(["m5", "gtx", "air"], PEERS, log=lambda *a: None, pair=pair)
    assert seen == [("m5", "gtx"), ("m5", "air"), ("gtx", "air")] and len(out["links"]) == 6 and out["mib"] == linkprofile.MIB == 2
    assert out["links"]["m5 -> gtx"] == {"rtt_ms": 7.0, "rtt_min_ms": 5.0, "mb_per_s": 20.0} and out["links"]["gtx -> m5"]["mb_per_s"] == 30.0
    assert autoplan.links_of(out["links"])[("air", "gtx")] == Link(9.0, 30.0)


# ---- the run driver and the run card ----------------------------------------------------------------------------------------
def test_hybrid_run_takes_a_placement_or_auto_and_keeps_the_planner_options_out_of_other_records(capsys):
    import argparse
    ap = argparse.ArgumentParser()
    autoplan.add_arguments(ap)
    dests = {a.dest for a in ap._actions if a.dest != "help"}
    assert dests | {"auto"} == set(hybrid_run.PLANNER_ARGS)
    assert ap.parse_args([]).allow_extra_hosts is False and ap.parse_args([]).reprofile is False and ap.parse_args([]).k == 1
    for argv, text in ((["--run-id", "x"], "give --placement FILE, or --auto"),
                       (["--run-id", "x", "--auto", "--placement", "p.yaml", "--hosts", "m5", "--model", "m"], "not both"),
                       (["--run-id", "x", "--auto", "--hosts", "m5"], "--auto needs --hosts and --model")):
        with pytest.raises(SystemExit):
            hybrid_run.main(argv)
        assert text in capsys.readouterr().err


def test_an_auto_run_that_cannot_plan_starts_nothing_and_says_why(tmp_path, monkeypatch, capsys):
    def boom(a, workload, log):
        raise RuntimeError("host air does not answer")
    monkeypatch.setattr(autoplan, "from_args", boom)
    monkeypatch.setattr(hybrid_run, "Operator", None, raising=False)
    rc = hybrid_run.main(["--auto", "--hosts", "m5,air", "--model", "m7", "--run-id", "AUTO_fail", "--session-dir", str(tmp_path)])
    rec = json.loads((tmp_path / "runs" / "AUTO_fail" / "record.json").read_text())
    assert rc == 3 and rec["outcome"] == "plan_rejected" and "host air does not answer" in rec["error"] and rec["planner"]["auto"] is True
    assert "commands" not in rec and "host air does not answer" in capsys.readouterr().out


def test_auto_with_pairs_is_checked_against_k_and_a_k_the_planner_lowered_starts_nothing(tmp_path, monkeypatch, capsys):
    import types
    with pytest.raises(SystemExit):                                          # K = 1 can carry no pair: refused before planning
        hybrid_run.main(["--auto", "--hosts", "m5", "--model", "m7", "--run-id", "x", "--tp-interleave", "2", "--session-dir", str(tmp_path)])
    assert "--tp-interleave 2 needs --slots 2 or more" in capsys.readouterr().err
    seen = {}

    def lowered(a, workload, log):                                           # asked K = 2, the KV memory holds one
        seen["k"] = a.k
        return {"result": types.SimpleNamespace(k=1, chosen=object()), "summary": {"reason": "K was lowered from 2 to 1"}}
    monkeypatch.setattr(autoplan, "from_args", lowered)
    monkeypatch.setattr(autoplan, "write", lambda out, d: {"placement": str(tmp_path / "p.yaml")})
    rc = hybrid_run.main(["--auto", "--hosts", "m5", "--model", "m7", "--k", "2", "--tp-interleave", "2", "--run-id", "AUTO_pair",
                          "--session-dir", str(tmp_path)])
    rec = json.loads((tmp_path / "runs" / "AUTO_pair" / "record.json").read_text())
    assert seen["k"] == 2 and rc == 3 and rec["outcome"] == "plan_rejected" and "K = 1 after planning" in rec["error"] and "commands" not in rec


def test_the_card_compares_the_prediction_with_what_the_run_measured():
    rec = {"prediction": {"workload": {"tokens_per_s": 11.0, "ms_per_decode_step": 90.0, "ttft_ms_mean": 300.0}, "bytes_per_token": 14384,
                          "busy_ms": {"m5": 48.0, "gtx": 36.0}, "form": "PP", "hosts": ["m5", "gtx"], "k": 2, "reason": "r", "rate": {"2": 12.0},
                          "bottleneck": "b"},
           "throughput": {"tokens_per_s": 10.0},
           "requests": [{"rid": "warmup_1", "n_gen": 8, "t0_mono_ns": 0, "first_token_mono_ns": 10 ** 9, "t1_mono_ns": 2 * 10 ** 9},
                        {"rid": "a", "n_gen": 11, "t0_mono_ns": 0, "first_token_mono_ns": 250 * 10 ** 6, "t1_mono_ns": 1250 * 10 ** 6}],
           "timeline": {"decode_bytes_per_step": 14400.0,
                        "per_rank_ms_per_step": {"s0/0": {"host": "m5", "compute": 47.0, "host_copy": 1.0}, "s1/0": {"host": "gtx", "compute": 39.0, "host_copy": 1.0}}}}
    rows = {r[0]: r[1:] for r in card.prediction_rows(rec)}
    assert rows["workload tokens per second"] == [11.0, 10.0, pytest.approx(10.0)]
    assert rows["ms per decode step of a request, pooled"] == [90.0, pytest.approx(100.0), pytest.approx(-10.0)]      # the warm-up is left out
    assert rows["ms to the first token, mean"][1] == pytest.approx(250.0)
    assert rows["compute per token on gtx, ms (U_h)"] == [36.0, 40.0, pytest.approx(-10.0)] and rows["compute per token on m5, ms (U_h)"][2] == pytest.approx(0.0)
    html = card.prediction_html({"prediction": card.prediction_rows(rec), "prediction_info": rec["prediction"]})
    assert "Predicted against measured" in html and "PP over m5, gtx at K = 2" in html and "--allow-extra-hosts" not in html
    assert card.prediction_rows({"throughput": {"tokens_per_s": 1.0}}) is None and card.prediction_html({}) == ""
    # a run on other prompts than the workload of the prediction: the workload rows are shown and not compared
    w1 = {"file": "w1.json", "sha256": "aa"}
    other = dict(rec, prediction=dict(rec["prediction"], workload_basis=w1), workload={"id": "x", "prompts": 1})
    orows = card.prediction_rows(other)
    assert all(card.OTHER_WORKLOAD in r[0] and r[3] is None and r[2] is not None for r in orows[:3]) and orows[4][3] == pytest.approx(-10.0)
    assert "not compared" in card.prediction_html({"prediction": orows, "prediction_info": rec["prediction"]}) and "not compared" not in html
    assert card.same_workload(dict(other, workload={"sha256": "aa"})) and not card.same_workload(dict(other, workload={"sha256": "bb"}))
    # token counts given by hand: compared only with a run of the same prompt and generated lengths, in the same order
    ran = [{"prompt_n": 46, "tokens": [1, 2, 3, 4]}, {"prompt_n": 78, "tokens": list(range(96))}]
    by_hand = dict(rec["prediction"], workload_basis={"file": "tokens.json", "requests": 2, "lengths_sha256": runconfig.lengths_sha256([(46, 4), (78, 96)])})
    assert card.same_workload(dict(rec, prediction=by_hand, prompts=ran))
    assert not card.same_workload(dict(rec, prediction=by_hand, prompts=ran[::-1]))                              # another order
    assert not card.same_workload(dict(rec, prediction=by_hand, prompts=[ran[0], dict(ran[1], prompt_n=79)]))    # the same count of requests, other lengths
    assert not card.same_workload(dict(rec, prediction=by_hand, prompts=[]))                                     # the run kept no lengths
    assert not card.same_workload(dict(rec, prediction=by_hand, workload={"sha256": "bb", "prompts": 2}))
    no_hash = dict(rec["prediction"], workload_basis={"file": "tokens.json", "requests": 2})
    assert not card.same_workload(dict(rec, prediction=no_hash, prompts=ran))                                    # nothing to compare with: left blank
    assert all(r[3] is None for r in card.prediction_rows(dict(rec, prediction=no_hash, prompts=ran))[:3])
    assert runconfig.lengths_sha256([(46, 4), (78, 96)]) != runconfig.lengths_sha256([(78, 96), (46, 4)])
    bare = card.prediction_rows({"prediction": {"workload": None, "busy_ms": {"m5": 1.0}}})
    assert all(r[3] is None for r in bare)                                    # nothing measured: no error is made up


def test_the_auto_run_recorded_on_the_m5_holds_its_prediction_and_profile():
    d = S12 / "runs" / "AUTO_m5_15b_k2_r1"
    if not (d / "record.json").exists():
        pytest.skip("the run folder is not on this machine")
    rec = json.loads((d / "record.json").read_text())
    assert rec["outcome"] == "completed" and rec["planner"]["auto"] and rec["planner"]["n_min"] == 1 and rec["args"]["slots"] == 2
    assert rec["prediction"]["form"] == "single" and rec["prediction"]["bytes_per_token"] == 0 and rec["profile"]["hosts"]["m5"]["kinds"]
    assert rec["placement"]["file"].endswith("AUTO_m5_15b_k2_r1/placement_auto.yaml")
    rows = {r[0]: r for r in card.prediction_rows(rec)}
    assert abs(rows["workload tokens per second"][3]) < 25
