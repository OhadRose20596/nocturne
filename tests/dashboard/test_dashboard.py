import json
import sys
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from nocturne.dashboard import jobs, join, launch_run, runs
from nocturne.dashboard.server import App, serve
from nocturne.dashboard.store import Store, buckets


def spec(name, stage, group_size=1, host="m5"):
    return {"name": name, "stage": stage, "stage_name": f"s{stage}", "group_size": group_size, "host": host, "device": "mps",
            "layers": [0, 4], "q0": 0, "q1": 4, "planned": {"total": 100, "weights": 80}}


def record(**over):
    rec = {"run_id": "T1", "date": "2026-11-28T10:00:00+0200", "outcome": "completed", "model": {"key": "~/models/gguf/M-Q8_0.gguf"},
           "placement": {"file": "p.yaml", "sha256": "abc"}, "planned": [spec("s0/0", 0), spec("s1/0", 1, host="air")],
           "prompts": [{"id": "a", "kind": "eval", "tokens": [1, 2, 3, 4, 5], "ms_per_step": 100.0, "score": 1.0, "text": "x"},
                       {"id": "b", "kind": "long", "tokens": [1, 2, 3], "ms_per_step": 400.0, "text": "y"}],
           "frames": {"bytes_per_step": 7192.0, "measured_per_step": 3.0, "predicted": {"total": 3}}, "load_s": 5.0,
           "timeline": {"per_rank_ms_per_step": {"s0/0": {"compute": 60.0, "host_copy": 1.0, "send": 1.0, "recv_wait": 38.0,
                                                          "allreduce_wait": 0.0, "other": 0.0, "total_ms": 100.0}}}}
    rec.update(over)
    return rec


def test_mode_of():
    assert runs.mode_of([spec("s0/0", 0)]) == "single"
    assert runs.mode_of([spec("s0/0", 0), spec("s1/0", 1)]) == "PP"
    assert runs.mode_of([spec("s0/0", 0, 2), spec("s0/1", 0, 2)]) == "TP"
    assert runs.mode_of([spec("s0/0", 0, 2), spec("s0/1", 0, 2), spec("s1/0", 1)]) == "hybrid"
    assert runs.mode_of([]) == "unknown"


def test_pooled_step_time_counts_n_minus_one_steps_per_prompt():
    ms, steps = runs.pooled_ms_per_step(record()["prompts"])
    assert steps == 6 and ms == pytest.approx((4 * 100.0 + 2 * 400.0) / 6)
    assert runs.pooled_ms_per_step([]) == (None, 0)


def test_log_end_adds_a_day_when_the_clock_wraps():
    start = runs.parse_date("2026-11-28T23:59:00+0200")
    end = runs.log_end("23:59:10 a\nnot stamped\n00:01:10 b\n", start)
    assert end - start == pytest.approx(130.0)
    assert runs.log_end("no stamps here", start) is None


def test_summarize_reduces_a_record_without_reading_files():
    s = runs.summarize(record(), session="sess", prompt_text={"a": "what is 1+1"}, end_ts=runs.parse_date("2026-11-28T10:02:00+0200"))
    assert s["id"] == "sess/T1" and s["model"] == "M-Q8_0" and s["mode"] == "PP" and s["hosts"] == ["m5", "air"]
    assert s["wall_s"] == 120.0 and s["tokens_out"] == 8 and s["decode_steps"] == 6 and s["accuracy"] == 1.0
    assert s["prompts"][0]["prompt"] == "what is 1+1" and s["prompts"][1]["prompt"] is None
    assert s["ranks"][0]["ms"]["compute"] == 60.0 and "ms" not in s["ranks"][1] and s["has_timeline"]
    assert "prompts" not in runs.brief(s)


def test_summarize_survives_a_record_that_failed_early():
    s = runs.summarize({"run_id": "F", "date": "bad", "outcome": "plan_rejected", "error": "over budget"})
    assert s["outcome"] == "plan_rejected" and s["mode"] == "unknown" and s["ranks"] == [] and s["ms_per_step"] is None


def test_buckets():
    assert buckets([(1, 1), (2, 0), (11, 1)], 0, 20, 2) == [0.5, 1.0]
    assert buckets([], 0, 20, 2) == [None, None]


def test_store_keeps_probes_and_jobs(tmp_path):
    st = Store(tmp_path / "s.sqlite")
    now = time.time()
    st.add_probes([{"ts": now - 10, "peer": "air", "ok": False, "ms": None, "detail": "x"},
                   {"ts": now, "peer": "air", "ok": True, "ms": 3.0, "detail": "y"}])
    assert st.latest()["air"]["ok"] == 1 and st.seen()["air"]["n"] == 2 and st.seen()["air"]["last_ok"] == pytest.approx(now)
    assert [ok for _, ok in st.series("air", now - 60)] == [0, 1]
    st.add_job("R1", "dashboard", "p.yaml", 123, {"mode": "custom"}, "/tmp/x.log")
    assert st.job("R1")["params"] == {"mode": "custom"} and st.job("none") is None


def summary(**over):
    s = {"id": "s/r", "outcome": "completed", "ms_per_step": 100.0, "placement_sha": "abc", "model": "M", "mode": "PP",
         "hosts": ["m5", "air"], "wall_s": 60.0, "gen_s": 40.0, "ship_s": 5.0, "first_token_s": 2.0, "load_s": 4.0,
         "prompts": [{"kind": "eval", "tokens": 4}]}
    s.update(over)
    return s


PL = {"sha256": "abc", "model": "M", "mode": "PP", "hosts": ["air", "m5"]}


def test_estimate_prefers_the_same_placement_and_leaves_shipping_out():
    e = jobs.estimate(PL, {"mode": "custom", "prompts": ["a", "b"], "max_tokens": 11},
                      [summary(), summary(placement_sha="zzz", ms_per_step=900.0)])
    assert e["basis"] == "the same placement file" and e["runs"] == 1 and e["upper_bound"]
    assert e["steps"] == 20 and e["parts"]["setup_s"] == 15.0 and e["parts"]["ship_s_max"] == 5.0
    assert e["seconds"] == pytest.approx(15.0 + 2 * 2.0 + 20 * 0.1)


def test_estimate_falls_back_to_model_mode_and_machines_then_to_nothing():
    e = jobs.estimate(dict(PL, sha256="new"), {"mode": "eval", "subset": 2, "tokens": 32, "long": 1, "fixed": 10}, [summary()])
    assert e["basis"] == "the same model, mode and machines" and e["steps"] == 2 * 4 + 10 - 3 and not e["upper_bound"]
    none = jobs.estimate(dict(PL, sha256="new", model="other"), {"mode": "custom", "prompts": ["a"], "max_tokens": 8}, [summary()])
    assert none["seconds"] is None and none["runs"] == 0
    assert jobs.estimate(PL, {"mode": "custom", "prompts": ["a"], "max_tokens": 8}, [summary(outcome="error")])["seconds"] is None


def test_operator_processes_are_told_from_shells_that_quote_them():
    py = "/Users/x/dev/nocturne-torch/bin/python"
    assert jobs.is_operator(f"{py} -m nocturne.engines.torch_tp.hybrid_run --placement a --run-id b")
    assert jobs.is_operator(f"{py} -u -m nocturne.dashboard.launch_run --run-id b")
    assert not jobs.is_operator(f"/bin/zsh -c {py} -m nocturne.dashboard.launch_run --run-id b")
    assert not jobs.is_operator(f"{py} -u -m nocturne.engines.torch_tp.coordinate --job x")
    assert jobs._seconds("08:37") == 517 and jobs._seconds("1-02:03:04") == 93784
    assert jobs._arg("x --run-id R7 --subset 3", "--run-id") == "R7" and jobs._arg("x", "--long", 1) == 1


@pytest.fixture
def one_rank(tmp_path, monkeypatch):
    """A placement on disk and a peers file that knows its host."""
    d = tmp_path / "experiments" / "t" / "placements"
    d.mkdir(parents=True)
    (d / "P1.yaml").write_text("# test placement\nmodel: ~/m/M.gguf\nstages:\n  - name: s0\n    layers: [0, 2]\n    ranks:\n"
                               "      - {host: m5, device: mps, port: 50070}\n")
    monkeypatch.setattr(jobs, "ROOT", tmp_path)
    monkeypatch.setattr(jobs, "SESSION_DIR", tmp_path / "experiments" / "dashboard")
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs")
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers:\n  m5: {ssh: null, python: /usr/bin/true, bind: 127.0.0.1, backend: metal}\n")
    return str(peers)


def test_build_makes_the_command_and_the_prompt_list(one_rank):
    pl = jobs.placements()
    assert [p["name"] for p in pl] == ["P1"] and pl[0]["mode"] == "single" and pl[0]["note"] == "test placement"
    b = jobs.build({"placement": pl[0]["file"], "mode": "custom", "prompts": ["hello", "  "], "max_tokens": 16}, one_rank, now=0)
    assert b["argv"][:3] == ["/usr/bin/true", "-m", "nocturne.dashboard.launch_run"] and "--timeline" in b["argv"]
    assert b["prompts"] == [{"id": "user_01", "kind": "user", "prompt": "hello", "n": 16, "ignore_eos": False}]
    assert b["argv"][b["argv"].index("--prompts-file") + 1].endswith(f"{b['run_id']}.prompts.json")
    e = jobs.build({"placement": pl[0]["file"], "mode": "eval", "subset": 2, "tokens": 8, "long": 0, "fixed": 4, "timeline": False,
                    "ship_weights": False, "run_id": "E1"}, one_rank)
    assert e["prompts"] is None and "--timeline" not in e["argv"] and "--no-ship-weights" in e["argv"]
    assert e["argv"][e["argv"].index("--subset") + 1] == "2"


@pytest.mark.parametrize("params", [
    {"placement": "/etc/passwd", "mode": "custom", "prompts": ["x"], "max_tokens": 8},
    {"mode": "custom", "prompts": [], "max_tokens": 8},
    {"mode": "custom", "prompts": ["x"], "max_tokens": 0},
    {"mode": "custom", "prompts": ["x"], "max_tokens": 8, "run_id": "../x"},
    {"mode": "custom", "prompts": ["x"], "max_tokens": 8, "run_id": "a b"},
    {"mode": "eval", "subset": 0, "long": 0},
])
def test_build_refuses_bad_requests(one_rank, params):
    params.setdefault("placement", jobs.placements()[0]["file"])
    with pytest.raises(jobs.JobError):
        jobs.build(params, one_rank)


def test_save_placement_checks_name_shape_and_hosts(one_rank):
    good = "model: ~/m/M.gguf\nstages:\n  - name: s0\n    layers: [0, 2]\n    ranks:\n      - {host: m5, device: mps, port: 50070}\n"
    assert jobs.save_placement("mine", good, one_rank)["file"] == "experiments/dashboard/placements/mine.yaml"
    for name, text in (("../x", good), ("ok", "model: x"), ("ok", good.replace("host: m5", "host: nobody"))):
        with pytest.raises(jobs.JobError):
            jobs.save_placement(name, text, one_rank)


def test_launch_run_swaps_the_prompts_and_asks_for_no_reference(tmp_path, monkeypatch):
    seen = {}
    fake = types.ModuleType("nocturne.engines.torch_tp.hybrid_run")
    fake.load_prompts = lambda *a: ["eval"]
    fake.main = lambda argv: seen.update(argv=argv, prompts=fake.load_prompts(8, 32, 1, 256)) or 0
    monkeypatch.setitem(sys.modules, "nocturne.engines.torch_tp.hybrid_run", fake)
    monkeypatch.setitem(sys.modules, "nocturne.engines.torch_tp", types.SimpleNamespace(hybrid_run=fake))
    f = tmp_path / "p.json"
    f.write_text(json.dumps([{"id": "user_01", "prompt": "hi", "n": 4}]))
    assert launch_run.main(["--run-id", "R", "--prompts-file", str(f), "--timeline"]) == 0
    assert seen["argv"] == ["--run-id", "R", "--timeline", "--reference"] and seen["prompts"][0]["prompt"] == "hi"
    fake.load_prompts = lambda *a: ["eval"]
    assert launch_run.main(["--run-id", "R"]) == 0
    assert seen["argv"] == ["--run-id", "R"] and seen["prompts"] == ["eval"]


def test_join_apply_refuses_names_and_paths_before_it_runs_anything():
    for report, peer in (("x.txt", "bad name"), ("../../.ssh/config", "pc"), ("no_such_report.txt", "pc")):
        with pytest.raises(join.JoinError):
            join.apply(report, peer)


@pytest.fixture
def server(tmp_path):
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers: {}\n")
    srv, url = serve(App(Store(tmp_path / "s.sqlite"), str(peers), probe_interval=0), port=0)
    yield url.rstrip("/")
    srv.shutdown()


def call(url, data=None, headers=None):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server_serves_pages_and_guards_requests(server):
    assert call(server + "/")[0] == 200 and b"Nocturne" in call(server + "/")[1]
    assert call(server + "/app.js")[0] == 200 and call(server + "/nope.js")[0] == 404
    assert call(server + "/api/peers")[0] == 200
    assert call(server + "/api/runs", headers={"Host": "evil.example"})[0] == 403
    assert call(server + "/api/peers/probe", data={})[0] == 403
    ok = {"X-Nocturne-Dashboard": "1", "Content-Type": "application/json"}
    assert call(server + "/api/peers/probe", data={}, headers=ok)[0] == 200
    assert call(server + "/api/runs/stop", data={"run_id": "not_ours"}, headers=ok)[0] == 400
    assert call(server + "/api/runs/launch", data={"placement": "/etc/passwd"}, headers=ok)[0] in (400, 409)
    assert call(server + "/files/x/..%2F..%2Fpyproject.toml/record.json")[0] == 404


# ---- automatic placement (the dashboard side; the pure function is tested in tests/placement) ---------------------------
from nocturne.dashboard import autoplace  # noqa: E402


def test_machine_budget_is_the_documented_memory_policy():
    assert autoplace.machine_budget({"backend": "metal", "mem_gb": 24, "metal_working_set_gb": 18.2})[0] == 16.7
    assert autoplace.machine_budget({"backend": "metal", "mem_gb": 16})[0] == 10.5
    assert autoplace.machine_budget({"backend": "cuda", "mem_gb": 8})[0] == 7.2


def run_row(model, mode, hosts, ms):
    return {"outcome": "completed", "model": model, "mode": mode, "hosts": hosts, "ms_per_step": ms}


def test_expected_prefers_runs_of_this_model_on_these_machines():
    runs = [run_row("A", "single", ["m5"], 100.0), run_row("A", "PP", ["m5", "air"], 130.0), run_row("A", "TP", ["m5", "air"], 800.0),
            run_row("B", "single", ["m5"], 10.0), run_row("B", "PP", ["m5", "gtx"], 20.0), run_row("B", "PP", ["m5"], 11.0),
            run_row("C", "PP", ["m5", "air"], 999.0), dict(run_row("A", "PP", ["m5", "air"], 1.0), outcome="error")]
    hist = autoplace.history(runs)
    typical = autoplace.typical_factors(hist)
    assert hist["A"]["ref"] == 100.0 and hist["C"]["ref"] is None
    assert typical["PP"] == (pytest.approx(1.65), 2) and typical["TP"] == (8.0, 1)        # loopback and models with no reference are left out
    e = autoplace.expected("A", "PP", ["air", "m5"], hist, typical)
    assert e["measured"] and e["factor"] == pytest.approx(1.3) and "1 run" in e["basis"]
    e = autoplace.expected("B", "TP", ["m5", "gtx"], hist, typical)
    assert not e["measured"] and e["factor"] == 8.0 and e["ms"] == 80.0
    assert autoplace.expected("A", "hybrid", ["m5", "air", "gtx"], hist, typical) is None


def test_decide_checks_the_request_and_takes_what_the_policy_takes(tmp_path, monkeypatch):
    model = tmp_path / "M-Q8_0.gguf"
    model.write_bytes(b"x")
    monkeypatch.setattr(autoplace, "local_models", lambda: [{"path": str(model), "name": "M-Q8_0", "kind": "GGUF", "bytes": 1}])
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers:\n  m5: {ssh: null, backend: metal, mem_gb: 24, python: /usr/bin/true}\n"
                     "  air: {ssh: air, backend: metal, mem_gb: 16}\n  gtx: {ssh: gtx, backend: cuda, mem_gb: 8}\n")
    seen = {}

    def fake_check(req, python):
        seen.update(req=req, python=python)
        stage = {"name": "s0", "layers": [0, 4], "embed": True, "ranks": [{"host": "m5", "device": "mps", "port": 50070}]}
        last = {"name": "s1", "layers": [4, 8], "lm_head": True, "ranks": [{"host": "air", "device": "mps", "port": 50070}]}
        ranks = [{"name": "s0/0", "host": "m5", "heads": [0, 8]}, {"name": "s1/0", "host": "air", "heads": [0, 8]}]
        return {"ok": True, "manifest": {}, "candidates": [
            {"mode": "single", "hosts": ["m5"], "feasible": False, "reason": "too big"},
            {"mode": "PP", "hosts": ["m5", "air"], "feasible": True, "reason": "2 stages", "ranks": ranks,
             "placement": {"model": str(model), "coordinator": {"host": "m5"}, "stages": [stage, last]}},
            {"mode": "TP", "hosts": ["m5", "air"], "feasible": True, "reason": "one group", "ranks": ranks,
             "placement": {"model": str(model), "coordinator": {"host": "m5"}, "stages": [dict(stage, lm_head=True, layers=[0, 8])]}}]}

    runs = [run_row("M-Q8_0", "single", ["m5"], 100.0), run_row("M-Q8_0", "TP", ["m5", "air"], 90.0), run_row("M-Q8_0", "PP", ["m5", "air"], 150.0)]
    autoplace._cache.clear()
    d = autoplace.decide({"model": str(model), "machines": [{"name": "air", "budget_gb": 9.0}, {"name": "nobody"}]}, runs, str(peers), check=fake_check)
    assert seen["python"] == "/usr/bin/true" and [p["name"] for p in seen["req"]["peers"]] == ["m5", "air"]
    assert seen["req"]["peers"][0]["budget_gb"] == 16.5 and seen["req"]["peers"][1]["budget_gb"] == 9.0
    c = d["candidates"][d["chosen"]]
    assert c["mode"] == "TP" and "0.9x one rank" in d["reason"] and c["expected"]["measured"]
    assert c["name"] == "auto_M-Q8_0_TP_2m_c4096" and c["yaml"].startswith("# Automatic placement") and len(c["sha256"]) == 64
    assert c["stages"][0]["ranks"][0]["heads"] == [0, 8] and "name" not in d["candidates"][0]
    for bad in ({"model": "/etc/passwd"}, {"model": str(model), "split": "magic"}, {"model": str(model), "max_seq_len": 7},
                {"model": str(model), "machines": [{"name": "air", "budget_gb": 0.1}]}):
        with pytest.raises(jobs.JobError):
            autoplace.decide(bad, runs, str(peers), check=fake_check)
    with pytest.raises(jobs.JobError):
        autoplace._cache.clear()
        autoplace.decide({"model": str(model)}, runs, str(peers), check=lambda req, py: {"ok": False, "error": "unsupported quant"})


def test_run_index_reads_a_model_key_as_its_file(tmp_path):
    d = tmp_path / "sess" / "runs" / "T1"
    d.mkdir(parents=True)
    (d / "record.json").write_text(json.dumps(record(model={"key": "qwen-key"})))
    idx = runs.RunIndex(tmp_path, aliases={"qwen-key": "~/models/hf/Qwen-X"})
    assert idx.all()[0]["model"] == "Qwen-X" and idx.get("sess", "T1")["session"] == "sess"


# ---- session 11: run card link, device states, comparison of ticked runs -------------------------------------------------
def test_summarize_tells_the_card_and_the_device_states():
    part = {"per_device": {"m5 mps": {"ranks": ["s0/0"], "window": {"window_ns": 10_000_000, "exact": True,
                                                                     "ns": {"compute": 6_000_000, "transfer": 1_000_000, "net_wait": 0,
                                                                            "peer_wait": 2_000_000, "idle": 1_000_000}}}}}
    rec = record()
    rec["timeline"]["partition"] = part
    s = runs.summarize(rec, files=["record.json", "run_card.html"])
    assert s["has_card"] and s["states"] == [{"device": "m5 mps", "ranks": ["s0/0"], "window_ms": 10.0, "exact": True,
                                              "ms": {"compute": 6.0, "transfer": 1.0, "idle": 1.0, "wait": 2.0},
                                              "near_split_share_of_wait": None, "split_reliable": False, "bound_ms": 0.0}]
    old = runs.summarize(record(), files=["record.json"])
    assert not old["has_card"] and old["states"] == []


def test_the_device_states_say_when_the_two_waits_are_one():
    """The wait rule of the card and the report (timeline.split_reliable): over 20 percent of the two waits within one
    clock bound of their split point, and the page gets one wait. The bound is that of the device's rank plus another."""
    def part(near_share=None, near_ns=None, net=1_000_000, peer=1_000_000):
        w = {"window_ns": 10_000_000, "exact": True, "ns": {"compute": 8_000_000 - 0, "transfer": 0, "net_wait": net, "peer_wait": peer, "idle": 2_000_000 - net - peer}}
        if near_share is not None:
            w["near_split_share_of_wait"] = near_share
        if near_ns is not None:
            w["near_split_ns"] = near_ns
        return {"bounds_ns": {"s0/0": 0, "s0/1": 300_000, "s0/2": 500_000},
                "per_device": {"gtx cuda": {"ranks": ["s0/1"], "window": w}}}
    one = lambda **k: runs.device_states(part(**k))[0]
    kept, merged = one(near_share=0.20), one(near_share=0.21)
    assert kept["split_reliable"] is True and merged["split_reliable"] is False
    assert kept["ms"] == {"compute": 8.0, "transfer": 0.0, "net_wait": 1.0, "peer_wait": 1.0, "idle": 0.0}
    assert merged["ms"] == {"compute": 8.0, "transfer": 0.0, "wait": 2.0, "idle": 0.0}     # one wait; compute and transfer as they were
    assert sum(merged["ms"].values()) == merged["window_ms"] == sum(kept["ms"].values())
    assert one(near_share=0.5)["bound_ms"] == 0.8                      # 300 us of its rank plus 500 us of the worst other rank
    older = one(near_ns=900_000)                                        # a record from before the share was stored: 0.9 ms of 2 ms
    assert older["near_split_share_of_wait"] == 0.45 and older["split_reliable"] is False
    assert one(near_ns=200_000)["split_reliable"] is True              # 10 percent
    unknown = one()                                                     # a wait and nothing that says how sure its split is
    assert unknown["near_split_share_of_wait"] is None and unknown["split_reliable"] is False
    assert one(net=0, peer=0)["split_reliable"] is True                # no wait, nothing to tell apart


def test_the_page_names_the_one_wait_as_the_card_does():
    from nocturne.engines.torch_tp import palette
    js = (Path(runs.__file__).parent / "static" / "app.js").read_text()
    assert palette.WAIT_LABEL[1:] in js and "var(--state-wait)" in js and "--state-wait:" in palette.css_vars()
    assert '{ key: "wait", label:' in js and "st.key in d.ms ? d.ms[st.key] : null" in js


def test_compare_groups_the_ticked_runs_and_serves_the_page(tmp_path):
    pytest.importorskip("matplotlib")
    exp = tmp_path / "experiments"
    one = [{"id": "a", "kind": "long", "prompt": "Tell.", "n": 5, "ignore_eos": True}]
    two = one + [{"id": "b", "kind": "long", "prompt": "More.", "n": 3, "ignore_eos": True}]
    # the arguments are the defaults in every run: a prompt list of the dashboard leaves them alone (Codex finding 1)
    for i, (rid, prompts, outcome) in enumerate((("A_r1", one, "completed"), ("A_r2", one, "completed"), ("B_r1", two, "completed"),
                                                 ("C_r1", one, "rank_failed"), ("C_r2", two, "rpc_disconnect"))):
        d = exp / "sess" / "runs" / rid
        d.mkdir(parents=True)
        rec = record(run_id=rid, date=f"2026-12-02T10:0{i}:00+0200", args={"subset": 8, "tokens": 32, "long": 0, "fixed": 0},
                     throughput={"tokens_per_s": 10.0 + i, "wall_s": 1.0}, outcome=outcome)
        (d / "record.json").write_text(json.dumps(rec))
        (d / "job.json").write_text(json.dumps({"prompts": prompts}))
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers: {}\n")
    app = App(Store(tmp_path / "s.sqlite"), str(peers), probe_interval=0)
    app.index = runs.RunIndex(exp)
    srv, url = serve(app, port=0)
    try:
        url, ok = url.rstrip("/"), {"X-Nocturne-Dashboard": "1", "Content-Type": "application/json"}
        assert b"--state-compute: #257de0" in call(url + "/palette.css")[1]
        assert call(url + "/api/compare", data={"runs": ["sess/A_r1"]}, headers=ok)[0] == 400
        assert call(url + "/api/compare", data={"runs": ["sess/A_r1", "sess/A_r1"]}, headers=ok)[0] == 400, "one run ticked twice is one run"
        assert call(url + "/api/compare", data={"runs": ["sess/A_r1", "sess/nope"]}, headers=ok)[0] == 404
        code, body = call(url + "/api/compare", data={"runs": ["sess/B_r1", "sess/A_r2", "sess/A_r1"]}, headers=ok)
        res = json.loads(body)
        assert code == 200 and res["baseline"] == "A", res
        assert res["configs"] == [{"name": "A", "runs": ["A_r1", "A_r2"], "notes": []}, {"name": "B", "runs": ["B_r1"], "notes": []}] and res["left_out"] == []
        # Codex finding 21: a failed run among the ticked ones is left out and named; it does not stop the comparison
        code, body = call(url + "/api/compare", data={"runs": ["sess/C_r1", "sess/A_r2", "sess/A_r1"]}, headers=ok)
        mixed = json.loads(body)
        assert code == 200 and mixed["configs"] == [{"name": "A", "runs": ["A_r1", "A_r2"], "notes": []}], mixed
        assert mixed["left_out"] == [{"run_id": "C_r1", "outcome": "rank_failed"}]
        assert b"Left out, not completed: C_r1 (rank_failed)" in call(url + mixed["url"])[1]
        code, body = call(url + "/api/compare", data={"runs": ["sess/C_r1", "sess/C_r2"]}, headers=ok)
        assert code == 400 and "none of the ticked runs completed" in json.loads(body)["error"]
        # review 3: two repeats from before the workload id, with no job file, are two configs of one run, and the answer says why
        for rid in ("A_r1", "A_r2"):
            (exp / "sess" / "runs" / rid / "job.json").unlink()
        app.index = runs.RunIndex(exp)
        code, body = call(url + "/api/compare", data={"runs": ["sess/A_r1", "sess/A_r2"]}, headers=ok)
        old = json.loads(body)
        assert code == 200 and [c["runs"] for c in old["configs"]] == [["A_r1"], ["A_r2"]], old
        assert all(any("does not say which prompts were executed" in n for n in c["notes"]) for c in old["configs"])
        assert b"which prompts were executed is not recorded" in call(url + old["url"])[1]
        code, page = call(url + res["url"])
        assert code == 200 and b"Change rule" in page and b"B: not enough runs" in page
        assert call(url + f"/compare/{res['id']}/report.csv")[0] == 200
        folder = exp / "dashboard" / "compare"
        (folder / res["id"] / "record.json").write_text("{}")           # the files exist, so a 404 is the check and not a missing file
        (folder / "notanid").mkdir()
        (folder / "notanid" / "report.csv").write_text("x")
        (exp / "sess" / "report.csv").write_text("x")
        assert call(url + f"/compare/{res['id']}/record.json")[0] == 404, "only the five files of the report"
        assert call(url + "/compare/notanid/report.csv")[0] == 404, "only an id the server made"
        assert call(url + "/compare/..%2F..%2Fsess/report.csv")[0] == 404 and call(url + "/compare/../../sess/report.csv")[0] == 404
        assert not list((exp / "sess").rglob("*.html")), "nothing is written into a run folder"
    finally:
        srv.shutdown()
