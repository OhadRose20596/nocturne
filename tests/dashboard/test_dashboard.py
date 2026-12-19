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


def test_log_end_does_not_take_a_plan_line_a_second_before_the_start_for_midnight():
    start = runs.parse_date("2026-12-19T16:20:19+0200")
    end = runs.log_end("16:20:18 [plan] m5: answered\n16:20:20 [hybrid] start\n16:20:33 [run] run card\n", start)
    assert end - start == pytest.approx(14.0)                           # it read 24 h and 14 s
    late = runs.parse_date("2026-12-19T23:59:59+0200")
    assert runs.log_end("23:59:58 [plan] a\n00:00:05 [run] b\n", late) - late == pytest.approx(6.0)
    early = runs.parse_date("2026-12-20T00:00:01+0200")
    assert runs.log_end("23:59:59 [plan] a\n00:00:05 [run] b\n", early) - early == pytest.approx(4.0)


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
                                              "near_split_share_of_wait": None, "split_reliable": False, "bound_ms": 0.0, "no_clock_ms": 0.0}]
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


# ---- the partition planner on the New run page (session 12; the planner itself: tests/placement, tests/bench) -----------
from nocturne.dashboard import planner  # noqa: E402

S12_PLAN = Path(__file__).resolve().parents[2] / "experiments" / "session12_planner" / "plan_s11_k3"


@pytest.fixture
def plan_env(tmp_path, monkeypatch):
    model = tmp_path / "M-Q8_0.gguf"
    model.write_bytes(b"x")
    for mod in (autoplace, planner):
        monkeypatch.setattr(mod, "local_models", lambda: [{"path": str(model), "name": "M-Q8_0", "kind": "GGUF", "bytes": 1}])
    monkeypatch.setattr(jobs, "active_runs", lambda: [])        # a run another session has in flight on this machine is not this test's
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(jobs, "SESSION_DIR", tmp_path / "experiments" / "dashboard")
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers:\n  m5: {ssh: null, backend: metal, mem_gb: 24, python: /usr/bin/true}\n"
                     "  air: {ssh: air, backend: metal, mem_gb: 16}\n  gtx: {ssh: gtx, backend: cuda, mem_gb: 8}\n")
    return str(model), str(peers)


def fake_planner(seen):
    def run(argv):
        seen["argv"] = argv
        out = Path(argv[argv.index("--out") + 1])
        for name in ("plan_table.json", "placement_auto.yaml"):
            (out / name).write_text((S12_PLAN / name).read_text())
        return 0, "written"
    return run


def test_review_m6_without_a_tracker_the_plan_and_the_run_read_the_registry_file_the_page_was_started_with(plan_env, tmp_path):
    model, peers = plan_env
    seen, reg = {}, str(tmp_path / "scratch_registry.sqlite")
    d = planner.decide({"model": model}, peers, run=fake_planner(seen), registry=reg)
    a = seen["argv"]
    assert a[a.index("--registry") + 1] == reg and "--tracker" not in a
    argv = jobs.build({"plan": d["plan"], "mode": "custom", "prompts": ["hello"], "max_tokens": 8}, peers, now=0, registry=reg)["argv"]
    assert argv[argv.index("--registry") + 1] == reg and "--tracker" not in argv
    planner.decide({"model": model}, peers, run=fake_planner(seen))
    assert "--registry" not in seen["argv"] and planner.via_tracker(["m5"], None) == [] and planner.via_tracker(["m5"], None, reg) == ["--registry", reg]
    app = App(Store(str(tmp_path / "state.sqlite")), peers, probe_interval=0, registry=reg, background_enroll=False)
    assert app.registry == reg and App(Store(str(tmp_path / "s2.sqlite")), peers, probe_interval=0, background_enroll=False).registry is None


class PlanView:
    """The little of a TrackerView a plan uses."""
    text, registry = "192.168.1.9:50080", "/tmp/copy.sqlite"

    def __init__(self, peers_path, of):
        from nocturne.dashboard.peers import load_peers
        self.data, self.of, self.sent = load_peers(peers_path), of, []

    def peers(self):
        return self.data

    def can_order(self):
        return True

    def upload_own(self, hosts=None):
        self.sent.append(list(hosts))
        return {"hosts": {"m5": {"profiles": 2}}, "not_sent": [{"what": "profile gtx shapeA", "why": "HTTP 500"}]}

    def refresh(self):
        return {"error": None, "cut": ["air"], "not_sent": []}

    def homes(self, data):
        return dict(self.of)


def test_review_m7_h8_a_plan_in_tracker_mode_keeps_the_networks_of_its_hosts_and_says_what_the_tracker_did_not_take(plan_env):
    model, peers = plan_env
    seen, view = {}, PlanView(peers, {"m5": "h1", "gtx": "h1", "air": "h2"})
    d = planner.decide({"model": model, "machines": [{"name": "gtx"}, {"name": "air"}]}, peers, run=fake_planner(seen), view=view)
    a = seen["argv"]
    assert a[a.index("--registry") + 1] == view.registry and "--tracker" not in a and view.sent == [["m5", "gtx", "air"]]
    assert d["homes"] == [["air"], ["gtx", "m5"]] and planner.read(d["plan"])["homes"] == d["homes"]
    assert "m5: 2 profiles sent to the tracker" in d["registry_note"] and "1 record(s) of this machine were not taken by the tracker" in d["registry_note"]
    assert "the copy does not hold the whole history of air" in d["registry_note"]
    ask = {"plan": d["plan"], "mode": "custom", "prompts": ["hello"], "max_tokens": 8}
    assert jobs.build(ask, peers, now=0, view=view)["argv"][3] == "--auto"
    view.of["gtx"] = "h3"                                           # gtx left the operator's network after the plan
    with pytest.raises(jobs.JobError, match="changed networks since it was made"):
        jobs.build(ask, peers, now=1, view=view)


def test_the_page_request_puts_this_machine_first_and_checks_k_and_budgets(plan_env):
    model, peers = plan_env
    v = planner.request({"model": model, "k": 3, "machines": [{"name": "gtx", "budget_gb": 6.5}, {"name": "nobody"}, {"name": "m5"}]}, peers)
    assert v == {"model": model, "hosts": ["m5", "gtx"], "requester": "m5", "budgets": {"m5": 16.5, "gtx": 6.5}, "k": 3, "max_seq_len": 4096,
                 "allow_extra_hosts": False}
    args = planner.plan_args(v, "/x/links.json")
    assert args == ["--hosts", "m5,gtx", "--model", model, "--k", "3", "--requester", "m5", "--budget", "m5=16.5,gtx=6.5", "--max-seq-len", "4096",
                    "--links", "/x/links.json"]
    assert "--allow-extra-hosts" in planner.plan_args(dict(v, allow_extra_hosts=True)) and "--links" not in planner.plan_args(v)
    for bad in ({"model": "/etc/passwd"}, {"model": model, "k": 0}, {"model": model, "k": 5}, {"model": model, "k": "many"}, {"model": model, "max_seq_len": 7},
                {"model": model, "machines": [{"name": "air", "budget_gb": 0.1}]}, {"model": model, "machines": [{"name": "air", "budget_gb": "big"}]}):
        with pytest.raises(jobs.JobError):
            planner.request(bad, peers)


def test_a_plan_of_the_page_is_the_planners_table_and_a_run_plans_the_same_way(plan_env):
    model, peers = plan_env
    seen = {}
    d = planner.decide({"model": model, "k": 3, "machines": [{"name": "gtx", "budget_gb": 6.5}, {"name": "air", "budget_gb": 6.0}]}, peers, run=fake_planner(seen))
    a = seen["argv"]
    assert a[:5] == ["/usr/bin/true", "-m", "nocturne.engines.torch_tp", "plan", "--auto"] and a[a.index("--peers") + 1] == peers
    assert a[a.index("--hosts") + 1] == "m5,gtx,air" and a[a.index("--k") + 1] == "3" and "--allow-extra-hosts" not in a
    c = d["rows"][d["chosen"]]
    assert planner.PLAN_ID.fullmatch(d["plan"]) and c["chosen"] and c["layout"] == "m5 0-10 | gtx 10-22 | air 22-28" and d["summary"]["n_min"] == 3
    assert [s["ranks"][0]["host"] for s in c["stages"]] == ["m5", "gtx", "air"] and c["stages"][0]["embed"] and c["stages"][2]["lm_head"]
    pl = d["placement"]
    assert pl["name"] == "auto_M-Q8_0_PP_3m_k3" and pl["mode"] == "PP" and pl["hosts"] == ["m5", "gtx", "air"] and len(pl["sha256"]) == 64
    assert pl["yaml"].startswith("# Planner (session 12)") and Path(pl["file"]).parent.name == d["plan"]
    links = json.loads(Path(d["links"]).read_text())
    assert set(links["links"]) == set(d["profile"]["links"]) and d["plan"] in links["source"]
    assert {r["form"] for r in d["rows"]} >= {"PP", "TP", "hybrid"} and all(r["stages"] for r in d["rows"] if r["feasible"])

    b = jobs.build({"plan": d["plan"], "mode": "custom", "prompts": ["hello"], "max_tokens": 8}, peers, now=0)
    argv = b["argv"]
    assert argv[:4] == ["/usr/bin/true", "-m", "nocturne.dashboard.launch_run", "--auto"] and "--placement" not in argv
    assert argv[argv.index("--hosts") + 1] == "m5,gtx,air" and argv[argv.index("--links") + 1] == d["links"] and argv[argv.index("--k") + 1] == "3"
    assert argv[argv.index("--budget") + 1] == "m5=16.5,gtx=6.5,air=6.0" and b["run_id"].startswith("D_auto_M-Q8_0_PP_3m_k3_")
    assert b["placement"]["sha256"] == pl["sha256"] and argv[argv.index("--session-dir") + 1] == "experiments/dashboard"
    import shutil
    shutil.copytree(planner.plans_dir() / d["plan"], planner.plans_dir().parent / "outside")
    with pytest.raises(jobs.JobError, match="gone"):
        planner.read("../outside")                                          # a plan id is never a path
    for gone in ("0" * 12, "../x", ""):
        with pytest.raises(jobs.JobError, match="gone|unknown placement"):
            jobs.build({"plan": gone, "mode": "custom", "prompts": ["x"], "max_tokens": 8}, peers)


def test_a_planner_that_fails_or_chooses_nothing_starts_no_run(plan_env):
    model, peers = plan_env
    with pytest.raises(jobs.JobError, match="host air does not answer"):
        planner.decide({"model": model}, peers, run=lambda argv: (2, "plan --auto: RuntimeError: host air does not answer"))
    assert not any(planner.plans_dir().iterdir())                           # the folder of a failed plan is removed

    def nothing(argv):
        out = Path(argv[argv.index("--out") + 1])
        j = json.loads((S12_PLAN / "plan_table.json").read_text())
        for r in j["rows"]:
            r["chosen"] = False
        (out / "plan_table.json").write_text(json.dumps(j))
        return 3, "nothing fits"
    d = planner.decide({"model": model}, peers, run=nothing)
    assert d["chosen"] is None and d["placement"] is None and d["rows"]
    with pytest.raises(jobs.JobError, match="chose no placement"):
        jobs.build({"plan": d["plan"], "mode": "custom", "prompts": ["x"], "max_tokens": 8}, peers)


def test_no_plan_is_made_while_a_run_is_in_flight_and_one_plan_at_a_time(plan_env, monkeypatch):
    model, peers = plan_env
    called = []
    monkeypatch.setattr(jobs, "active_runs", lambda: [{"run_id": "R1", "pid": 7}])
    with pytest.raises(jobs.JobError, match="run R1 is in flight"):
        planner.decide({"model": model}, peers, run=lambda argv: called.append(argv) or (0, ""))
    monkeypatch.setattr(jobs, "active_runs", lambda: [])

    def second(argv):                                                       # a second request arrives while the first one plans
        with pytest.raises(jobs.JobError, match="another plan"):
            planner.decide({"model": model}, peers, run=lambda a: called.append(a) or (0, ""))
        return fake_planner({})(argv)
    assert planner.decide({"model": model}, peers, run=second)["chosen"] is not None and not called
    assert planner.decide({"model": model}, peers, run=fake_planner({}))["chosen"] is not None      # the lock is free again


def test_no_run_starts_while_a_plan_is_being_made_and_no_plan_while_a_run_starts(plan_env, monkeypatch):
    model, peers = plan_env
    started = []
    monkeypatch.setattr(jobs, "active_runs", lambda: [])
    monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **k: started.append(a) or types.SimpleNamespace(pid=1))

    def during(argv):                                                       # a second tab presses Start run while the plan is at work
        with pytest.raises(jobs.JobError, match="a plan is being made"):
            jobs.launch({"placement": "x"}, None, [], peers)
        return fake_planner({})(argv)
    assert planner.decide({"model": model}, peers, run=during)["chosen"] is not None and not started
    assert jobs.machines.acquire(blocking=False)                            # the plan gave the lock back
    jobs.machines.release()
    with pytest.raises(jobs.JobError) as e:                                 # after the plan a launch gets to its own checks
        jobs.launch({"placement": "no such file"}, None, [], peers)
    assert "a plan is being made" not in str(e.value) and not started

    def starting(params, peers_path, now=None):                             # the other way: a plan arrives while a run starts
        with pytest.raises(jobs.JobError, match="a run is starting"):
            planner.decide({"model": model}, peers, run=fake_planner({}))
        raise jobs.JobError("stopped by the test")
    monkeypatch.setattr(jobs, "build", starting)
    with pytest.raises(jobs.JobError, match="stopped by the test"):
        jobs.launch({}, None, [], peers)
    assert jobs.machines.acquire(blocking=False)
    jobs.machines.release()


def test_the_dashboard_refuses_every_spelling_of_all_addresses(monkeypatch):
    from nocturne.dashboard import __main__ as entry
    reached = []
    monkeypatch.setattr(entry, "serve", lambda *a, **k: reached.append(a) or (_ for _ in ()).throw(OSError("not in a test")))
    for every in ("0.0.0.0", "0", "0x0", "::", ""):
        with pytest.raises(SystemExit):
            entry.main(["--host", every, "--port", "1"])
    assert not reached


def test_old_plan_folders_are_removed_and_other_folders_are_left(plan_env):
    model, peers = plan_env
    d = planner.plans_dir()
    (d / "keep_me").mkdir(parents=True)
    ids = [planner.decide({"model": model}, peers, run=fake_planner({}))["plan"] for _ in range(4)]
    planner.prune(keep=2)
    left = sorted(p.name for p in d.iterdir())
    assert "keep_me" in left and len(left) == 3 and ids[-1] in left and ids[0] not in left


def test_the_server_names_its_planner_and_v1_stays_behind_a_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(autoplace, "local_models", lambda: [])
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers: {}\n")
    ok = {"X-Nocturne-Dashboard": "1", "Content-Type": "application/json"}
    for flag, name in ((False, "v2"), (True, "v1")):
        srv, url = serve(App(Store(tmp_path / f"s{name}.sqlite"), str(peers), probe_interval=0, placement_v1=flag), port=0)
        try:
            m = json.loads(call(url.rstrip("/") + "/api/models")[1])
            assert m["planner"] == name and m["k_max"] == 4
            code, body = call(url.rstrip("/") + "/api/placements/plan", data={"model": "/etc/passwd"}, headers=ok)
            assert code == 400 and b"choose a model" in body
            assert call(url.rstrip("/") + "/api/runs/launch", data={"plan": "0" * 12}, headers=ok)[0] in (400, 409)
        finally:
            srv.shutdown()
    js = (Path(runs.__file__).parent / "static" / "app.js").read_text()
    assert "/api/placements/plan" in js and "/api/placements/auto" in js and 'md.planner !== "v1"' in js
    from nocturne.dashboard import __main__ as entry
    assert "--placement-v1" in Path(entry.__file__).read_text()


# ---- the registry on the page (session 14 part 1) ---------------------------------------------------------------------------
from nocturne.dashboard import regview  # noqa: E402
from nocturne.registry.store import Registry  # noqa: E402

T0 = 1_800_000_000.0
FRESH = {"state": "fresh", "owed": 0, "owed_summary": False, "inventory_age_s": 60.0}


def test_what_the_background_does_next():
    nj = regview.next_job
    gone = {"host": "x", "state": "missing", "profiles": [], "links": [], "owed": 0}                  # the row of a host with no record at all
    states = {"m5": FRESH, "air": dict(gone), "gtx": dict(gone)}
    assert nj(["m5", "air", "gtx"], states, {}, T0, T0, False, False) == ("enroll", "air")              # one host at a time, by name
    assert nj(["m5", "gtx"], states, {}, T0, T0, False, False) == ("enroll", "gtx")                     # air does not answer now
    assert nj(["m5", "air", "gtx"], states, {}, T0, T0, True, False) is None                            # never while a run is active
    assert nj(["m5", "air", "gtx"], states, {}, T0, T0, False, True) is None                            # nor beside another enroll
    tried = {"air": T0 - 3600, "gtx": T0 - 7 * 3600}
    assert nj(["m5", "air", "gtx"], states, tried, T0, T0, False, False) == ("enroll", "gtx")           # air was tried an hour ago: not again yet
    assert nj(["m5", "pc"], {"m5": FRESH}, {}, T0, T0, False, False) == ("enroll", "pc")                # a host the registry has never seen
    # a join is cold (Ohad, 2026-12-12): records that are stale, owed or absent are benchmarks, and the background starts none
    for owing in ({"state": "stale", "owed": 2, "owed_summary": False}, dict(FRESH, owed=3), dict(FRESH, owed_summary=True), {"state": "cold", "owed": 12, "owed_summary": True}):
        assert nj(["m5", "air"], {"m5": FRESH, "air": dict(owing, inventory_age_s=60.0)}, {}, T0, T0, False, False) is None
    assert nj(["m5", "air"], {"m5": FRESH, "air": {"state": "stale", "inventory_age_s": None}}, {}, T0, T0, False, False) == ("enroll", "air")   # imported records, no inventory
    both = {"m5": FRESH, "air": FRESH}
    assert nj(["m5", "air"], both, {}, T0 - 1700, T0, False, False) is None
    assert nj(["m5", "air"], both, {}, T0 - 1801, T0, False, False) == ("links", None)                  # every 30 minutes
    assert nj(["m5"], both, {}, T0 - 9999, T0, False, False) is None                                    # one host online: no pair


def test_the_badge_of_a_plan_says_registry_estimated_or_low_confidence():
    reg = {"source": "registry", "age_s": 600, "stale": []}
    b = regview.plan_badge({"sources": {"hosts": {"m5": reg, "air": dict(reg, age_s=7200)}, "links": {}}})
    assert b["cls"] == "good" and b["text"] == "from registry, 2 hours old"
    b = regview.plan_badge({"sources": {"hosts": {"m5": dict(reg, stale=["older than 30 days"])}, "links": {}}})
    assert b["cls"] == "warn" and b["text"].startswith("from registry") and "m5" in b["why"]
    est = {"source": "estimated", "confidence": "estimated", "basis": ["the device summary"]}
    assert regview.plan_badge({"sources": {"hosts": {"m5": reg, "air": est}}})["text"] == "estimated"
    low = regview.plan_badge({"sources": {"hosts": {"m5": reg, "air": dict(est, confidence="estimated, low confidence")}}})
    assert low["cls"] == "bad" and low["text"] == "estimated, low confidence" and "air" in low["why"]
    assert regview.plan_badge({"sources": {"hosts": {"m5": {"source": "fresh", "age_s": 0, "stale": []}}}})["text"] == "measured now"
    assert regview.plan_badge({}) is None and regview.plan_badge({"sources": {"hosts": {}}}) is None    # a plan from files alone


class FakeProc:
    def __init__(self, argv, **kw):
        self.argv, self.rc = argv, None
        kw["stdout"].write("[enroll] air: device summary in 20.0 s\n")

    def poll(self):
        return self.rc

    @property
    def returncode(self):
        return self.rc

    def terminate(self):
        self.rc = -15


def enroller(tmp_path, runs=(), background=True):
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers:\n  m5: {host: x, ssh: null, python: /engine/python, backend: metal}\n  air: {host: a, ssh: air, backend: metal}\n")
    started = []

    def popen(argv, **kw):
        started.append(FakeProc(argv, **kw))
        return started[-1]

    e = regview.Enroller(str(peers), str(tmp_path / "r.sqlite"), background, popen, lambda: list(runs), tmp_path / "enroll.log")
    return e, started


def test_an_enroll_from_the_page_is_one_child_process_at_a_time(tmp_path):
    e, started = enroller(tmp_path)
    st = e.start("air")
    argv = started[0].argv
    assert argv[:4] == ["/engine/python", "-u", "-m", "nocturne.registry"] and argv[-4:-1] == ["enroll", "--peers", e.peers_path] and argv[-1] == "air"
    assert argv[argv.index("--registry") + 1] == str(tmp_path / "r.sqlite") and "bench" not in argv and "--budget-s" not in argv       # the join: no benchmark
    assert st["what"]["bench"] is False
    assert st["running"] and st["what"]["host"] == "air" and st["log"] == ["[enroll] air: device summary in 20.0 s"]
    with pytest.raises(jobs.JobError, match="an enroll is running"):
        e.start("m5")
    with pytest.raises(jobs.JobError, match="no such peer"):
        regview.Enroller(e.peers_path, e.registry, popen=None, active_runs=lambda: [], log_path=tmp_path / "x.log").start("nobody")
    started[0].rc = 0
    done = e.status()
    assert not done["running"] and done["last"]["rc"] == 0 and done["last"]["host"] == "air"
    e.start(links=True)
    assert started[1].argv[-1] == "--refresh-links" and e.stop()["last"]["rc"] == -15
    st = e.start("air", bench=True, budget_s=300.0)                         # the benchmark is its own job, on the operator's word
    assert started[2].argv[-6:] == ["bench", "--peers", e.peers_path, "air", "--budget-s", "300.0"]
    assert "enroll" not in started[2].argv and st["what"]["bench"] is True and st["what"]["text"] == "the benchmark of host air"


def test_no_enroll_starts_while_a_run_is_in_flight(tmp_path):
    e, started = enroller(tmp_path, runs=[{"run_id": "R7", "pid": 1}])
    with pytest.raises(jobs.JobError, match="run R7 is in flight"):
        e.start("air")
    assert started == []


def test_the_background_enrolls_only_where_a_registry_exists_and_only_what_is_owed(tmp_path):
    e, started = enroller(tmp_path)
    probes = [{"peer": "m5", "ok": True}, {"peer": "air", "ok": True}]
    assert e.tick(probes) is None and started == []                        # no registry on this machine: nothing starts by itself
    Registry(e.registry).put_host({"host": "m5", "device": "mps"})
    assert e.tick(probes) == ("enroll", "air") and started[0].argv[-1] == "air" and "bench" not in started[0].argv and e.what["why"].startswith("background")
    started[0].rc = 0
    assert e.tick(probes) is None and len(started) == 1                    # m5 has its inventory and no benchmark record: nothing starts for it
    Registry(e.registry).put_host({"host": "air", "device": "mps"})
    e.tried.clear()
    assert e.tick(probes) is None and len(started) == 1                    # both joined, both without a benchmark: the background is done
    off, none = enroller(tmp_path, background=False)
    assert off.tick(probes) is None and none == []


def test_the_registry_routes_of_the_page(tmp_path):
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers:\n  m5: {host: x, ssh: null, backend: metal}\n")
    reg = tmp_path / "r.sqlite"
    srv, url = serve(App(Store(tmp_path / "s.sqlite"), str(peers), probe_interval=0, registry=str(reg)), port=0)
    try:
        ok = {"X-Nocturne-Dashboard": "1", "Content-Type": "application/json"}
        code, body = call(url + "api/registry")
        d = json.loads(body)
        assert code == 200 and d["exists"] is False and d["hosts"] == {} and d["enroll"]["running"] is False and d["enroll"]["background"] is False
        Registry(str(reg)).put_host({"host": "m5", "device": "mps", "backend": "metal", "ram_gb": 24})
        d = json.loads(call(url + "api/registry")[1])
        assert d["exists"] and d["hosts"]["m5"]["state"] == "cold" and d["hosts"]["m5"]["badge"]["text"] == "Joined" and d["hosts"]["m5"]["badge"]["cls"] == "good"
        assert d["hosts"]["m5"]["ram_gb"] == 24 and d["hosts"]["m5"]["memory"] is None
        assert call(url + "api/registry/enroll", data={"peer": "nobody"}, headers=ok)[0] == 400
        assert call(url + "api/registry/enroll", data={"peer": "m5"})[0] == 403                    # the same guard as every POST
    finally:
        srv.shutdown()


# ---- session 14, C1 to C4: the timeline of the run page -------------------------------------------------------------------------
def timeline_file(d, rank, gid, host, device, events):
    """One timeline_<rank>.jsonl.gz as the recorder writes it: a head line, then one array per span in the order of COLS."""
    import gzip
    with gzip.open(d / f"timeline_{rank.replace('/', '_')}.jsonl.gz", "wt") as f:
        f.write(json.dumps({"rank": rank, "gid": gid, "host": host, "device": device}) + "\n")
        for e in events:
            f.write(json.dumps(e) + "\n")


def test_the_run_page_gets_two_lanes_per_device_the_table_and_every_color_from_palette_py(tmp_path):
    from nocturne.engines.torch_tp import palette
    ms = 1_000_000
    exp = tmp_path / "experiments"
    d = exp / "sess" / "runs" / "L1"
    d.mkdir(parents=True)
    reqs = [{"req": 1, "rid": "p1", "slot": 0, "t0_mono_ns": 0, "t1_mono_ns": 40 * ms, "first_token_mono_ns": None, "n_gen": 2, "prompt_n": 4}]
    clock = {"s1/0": {"start": {"offset_mono_ns": 0, "offset_wall_ns": 0, "rtt_ns": 1000, "rtt_median_ns": 1000, "rounds": 16, "at_mono_ns": 0, "at_wall_ns": 0}}}
    (d / "record.json").write_text(json.dumps(record(run_id="L1", requests=reqs, clock=clock)))       # the clock of the far rank was measured
    # kind, t0, t1, step, req, peer, bytes, tokens, slot, channel, start of the read
    timeline_file(d, "s0/0", 0, "m5", "mps", [["compute", 0, 10 * ms, 0, 1, None, 0, 1, 0, None, None], ["send", 10 * ms, 10.2 * ms, 0, 1, "s1/0", 64, 1, 0, "p", None],
                                              ["recv_wait", 10.2 * ms, 40 * ms, 0, 1, "s1/0", 16, 1, 0, "p", 39 * ms]])
    timeline_file(d, "s1/0", 1, "air", "mps", [["recv_wait", 0, 12 * ms, 0, 1, "s0/0", 64, 1, 0, "p", 11 * ms], ["compute", 12 * ms, 30 * ms, 0, 1, None, 0, 1, 0, None, None],
                                               ["send", 30 * ms, 30.1 * ms, 0, 1, "s0/0", 16, 1, 0, "p", None]])
    (exp / "sess" / "runs" / "L2").mkdir()
    (exp / "sess" / "runs" / "L2" / "record.json").write_text(json.dumps(record(run_id="L2")))
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers: {}\n")
    app = App(Store(tmp_path / "s.sqlite"), str(peers), probe_interval=0)
    app.index = runs.RunIndex(exp)
    srv, url = serve(app, port=0)
    try:
        url = url.rstrip("/")
        code, body = call(url + "/api/runs/sess/L1/lanes")
        got = json.loads(body)
        assert code == 200 and got["scope"] == "the inference window of the run" and got["requests"] == [1] and got["req"] is None
        L = got["lanes"]
        assert [x["name"] for x in L["devices"]] == ["m5 mps", "air mps"] and L["has_read"] and L["flights"][0][2:4] == [10.2, 11.0]
        assert L["colors"]["request"] == list(palette.REQUEST_COLORS)
        assert got["table"]["rows"][1][0] == "m5 mps" and got["table"]["links"][1] == ["s0/0 to s1/0", "1", "0", "0", "64", "64"]
        one = json.loads(call(url + "/api/runs/sess/L1/lanes?req=1")[1])
        assert one["scope"] == "request 1" and one["lanes"]["origin"] == "time since the start of request 1"
        assert call(url + "/api/runs/sess/L1/lanes?req=x")[0] == 400 and call(url + "/api/runs/sess/nope/lanes")[0] == 404
        assert json.loads(call(url + "/api/runs/sess/L2/lanes")[1]) == {"error": "This run was recorded without a timeline."}
        assert "No request 7" in json.loads(call(url + "/api/runs/sess/L1/lanes?req=7")[1])["error"]
        (d / "record.json").write_text(json.dumps(record(run_id="L1", requests=reqs)))       # M8: the same run with no clock measurement
        blind = json.loads(call(url + "/api/runs/sess/L1/lanes")[1])["lanes"]
        assert blind["flights"] == [] and [x["split"] for x in blind["devices"]] == [False, False] and any("no measured relation" in n for n in blind["notes"])
        (d / "record.json").write_text(json.dumps(record(run_id="L1", requests=reqs, clock=clock)))
        # M14: a file of a run folder that leads outside it is not read, not parsed and not served
        away = tmp_path / "away"
        away.mkdir()
        (away / "record.json").write_text(json.dumps(record(run_id="L3", requests=reqs)))
        (away / "coordinator.log").write_text("a line from outside\n")
        timeline_file(away, "s9/9", 0, "m5", "mps", [["compute", 0, 10 * ms, 0, 1, None, 0, 1, 0, None, None]])
        l3 = exp / "sess" / "runs" / "L3"
        l3.mkdir()
        (l3 / "record.json").symlink_to(away / "record.json")
        assert call(url + "/api/runs/sess/L3/lanes")[0] == 404 and runs.RunIndex(exp).get("sess", "L3") is None
        assert "leads outside its folder" in runs.lanes(l3)["error"]
        for f in away.glob("timeline_*"):
            (d / f.name).symlink_to(f)
        (d / "coordinator.log").symlink_to(away / "coordinator.log")
        app._lanes = []
        assert "leads outside the run folder" in json.loads(call(url + "/api/runs/sess/L1/lanes")[1])["error"]
        assert app.run_file("sess", "L1", "coordinator.log") is None and app.run_file("sess", "L1", "record.json") is not None
        for f in list(d.glob("timeline_s9*")) + [d / "coordinator.log"]:
            f.unlink()
        app._lanes = []
        js = call(url + "/lanes.js")
        assert js[0] == 200 and b"const Lanes = " in js[1] and b"/lanes.js" in call(url + "/")[1]
        css = call(url + "/palette.css")[1].decode()
        assert "--plane:" in css and "prefers-color-scheme: dark" in css and "--req-0:" in css and "--shadow:" in css
        own = call(url + "/app.css")[1].decode()
        assert not __import__("re").search(r"#[0-9a-fA-F]{6}\b|rgba?\(", own), "the page colors come from /palette.css"
    finally:
        srv.shutdown()


# ---- a join report and the peer it belongs to (part 7, D0 row 19) ----------------------------------------------------------
TWO_OHADS = {"peers": {"m5": {"host": "MMF4FWRG4R", "ssh": None, "bind": "192.168.1.242", "backend": "metal"},
                       "gtx": {"host": "Ohad", "ssh": "gtx", "bind": "192.168.1.168", "backend": "cuda", "networks": {"wifi": "192.168.1.168"}},
                       "surface": {"host": "Ohad", "ssh": "surface", "bind": "192.168.1.147", "backend": "cpu"}}, "models": {}}


def _report(name, host, ip, device, mtime=0.0):
    return {"file": name, "mtime": mtime, "facts": {"host": host, "ip": ip, "device": device}, "checks": []}


def test_a_report_goes_to_the_peer_that_holds_its_address_not_to_one_of_the_same_host_name(monkeypatch):
    """Two Windows machines are both named Ohad. The Surface's report carried the Surface's address and was offered as
    peer gtx, the first peer of that host name; Apply would then have written the Surface's address into gtx."""
    reports = [_report("surface.txt", "Ohad", "192.168.1.147", "cpu", 3.0), _report("gtx.txt", "Ohad", "192.168.1.168", "cuda", 2.0),
               _report("mac.txt", "MMF4FWRG4R", "192.168.1.242", "mps", 1.0)]
    monkeypatch.setattr(join, "join_reports", lambda: reports)
    monkeypatch.setattr(join, "load_peers", lambda path=None: TWO_OHADS)
    got = {r["file"]: (r["peer"], r["suggest"]) for r in join.inbox()}
    assert got == {"surface.txt": ("surface", "surface"), "gtx.txt": ("gtx", "gtx"), "mac.txt": ("m5", "m5")}


def test_the_host_name_decides_only_when_no_peer_holds_the_address_and_one_peer_fits():
    from nocturne.dashboard import peers as P
    known = TWO_OHADS["peers"]
    assert P.owner_of(_report("r", "Ohad", "192.168.1.147", "cpu"), known) == "surface"            # by address
    assert P.owner_of(_report("r", "ohad", "192.168.1.147", "cuda"), known) == "surface"           # the address wins over everything else
    assert P.owner_of(_report("r", "Ohad", "192.168.1.200", "cuda"), known) == "gtx"               # a new address: the one Ohad with a CUDA card
    assert P.owner_of(_report("r", "Ohad", "192.168.1.200", "cpu"), known) == "surface"
    assert P.owner_of(_report("r", "Ohad", "192.168.1.200", None), known) is None                  # two peers of that name, nothing to tell them apart
    assert P.owner_of(_report("r", "MMF4FWRG4R", "10.100.102.201", "mps"), known) == "m5"          # one peer of that name
    assert P.owner_of(_report("r", "stranger", "192.168.1.201", "cpu"), known) is None
    assert P.owner_of(_report("r", "", "", "cpu"), known) is None


def test_a_worker_card_shows_its_own_report(tmp_path, monkeypatch):
    from nocturne.dashboard import peers as P
    reports = [_report("surface.txt", "Ohad", "192.168.1.147", "cpu", 3.0), _report("gtx.txt", "Ohad", "192.168.1.168", "cuda", 2.0)]
    monkeypatch.setattr(P, "join_reports", lambda: reports)
    monkeypatch.setattr(P, "load_peers", lambda path=None: TWO_OHADS)
    rows = {r["name"]: r for r in P.overview(Store(tmp_path / "s.sqlite"), [])}
    assert rows["gtx"]["join"]["file"] == "gtx.txt" and rows["surface"]["join"]["file"] == "surface.txt" and rows["m5"]["join"] is None
