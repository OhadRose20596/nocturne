"""The findings of the review of session 14 part 7 that sit in the dashboard (experiments/session14_trust/REVIEW_DASHBOARD.md).
Run: .venv/bin/python -m pytest tests/dashboard/test_review_part7.py"""
import json

import pytest

from nocturne.dashboard import planner, regview, runs
from nocturne.dashboard.server import App
from nocturne.dashboard.store import Store
from nocturne.registry.store import Registry

SEEN, SEEN6 = "84.1.2.3", "2a02:14f:1:2::9"
PEERS = "peers:\n  m5: {ssh: null, backend: metal, mem_gb: 24, python: /usr/bin/true}\n  air: {ssh: air, backend: metal, mem_gb: 16}\n"


# ---- H4: the page never gets the address the tracker saw the writer of a record at --------------------------------------
def test_h4_the_writer_of_a_record_reaches_the_page_as_its_kind():
    assert runs.source_kind(f"agent@{SEEN}") == "agent" and runs.source_kind(f"agent@[{SEEN6}]:51000") == "agent"
    assert runs.source_kind("enroll") == "enroll" and runs.source_kind("import:experiments/s12/links.json") == "import:experiments/s12/links.json"
    assert runs.source_kind(f"probe from {SEEN}:50076") == "probe from (address)" and runs.source_kind(None) is None
    got = runs.no_writer_address({"hosts": {"m5": {"source": "registry", "row": f"agent@{SEEN}"}}, "links": [{"_source": f"agent@{SEEN6}", "rtt_ms": 3.0}]})
    assert got == {"hosts": {"m5": {"source": "registry", "row": "agent"}}, "links": [{"_source": "agent", "rtt_ms": 3.0}]}


def test_h4_the_registry_answer_of_the_workers_page_holds_no_address_the_tracker_saw(tmp_path):
    peers = tmp_path / "peers.yaml"
    peers.write_text(PEERS)
    reg = Registry(str(tmp_path / "registry.sqlite"))
    reg.put_host({"host": "m5", "device": "mps", "hostname": "M5.local"})
    reg.put_host({"host": "air", "device": "mps", "hostname": "Air.local"})
    reg.put_profile("m5", "shape-a", "default", {"host": "M5.local", "kinds": [{"decode_ms": 5.0}], "time": 1.0}, source=f"agent@{SEEN}")
    reg.put_link("m5", "air", {"rtt_ms": 2.0, "mb_per_s": 90.0, "time": 1.0}, path="lan", source=f"agent@{SEEN6}")
    st = regview.state(str(peers), reg.path)
    assert [p["source"] for p in st["hosts"]["m5"]["profiles"]] == ["agent"] and [k["source"] for k in st["hosts"]["m5"]["links"]] == ["agent"]
    app = App(Store(str(tmp_path / "state.sqlite")), str(peers), probe_interval=0, registry=reg.path, background_enroll=False)
    for answer in (st, app.get("/api/registry", {})):
        text = json.dumps(answer)
        assert SEEN not in text and SEEN6 not in text and '"agent"' in text


def test_h4_the_plan_answer_holds_no_address_the_tracker_saw(tmp_path, monkeypatch):
    monkeypatch.setattr(planner, "plans_dir", lambda: tmp_path)
    d = tmp_path / "0123456789ab"
    assert planner.PLAN_ID.fullmatch(d.name)
    d.mkdir()
    (d / "request.json").write_text(json.dumps({"model": "/models/M-Q8_0.gguf", "hosts": ["m5", "air"]}))
    sources = {"hosts": {"m5": {"source": "registry", "age_s": 60.0, "stale": [], "row": f"agent@{SEEN}"}},
               "links": {"m5 -> air": {"source": "registry", "age_s": 60.0, "stale": [], "row": f"agent@{SEEN6}"}}}
    (d / "plan_table.json").write_text(json.dumps({"rows": [], "summary": {"sources": sources, "source_lines": ["m5: profile from the registry, 1 minutes old"]},
                                                   "profile": {"sources": sources, "hosts": {}, "links": {"m5 -> air": {"lan": {"rtt_ms": 2.0, "_source": f"agent@{SEEN}"}}}}}))
    got = planner.read(d.name)
    text = json.dumps(got)
    assert SEEN not in text and SEEN6 not in text
    assert got["summary"]["sources"]["hosts"]["m5"] == {"source": "registry", "age_s": 60.0, "stale": [], "row": "agent"}
    assert got["profile"]["links"]["m5 -> air"]["lan"] == {"rtt_ms": 2.0, "_source": "agent"}


# ---- H5: a run from a plan names the tracker when any candidate of the plan is behind an agent ---------------------------
class View:
    text, registry = "192.168.1.9:50080", "/tmp/copy.sqlite"

    def __init__(self, order=True):
        self.order = order

    def peers(self):
        return {"peers": {"m5": {"ssh": None, "backend": "metal", "python": "/usr/bin/true"}, "air": {"ssh": "air", "backend": "metal"},
                          "alice": {"agent": True, "backend": "cuda"}}}

    def can_order(self):
        return self.order

    def status(self):
        return {"why_read_only": "no operator key"}


def plan_of(monkeypatch, tmp_path, candidates, winner):
    from nocturne.dashboard import jobs
    monkeypatch.setattr(jobs, "SESSION_DIR", tmp_path / "experiments" / "dashboard")
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs")
    request = {"hosts": candidates, "model": "/models/M-Q8_0.gguf", "k": 1, "requester": "m5", "budgets": {h: 8.0 for h in candidates},
               "max_seq_len": 2048, "allow_extra_hosts": False}
    plan = {"request": request, "links": str(tmp_path / "links.json"),
            "placement": {"file": str(tmp_path / "placement_auto.yaml"), "name": "auto_M_single_1m_k1", "hosts": winner}}
    monkeypatch.setattr(planner, "read", lambda plan_id: plan)
    return jobs


def test_h5_the_run_of_a_plan_keeps_the_tracker_when_a_candidate_that_did_not_win_is_behind_an_agent(tmp_path, monkeypatch):
    peers = tmp_path / "peers.yaml"
    peers.write_text(PEERS)
    jobs = plan_of(monkeypatch, tmp_path, ["m5", "alice"], ["m5"])              # the winner is the operator alone
    b = jobs.build({"plan": "0" * 12, "mode": "custom", "prompts": ["hello"], "max_tokens": 8}, str(peers), now=0, view=View())
    argv = b["argv"]
    assert argv[argv.index("--hosts") + 1] == "m5,alice" and argv[argv.index("--tracker") + 1] == View.text and b["net"] is True
    assert argv[argv.index("--registry") + 1] == View.registry
    with pytest.raises(jobs.JobError, match="alice: behind an agent, and this page is read only"):
        jobs.build({"plan": "0" * 12, "mode": "custom", "prompts": ["hello"], "max_tokens": 8}, str(peers), now=1, view=View(order=False))
    with pytest.raises(jobs.JobError, match="hosts not in peers.yaml: alice"):    # with no tracker the candidate cannot resolve: said here, before a launch
        jobs.build({"plan": "0" * 12, "mode": "custom", "prompts": ["hello"], "max_tokens": 8}, str(peers), now=2)
    jobs = plan_of(monkeypatch, tmp_path, ["m5", "air"], ["m5"])                # no candidate behind an agent: a LAN run, as before
    b = jobs.build({"plan": "0" * 12, "mode": "custom", "prompts": ["hello"], "max_tokens": 8}, str(peers), now=3, view=View())
    assert "--tracker" not in b["argv"] and b["net"] is False and b["argv"][b["argv"].index("--registry") + 1] == View.registry


# ---- H8: the plan says what went to the tracker and what the tracker did not take; H7: and what the copy does not hold ---
def test_h8_the_plan_says_what_the_tracker_did_not_take_and_what_the_copy_does_not_hold():
    sent = {"hosts": {"m5": {"profiles": 2, "summary": True, "inventory": False, "kept": 1, "not_sent": 0}, "gtx": {"profiles": 0}}, "not_sent": []}
    assert planner.registry_note(sent, {}) == "the tracker's registry; m5: 2 profiles sent to the tracker"
    left = [{"what": "profile m5 shapeA", "why": "HTTP 500"}, {"what": "device m5", "why": "HTTP 500"}]
    note = planner.registry_note({"hosts": {"m5": {"profiles": 0}}, "not_sent": left}, {})
    assert "profiles sent" not in note and "2 record(s) of this machine were not taken by the tracker and are sent again at the next read (profile m5 shapeA: HTTP 500)" in note
    assert "1 record(s)" in planner.registry_note({"hosts": {}, "not_sent": left}, {"not_sent": left[1:]})            # what the read after it still holds
    note = planner.registry_note({"hosts": {}, "not_sent": []}, {"cut": ["lior", "air"], "reset": True})
    assert "the copy does not hold the whole history of lior, air" in note and "the tracker holds another registry than before" in note


def test_h8_a_plan_sends_the_records_of_its_own_hosts_only(tmp_path):
    from nocturne.dashboard.trackerview import TrackerView

    from ..tracker.util import TrackerThread
    peers = tmp_path / "peers.yaml"
    peers.write_text("peers:\n  m5: {host: m5.local, ssh: null, bind: 192.168.1.5, backend: metal, mem_gb: 24}\n"
                     "  gtx: {host: gtx.local, ssh: gtx, bind: 192.168.1.7, backend: cuda, mem_gb: 8}\n")
    local = Registry(str(tmp_path / "local.sqlite"))
    for h in ("m5", "gtx"):
        local.put_profile(h, "shapeA", "default", {"host": h, "decode_ms": 9.0, "time": 2000.0}, source="enroll")
    tt = TrackerThread(tmp_path, gone_s=30.0)
    try:
        view = TrackerView(("127.0.0.1", tt.port), str(peers), str(tmp_path / "copy.sqlite"), own_code={"engine": "e", "net": "n", "compute": "c"})
        res = view.upload_own(local.path, hosts=["m5", "lior"])
        assert list(res["hosts"]) == ["m5"] and res["hosts"]["m5"]["profiles"] == 1 and res["not_sent"] == []
        assert list(tt.st.reg.host_profiles("m5")) == [("shapeA", "default")] and tt.st.reg.host_profiles("gtx") == {}
        assert sorted(view.upload_own(local.path)["hosts"]) == ["gtx", "m5"] and list(tt.st.reg.host_profiles("gtx")) == [("shapeA", "default")]
    finally:
        tt.stop()


# ---- M6: a registry file of its own is never taken for the registry of a tracker on another machine ----------------------
def test_m6_a_plain_registry_file_is_refused_for_a_tracker_on_another_machine(tmp_path):
    from nocturne.dashboard.trackerview import TrackerView
    peers = tmp_path / "peers.yaml"
    peers.write_text(PEERS)
    own = Registry(str(tmp_path / "own.sqlite"))
    own.put_host({"host": "m5", "device": "mps", "hostname": "M5.local"})
    with pytest.raises(RuntimeError, match="holds a registry of its own, and the tracker 203.0.113.7:50080 is on another machine"):
        TrackerView(("203.0.113.7", 50080), str(peers), own.path, own_code={"engine": "e", "net": "n", "compute": "c"})
    here = TrackerView(("127.0.0.1", 50080), str(peers), own.path, own_code={"engine": "e", "net": "n", "compute": "c"})      # the page on the tracker host
    assert type(here.reg) is Registry and here.registry == own.path
    far = TrackerView(("203.0.113.7", 50080), str(peers), str(tmp_path / "copy.sqlite"), own_code={"engine": "e", "net": "n", "compute": "c"})
    assert type(far.reg).__name__ == "Mirror"


# ---- M7: a saved plan starts a run only while its hosts are grouped in networks as they were when it was made -------------
class Homes(View):
    def __init__(self, of):
        super().__init__()
        self.of = of

    def homes(self, data):
        return dict(self.of)


def test_m7_a_plan_whose_hosts_changed_networks_does_not_start_a_run(tmp_path, monkeypatch):
    peers = tmp_path / "peers.yaml"
    peers.write_text(PEERS)
    together = Homes({"m5": "home-1", "air": "home-1", "alice": "home-1"})
    apart = Homes({"m5": "home-1", "air": "home-1", "alice": "home-2"})
    assert planner.home_groups(["m5", "alice", "air"], together) == [["air", "alice", "m5"]] and planner.home_groups(["m5", "alice"], apart) == [["alice"], ["m5"]]
    assert planner.home_groups(["m5", "alice"], Homes({"m5": None, "alice": None})) == [["alice"], ["m5"]]         # no known home: each alone
    assert planner.home_groups(["m5"], View()) is None
    jobs = plan_of(monkeypatch, tmp_path, ["m5", "alice"], ["m5", "alice"])
    plan = planner.read("0" * 12)
    plan["homes"] = planner.home_groups(["m5", "alice"], together)              # alice sat in the operator's network when the plan was made
    ask = {"plan": "0" * 12, "mode": "custom", "prompts": ["hello"], "max_tokens": 8}
    assert jobs.build(ask, str(peers), now=0, view=together)["net"] is True
    with pytest.raises(jobs.JobError, match=r"changed networks since it was made \(then: alice and m5 together; now: alice alone; m5 alone\).*Press Plan again"):
        jobs.build(ask, str(peers), now=1, view=apart)
    plan["homes"] = None                                                        # a plan from before the homes were kept starts as before
    assert jobs.build(ask, str(peers), now=2, view=apart)["net"] is True and planner.moved(plan, apart) is None


# ---- M8: with several requests in flight the progress counts a request when it ends, not when the summary is written ------
def test_m8_a_run_with_two_requests_in_flight_shows_progress_while_one_still_runs():
    from nocturne.dashboard import jobs
    log = ["10:00:00 [hybrid] request warmup_0 prompt_n=4 max_tokens=4 slot=0 chunks=1", "10:00:01 [hybrid] done warmup_0 n_gen=4 finish=length slot=0",
           "10:00:02 [hybrid] request a prompt_n=9 max_tokens=30 slot=0 chunks=1", "10:00:02 [hybrid] request b prompt_n=9 max_tokens=60 slot=1 chunks=1",
           "10:00:05 [hybrid] done a n_gen=30 finish=length slot=0"]
    assert jobs.finished(log) == [("a", 30, 36005)] and jobs.rate_of(log) == 10.0           # 30 tokens in 3 s, the warm-up left out, b still runs
    end = log + ["10:00:08 [hybrid] done b n_gen=60 finish=length slot=1", "10:00:08 [run] a: 30 tokens", "10:00:08 [run] b: 60 tokens"]
    assert [(r, n) for r, n, _ in jobs.finished(end)] == [("a", 30), ("b", 60)] and jobs.rate_of(end) == 15.0      # the summary lines add nothing twice
    old = ["10:00:02 [hybrid] request a prompt_n=9", "10:00:05 [run] a: 30 tokens"]         # a log with summary lines only counts as before
    assert jobs.finished(old) == [("a", 30, 36005)] and jobs.rate_of(old) == 10.0
