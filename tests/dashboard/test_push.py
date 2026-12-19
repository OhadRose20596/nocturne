"""The operator's side of the guest view (docs/DASHBOARD.md section 16): the line of a run in flight and the pages of a
finished run go to a tracker on loopback. Run: .venv/bin/python -m pytest tests/dashboard/test_push.py"""
import json
from pathlib import Path

import httpx
import pytest

from nocturne.dashboard import jobs, push
from nocturne.dashboard.runs import RunIndex
from nocturne.dashboard.server import App, serve
from nocturne.dashboard.store import Store
from nocturne.dashboard.trackerview import TrackerView
from nocturne.net.client import Tracker, TrackerError
from nocturne.tracker import pages
from tests.bench.test_session11_report import write_run as recorded_run

from ..tracker.util import TrackerThread
from .test_tracker_mode import MINE, PEERS, NotOperator, call

LOG = ["07:35:28 [hybrid] all 2 ranks ready", "07:35:29 [hybrid] request warmup_1 prompt_n=36 max_tokens=8", "07:35:32 [run] warm-up: 1 requests, 8 tokens, 3.0 s (not counted)",
       "07:35:32 [hybrid] request arith_01 prompt_n=46 max_tokens=32", "07:35:36 [run] arith_01: 4 tokens", "07:35:36 [hybrid] request arith_02 prompt_n=47",
       "07:35:42 [run] arith_02: 16 tokens"]
ROW = {"run_id": "A_r1", "session": "sess", "phase": "generating", "elapsed_s": 12.0, "prompts_total": 9, "prompts_done": 2, "tokens_done": 20, "tokens_per_s": 2.0,
       "ship": [{"rank": "s1/0", "sent": 10, "need": 100, "total": 200, "mb_per_s": 1.5, "left_s": 60, "done": False}],
       "log": ["10:00:00 [net] link to 84.1.2.3:50076"], "cmd": "python -m nocturne.engines.torch_tp.hybrid_run --tracker 84.1.2.3:50080", "pid": 7}
TEXT = "The input text of request {i} of {run_id}, which stays on this machine."


def write_run(root, run_id, job=True):
    """A recorded run; with `job`, the job that holds the prompt text of each of its requests (a run started from the page)."""
    d = recorded_run(root, run_id)
    if job:
        ids = [q["id"] for q in json.loads((d / "record.json").read_text())["prompts"]]
        (d / "job.json").write_text(json.dumps({"prompts": [{"id": i, "prompt": TEXT.format(i=i, run_id=run_id)} for i in ids]}))
    return d


CARD = "<!doctype html><title>Run card</title><p>ranks at 192.168.1.5:50076 and 84.1.2.3; model in /Users/somebody/models/m.gguf</p>"


# ---- pure -------------------------------------------------------------------------------------------------------------
def test_tokens_per_second_so_far_counts_from_the_first_request_that_counts():
    assert jobs.rate_of(LOG) == 2.0                                                 # 20 tokens from 07:35:32 to 07:35:42, the warm-up left out
    assert jobs.rate_of(LOG[:4]) is None and jobs.rate_of(LOG[:5]) == 1.0 and jobs.rate_of([]) is None
    assert jobs.rate_of(["23:59:58 [hybrid] request a prompt_n=1", "00:00:02 [run] a: 8 tokens"]) == 2.0      # past midnight
    assert jobs.rate_of(["no clock [hybrid] request a", "no clock [run] a: 8 tokens"]) is None


def test_the_line_of_a_run_in_flight_holds_no_log_and_no_command():
    line = push.live_line(ROW)
    assert set(line) == {"run_id", "session", "phase", "elapsed_s", "prompts_total", "prompts_done", "tokens_done", "tokens_per_s", "ship"}
    assert line["tokens_per_s"] == 2.0 and line["ship"] == ROW["ship"] and "84.1.2.3" not in str(line)
    assert push.run_line({"run_id": "A", "date": "d", "ts": 1.0, "outcome": "completed", "model": "m", "mode": "PP", "hosts": ["a"], "n_ranks": 1,
                          "ms_per_step": 2.0, "tok_per_s": 3.0, "tokens_out": 4, "error": "boom", "placement_file": "/x", "prompts": ["secret"]}) == \
        {"date": "d", "ts": 1.0, "outcome": "completed", "model": "m", "mode": "PP", "hosts": ["a"], "n_ranks": 1, "ms_per_step": 2.0, "tok_per_s": 3.0, "tokens_out": 4}


def test_a_run_with_no_readable_record_is_a_run_whose_texts_are_not_known(tmp_path):
    d = write_run(tmp_path, "A_r1")
    assert push.texts_of(d)[1] == []
    (d / "record.json").write_text("{ not json")
    assert push.texts_of(d) == (set(), ["the record of the run"])
    (d / "record.json").unlink()
    assert push.texts_of(d) == (set(), ["the record of the run"])


def test_a_page_leaves_this_machine_with_no_address_and_no_home_folder_name():
    text, n = push.public_page(CARD)
    assert n == 3 and "192.168" not in text and "84.1.2.3" not in text and "somebody" not in text
    assert "ranks at (address) and (address); model in /Users/(user)/models/m.gguf" in text
    assert push.public_page("<p>1.5, 2.25 and version 2.5.1</p>") == ("<p>1.5, 2.25 and version 2.5.1</p>", 0)
    assert push.public_page("<p>via fe80::1c2:3ff:fe4:5 and aa:bb:cc:dd:ee:ff at 10:20:30</p><style>a::before{x:1}</style>") == \
        ("<p>via (address) and (address) at 10:20:30</p><style>a::before{x:1}</style>", 2)


def test_m4_the_mask_finds_what_the_review_got_through_it():
    assert push.public_page("label run_192.168.1.5_x and peer_84.1.2.3:50076_y") == ("label run_(address)_x and peer_(address)_y", 2)
    assert push.public_page("card of AA-BB-CC-00-11-22, id 550e8400-e29b-41d4-a716-446655440000") == ("card of (address), id 550e8400-e29b-41d4-a716-446655440000", 1)
    assert push.public_page(r"C:\Users\Some Body\models and C:/Users/other/x") == (r"C:\Users\(user)\models and C:/Users/(user)/x", 2)
    assert push.public_page(json.dumps({"p": "C:\\Users\\somebody\\m.gguf"}))[0] == json.dumps({"p": "C:\\Users\\(user)\\m.gguf"})
    assert push.public_page("in /Users/Some Body/models/m.gguf and /home/a b") == ("in /Users/(user)/models/m.gguf and /home/(user) b", 2)
    assert push.public_page("<td>/Users/somebody</td> 3.25 ms, 12-34 and 2026-12-19") == ("<td>/Users/(user)</td> 3.25 ms, 12-34 and 2026-12-19", 1)
    row = push.run_line({"model": "/Users/somebody/m.gguf", "hosts": ["m5", "192.168.1.7"], "outcome": "failed at 84.1.2.3:50076", "n_ranks": 2})
    assert row["model"] == "/Users/(user)/m.gguf" and row["hosts"] == ["m5", "(address)"] and row["outcome"] == "failed at (address)" and row["n_ranks"] == 2


# ---- against a tracker on loopback ------------------------------------------------------------------------------------
@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setitem(pages._index, "v", None)            # the tracker host holds no experiments folder
    tt = TrackerThread(tmp_path, gone_s=30.0)
    peers = tmp_path / "peers.yaml"
    peers.write_text(PEERS)
    d = write_run(tmp_path / "experiments" / "sess" / "runs", "A_r1")
    (d / "run_card.html").write_text(CARD)
    (d / "timeline.html").write_text("<p>timeline</p>")
    view = TrackerView(("127.0.0.1", tt.port), str(peers), str(tmp_path / "copy.sqlite"), own_code=MINE)
    flying = []
    said = []
    make = lambda mode="pages", v=view: push.Pusher(v, RunIndex(tmp_path / "experiments"), mode=mode, live=lambda: list(flying), log=said.append)   # noqa: E731
    yield {"tt": tt, "view": view, "flying": flying, "said": said, "make": make, "peers": str(peers), "tmp": tmp_path, "run": d}
    tt.stop()


def guest(env, path):
    return httpx.get(env["tt"].url + path, timeout=5.0, trust_env=False)


def test_the_run_in_flight_and_then_its_pages_reach_the_trackers_page(env):
    p = env["make"]()
    assert p.tick()["live"] == 0 and guest(env, "/api/view/active").json()["active"] == []
    env["flying"].append(dict(ROW))
    assert p.tick() == {"mode": "pages", "ok": True, "error": None, "at": p.state["at"], "live": 1, "published": []}
    line = guest(env, "/api/view/active").json()["active"][0]
    assert (line["run_id"], line["session"], line["phase"], line["tokens_done"], line["tokens_per_s"], line["pushed"]) == ("A_r1", "sess", "generating", 20, 2.0, True)
    assert "log" not in line and "cmd" not in line and "84.1.2.3" not in str(line)
    assert guest(env, "/api/view/runs").json()["runs"] == []                    # nothing of a run goes before it ends
    env["flying"].clear()                                                       # the operator process ended
    got = p.tick()
    assert got["ok"] and got["live"] == 0 and [(g["run_id"], g["pages"], g["masked"]) for g in got["published"]] == [("A_r1", ["run_card.html", "timeline.html"], 3)]
    assert guest(env, "/api/view/active").json()["active"] == []
    runs = guest(env, "/api/view/runs").json()["runs"]
    assert [(r["session"], r["run_id"], r["pages"], r["outcome"], r["hosts"]) for r in runs] == [("sess", "A_r1", ["run_card.html", "timeline.html"], "completed", ["ha", "hb"])]
    card = guest(env, "/view/files/sess/A_r1/run_card.html").text
    assert "(address)" in card and "192.168" not in card and "84.1.2.3" not in card and "somebody" not in card
    assert guest(env, "/view/files/sess/A_r1/timeline.html").text == "<p>timeline</p>"
    assert CARD == (env["run"] / "run_card.html").read_text()                   # the page in the run folder is not changed
    assert any("on the tracker's page with run_card.html, timeline.html; 3 address(es) masked" in s for s in env["said"])
    assert p.tick()["published"] == got["published"] and p.published() == {"sess/A_r1": ["run_card.html", "timeline.html"]}


def test_with_live_only_no_page_goes_and_with_off_nothing_goes(env):
    p = env["make"]("live")
    env["flying"].append(dict(ROW))
    p.tick()
    assert len(guest(env, "/api/view/active").json()["active"]) == 1
    env["flying"].clear()
    assert p.tick()["published"] == [] and guest(env, "/api/view/runs").json()["runs"] == [] and guest(env, "/api/view/active").json()["active"] == []

    class Never:
        def can_order(self):
            raise AssertionError("the tracker was asked")
        client = status = can_order
    off = push.Pusher(Never(), RunIndex(env["tmp"] / "experiments"), mode="off", live=lambda: [dict(ROW)])
    assert off.tick()["ok"] is None
    off.start()
    assert off._thread is None
    with pytest.raises(ValueError):
        push.Pusher(env["view"], RunIndex(env["tmp"] / "experiments"), mode="everything")


def test_with_no_run_in_flight_the_tracker_is_not_asked(env):
    class Counting:
        n = 0

        def can_order(self):
            Counting.n += 1
            return True
        client = status = can_order
    p = push.Pusher(Counting(), RunIndex(env["tmp"] / "experiments"), live=lambda: [])
    for _ in range(3):
        p.tick()
    assert Counting.n == 0


def test_a_machine_with_no_operator_key_sends_nothing_and_says_why(env):
    view = TrackerView(("127.0.0.1", env["tt"].port), env["peers"], str(env["tmp"] / "copy2.sqlite"), client=NotOperator(Tracker("127.0.0.1", env["tt"].port)), own_code=MINE)
    view.has_key = False
    p = env["make"](v=view)
    env["flying"].append(dict(ROW))
    st = p.tick()
    assert st["ok"] is False and "not shown on the tracker's page" in st["error"] and "holds no operator key" in st["error"]
    assert guest(env, "/api/view/active").json()["active"] == []
    with pytest.raises(jobs.JobError, match="takes nothing from this machine"):
        p.publish_run("sess", "A_r1")
    with pytest.raises(jobs.JobError, match="takes nothing from this machine"):
        p.remove_run("sess", "A_r1")


class Flaky:
    """A view whose tracker answers with an error for a while."""
    def __init__(self, view, error):
        self.view, self.error, self.calls = view, error, 0

    def can_order(self):
        return True

    def status(self):
        return {}

    def client(self):
        return self

    def call(self, method, path, **kw):
        self.calls += 1
        if self.error:
            raise TrackerError(self.error)
        return self.view.client().call(method, path, **kw)


def test_a_tracker_with_older_code_is_asked_again_only_after_a_minute(env):
    t = [1000.0]
    fl = Flaky(env["view"], "POST /api/view/live: 404 {\"detail\":\"Not Found\"}")
    p = push.Pusher(fl, RunIndex(env["tmp"] / "experiments"), live=lambda: [dict(ROW)], log=env["said"].append, now=lambda: t[0])
    st = p.tick()
    assert st["ok"] is False and "runs code from before part 7" in st["error"] and fl.calls == 1
    t[0] += 30
    p.tick()
    assert fl.calls == 1                                    # silent for a minute
    t[0] += push.RETRY_S
    fl.error = None
    assert p.tick()["ok"] is True and fl.calls == 2 and len(guest(env, "/api/view/active").json()["active"]) == 1
    assert sum("runs code from before part 7" in s for s in env["said"]) == 1       # said once


def test_a_run_that_ends_while_the_tracker_is_silent_is_published_when_it_answers(env):
    t = [1000.0]
    fl = Flaky(env["view"], None)
    p = push.Pusher(fl, RunIndex(env["tmp"] / "experiments"), live=lambda: list(env["flying"]), log=env["said"].append, now=lambda: t[0])
    env["flying"].append(dict(ROW))
    assert p.tick()["ok"] is True
    env["flying"].clear()
    fl.error = "the tracker at http://127.0.0.1:1 does not answer (ConnectError)"
    st = p.tick()
    assert st["ok"] is False and "did not take the line" in st["error"] and p.pending == {("sess", "A_r1"): 1000.0}
    t[0] += 20
    fl.error = None
    assert [g["run_id"] for g in p.tick()["published"]] == ["A_r1"] and p.pending == {}
    assert guest(env, "/api/view/runs").json()["runs"][0]["pages"] == ["run_card.html", "timeline.html"]
    env["flying"].append(dict(ROW, run_id="B_r1"))          # a run with no record in this checkout: said, nothing published, not tried again
    p.tick()
    env["flying"].clear()
    p.tick()
    assert p.pending == {} and any("sess/B_r1 ended with no record in this checkout" in s for s in env["said"])
    env["flying"].append(dict(ROW))
    p.tick()
    env["flying"].clear()
    fl.error = "the tracker at http://127.0.0.1:1 does not answer (ConnectError)"
    p.tick()
    t[0] += push.PENDING_S + 1
    p.tick()
    assert p.pending == {}                                  # given up after ten minutes


def test_the_page_actions_show_a_finished_run_on_the_trackers_page_and_take_it_off(env):
    app = App(Store(str(env["tmp"] / "state.sqlite")), env["peers"], probe_interval=0, view=env["view"])
    app.index = RunIndex(env["tmp"] / "experiments")
    app.pusher.index = app.index
    srv, url = serve(app, port=0)
    try:
        assert call(url + "/api/published") == (200, {"tracker": env["view"].text, "published": {}, "can": True, "why": None, "can_remove": True, "mode": "pages"})
        assert call(url + "/api/tracker")[1]["push"]["mode"] == "pages" and call(url + "/api/models")[1]["push"]["mode"] == "pages"
        code, got = call(url + "/api/runs/publish", {"session": "sess", "run_id": "A_r1"})
        assert code == 200 and got["pages"] == ["run_card.html", "timeline.html"] and got["masked"] == 3
        assert call(url + "/api/published")[1]["published"] == {"sess/A_r1": ["run_card.html", "timeline.html"]}
        assert "(address)" in guest(env, "/view/files/sess/A_r1/run_card.html").text
        assert call(url + "/api/runs/publish", {"session": "sess", "run_id": "none"}) == (400, {"error": "no such run"})
        assert call(url + "/api/runs/unpublish", {"session": "sess", "run_id": "A_r1"}) == (200, {"ok": True, "removed": True})
        assert call(url + "/api/published")[1]["published"] == {} and guest(env, "/view/files/sess/A_r1/run_card.html").status_code == 404
    finally:
        srv.shutdown()
    plain = App(Store(str(env["tmp"] / "state2.sqlite")), env["peers"], probe_interval=0)
    assert plain.pusher is None and plain.get("/api/published", {}) == {"tracker": None, "published": {}, "can": False}
    assert plain.post("/api/runs/publish", {"session": "sess", "run_id": "A_r1"})[0] == 400


def test_the_command_line_shows_and_removes_a_run(env, monkeypatch, capsys):
    monkeypatch.setattr(push, "RunIndex", lambda: RunIndex(env["tmp"] / "experiments"))
    addr = f"127.0.0.1:{env['tt'].port}"
    assert push.main(["--tracker", addr, str(env["run"])]) == 0
    assert "sess/A_r1: on the tracker's page with run_card.html, timeline.html; 3 address(es) masked" in capsys.readouterr().out
    assert guest(env, "/api/view/runs").json()["runs"][0]["pages"] == ["run_card.html", "timeline.html"]
    assert push.main(["--tracker", addr, "--remove", "sess/A_r1"]) == 0 and "removed" in capsys.readouterr().out
    assert guest(env, "/api/view/runs").json()["runs"] == []
    assert push.main(["--tracker", addr, "--no-pages", str(env["run"])]) == 0 and guest(env, "/api/view/runs").json()["runs"][0]["pages"] == []
    assert push.main(["--tracker", addr, str(env["tmp"] / "experiments" / "sess" / "runs" / "absent")]) == 1
    assert push.main(["--tracker", "127.0.0.1:1", str(env["run"])]) == 1 and "does not answer" in capsys.readouterr().err


def test_the_page_script_says_what_guests_see_and_asks_before_it_shows_a_run():
    js = (Path(push.__file__).parent / "static" / "app.js").read_text()
    assert "function guestRow(session, runId)" in js and '"/api/runs/publish"' in js and '"/api/runs/unpublish"' in js and '"/api/published"' in js
    assert "anyone who reaches the tracker's port can read them" in js and "confirm(`Show ${runId} on the tracker's page?" in js
    assert "trackerNote(tk, tkPush)" in js and "trackerNote(md.tracker, md.push)" in js and "tokens per second so far" in js


# ---- what the mutation check of part 7 left alive (experiments/session14_trust/VERIFY_DASHBOARD.md) ----------------------
def test_a_shipping_row_of_the_live_line_keeps_its_fixed_fields_only():
    row = dict(ROW, ship=[dict(ROW["ship"][0], peer="84.1.2.3:50076", path="/Users/somebody/w")])
    assert push.live_line(row)["ship"] == ROW["ship"] and "84.1.2.3" not in str(push.live_line(row))


def test_a_page_that_is_a_link_to_another_file_is_not_sent(env):
    secret = env["tmp"] / "notes.html"
    secret.write_text("<p>not a page of the run</p>")
    (env["run"] / "timeline.html").unlink()
    (env["run"] / "timeline.html").symlink_to(secret)
    got = env["make"]().publish_run("sess", "A_r1")
    assert got["pages"] == ["run_card.html"] and rows(env) == {"A_r1": ["run_card.html"]}


def test_a_run_that_flies_again_does_not_wait_to_be_published_as_ended(env):
    p = env["make"]()
    p.view.can_order = lambda: False                    # nothing is sent in this test: only what waits is looked at
    env["flying"].append(dict(ROW))
    p.tick()
    env["flying"].clear()
    p.tick()
    assert ("sess", "A_r1") in p.pending
    env["flying"].append(dict(ROW))
    p.tick()
    assert p.pending == {} and p.flying == {("sess", "A_r1")}


def test_the_list_of_what_this_machine_published_leaves_out_the_trackers_own_runs(env):
    class Client:
        def call(self, method, path, **kw):
            return {"runs": [{"session": "sess", "run_id": "A_r1", "pages": ["run_card.html"], "pushed": True},
                             {"session": "local", "run_id": "L_r1", "pages": ["run_card.html", "timeline.html"]}]}     # a run of the tracker host's own folder
    p = env["make"]()
    p.view.client = lambda: Client()
    assert p.published() == {"sess/A_r1": ["run_card.html"]}


def test_the_command_line_sends_nothing_from_a_machine_the_tracker_does_not_take_as_its_operator(env, monkeypatch, capsys):
    monkeypatch.setattr(push, "RunIndex", lambda: RunIndex(env["tmp"] / "experiments"))
    monkeypatch.setattr(push._View, "can_order", lambda self: False)
    assert push.main(["--tracker", f"127.0.0.1:{env['tt'].port}", str(env["run"])]) == 1
    out = capsys.readouterr()
    assert "holds no operator key" in out.err and "on the tracker's page" not in out.out and rows(env) == {}


# ---- review of part 7, M4: a page that holds text of its run stays here, and one that cannot be checked waits for the operator ----
def test_m4_a_page_that_holds_a_text_of_its_run_is_not_sent(env):
    quote = TEXT.format(i=json.loads((env["run"] / "record.json").read_text())["prompts"][0]["id"], run_id="A_r1")
    (env["run"] / "timeline.html").write_text(f"<p>timeline</p><script>var d = {json.dumps({'prompt': quote + ' <b>'})};</script>")
    (env["run"] / "run_card.html").write_text(CARD + "<p>" + quote.replace("which", "which &amp;") + "</p>")      # not the text: one word differs
    p = env["make"]()
    env["flying"].append(dict(ROW))
    p.tick()
    env["flying"].clear()
    got = p.tick()["published"][0]
    assert got["pages"] == ["run_card.html"] and got["held"] == {"timeline.html": push.HOLDS} and rows(env) == {"A_r1": ["run_card.html"]}
    assert any("timeline.html was not sent: it holds a prompt or answer text of the run" in s for s in env["said"])
    with pytest.raises(Exception):
        guest(env, "/view/sess/A_r1/timeline.html").raise_for_status()
    assert p.publish_run("sess", "A_r1")["held"] == {"timeline.html": push.HOLDS}           # asked for by name: still not sent
    assert push.holds_text("<p>a &lt;b&gt; text of the run, long enough</p>", {"a <b> text of the run, long enough"})
    assert push.holds_text(json.dumps({"p": 'say "hi" to the run, long enough'}), {'say "hi" to the run, long enough'})      # as JSON writes it
    assert not push.holds_text("<p>another text, long enough</p>", {"a text of the run, long enough"})


def test_m4_a_run_whose_prompt_texts_are_not_here_shows_its_row_and_its_pages_wait_for_the_operator(env):
    b = write_run(env["tmp"] / "experiments" / "sess" / "runs", "B_r1", job=False)
    (b / "run_card.html").write_text("<p>card of B</p>")
    p = env["make"]()
    env["flying"].append(dict(ROW, run_id="B_r1"))
    p.tick()
    env["flying"].clear()
    got = p.tick()["published"][0]
    assert got["pages"] == [] and got["held"] == {"run_card.html": push.UNKNOWN} and rows(env)["B_r1"] == []
    assert any("run_card.html was not sent: the prompt texts of the run are not known on this machine" in s for s in env["said"])
    assert p.publish_run("sess", "B_r1")["pages"] == ["run_card.html"] and rows(env)["B_r1"] == ["run_card.html"]      # the operator's own word


# ---- review of part 7, H1: off means off, and a second start leaves no other settings in force in silence --------------
def test_h1_with_publishing_off_the_page_action_sends_nothing_and_removal_still_works(env):
    env["make"]().publish_run("sess", "A_r1")
    off = env["make"]("off")
    assert off.can_publish() == (False, push.OFF)
    with pytest.raises(jobs.JobError, match="publishing is off"):
        off.publish_run("sess", "A_r1")
    assert off.remove_run("sess", "A_r1") == {"ok": True, "removed": True}          # taking a run off the page works in every mode
    with pytest.raises(jobs.JobError, match="publishing is off"):
        off.publish_run("sess", "A_r1")
    assert guest(env, "/api/view/runs").json()["runs"] == []
    app = App(Store(str(env["tmp"] / "state.sqlite")), env["peers"], probe_interval=0, view=env["view"], publish="off")
    got = app.get("/api/published", {})
    assert (got["can"], got["why"], got["can_remove"], got["mode"]) == (False, push.OFF, True, "off")
    assert app.get("/api/version", {})["settings"] == {"tracker": env["view"].text, "publish": "off"}
    live = App(Store(str(env["tmp"] / "state2.sqlite")), env["peers"], probe_interval=0, view=env["view"], publish="live")
    assert live.get("/api/published", {})["can"] is True and live.pusher.can_publish() == (True, None)


def test_h1_a_second_start_with_other_settings_is_refused_and_says_what_stays_in_force(monkeypatch, capsys):
    from nocturne.dashboard import __main__ as start
    from nocturne.dashboard.server import CODE, differences, settings_of
    assert settings_of(None, "pages") == {"tracker": None, "publish": "off"}        # with no tracker nothing is published
    assert differences(None, settings_of(None, "off")) == ["it does not say what it was started with"]

    def busy(*a, **kw):
        raise OSError(48, "Address already in use")
    monkeypatch.setattr(start, "serve", busy)
    monkeypatch.setattr(start, "running", lambda url: {"pid": 1, "code": CODE, "settings": settings_of("192.168.1.9:50080", "pages")})
    assert start.main(["--tracker", "192.168.1.9:50080", "--publish", "off"]) == 1
    out = capsys.readouterr().out
    assert "other settings, and they stay in force" in out and "--publish pages and this command asks for --publish off" in out and "--restart" in out
    assert start.main(["--tracker", "192.168.1.10:50080"]) == 1
    assert "its tracker is 192.168.1.9:50080 and this command asks for 192.168.1.10:50080" in capsys.readouterr().out
    assert start.main([]) == 1 and "this command asks for none" in capsys.readouterr().out
    assert start.main(["--tracker", "192.168.1.9:50080"]) == 0 and "already running" in capsys.readouterr().out


# ---- review of part 7, H2: a run taken off the page stays off, and one run that fails does not hold the next ------------
class PageFails(Flaky):
    """The tracker answers `status` to the upload of the run card of run A."""
    def call(self, method, path, **kw):
        self.calls += 1
        if self.error and path.endswith("/A_r1/run_card.html"):
            raise TrackerError(f"{method} {path}: {self.error}")
        return self.view.client().call(method, path, **kw)


def rows(env):
    return {r["run_id"]: r["pages"] for r in guest(env, "/api/view/runs").json()["runs"]}


def test_h2_a_run_taken_off_the_page_is_not_sent_again_by_the_retry(env):
    t = [1000.0]
    fl = PageFails(env["view"], "503 busy")
    p = push.Pusher(fl, RunIndex(env["tmp"] / "experiments"), live=lambda: list(env["flying"]), log=env["said"].append, now=lambda: t[0])
    env["flying"].append(dict(ROW))
    p.tick()
    env["flying"].clear()
    st = p.tick()
    assert st["ok"] is False and "did not take sess/A_r1" in st["error"] and p.pending == {("sess", "A_r1"): 1000.0}
    assert rows(env) == {"A_r1": []}                        # the row went up before the page that failed
    assert p.remove_run("sess", "A_r1")["removed"] is True and p.pending == {} and rows(env) == {}
    fl.error = None
    for _ in range(3):
        t[0] += 5
        p.tick()
    assert rows(env) == {}                                  # the retry does not put it back
    env["flying"].append(dict(ROW))                         # the same run id flies and ends again: nothing goes by itself
    p.tick()
    env["flying"].clear()
    p.tick()
    assert rows(env) == {} and p.pending == {}
    p.publish_run("sess", "A_r1")                           # asked for by name: sent, and automatic again from here
    assert rows(env) == {"A_r1": ["run_card.html", "timeline.html"]} and p.removed == set()


@pytest.mark.parametrize("answer,stays", [("503 busy", True), ("413 the page is too large", False)])
def test_h2_a_run_that_fails_does_not_hold_the_next_one(env, answer, stays):
    b = write_run(env["tmp"] / "experiments" / "sess" / "runs", "B_r1")
    (b / "run_card.html").write_text("<p>card of B</p>")
    t = [1000.0]
    fl = PageFails(env["view"], answer)
    p = push.Pusher(fl, RunIndex(env["tmp"] / "experiments"), live=lambda: list(env["flying"]), log=env["said"].append, now=lambda: t[0])
    env["flying"].extend([dict(ROW), dict(ROW, run_id="B_r1")])
    p.tick()
    env["flying"].clear()
    st = p.tick()
    assert st["ok"] is False and rows(env) == {"A_r1": [], "B_r1": ["run_card.html"]}          # B got its turn in the same tick
    assert (("sess", "A_r1") in p.pending) is stays and ("sess", "B_r1") not in p.pending
    assert any("the tracker refused it, so it is not sent again" in s for s in env["said"]) is not stays
    fl.error = None
    t[0] += 5
    p.tick()
    assert rows(env)["A_r1"] == (["run_card.html", "timeline.html"] if stays else [])          # a busy tracker is tried again, a refusal is not
