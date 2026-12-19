"""What the operator of a run pushes to the tracker for the read only page (docs/INTERNET.md section 14): the line of a
run in flight and the pages of a finished run. Run: .venv/bin/python -m pytest tests/tracker/test_pushed.py"""
import json
import os

import httpx
import pytest

from nocturne.tracker import pages, pushed
from nocturne.tracker.pushed import Pushed

from .test_tracker import Outside
from .util import TrackerThread

OPKEY = "0f" * 32
LINE = {"run_id": "R1", "session": "dashboard", "phase": "generating", "elapsed_s": 12.5, "prompts_total": 9, "prompts_done": 2, "tokens_done": 40,
        "tokens_per_s": 3.5, "ship": [{"rank": "s1/0", "sent": 10, "need": 100, "total": 200, "mb_per_s": 1.5, "left_s": 60, "done": False}]}
ROW = {"date": "2026-12-19T10:00:00+0200", "ts": 1797666000.0, "outcome": "completed", "model": "qwen2.5-7b-bf16", "mode": "PP", "hosts": ["m5", "air"],
       "n_ranks": 2, "ms_per_step": 180.5, "tok_per_s": 5.5, "tokens_out": 320}
CARD = b"<!doctype html><title>Run card: R1</title><p>prompt and answer</p>"


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


# ---- the store ------------------------------------------------------------------------------------------------------
def test_a_live_line_keeps_its_fixed_fields_and_nothing_else():
    got = pushed.clean_live(dict(LINE, log=["10:00:00 [net] link to 84.1.2.3:50076"], cmd="python -m x", error="boom"))
    assert got == LINE and "log" not in got
    assert pushed.clean_live({"run_id": "R1", "session": "s"})["tokens_per_s"] is None           # a run that has only started
    for bad in ({"run_id": "../x"}, {"run_id": ".."}, {"session": "a/b"}, {"phase": "x" * 61}, {"phase": "two\nlines"}, {"tokens_done": -1},
                {"tokens_done": "7"}, {"elapsed_s": float("nan")}, {"prompts_done": True}, {"ship": "all"}, {"ship": [{"rank": "a b"}]},
                {"ship": [{"rank": "s0/0", "sent": -5}]}, {"ship": [{"rank": "s0/0"}] * 33}):
        with pytest.raises(ValueError):
            pushed.clean_live(dict(LINE, **bad))


def test_a_line_is_shown_while_the_operator_keeps_sending_it(tmp_path):
    clock = Clock()
    p = Pushed(tmp_path / "pages", now=clock)
    assert p.live() == [] and p.set_live(LINE) == {"ok": True, "shown": True}
    clock.t += 4
    assert p.live() == [dict(LINE, age_s=4.0, pushed=True)]
    clock.t += pushed.LIVE_KEEP_S                                   # the operator went silent: its run is not shown as in flight
    assert p.live() == []
    p.set_live(LINE)
    assert p.set_live(dict(LINE, ended=True)) == {"ok": True, "shown": False} and p.live() == []
    for i in range(pushed.MAX_LIVE):
        p.set_live(dict(LINE, run_id=f"R{i}"))
    with pytest.raises(ValueError, match="runs in flight are shown already"):
        p.set_live(dict(LINE, run_id="one_more"))
    p.set_live(dict(LINE, run_id="R0", tokens_done=99))             # a line of a run already shown is taken
    assert not (tmp_path / "pages").exists()                        # a line is kept in memory only


def test_the_row_and_the_two_pages_of_a_finished_run(tmp_path):
    p = Pushed(tmp_path / "pages")
    with pytest.raises(ValueError, match="before its pages"):
        p.put_page("dashboard", "R1", "run_card.html", CARD)
    p.put_run("dashboard", "R1", dict(ROW, error="a text that is not a field", placement_file="/Users/x/p.yaml"))
    assert p.runs() == [dict(ROW, run_id="R1", session="dashboard", pages=[], pushed=True)]
    assert p.put_page("dashboard", "R1", "run_card.html", CARD) == {"ok": True, "bytes": len(CARD), "removed": []}
    p.put_page("dashboard", "R1", "timeline.html", b"<p>t</p>")
    p.put_run("dashboard", "R0", dict(ROW, ts=ROW["ts"] - 60))
    assert [(r["run_id"], r["pages"]) for r in p.runs()] == [("R1", ["run_card.html", "timeline.html"]), ("R0", [])]      # newest first
    assert p.page("dashboard", "R1", "run_card.html") == CARD and p.page("dashboard", "R0", "run_card.html") is None
    for name in ("record.json", "meta.json", "coordinator.log", "../R1/run_card.html", "run_card.html.part"):
        with pytest.raises(ValueError, match="only run_card.html and timeline.html"):
            p.put_page("dashboard", "R1", name, b"x")
        assert p.page("dashboard", "R1", name) is None
    for bad in ({"outcome": "x" * 41}, {"hosts": ["m5", "84.1.2.3:50080"]}, {"hosts": "m5"}, {"ts": "now"}, {"model": "a\nb"}):
        with pytest.raises(ValueError):
            p.put_run("dashboard", "R2", dict(ROW, **bad))
    for session, run_id in (("..", "R1"), ("dashboard", ".."), ("a/b", "R1"), ("", "R1"), (".hidden", "R1")):
        with pytest.raises(ValueError, match="a plain name"):
            p.put_run(session, run_id, ROW)
        assert p.page(session, run_id, "run_card.html") is None
    assert p.remove("dashboard", "R1") is True and p.remove("dashboard", "R1") is False and [r["run_id"] for r in p.runs()] == ["R0"]


def test_a_link_in_the_folder_of_the_pages_is_never_read(tmp_path):
    p = Pushed(tmp_path / "pages")
    p.put_run("s", "R1", ROW)
    secret = tmp_path / "secret.html"
    secret.write_text("private")
    os.symlink(secret, tmp_path / "pages" / "s" / "R1" / "run_card.html")
    assert p.page("s", "R1", "run_card.html") is None and p.runs()[0]["pages"] == []
    os.symlink(tmp_path, tmp_path / "pages" / "s" / "out")
    (tmp_path / "meta.json").write_text('{"session": "s", "run_id": "out"}')
    assert [r["run_id"] for r in p.runs()] == ["R1"]


def test_past_the_cap_the_runs_pushed_first_are_removed(tmp_path):
    clock = Clock()
    p = Pushed(tmp_path / "pages", cap_bytes=2500, now=clock)
    removed = []
    for i in range(3):
        clock.t += 1
        removed += p.put_run("s", f"R{i}", dict(ROW, ts=ROW["ts"] - i))["removed"]            # R0 is the newest run and the one pushed first
        removed += p.put_page("s", f"R{i}", "run_card.html", b"x" * 900)["removed"]
    assert removed == ["s/R0"] and sorted(r["run_id"] for r in p.runs()) == ["R1", "R2"]
    with pytest.raises(ValueError, match="too large"):
        p.put_page("s", "R2", "timeline.html", b"x" * 2501)
    clock.t += 1
    meta = len(json.dumps(dict(ROW, run_id="R3", session="s", pushed_at=clock.t)))
    gone = p.put_run("s", "R3", ROW)["removed"] + p.put_page("s", "R3", "timeline.html", b"x" * (2500 - meta - 10))["removed"]
    assert gone == ["s/R1", "s/R2"] and [r["run_id"] for r in p.runs()] == ["R3"]            # the run just written stays; the older ones made room


def used(root):
    return sum(f.stat().st_size for f in root.rglob("*") if f.is_file())


def test_review_m1_the_cap_is_never_passed_and_a_run_that_does_not_fit_removes_nothing(tmp_path, monkeypatch):
    clock = Clock()
    p = Pushed(tmp_path / "pages", cap_bytes=1024, now=clock)
    p.put_run("s", "R1", ROW)
    p.put_page("s", "R1", "run_card.html", b"x" * 700)
    clock.t += 1
    assert p.put_run("s", "R2", ROW)["removed"] == ["s/R1"]                                  # the line of a run counts: R1 goes before the line of R2 is written
    p.put_page("s", "R2", "run_card.html", b"x" * 700)
    with pytest.raises(ValueError, match="does not fit under the cap of the pages"):         # the second page does not fit beside the first
        p.put_page("s", "R2", "timeline.html", b"x" * 700)
    assert used(tmp_path / "pages") <= 1024 and [(r["run_id"], r["pages"]) for r in p.runs()] == [("R2", ["run_card.html"])]
    q = Pushed(tmp_path / "small", cap_bytes=100, now=clock)
    with pytest.raises(ValueError, match="does not fit under the cap"):                      # a line alone that is larger than the cap
        q.put_run("s", "R1", ROW)
    assert not (tmp_path / "small" / "s" / "R1").exists()
    clock.t += 1
    monkeypatch.setattr(pushed.shutil, "rmtree", lambda *a, **k: None)                       # a run that cannot be removed frees nothing
    with pytest.raises(ValueError, match="older runs could not be removed"):
        p.put_run("s", "R3", ROW)
    assert [r["run_id"] for r in p.runs()] == ["R2"] and p.page("s", "R2", "run_card.html") == b"x" * 700 and used(tmp_path / "pages") <= 1024
    monkeypatch.undo()
    assert p.put_run("s", "R3", ROW)["removed"] == ["s/R2"] and used(tmp_path / "pages") <= 1024


def test_review_m2_no_write_scan_or_removal_goes_through_a_link(tmp_path):
    outside = tmp_path / "outside"
    (outside / "R1").mkdir(parents=True)
    (outside / "R1" / "meta.json").write_text(json.dumps(dict(ROW, session="s", run_id="R1", pushed_at=1.0)))
    (outside / "R1" / "keep.txt").write_text("not the tracker's")
    p = Pushed(tmp_path / "pages")
    p.put_run("t", "R0", ROW)
    os.symlink(outside, tmp_path / "pages" / "s")                                            # a session folder that is a link
    for call in (lambda: p.put_run("s", "R1", ROW), lambda: p.put_page("s", "R1", "run_card.html", b"x")):
        with pytest.raises(ValueError, match="a link in the folder of the pages is not followed"):
            call()
    assert p.remove("s", "R1") is False and (outside / "R1" / "keep.txt").exists() and [r["run_id"] for r in p.runs()] == ["R0"]
    assert p.page("s", "R1", "run_card.html") is None and not (outside / "R1" / "run_card.html").exists()
    os.symlink(outside / "R1", tmp_path / "pages" / "t" / "R9")                              # a run folder that is a link
    with pytest.raises(ValueError, match="a link in the folder"):
        p.put_run("t", "R9", ROW)
    assert p.remove("t", "R9") is False and [r["run_id"] for r in p.runs()] == ["R0"]
    target = tmp_path / "target.html"                                                        # the temporary file and the target are never written through a link
    target.write_text("private")
    os.symlink(target, tmp_path / "pages" / "t" / "R0" / "run_card.html.part")
    os.symlink(target, tmp_path / "pages" / "t" / "R0" / "timeline.html")
    p.put_page("t", "R0", "run_card.html", b"<p>card</p>")
    p.put_page("t", "R0", "timeline.html", b"<p>time</p>")
    assert target.read_text() == "private" and p.page("t", "R0", "timeline.html") == b"<p>time</p>" and p.page("t", "R0", "run_card.html") == b"<p>card</p>"
    os.symlink(target, tmp_path / "pages" / "t" / "R0" / "meta.json.part")
    p.put_run("t", "R0", ROW)
    assert target.read_text() == "private"
    if os.name == "posix":
        assert (tmp_path / "pages").stat().st_mode & 0o077 == 0 and (tmp_path / "pages" / "t" / "R0" / "run_card.html").stat().st_mode & 0o077 == 0
    linked = Pushed(tmp_path / "root_link")
    os.symlink(outside, tmp_path / "root_link")                                              # the pages folder itself is a link
    with pytest.raises(ValueError, match="a link in the folder"):
        linked.put_run("R1", "x", ROW)
    assert linked.runs() == [] and linked.remove("R1", "x") is False


# ---- over HTTP --------------------------------------------------------------------------------------------------------
@pytest.fixture()
def tt(tmp_path, monkeypatch):
    monkeypatch.setitem(pages._index, "v", None)            # a tracker host with no experiments folder, as the operator's layout has it
    t = TrackerThread(tmp_path)
    yield t
    t.stop()


def test_only_the_operator_pushes_and_anyone_reads(tt):
    tt.st.front.peers = Outside()
    tt.st.operator_key = OPKEY
    base = tt.url + "/api/view/runs/dashboard/R1"
    for headers in ({}, {"X-Nocturne-Operator": "0e" * 32}, {"X-Nocturne-Worker": OPKEY}):
        with httpx.Client(trust_env=False, headers=headers) as c:
            assert c.post(tt.url + "/api/view/live", json=LINE).status_code == 403
            assert c.put(base, json=ROW).status_code == 403
            assert c.put(base + "/run_card.html", content=CARD).status_code == 403
            assert c.delete(base).status_code == 403
            assert c.get(tt.url + "/api/view/active").json() == {"active": [], "note": "no run data on this tracker host"}
            assert c.get(tt.url + "/api/view/runs").json() == {"runs": [], "note": "no run data on this tracker host"}
    with httpx.Client(trust_env=False, headers={"X-Nocturne-Operator": OPKEY}) as c:
        assert c.post(tt.url + "/api/view/live", json=dict(LINE, log=["a log line"])).json() == {"ok": True, "shown": True}
        assert c.put(base, json=ROW).status_code == 200
        assert c.put(base + "/run_card.html", content=CARD).json()["bytes"] == len(CARD)
        assert c.put(base + "/record.json", content=b"{}").status_code == 400
        assert c.put(tt.url + "/api/view/runs/dashboard/R2/run_card.html", content=CARD).status_code == 400            # no row yet
        assert c.post(tt.url + "/api/view/live", json=dict(LINE, run_id="../x")).status_code == 400
        assert c.put(base, json=dict(ROW, hosts=["a b"])).status_code == 400
        assert c.put(base + "/timeline.html", content=b"x" * (pushed.MAX_PAGE + 1)).status_code == 413
        assert c.post(tt.url + "/api/view/live", content=b"x" * (70 << 10)).status_code == 413
    with httpx.Client(trust_env=False) as c:                                                 # a guest
        active = c.get(tt.url + "/api/view/active").json()["active"]
        assert len(active) == 1 and active[0]["pushed"] is True and active[0]["phase"] == "generating" and "log" not in active[0]
        assert active[0]["tokens_per_s"] == 3.5 and active[0]["ship"][0]["rank"] == "s1/0"
        runs = c.get(tt.url + "/api/view/runs").json()["runs"]
        assert [(r["session"], r["run_id"], r["pages"], r["pushed"]) for r in runs] == [("dashboard", "R1", ["run_card.html"], True)]
        page = c.get(tt.url + "/view/files/dashboard/R1/run_card.html")
        assert page.status_code == 200 and page.content == CARD and page.headers["content-type"].startswith("text/html")
        csp = page.headers["content-security-policy"]
        assert csp.startswith("sandbox allow-scripts;") and "default-src 'none'" in csp and "allow-same-origin" not in csp
        for name in ("timeline.html", "meta.json", "record.json"):
            assert c.get(tt.url + f"/view/files/dashboard/R1/{name}").status_code == 404, name
        assert c.get(tt.url + "/view/files/dashboard/R2/run_card.html").status_code == 404
    with httpx.Client(trust_env=False, headers={"X-Nocturne-Operator": OPKEY}) as c:
        assert c.post(tt.url + "/api/view/live", json=dict(LINE, ended=True)).json()["shown"] is False
        assert c.delete(base).json() == {"ok": True, "removed": True} and c.delete(base).json()["removed"] is False
    with httpx.Client(trust_env=False) as c:
        assert c.get(tt.url + "/api/view/active").json()["active"] == [] and c.get(tt.url + "/api/view/runs").json()["runs"] == []
        assert c.get(tt.url + "/view/files/dashboard/R1/run_card.html").status_code == 404


def test_the_pages_are_kept_where_the_tracker_was_told_and_its_page_says_what_they_hold(tt, tmp_path):
    with httpx.Client(trust_env=False) as c:                # on loopback the caller is the tracker host itself
        assert c.put(tt.url + "/api/view/runs/s/R1", json=ROW).status_code == 200
        assert c.put(tt.url + "/api/view/runs/s/R1/timeline.html", content=b"<p>t</p>").status_code == 200
        html = c.get(tt.url + "/").text
    assert (tmp_path / "pages" / "s" / "R1" / "timeline.html").read_bytes() == b"<p>t</p>"
    assert "sent by the operator" in html and "tokens per second so far" in html and "Phase:" in html
    assert "show the model, the placement, the host names and the times of the run" in html and "${a.log ?" in html          # no log box for a pushed line
