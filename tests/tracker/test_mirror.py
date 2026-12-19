"""The operator's copy of the tracker's registry (nocturne/registry/mirror.py) against a tracker on loopback.
Run: .venv/bin/python -m pytest tests/tracker/test_mirror.py"""
import time

import pytest

from nocturne.registry import mirror
from nocturne.registry.mirror import Mirror
from nocturne.registry.store import Registry

from ..net.util import free_port
from .util import TrackerThread

LIOR = {"host": "lior", "hostname": "LAPTOP-1", "device": "cuda:0", "observed": "84.0.0.9"}
PROFILE = {"host": "LAPTOP-1", "decode_ms": 21.0, "time": 1000.0}
SHAPE = {"hidden": 8, "intermediate": 8, "n_heads": 1, "n_kv_heads": 1, "head_dim": 8, "vocab": 8, "dtype": "bfloat16", "kinds": [{"layers": [0], "qtypes": None}],
         "head_qtype": None, "embed_qtype": None}


@pytest.fixture()
def tt(tmp_path):
    t = TrackerThread(tmp_path)
    yield t
    t.stop()


@pytest.fixture()
def copy(tt, tmp_path):
    return Mirror(str(tmp_path / "copy.sqlite"), ("127.0.0.1", tt.port), gap_s=0.0)


def test_the_copy_reads_what_the_tracker_holds_and_later_only_the_new_rows(tt, copy):
    there = tt.st.reg
    there.put_host(LIOR, source="agent@84.0.0.9")
    there.put_profile("lior", "shapeA", "default", PROFILE, source="agent@84.0.0.9")
    there.put_link("lior", "air", {"rtt_ms": 30.0, "mb_per_s": 2.0, "time": 1000.0}, path="relay")
    there.put_shape("shapeA", SHAPE, models=["qwen-7b"])
    assert copy.hosts()["lior"]["observed"] == "84.0.0.9" and copy.hosts()["lior"]["_source"] == "agent@84.0.0.9"
    assert copy.host_profiles("lior")[("shapeA", "default")]["decode_ms"] == 21.0
    assert copy.get_links(["lior", "air"], by_path=True)["lior -> air"]["relay"]["rtt_ms"] == 30.0
    assert copy.shapes()["shapeA"]["hidden"] == 8
    n = copy.count()
    assert copy.pull(force=True)["rows"] == 0 and copy.count() == n                      # nothing twice
    assert abs(copy.hosts()["lior"]["_t"] - there.hosts()["lior"]["_t"]) < 1e-6           # the row keeps the tracker's time
    there.put_profile("lior", "shapeB", "default", dict(PROFILE, decode_ms=50.0), source="agent@84.0.0.9")     # an agent posts during a plan
    assert copy.host_profiles("lior")[("shapeB", "default")]["decode_ms"] == 50.0


def test_a_host_with_link_rows_only_is_read_when_the_copy_asks_for_it(tt, copy):
    there = tt.st.reg
    there.put_host(LIOR, source="agent@84.0.0.9")
    there.put_link("m5", "lior", {"rtt_ms": 23.0, "mb_per_s": 4.0, "time": 1000.0}, path="reverse")     # m5 has no inventory at the tracker
    copy.pull(force=True)
    assert copy.get_links(["m5", "lior"], by_path=True) == {}
    copy.ask.add("m5")
    copy.pull(force=True)
    assert copy.get_links(["m5", "lior"], by_path=True)["m5 -> lior"]["reverse"]["rtt_ms"] == 23.0
    there.put_link("m5", "lior", {"rtt_ms": 60.0, "mb_per_s": 1.0, "time": 1001.0}, path="relay")
    fresh = Mirror(copy.path, copy.tracker, gap_s=0.0)                       # a host the copy already holds is asked for again
    fresh.pull(force=True)
    assert sorted(fresh.get_links(["m5", "lior"], by_path=True)["m5 -> lior"]) == ["relay", "reverse"]


def test_a_row_the_tracker_marked_not_valid_is_not_read_from_the_copy(tt, copy):
    tt.st.reg.put_profile("lior", "shapeA", "default", PROFILE)
    tt.st.reg.put_profile("lior", "shapeA", "default", dict(PROFILE, decode_ms=99.0), valid=False, note="contradicts itself")
    assert copy.host_profiles("lior")[("shapeA", "default")]["decode_ms"] == 21.0
    assert [r["valid"] for r in copy.history("lior")] == [False, True]


def test_a_profile_a_summary_and_a_link_written_here_go_to_the_tracker_and_a_probe_stays_here(tt, copy):
    copy.put_profile("m5", "shapeA", "default", {"host": "Ohads-M5", "decode_ms": 9.0, "time": 2000.0}, source="enroll")
    copy.put_device_summary("m5", {"host": "Ohads-M5", "gemm_gflops": 400.0}, source="enroll")
    copy.put_link("m5", "air", {"rtt_ms": 0.4, "mb_per_s": 80.0, "time": 2000.0}, path="lan", source="request")
    copy.put_probe("m5", {"ram": {"available_bytes": 1}}, source="request")
    there = tt.st.reg
    assert there.host_profiles("m5")[("shapeA", "default")]["decode_ms"] == 9.0 and there.device_summary("m5")["gemm_gflops"] == 400.0
    assert there.get_links(["m5", "air"], by_path=True)["m5 -> air"]["lan"]["mb_per_s"] == 80.0
    assert there.probe("m5") is None and copy.probe("m5")["ram"]["available_bytes"] == 1 and copy.not_sent == []


def test_the_trackers_order_of_rows_rules_whatever_their_times_say(tt, copy):
    """Review H7: the tracker picks the newest row of a key by its order of arrival. The copy read the time and kept the older row."""
    copy.ask.add("m5")                                                                    # a host with link rows only
    copy.hosts()                                                                          # the first pull
    tt.st.reg._put("link", "m5", "lior|relay", {"rtt_ms": 30.0, "time": 3.0}, "agent@x", t=3.0)
    tt.st.reg._put("link", "m5", "lior|relay", {"rtt_ms": 25.0, "time": 2.5}, "agent@x", t=2.5)       # arrived later, carries an earlier time
    assert tt.st.reg.get_links(["m5", "lior"], by_path=True)["m5 -> lior"]["relay"]["rtt_ms"] == 25.0
    assert copy.get_links(["m5", "lior"], by_path=True)["m5 -> lior"]["relay"]["rtt_ms"] == 25.0
    copy._put("link", "m5", "lior|relay", {"rtt_ms": 20.0, "time": time.time()}, "request")           # a row of this machine alone, written after the read
    assert copy.get_links(["m5", "lior"], by_path=True)["m5 -> lior"]["relay"]["rtt_ms"] == 20.0


def test_a_tracker_that_is_off_leaves_the_copy_readable_and_says_so(tt, copy, tmp_path):
    tt.st.reg.put_host(LIOR)
    assert "lior" in copy.hosts()
    said = []
    off = Mirror(copy.path, ("127.0.0.1", tt.port), gap_s=0.0, log=lambda *x: said.append(" ".join(map(str, x))))
    off.tracker = ("127.0.0.1", free_port())
    assert "lior" in off.hosts() and off.last_error and "was not read" in said[0] and "s ago serves" in said[0]
    assert len(said) == 1 and "lior" in off.hosts() and len(said) == 1                    # no second try for BACKOFF_S


def test_one_file_per_tracker_and_never_a_registry_of_its_own(tt, copy, tmp_path):
    with pytest.raises(RuntimeError, match="another tracker"):
        Mirror(copy.path, ("127.0.0.1", tt.port + 1))
    own = Registry(str(tmp_path / "own.sqlite"))
    own.put_host({"host": "m5"})
    with pytest.raises(RuntimeError, match="a registry of its own"):
        Mirror(own.path, ("127.0.0.1", tt.port))
    assert mirror.is_copy(copy.path) and not mirror.is_copy(own.path) and not mirror.is_copy(str(tmp_path / "none.sqlite"))


def test_open_registry_is_the_local_file_on_the_tracker_host_and_the_copy_on_another_machine(tt, copy, tmp_path, monkeypatch):
    here = ("127.0.0.1", tt.port)
    plain = str(tmp_path / "plain.sqlite")
    assert type(mirror.open_registry(plain)) is Registry
    assert type(mirror.open_registry(plain, here)) is Registry                             # the tracker writes that same file
    assert type(mirror.open_registry(copy.path, here)) is Mirror                           # a file that is a copy stays one
    monkeypatch.setattr(mirror, "tracker_is_here", lambda addr: False)                 # the operator sits on another machine (ADR-011)
    monkeypatch.setattr(mirror, "copy_path", lambda tracker: str(tmp_path / f"of_{mirror.tag(tracker)}.sqlite"))
    said = []
    got = mirror.open_registry(None, here, log=lambda *x: said.append(" ".join(map(str, x))))
    assert type(got) is Mirror and mirror.tag(here) in got.path and "127.0.0.1" not in got.path and "through the copy" in said[0]
    assert type(mirror.open_registry(str(tmp_path / "new.sqlite"), here)) is Mirror
    assert type(mirror.open_registry(plain, here)) is Registry                             # a registry of its own is never turned into a copy


def test_a_run_writes_its_observation_to_the_copy_only_when_this_machine_holds_one(tt, copy, tmp_path, monkeypatch):
    at = f"127.0.0.1:{tt.port}"
    assert mirror.observation_path("given.sqlite", at) == "given.sqlite" and mirror.observation_path(None, None) is None
    assert mirror.observation_path(None, at) is None                                       # the tracker is here: the local registry
    monkeypatch.setattr(mirror, "tracker_is_here", lambda addr: False)
    monkeypatch.setattr(mirror, "copy_path", lambda tracker: str(tmp_path / "none.sqlite"))
    assert mirror.observation_path(None, at) is None                                       # no copy yet: a run does not create one
    monkeypatch.setattr(mirror, "copy_path", lambda tracker: copy.path)
    assert mirror.observation_path(None, at) == copy.path


def test_upload_sends_the_records_of_the_operators_host_once(tt, copy, tmp_path):
    local = Registry(str(tmp_path / "local.sqlite"))
    local.put_host({"host": "m5", "hostname": "Ohads-M5", "device": "mps"}, source="join")
    for i, k in enumerate(("shapeA", "shapeB", "shapeC")):
        local.put_profile("m5", k, "default", {"host": "Ohads-M5", "decode_ms": 9.0 + i, "time": 2000.0 + i}, source="enroll")
    local.put_device_summary("m5", {"host": "Ohads-M5", "gemm_gflops": 400.0, "time": 2000.0}, source="enroll")
    said = []
    res = mirror.upload(local, copy, ["m5"], log=said.append)
    assert res["hosts"]["m5"] == {"profiles": 3, "summary": True, "inventory": True, "kept": 0, "not_sent": 0} and res["not_sent"] == []
    there = tt.st.reg
    assert sorted(k for k, _ in there.host_profiles("m5")) == ["shapeA", "shapeB", "shapeC"] and there.device_summary("m5")["gemm_gflops"] == 400.0
    assert "m5" not in there.hosts() and copy.hosts()["m5"]["device"] == "mps"           # the tracker takes an inventory from an agent only
    again = mirror.upload(local, copy, ["m5"], log=said.append)
    assert again["hosts"]["m5"] == {"profiles": 0, "summary": False, "inventory": False, "kept": 3, "not_sent": 0}
    assert len(there.history("m5")) == 4
    local.put_profile("m5", "shapeA", "default", {"host": "Ohads-M5", "decode_ms": 8.0, "time": time.time()}, source="enroll")
    assert mirror.upload(local, copy, ["m5"], log=said.append)["hosts"]["m5"]["profiles"] == 1 and there.host_profiles("m5")[("shapeA", "default")]["decode_ms"] == 8.0


def test_the_mirror_command_reads_the_tracker_and_uploads_once(tt, tmp_path, capsys):
    from nocturne.registry.__main__ import main
    tt.st.reg.put_host(LIOR, source="agent@84.0.0.9")
    local = Registry(str(tmp_path / "local.sqlite"))
    local.put_host({"host": "m5", "hostname": "Ohads-M5", "device": "mps"}, source="join")
    local.put_profile("m5", "shapeA", "default", {"host": "Ohads-M5", "decode_ms": 9.0, "time": 2000.0}, source="enroll")
    at, copy = f"127.0.0.1:{tt.port}", str(tmp_path / "copy.sqlite")
    assert main(["--registry", copy, "mirror", "--tracker", at]) == 0
    out = capsys.readouterr().out
    assert "1 new rows" in out and "rows of lior" in out and "84.0.0.9" not in out
    assert main(["--registry", copy, "mirror", "--tracker", at, "--upload", "m5", "--from", local.path]) == 0
    assert "m5: 1 profiles sent, 0 already at the tracker, the inventory to the copy" in capsys.readouterr().out
    assert tt.st.reg.host_profiles("m5")[("shapeA", "default")]["decode_ms"] == 9.0
    assert main(["--registry", copy, "mirror", "--tracker", at, "--upload", "m5", "--from", local.path]) == 0
    assert "m5: 0 profiles sent, 1 already at the tracker" in capsys.readouterr().out
    assert main(["--registry", copy, "mirror", "--tracker", f"127.0.0.1:{free_port()}"]) != 0      # another tracker: not this file


# ---- review of part 7, H7 and H8: against a stand-in tracker over a registry file ---------------------------------------------
class Far:
    """The routes of a tracker the copy uses, over a registry file. paging False: a tracker with older code, which gives
    the newest 500 rows of a host and knows no page before them, and names no generation. refuse: it takes no write."""
    def __init__(self, reg, paging=True, refuse=None):
        self.reg, self.paging, self.refuse, self.posts = reg, paging, refuse, 0
        self.states, self.sent, self.refuse_paths = 0, [], ()       # reads of the state, the bodies posted, the routes that take no write

    def call(self, method, path, params=None, json=None, **kw):
        from nocturne.net.client import TrackerError
        if method == "GET" and path == "/api/registry/state":
            self.states += 1
            return dict({"hosts": [{"host": h} for h in self.reg.names()]}, **({"generation": self.reg.generation()} if self.paging else {}))
        if method == "GET" and path.startswith("/api/registry/history/"):
            return {"rows": self.reg.history(path.rsplit("/", 1)[1], min(params["limit"], 500), params.get("before") if self.paging else None)}
        assert method == "POST", (method, path)
        self.posts += 1
        if self.refuse or path in self.refuse_paths:
            raise TrackerError(f"POST {path}: {self.refuse or '500 this route fails'}")
        self.sent.append((path, json))
        b, src = json, "agent@192.168.1.2"
        if path.endswith("/profile"):
            return {"ok": True, "id": self.reg.put_profile(b["host"], b["shape_key"], b["mode"], b["profile"], source=src)}
        if path.endswith("/device"):
            return {"ok": True, "id": self.reg.put_device_summary(b["host"], b["summary"], source=src)}
        return {"ok": True, "id": self.reg.put_link(b["a"], b["b"], b["link"], path=b["path"], source=src)}


def far_copy(tmp_path, name="copy", **kw):
    said = []
    far = kw.pop("far", None) or Far(Registry(str(tmp_path / "tracker.sqlite")), **kw)
    return far, Mirror(str(tmp_path / f"{name}.sqlite"), ("127.0.0.1", 50080), client=far, gap_s=0.0, log=lambda *x: said.append(" ".join(map(str, x)))), said


@pytest.mark.parametrize("generation", [True, False])
def test_h7_another_registry_at_the_same_address_replaces_what_the_copy_read(tmp_path, generation):
    far, copy, said = far_copy(tmp_path, paging=generation)
    far.reg._put("profile", "lior", "shapeA|default", dict(PROFILE, decode_ms=21.0), "agent@x", t=1000.0)
    assert copy.host_profiles("lior")[("shapeA", "default")]["decode_ms"] == 21.0
    far.reg = Registry(str(tmp_path / "tracker_new.sqlite"))                                # the tracker's file was replaced
    far.reg._put("profile", "lior", "shapeA|default", dict(PROFILE, decode_ms=99.0), "agent@x", t=1000.0)     # the same host, key, time and source
    got = copy.pull(force=True)
    assert got["error"] is None and got["reset"] and got["rows"] == 1
    assert copy.host_profiles("lior")[("shapeA", "default")]["decode_ms"] == 99.0 and len(copy.history("lior")) == 1
    assert any("holds another registry than the copy was read from" in s for s in said)
    assert not copy.pull(force=True)["reset"] and len(copy.history("lior")) == 1            # read once, then as before


def test_h7_a_registry_with_fewer_rows_than_the_copy_read_is_another_registry(tmp_path):
    far, copy, _ = far_copy(tmp_path, paging=False)
    for i in range(3):
        far.reg._put("link", "m5", "lior|relay", {"rtt_ms": 30.0 + i, "time": 1.0 + i}, "agent@x", t=1.0 + i)
    copy._put("probe", "m5", "", {"ram": {"available_bytes": 5}}, "request")              # a row of this machine alone
    assert copy.get_links(["m5", "lior"], by_path=True)["m5 -> lior"]["relay"]["rtt_ms"] == 32.0
    far.reg = Registry(str(tmp_path / "tracker_new.sqlite"))
    far.reg._put("link", "m5", "lior|relay", {"rtt_ms": 7.0, "time": 9.0}, "agent@x", t=9.0)
    assert copy.get_links(["m5", "lior"], by_path=True)["m5 -> lior"]["relay"]["rtt_ms"] == 7.0
    assert [r["kind"] for r in copy.history("m5")] == ["link", "probe"]                     # what this machine wrote alone stays


def test_h7_a_registry_that_holds_no_row_of_a_host_the_copy_read_is_another_registry(tmp_path):
    far, copy, _ = far_copy(tmp_path, paging=False)                                         # a tracker that names no generation
    far.reg._put("profile", "lior", "shapeA|default", dict(PROFILE, decode_ms=21.0), "agent@x", t=1000.0)
    assert copy.host_profiles("lior")[("shapeA", "default")]["decode_ms"] == 21.0
    far.reg = Registry(str(tmp_path / "tracker_new.sqlite"))                                # replaced by a file that never heard of lior
    far.reg._put("profile", "air", "shapeA|default", dict(PROFILE, decode_ms=5.0), "agent@x", t=1000.0)
    got = copy.pull(force=True)
    assert got["error"] is None and got["reset"] == "the last row read of lior is no longer there"
    assert copy.host_profiles("lior") == {} and copy.host_profiles("air")[("shapeA", "default")]["decode_ms"] == 5.0


def test_h7_a_copy_made_by_the_code_before_the_review_is_read_again_and_the_trackers_rows_win(tmp_path):
    before = Registry(str(tmp_path / "copy.sqlite"))                                        # the older copy: rows and no note of where they came from
    before._put("profile", "lior", "shapeA|default", dict(PROFILE, decode_ms=50.0), "agent@x", t=3000.0)      # a later time than the tracker's newest
    db = before._db()
    with db:
        db.execute("INSERT INTO meta VALUES ('mirror_of', ?)", (mirror.tag(("127.0.0.1", 50080)),))
    db.close()
    far, copy, _ = far_copy(tmp_path)
    far.reg._put("profile", "lior", "shapeA|default", dict(PROFILE, decode_ms=50.0), "agent@x", t=3000.0)
    far.reg._put("profile", "lior", "shapeA|default", dict(PROFILE, decode_ms=21.0), "agent@x", t=1000.0)     # the tracker's newest row, by its order
    assert copy.host_profiles("lior")[("shapeA", "default")]["decode_ms"] == 21.0 and len(copy.history("lior")) == 3


def test_h7_a_long_history_is_read_in_pages_and_a_hole_stays_said_until_it_is_repaired(tmp_path):
    far, copy, said = far_copy(tmp_path)
    far.reg.put_host(LIOR)                                                                  # one inventory, then more link rows than one page
    for i in range(mirror.FIRST + 20):
        far.reg._put("link", "lior", "m5|relay", {"rtt_ms": float(i), "time": float(i)}, "agent@x", t=float(i))
    got = copy.pull(force=True)
    assert got["cut"] == [] and got["rows"] == mirror.FIRST + 21 and "lior" in copy.hosts() and copy.incomplete() == []
    assert copy.get_links(["lior", "m5"], by_path=True)["lior -> m5"]["relay"]["rtt_ms"] == mirror.FIRST + 19

    old, copy2, said2 = far_copy(tmp_path, "copy2", far=Far(far.reg, paging=False))         # the same registry behind a tracker with older code
    got = copy2.pull(force=True)
    assert got["cut"] == ["lior"] and got["rows"] == mirror.FIRST and "lior" not in Registry.hosts(copy2) and copy2.incomplete() == ["lior"]
    assert any("the copy does not hold the whole history" in s for s in said2)
    far.reg._put("link", "lior", "m5|relay", {"rtt_ms": 5000.0, "time": 5000.0}, "agent@x", t=5000.0)
    assert copy2.pull(force=True)["cut"] == ["lior"] and copy2.incomplete() == ["lior"]     # a later read that is whole by itself does not hide the hole
    old.paging = True                                                                        # the tracker runs the new code
    got = copy2.pull(force=True)
    assert got["cut"] == [] and copy2.incomplete() == [] and "lior" in copy2.hosts()
    assert copy2.get_links(["lior", "m5"], by_path=True)["lior -> m5"]["relay"]["rtt_ms"] == 5000.0
    assert len(copy2.history("lior", 5000)) == mirror.FIRST + 22                            # each row of the tracker once


def test_h8_a_record_the_tracker_did_not_take_is_not_counted_as_sent_and_is_sent_again(tmp_path):
    far, copy, said = far_copy(tmp_path, refuse="403 this machine is not the operator")
    local = Registry(str(tmp_path / "local.sqlite"))
    local.put_host({"host": "m5", "hostname": "Ohads-M5", "device": "mps"}, source="join")
    local.put_profile("m5", "shapeA", "default", {"host": "Ohads-M5", "decode_ms": 9.0, "time": 2000.0}, source="enroll")
    local.put_device_summary("m5", {"host": "Ohads-M5", "gemm_gflops": 400.0, "time": 2000.0}, source="enroll")
    res = mirror.upload(local, copy, ["m5"], log=said.append)
    assert res["hosts"]["m5"] == {"profiles": 0, "summary": False, "inventory": True, "kept": 0, "not_sent": 2}
    assert [x["what"] for x in res["not_sent"]] == ["the profile of m5 for shapeA (default)", "the device summary of m5"] and "403" in res["not_sent"][0]["why"]
    assert far.reg.host_profiles("m5") == {} and far.posts == 2 and any("2 not taken by the tracker" in s for s in said)
    rows = copy.count()
    res = mirror.upload(local, copy, ["m5"], log=said.append)                              # the second try: asked again, not written again
    assert res["hosts"]["m5"]["not_sent"] == 2 and res["hosts"]["m5"]["profiles"] == 0 and copy.count() == rows and far.posts == 4
    assert copy.host_profiles("m5")[("shapeA", "default")]["decode_ms"] == 9.0             # this machine still plans with its own record
    far.refuse = None
    res = mirror.upload(local, copy, ["m5"], log=said.append)
    assert res["sent_again"] == 2 and res["not_sent"] == [] and res["hosts"]["m5"] == {"profiles": 0, "summary": False, "inventory": False, "kept": 1, "not_sent": 0}
    assert far.reg.host_profiles("m5")[("shapeA", "default")]["decode_ms"] == 9.0 and far.reg.device_summary("m5")["gemm_gflops"] == 400.0
    _, second, _ = far_copy(tmp_path, "second", far=far)                                    # another operator's empty copy gets the record
    assert second.host_profiles("m5")[("shapeA", "default")]["decode_ms"] == 9.0
    assert mirror.upload(local, copy, ["m5"], log=said.append)["hosts"]["m5"]["kept"] == 1 and far.posts == 6     # nothing is sent a second time


def test_h8_a_row_the_tracker_has_not_taken_is_the_newest_here_until_it_takes_it(tmp_path):
    far, copy, _ = far_copy(tmp_path, refuse="503 busy")
    copy.put_link("m5", "lior", {"rtt_ms": 20.0, "mb_per_s": 3.0, "time": time.time()}, path="relay", source="request")
    far.reg._put("link", "m5", "lior|relay", {"rtt_ms": 77.0, "time": 5.0}, "agent@x")     # another writer's row reaches the tracker meanwhile
    assert copy.get_links(["m5", "lior"], by_path=True)["m5 -> lior"]["relay"]["rtt_ms"] == 20.0 and len(copy.not_sent) == 1
    again = Mirror(copy.path, ("127.0.0.1", 50080), client=far, gap_s=0.0)                 # the list of what waits is in the file, not in the process
    assert [x["why"] for x in again.not_sent] == ["not sent yet"]
    far.refuse = None
    assert again.pull(force=True)["sent_again"] == 1 and again.not_sent == []
    assert far.reg.get_links(["m5", "lior"], by_path=True)["m5 -> lior"]["relay"]["rtt_ms"] == 20.0          # now the newest for everyone
    assert again.get_links(["m5", "lior"], by_path=True)["m5 -> lior"]["relay"]["rtt_ms"] == 20.0


def test_the_copy_is_a_file_for_its_owner_alone(tmp_path):
    import os
    import stat
    _, copy, _ = far_copy(tmp_path)
    assert stat.S_IMODE(os.stat(copy.path).st_mode) == 0o600


# ---- what the mutation check of part 7 left alive (experiments/session14_trust/VERIFY_DASHBOARD.md) ------------------------
def test_reads_inside_the_gap_ask_the_tracker_once(tmp_path):
    far, t = Far(Registry(str(tmp_path / "tracker.sqlite"))), [100.0]
    far.reg.put_host(LIOR)
    copy = Mirror(str(tmp_path / "copy.sqlite"), ("127.0.0.1", 50080), client=far, gap_s=2.0, clock=lambda: t[0])
    assert "lior" in copy.hosts() and "lior" in copy.hosts() and copy.host_profiles("lior") == {} and far.states == 1
    t[0] += 2.5
    copy.hosts()
    assert far.states == 2


def test_what_goes_to_the_tracker_is_valid_and_carries_no_field_of_the_registry(tmp_path):
    far, copy, _ = far_copy(tmp_path)
    against_itself = {"host": "Ohads-M5", "kinds": [{"decode_ms": 20.0, "raw_ms": {"decode_1": 160.0, "decode_3": 200.0}}], "time": 2000.0}
    copy.put_profile("m5", "shapeA", "default", against_itself, source="enroll")
    assert far.posts == 0 and copy.not_sent == [] and copy.host_profiles("m5") == {}       # written not valid here, and it stays here
    copy.put_link("m5", "lior", {"rtt_ms": 3.0, "mb_per_s": 9.0, "time": 2000.0, "_source": "agent@84.0.0.9", "_t": 5.0}, path="relay", source="request")
    path, body = far.sent[-1]
    assert path == "/api/registry/link" and body["link"] == {"rtt_ms": 3.0, "mb_per_s": 9.0, "time": 2000.0} and "84.0.0.9" not in str(body)


def test_a_tracker_on_this_machine_is_its_own_file_for_a_plan_and_for_an_observation(tmp_path, monkeypatch):
    from nocturne.registry import store
    monkeypatch.setattr(store, "DEFAULT_PATH", str(tmp_path / "registry.sqlite"))
    reg = mirror.open_registry(None, ("127.0.0.1", 50080))
    assert type(reg) is Registry and reg.path == str(tmp_path / "registry.sqlite") and not mirror.is_copy(reg.path)
    _, copy, _ = far_copy(tmp_path)                                  # a copy this machine holds of some tracker
    monkeypatch.setattr(mirror, "copy_path", lambda tracker: copy.path)
    assert mirror.observation_path(None, "127.0.0.1:50080") is None  # the tracker is here: the observation goes to the local registry
    assert mirror.observation_path(None, "203.0.113.7:50080") == copy.path


def test_upload_reads_the_tracker_before_it_decides_what_to_send(tmp_path):
    far, copy, said = far_copy(tmp_path)
    far.reg.put_profile("m5", "shapeA", "default", {"host": "Ohads-M5", "decode_ms": 8.0, "time": 3000.0}, source="agent@x")     # another writer was here first
    local = Registry(str(tmp_path / "local.sqlite"))
    local.put_profile("m5", "shapeA", "default", {"host": "Ohads-M5", "decode_ms": 9.0, "time": 2000.0}, source="enroll")
    res = mirror.upload(local, copy, ["m5"], log=said.append)        # the copy was never read before this call
    assert res["hosts"]["m5"]["kept"] == 1 and res["hosts"]["m5"]["profiles"] == 0 and far.posts == 0


def test_a_row_that_fails_again_does_not_hold_the_rows_after_it(tmp_path):
    far, copy, _ = far_copy(tmp_path, refuse="503 busy")
    copy.put_profile("m5", "shapeA", "default", {"host": "Ohads-M5", "decode_ms": 9.0, "time": 2000.0}, source="enroll")
    copy.put_device_summary("m5", {"host": "Ohads-M5", "gemm_gflops": 400.0, "time": 2000.0}, source="enroll")
    assert len(copy.not_sent) == 2
    far.refuse, far.refuse_paths = None, ("/api/registry/profile",)
    got = copy.pull(force=True)
    assert got["sent_again"] == 1 and [x["what"] for x in got["not_sent"]] == ["the profile of m5 for shapeA (default)"]
    assert far.reg.device_summary("m5")["gemm_gflops"] == 400.0


def test_h7_another_registry_that_ends_in_the_same_row_is_seen_by_its_generation(tmp_path):
    far, copy, said = far_copy(tmp_path)
    far.reg._put("profile", "lior", "shapeA|default", dict(PROFILE, decode_ms=21.0), "agent@x", t=1000.0)
    far.reg._put("link", "lior", "m5|relay", {"rtt_ms": 30.0, "time": 2.0}, "agent@x", t=2.0)
    assert copy.host_profiles("lior")[("shapeA", "default")]["decode_ms"] == 21.0
    far.reg = Registry(str(tmp_path / "tracker_new.sqlite"))        # another file: an older row differs, the last row is the same
    far.reg._put("profile", "lior", "shapeA|default", dict(PROFILE, decode_ms=99.0), "agent@x", t=1000.0)
    far.reg._put("link", "lior", "m5|relay", {"rtt_ms": 30.0, "time": 2.0}, "agent@x", t=2.0)
    got = copy.pull(force=True)
    assert got["reset"] == "the tracker names another registry" and copy.host_profiles("lior")[("shapeA", "default")]["decode_ms"] == 99.0
    assert len(copy.history("lior")) == 2
