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


def test_an_older_row_of_the_tracker_does_not_hide_a_newer_one_written_here(tt, copy):
    copy.hosts()                                                                          # the first pull
    copy._put("link", "m5", "lior|relay", {"rtt_ms": 20.0, "time": time.time()}, "request")
    tt.st.reg._put("link", "m5", "lior|relay", {"rtt_ms": 77.0, "time": time.time() - 500}, "agent@x", t=time.time() - 500)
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
    assert res["hosts"]["m5"] == {"profiles": 3, "summary": True, "inventory": True, "kept": 0} and res["not_sent"] == []
    there = tt.st.reg
    assert sorted(k for k, _ in there.host_profiles("m5")) == ["shapeA", "shapeB", "shapeC"] and there.device_summary("m5")["gemm_gflops"] == 400.0
    assert "m5" not in there.hosts() and copy.hosts()["m5"]["device"] == "mps"           # the tracker takes an inventory from an agent only
    again = mirror.upload(local, copy, ["m5"], log=said.append)
    assert again["hosts"]["m5"] == {"profiles": 0, "summary": False, "inventory": False, "kept": 3}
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
