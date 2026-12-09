"""The registry store: append only, newest valid row, links per path type, two writers.
Run: .venv/bin/python -m pytest tests/tracker/test_registry.py"""
import threading
import time

import pytest

from nocturne.registry.store import Registry


@pytest.fixture()
def reg(tmp_path):
    return Registry(str(tmp_path / "r.sqlite"))


def test_writes_append_and_reads_return_the_newest(reg):
    reg.put_host({"host": "m5", "ram_gb": 24}, source="join")
    reg.put_host({"host": "m5", "ram_gb": 24, "torch": "2.14.1"}, source="agent")
    assert reg.hosts()["m5"]["torch"] == "2.14.1" and reg.hosts()["m5"]["_source"] == "agent"
    hist = reg.history("m5")
    assert len(hist) == 2 and hist[0]["body"]["torch"] == "2.14.1" and "torch" not in hist[1]["body"]
    assert reg.count() == 2


def test_an_invalid_row_is_kept_but_not_read(reg):
    reg.put_profile("m5", "shapeA", "gpu", {"decode_ms": 10.0})
    reg.put_profile("m5", "shapeA", "gpu", {"decode_ms": 99.0}, valid=False, note="torch changed")
    got = reg.get_profiles(["m5"], "shapeA")
    assert got["m5"]["gpu"]["decode_ms"] == 10.0
    assert [h["valid"] for h in reg.history("m5")] == [False, True]


def test_profiles_by_shape_and_mode(reg):
    reg.put_profile("m5", "shape_A", "gpu", {"decode_ms": 10.0})
    reg.put_profile("m5", "shape_A", "cpu", {"decode_ms": 40.0})
    reg.put_profile("m5", "shapeXA", "gpu", {"decode_ms": 1.0})     # "_" in a key is not a wildcard
    reg.put_profile("air", "shape_A", "gpu", {"decode_ms": 20.0})
    got = reg.get_profiles(["m5", "air", "nobody"], "shape_A")
    assert set(got) == {"m5", "air"} and set(got["m5"]) == {"gpu", "cpu"}
    assert reg.get_profiles(["m5"], "shape_A", modes=["cpu"]) == {"m5": {"cpu": got["m5"]["cpu"]}}
    assert reg.get_profiles([], "shape_A") == {}


def test_links_per_path_type(reg):
    reg.put_link("m5", "pc", {"rtt_ms": 30.0, "mb_per_s": 2.0}, path="relay")
    reg.put_link("m5", "pc", {"rtt_ms": 12.0, "mb_per_s": 3.5}, path="mapped")
    reg.put_link("pc", "m5", {"rtt_ms": 12.5, "mb_per_s": 9.0}, path="mapped")
    reg.put_link("m5", "air", {"rtt_ms": 0.4, "mb_per_s": 80.0})
    reg.put_link("m5", "gone", {"rtt_ms": 1.0, "mb_per_s": 1.0})
    by = reg.get_links(["m5", "pc", "air"], by_path=True)
    assert set(by["m5 -> pc"]) == {"relay", "mapped"} and set(by) == {"m5 -> pc", "pc -> m5", "m5 -> air"}
    best = reg.get_links(["m5", "pc", "air"])
    assert best["m5 -> pc"]["path"] == "mapped" and best["m5 -> pc"]["mb_per_s"] == 3.5 and best["m5 -> air"]["path"] == "lan"
    reg.put_link("m5", "pc", {"rtt_ms": 11.0, "mb_per_s": 4.0}, path="mapped")
    assert reg.get_links(["m5", "pc"])["m5 -> pc"]["mb_per_s"] == 4.0
    with pytest.raises(ValueError):
        reg.put_link("m5", "pc", {}, path="carrier pigeon")


def test_host_state_and_age(reg):
    assert reg.host_state("m5") is None
    reg.put_host({"host": "m5"})
    reg.put_profile("m5", "s", "gpu", {"decode_ms": 1.0}, t=time.time() - 40 * 86400)
    reg.put_device_summary("m5", {"bandwidth_gb_s": 60.0})
    st = reg.host_state("m5")
    assert st["device_summary"] and st["profiles"][0]["stale"] == ["older than 30 days"] and st["links"] == []
    assert reg.device_summary("m5")["bandwidth_gb_s"] == 60.0


def test_two_writers_at_once(tmp_path):
    path = str(tmp_path / "r.sqlite")
    Registry(path)

    def write(name):
        r = Registry(path)
        for i in range(60):
            r.put_link(name, "x", {"i": i})

    ts = [threading.Thread(target=write, args=(n,)) for n in ("a", "b", "c")]
    [t.start() for t in ts]
    [t.join() for t in ts]
    r = Registry(path)
    assert r.count() == 180 and all(len(r.history(n)) == 60 for n in ("a", "b", "c"))
    assert r.get_links(["a", "x"])["a -> x"]["i"] == 59
