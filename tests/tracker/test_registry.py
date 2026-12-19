"""The registry store: append only, newest valid row, links per path type, two writers.
Run: .venv/bin/python -m pytest tests/tracker/test_registry.py"""
import os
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


# ---- session 14 part 1: the catalog, what a host owes, observations, the import of the old caches --------------------------
import json

from nocturne.registry import catalog, enroll
from nocturne.registry.__main__ import badge, main, state_rows, state_text

NOW = time.time()
COMP = "c" * 64


def a_shape(hidden=1536, inter=8960, heads=12, kv=2, q=None):
    return {"arch": "qwen2", "hidden": hidden, "intermediate": inter, "n_heads": heads, "n_kv_heads": kv, "head_dim": hidden // heads,
            "vocab": 1000, "dtype": "bfloat16", "head_qtype": None, "embed_qtype": None,
            "kinds": [{"layers": [0, 1], "qtypes": ({r: q for r in ("q", "k", "v", "o", "gate", "up", "down")} if q else None)}]}


def a_profile(**more):
    return dict({"kinds": [{"layers": [0, 1], "qtypes": None, "decode_ms": 1.0, "prefill_ms": 0.01}], "head_ms": 1.0, "embed_ms": 0.1,
                 "step_ms": 0.3, "contention": 1.0, "time": NOW - 60, "compute_sha256": COMP, "torch": "2.14.1", "device": "mps"}, **more)


def test_a_shape_is_written_once_and_again_only_when_it_changes(reg):
    first = reg.put_shape("A", a_shape(), models=["m1"])
    assert reg.put_shape("A", a_shape(), models=["m1"]) == first and reg.count() == 1
    assert reg.put_shape("A", a_shape(), models=["m2"]) != first and reg.shapes(raw=True)["A"]["models"] == ["m1", "m2"]
    assert reg.shapes() == {"A": a_shape()} and reg.hosts() == {} and reg.names() == []       # the catalog is not a host


def test_what_a_host_owes_follows_the_catalog_and_the_stale_rules(reg):
    reg.put_shape("A", a_shape())
    reg.put_shape("B", a_shape(3584, 18944, 28, 4))
    reg.put_host({"host": "m5", "device": "mps", "backend": "metal", "ram_gb": 24, "torch": "2.14.1"})
    w = reg.wanted("m5", COMP)
    assert [(i["shape_key"], i["mode"]) for i in w["items"]] == [("A", "default"), ("B", "default")] and w["summary"] and w["device"] == "mps"
    reg.put_profile("m5", "A", "default", a_profile())
    reg.put_device_summary("m5", {"types": {}, "time": NOW - 60, "compute_sha256": COMP, "torch": "2.14.1", "device": "mps"})
    w = reg.wanted("m5", COMP)
    assert [i["shape_key"] for i in w["items"]] == ["B"] and not w["summary"]
    assert [i["shape_key"] for i in reg.wanted("m5", "d" * 64)["items"]] == ["A", "B"] and reg.wanted("m5", "d" * 64)["summary"]   # the compute code changed
    reg.put_host({"host": "m5", "device": "mps", "backend": "metal", "ram_gb": 24, "torch": "2.15.0"})
    assert [i["shape_key"] for i in reg.wanted("m5", COMP)["items"]] == ["A", "B"]                                                 # torch changed
    assert [i["shape_key"] for i in reg.wanted("m5", COMP, only={"B"})["items"]] == ["B"]


def test_a_cpu_host_owes_every_mode_and_a_small_host_skips_what_does_not_fit(reg):
    reg.put_shape("A", a_shape(q="Q4_K"))
    reg.put_shape("BIG", a_shape(5120, 27648, 40, 8))
    reg.put_host({"host": "surface", "device": "cpu", "backend": "cpu", "ram_gb": 3})
    w = reg.wanted("surface", COMP)
    assert [(i["shape_key"], i["mode"]) for i in w["items"]] == [("A", "default"), ("A", "float32+chunked"), ("A", "bfloat16+dense"), ("A", "float32+dense")]
    assert {s["shape_key"] for s in w["skipped"]} == {"BIG"} and all("budget" in s["why"] for s in w["skipped"])


def test_host_state_and_its_text_say_cold_fresh_stale_and_missing(reg):
    reg.put_shape("A", a_shape())
    reg.put_host({"host": "m5", "os": "Darwin", "device": "mps", "backend": "metal", "ram_gb": 24, "torch": "2.14.1", "hardware": "Apple M5", "power": "ac"})
    rows = state_rows(reg, now=NOW, compute_sha256=COMP)
    assert rows[0]["state"] == "cold" and rows[0]["owed"] == 1 and rows[0]["owed_summary"]              # joined: no benchmark record
    assert badge(rows[0])["text"] == "Joined" and badge(rows[0])["cls"] == "good"
    cold = "\n".join(state_text(rows))
    assert "m5: joined, no benchmark; Darwin, mps (Apple M5), RAM 24 GB, torch 2.14.1, power ac" in cold and "measures a shape at the first request" in cold
    assert "owed" not in cold and "device summary" not in cold and "memory at join" not in cold
    reg.put_probe("m5", {"ram": {"total_bytes": 24_000_000_000, "available_bytes": 9_500_000_000}, "time": NOW - 120}, t=NOW - 120)
    assert "  memory at join: 9.5 of 24.0 GB free, 2 minutes old" in state_text(state_rows(reg, now=NOW, compute_sha256=COMP))
    reg.put_profile("m5", "A", "default", a_profile())
    reg.put_link("m5", "air", {"rtt_ms": 4.0, "mb_per_s": 30.0, "time": NOW - 7 * 3600}, path="lan")
    row = state_rows(reg, now=NOW, compute_sha256=COMP)[0]
    assert row["state"] == "fresh" and row["profiles"][0]["state"] == "fresh" and row["links"][0]["state"] == "stale"
    text = "\n".join(state_text([row]))
    assert "m5: fresh; Darwin, mps (Apple M5), RAM 24 GB, torch 2.14.1, power ac" in text and "device summary: missing" in text and "link to air on lan: stale, 7 hours old" in text
    reg.put_profile("m5", "A", "default", a_profile(compute_sha256="old"))
    assert state_rows(reg, now=NOW, compute_sha256=COMP)[0]["state"] == "stale"
    assert state_rows(reg, ["nobody"], NOW, COMP) == [{"host": "nobody", "state": "missing", "profiles": [], "links": [], "owed": 0}]


def test_a_host_with_records_and_no_inventory_is_listed_as_not_enrolled(reg):
    reg.put_profile("gtx", "A", "default", a_profile())
    assert reg.names() == ["gtx"] and reg.host_state("gtx")["inventory"] == {}
    assert "gtx: fresh; no inventory (not enrolled)" in state_text(state_rows(reg, now=NOW, compute_sha256=COMP))[0]


def test_observations_are_kept_per_run_and_are_not_profiles(reg):
    reg.put_observation("m5", "A", "run1", {"ms_per_layer": 5.0})
    reg.put_observation("m5", "A", "run2", {"ms_per_layer": 6.0})
    reg.put_observation("m5", "B", "run3", {"ms_per_layer": 9.0})
    assert sorted(o["ms_per_layer"] for o in reg.observations("m5", "A")) == [5.0, 6.0] and len(reg.observations("m5")) == 3
    assert reg.host_profiles("m5") == {} and reg.get_profiles(["m5"], "A") == {}


def old_cache(tmp_path, fresh: bool):
    """A profile cache and a phase folder as sessions 12 and 13 left them."""
    shape = a_shape()
    key = catalog.shape_key(shape)
    prof = a_profile(shape_key=key, time=NOW - 3600)
    if not fresh:
        prof.pop("compute_sha256")
    cache = tmp_path / "profile" / "m5"
    cache.mkdir(parents=True)
    (cache / f"{key}.json").write_text(json.dumps(prof))
    (cache / "broken.json").write_text("{")
    phase = tmp_path / "repo" / "experiments" / "session12_planner" / "phase_a"
    phase.mkdir(parents=True)
    (phase / "profile_x_r1.json").write_text(json.dumps({"shape": shape, "model": "qwen-x", "hosts": {
        "air": dict(prof, time=NOW - 7200), "gtx": {"kinds": [], "time": NOW}}}))
    (phase / "links_median.json").write_text(json.dumps({"links": {"m5 -> air": {"rtt_ms": 4.0, "mb_per_s": 30.0}}}))
    os.utime(phase / "links_median.json", (NOW - 3600, NOW - 3600))       # the time of a link is the time of its file
    return str(tmp_path / "profile"), tmp_path / "repo", key


def test_the_import_keeps_what_passes_the_rules_and_says_why_for_the_rest(reg, tmp_path, monkeypatch):
    monkeypatch.setattr(enroll, "compute_hash", lambda: COMP)
    cache, root, key = old_cache(tmp_path, fresh=True)
    log = []
    res = enroll.import_cache(reg, cache, root, log=log.append, now=NOW)
    assert [(r["host"], r["shape_key"], r["mode"]) for r in res["kept"]] == [("air", key, "default"), ("m5", key, "default")]
    assert res["stale"] == [] and [s["why"] for s in res["skipped"]] == ["not a complete profile"] and res["links"] == 1
    assert reg.shapes(raw=True)[key]["models"] == ["qwen-x"]
    assert reg.host_profiles("m5")[(key, "default")]["_source"].startswith("import:~/.nocturne/profile/m5/")
    assert reg.host_profiles("air")[(key, "default")]["_source"] == "import:experiments/session12_planner/phase_a/profile_x_r1.json"
    again = enroll.import_cache(reg, cache, root, log=log.append, now=NOW)       # once: a second import adds nothing
    assert not again["kept"] and {s["why"] for s in again["skipped"]} == {"not a complete profile", "already in the registry"} and again["links"] == 0


def test_a_stale_import_is_a_row_no_read_returns_unless_asked_to_keep_it(reg, tmp_path, monkeypatch):
    monkeypatch.setattr(enroll, "compute_hash", lambda: COMP)
    cache, root, key = old_cache(tmp_path, fresh=False)
    log = []
    res = enroll.import_cache(reg, cache, root, log=log.append, now=NOW)
    assert not res["kept"] and len(res["stale"]) == 2 and "not kept" in log[0] and "no compute code hash" in log[0]
    row = [h for h in reg.history("m5") if h["kind"] == "profile"][0]
    assert reg.host_profiles("m5") == {} and row["valid"] is False and "compute code" in row["note"]
    other = Registry(str(tmp_path / "keep.sqlite"))
    res = enroll.import_cache(other, cache, root, keep_stale=True, log=log.append, now=NOW)
    assert len(res["stale"]) == 2 and (key, "default") in other.host_profiles("m5")
    assert state_rows(other, ["m5"], NOW, COMP)[0]["profiles"][0]["state"] == "stale"


# ---- enroll with stand-in hosts ---------------------------------------------------------------------------------------------
LAN = {"peers": {"m5": {"host": "x", "ssh": None, "bind": "127.0.0.1"}, "air": {"host": "a", "ssh": "air", "bind": "10.0.0.3"},
                 "gtx": {"host": "g", "ssh": "gtx", "bind": "10.0.0.2"}, "m5b": {"host": "x", "ssh": None, "bind": "127.0.0.1"}}}


def a_host(log):
    """What a host answers to the three commands of the fixed test."""
    def run(peer, module, args, mark, timeout):
        log.append((peer["name"], module.rsplit(".", 1)[1], args[0]))
        if args[0] == "inventory":
            return {"device": "mps", "backend": "metal", "ram_gb": 24, "torch": "2.14.1", "hardware": "Apple M5", "power": "ac"}
        if args[0] == "summary":
            return {"types": {"BF16": {"ns_per_weight": 0.02, "layer_ms": 0.0}}, "time": time.time(), "compute_sha256": COMP, "torch": "2.14.1", "device": "mps"}
        if '"hidden": 3584' in args[2] and "fail" in peer:
            raise RuntimeError("out of memory")
        return a_profile(time=time.time())
    return run


def test_enroll_of_a_lan_host_writes_inventory_summary_and_every_owed_profile_cheapest_first(reg, monkeypatch):
    monkeypatch.setattr(enroll, "compute_hash", lambda: COMP)
    reg.put_shape("BIG", a_shape(3584, 18944, 28, 4))
    reg.put_shape("SMALL", a_shape())
    calls, said = [], []
    res = enroll.enroll_shell(reg, "air", LAN["peers"]["air"], said.append, run=a_host(calls))
    assert [c[2] for c in calls] == ["inventory", "summary", "bench", "bench"] and all(c[0] == "air" for c in calls)
    assert [p["shape_key"] for p in res["profiles"]] == ["SMALL", "BIG"] and all(p["ok"] for p in res["profiles"]) and res["left"] == []
    assert reg.hosts()["air"]["hardware"] == "Apple M5" and reg.hosts()["air"]["_source"] == "enroll" and reg.device_summary("air")["_source"] == "enroll"
    assert set(reg.host_profiles("air")) == {("SMALL", "default"), ("BIG", "default")} and res["summary_s"] is not None
    assert state_rows(reg, ["air"], compute_sha256=COMP)[0]["state"] == "fresh"
    again = enroll.enroll_shell(reg, "air", LAN["peers"]["air"], said.append, run=a_host(calls))        # nothing owed: the inventory alone
    assert again["profiles"] == [] and again["summary_s"] is None and [c[2] for c in calls[4:]] == ["inventory"]


def a_probe(peer):
    return {"time": time.time(), "os": "Linux", "ram": {"total_bytes": 6_200_000_000, "available_bytes": 3_900_000_000, "source": "psutil.virtual_memory"},
            "cpu": {"logical": 8}, "state": {"power": "ac"}, "notes": []}


def test_the_join_of_a_lan_host_is_cold_inventory_and_free_memory_and_no_benchmark(reg, monkeypatch):
    """Ohad, 2026-12-12: the test when a device joins runs no benchmark. On that day the device summary alone took the
    Surface past 15 minutes and the join failed."""
    monkeypatch.setattr(enroll, "compute_hash", lambda: COMP)
    reg.put_shape("BIG", a_shape(3584, 18944, 28, 4))
    reg.put_shape("SMALL", a_shape())
    calls, said = [], []
    res = enroll.join_shell(reg, "air", LAN["peers"]["air"], said.append, run=a_host(calls), probe=a_probe)
    assert [c[2] for c in calls] == ["inventory"] and said == []                        # one command on the host: no summary, no bench
    assert res["how"] == "shell" and res["memory"]["available_bytes"] == 3_900_000_000 and res["probe_error"] is None
    assert reg.hosts()["air"]["hardware"] == "Apple M5" and reg.hosts()["air"]["_source"] == "enroll"
    assert reg.probe("air")["ram"]["total_bytes"] == 6_200_000_000 and reg.probe("air")["_source"] == "enroll"
    assert reg.host_profiles("air") == {} and reg.device_summary("air") is None
    row = state_rows(reg, ["air"], compute_sha256=COMP)[0]
    assert row["state"] == "cold" and row["owed"] == 2 and row["memory"]["available_bytes"] == 3_900_000_000
    assert "air: joined, no benchmark" in state_text([row])[0] and "memory at join: 3.9 of 6.2 GB free" in state_text([row])[1]
    bench = enroll.enroll_shell(reg, "air", LAN["peers"]["air"], said.append, run=a_host(calls))       # the fixed test is still there, on its own command
    assert [c[2] for c in calls[1:]] == ["inventory", "summary", "bench", "bench"] and len(bench["profiles"]) == 2
    assert state_rows(reg, ["air"], compute_sha256=COMP)[0]["state"] == "fresh" and reg.probe("air") is not None


def test_a_join_whose_memory_probe_fails_still_writes_the_inventory(reg):
    def broken(peer):
        raise RuntimeError("the host probe on air gave no result")
    said = []
    res = enroll.join_shell(reg, "air", LAN["peers"]["air"], said.append, run=a_host([]), probe=broken)
    assert res["memory"] is None and "gave no result" in res["probe_error"] and "the light probe failed" in said[0]
    assert reg.hosts()["air"]["device"] == "mps" and reg.probe("air") is None
    assert state_rows(reg, ["air"], compute_sha256=COMP)[0]["memory"] is None


class ProbeTracker:
    def __init__(self):
        self.orders = []

    def run(self, host, op, args, timeout_s=None, ttl_s=None):
        self.orders.append((host, op, args))
        return a_probe(None)


def test_the_join_of_an_agent_host_asks_its_agent_for_the_light_probe_and_nothing_else(reg):
    tr = ProbeTracker()
    with pytest.raises(RuntimeError, match="has not announced"):
        enroll.join_agent(tr, reg, "pc")
    reg.put_shape("S0", a_shape())
    reg.put_host({"host": "pc", "device": "cuda:0", "backend": "cuda", "gpu_gb": 12, "torch": "2.14.1"})
    res = enroll.join_agent(tr, reg, "pc", lambda *a: None)
    assert tr.orders == [("pc", "host_probe", {"light": True})]                         # never fixed_test
    assert res["how"] == "agent" and res["memory"]["available_bytes"] == 3_900_000_000 and reg.probe("pc")["_source"] == "agent"
    assert reg.host_profiles("pc") == {} and state_rows(reg, ["pc"], compute_sha256=COMP)[0]["state"] == "cold"


def test_the_enroll_command_takes_no_benchmark_option(tmp_path, capsys):
    """The benchmark options moved to `bench`: an old command line with them fails loudly, it does not start a benchmark."""
    for old in (["--budget-s", "0"], ["--shapes", "catalog"], ["--no-contend"]):
        with pytest.raises(SystemExit) as e:
            main(["--registry", str(tmp_path / "r.sqlite"), "enroll", "air"] + old)
        assert e.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["--registry", str(tmp_path / "r.sqlite"), "bench"])                      # bench needs a host


def test_the_order_goes_by_the_summary_rates_where_the_host_has_them_and_by_memory_where_not():
    """A small quantized shape is slower than a large plain one on a device whose K quant rate is 30 times the plain rate."""
    items = [{"shape_key": "PLAIN_BIG", "mode": "default", "shape": a_shape(3584, 18944, 28, 4)},
             {"shape_key": "QUANT_SMALL", "mode": "default", "shape": a_shape(q="Q4_K")}]
    by_memory = [i["shape_key"] for i in enroll.cheapest_first(items)]
    assert by_memory == ["QUANT_SMALL", "PLAIN_BIG"]
    summary = {"types": {"BF16": {"ns_per_weight": 0.02, "layer_ms": 0.1}, "Q4_K": {"ns_per_weight": 0.6, "layer_ms": 0.3}}}
    assert [i["shape_key"] for i in enroll.cheapest_first(items, summary)] == ["PLAIN_BIG", "QUANT_SMALL"]
    lacks = {"types": {"BF16": {"ns_per_weight": 0.02, "layer_ms": 0.1}}}                    # no rate for Q4_K: the memory order for all
    assert [i["shape_key"] for i in enroll.cheapest_first(items, lacks)] == by_memory
    assert enroll.cheapest_first([]) == [] and enroll.cheapest_first([], summary) == []


def test_a_stored_type_the_summary_did_not_measure_is_priced_by_its_stand_in_and_the_rate_order_holds():
    """The 0.5B Q4_K_M shape holds a Q5_0 tensor and the summary has no Q5_0 rate: on 2026-12-12 that put the whole
    catalog of the M5 back in the memory order."""
    measured = {t: {"ns_per_weight": 0.6, "layer_ms": 0.3} for t in ("Q4_K", "Q5_K", "Q6_K", "Q8_0")}
    summary = {"types": dict(measured, BF16={"ns_per_weight": 0.02, "layer_ms": 0.1})}
    assert enroll.stand_in("Q5_0", summary["types"]) == "Q5_K" and enroll.stand_in("Q4_0", summary["types"]) == "Q4_K"
    assert enroll.stand_in("Q5_0", {"BF16": {}}) is None and enroll.stand_in("BF16", measured) is None        # never across the two families
    assert enroll.stand_in("Q5_0", {"Q4_K": {}, "Q6_K": {}}) == "Q4_K"                                       # 1.0 bit away, Q6_K is 1.06
    items = [{"shape_key": "PLAIN_BIG", "mode": "default", "shape": a_shape(3584, 18944, 28, 4)},
             {"shape_key": "QUANT_SMALL", "mode": "default", "shape": a_shape(q="Q5_0")}]
    assert [i["shape_key"] for i in enroll.cheapest_first(items)] == ["QUANT_SMALL", "PLAIN_BIG"]
    assert [i["shape_key"] for i in enroll.cheapest_first(items, summary)] == ["PLAIN_BIG", "QUANT_SMALL"]
    slow_q5 = {"types": dict(summary["types"], Q5_K={"ns_per_weight": 6.0, "layer_ms": 0.3})}                # the stand-in's own rate is the one used
    both = items + [{"shape_key": "QUANT_Q4", "mode": "default", "shape": a_shape(q="Q4_K")}]
    assert [i["shape_key"] for i in enroll.cheapest_first(both, slow_q5)] == ["PLAIN_BIG", "QUANT_Q4", "QUANT_SMALL"]


def test_enroll_stops_starting_benchmarks_after_its_budget_and_says_what_is_left(reg, monkeypatch):
    monkeypatch.setattr(enroll, "compute_hash", lambda: COMP)
    for k, s in (("A", a_shape()), ("B", a_shape(3584, 18944, 28, 4)), ("C", a_shape(5120, 27648, 40, 8))):
        reg.put_shape(k, s)
    ticks = iter(range(0, 100000, 70))              # every look at the clock is 70 s later
    calls, said = [], []
    res = enroll.enroll_shell(reg, "air", LAN["peers"]["air"], said.append, run=a_host(calls), budget_s=300.0, clock=lambda: next(ticks))
    assert [p["shape_key"] for p in res["profiles"]] == ["A"] and res["left"] == [{"shape_key": "B", "mode": "default"}, {"shape_key": "C", "mode": "default"}]
    assert "2 benchmarks left after 300 s" in said[-1] and [i["shape_key"] for i in reg.wanted("air", COMP)["items"]] == ["B", "C"]


def test_a_benchmark_that_fails_is_reported_and_the_rest_runs(reg, monkeypatch):
    monkeypatch.setattr(enroll, "compute_hash", lambda: COMP)
    reg.put_shape("BIG", a_shape(3584, 18944, 28, 4))
    reg.put_shape("SMALL", a_shape())
    res = enroll.enroll_shell(reg, "air", dict(LAN["peers"]["air"], fail=True), lambda *a: None, run=a_host([]))
    assert [(p["shape_key"], p["ok"]) for p in res["profiles"]] == [("SMALL", True), ("BIG", False)] and "out of memory" in res["profiles"][1]["why"]
    assert set(reg.host_profiles("air")) == {("SMALL", "default")}


class FakeTracker:
    """The tracker's side of the order fixed_test: the agent's results arrive in the same registry."""

    def __init__(self, reg):
        self.reg, self.orders = reg, []

    def run(self, host, op, args, timeout_s=None):
        self.orders.append((host, op, [i["shape_key"] for i in args["items"]], args["summary"]))
        for i in args["items"]:
            self.reg.put_profile(host, i["shape_key"], i["mode"], a_profile(time=time.time(), device="cuda:0"), source="agent")
        if args["summary"]:
            self.reg.put_device_summary(host, {"types": {}, "time": time.time(), "compute_sha256": COMP}, source="agent")
        return {"items": [{"shape_key": i["shape_key"], "mode": i["mode"], "ok": True, "s": 1.0} for i in args["items"]],
                "summary": {"ok": True, "s": 2.0} if args["summary"] else None}


def test_enroll_of_an_agent_host_is_the_same_test_through_its_agent(reg, monkeypatch):
    monkeypatch.setattr(enroll, "compute_hash", lambda: COMP)
    for i in range(6):
        reg.put_shape(f"S{i}", a_shape(1024 + 256 * i, 4096 + 1024 * i, 8, 2))
    reg.put_host({"host": "pc", "device": "cuda:0", "backend": "cuda", "gpu_gb": 12, "torch": "2.14.1"})
    tr = FakeTracker(reg)
    res = enroll.enroll_agent(tr, reg, "pc", lambda *a: None)
    assert [(o[1], o[2], o[3]) for o in tr.orders] == [("fixed_test", ["S0", "S1", "S2", "S3"], True), ("fixed_test", ["S4", "S5"], False)]
    assert res["how"] == "agent" and len(res["profiles"]) == 6 and res["summary_s"] == 2.0 and res["left"] == []
    assert reg.wanted("pc", COMP) == {"items": [], "skipped": [], "device": "cuda:0", "summary": False}
    assert enroll.enroll_agent(tr, reg, "pc", lambda *a: None)["profiles"] == [] and len(tr.orders) == 2      # nothing owed: no order


def a_pair(calls, fail=()):
    def pair(a, b, peers, port, mib, log):
        calls.append((a, b, port, mib))
        if b in fail:
            raise RuntimeError("connection refused")
        return {"rtt_median_ns": 4e6, "rtt_min_ns": 3e6, "out": {"mb_per_s": 30.0}, "back": {"mb_per_s": 20.0}}
    return pair


def test_the_links_of_a_new_host_go_to_every_registered_host_that_answers_on_a_run_port(reg):
    for h in ("m5", "air", "gtx", "m5b"):
        reg.put_host({"host": h})
    calls = []
    res = enroll.enroll_links(reg, "m5", LAN, lambda *a: None, answers=lambda p: p["name"] != "gtx", pair=a_pair(calls))
    assert calls == [("m5", "air", 50078, 2)] and res["links"] == ["air"] and res["failed"] == {"gtx": "no answer in 3 s"} and res["port"] == 50078
    got = reg.get_links(["m5", "air"], by_path=True)
    assert got["m5 -> air"]["lan"]["mb_per_s"] == 30.0 and got["air -> m5"]["lan"]["mb_per_s"] == 20.0
    assert got["m5 -> air"]["lan"]["port"] == 50078 and got["m5 -> air"]["lan"]["mib"] == 2 and got["m5 -> air"]["lan"]["_source"] == "enroll"
    assert 50070 <= enroll.LINK_PORT <= 50078 and enroll.AGENT_PATHS == "lan,relay"         # a run port; no router is asked by default


def test_a_pair_with_an_agent_host_needs_the_tracker_and_one_failed_pair_does_not_end_the_rest(reg):
    for h in ("m5", "air", "gtx", "pc"):
        reg.put_host({"host": h})
    calls = []
    res = enroll.enroll_links(reg, "m5", LAN, lambda *a: None, answers=lambda p: True, pair=a_pair(calls, fail={"air"}))
    assert [c[1] for c in calls] == ["air", "gtx"] and res["links"] == ["gtx"]
    assert "connection refused" in res["failed"]["air"] and res["failed"]["pc"] == "an agent host: give --tracker HOST:PORT"


def test_the_refresher_probes_every_online_lan_pair_once(reg):
    for h in ("m5", "air", "gtx", "m5b", "pc"):
        reg.put_host({"host": h})
    calls = []
    res = enroll.refresh_links(reg, LAN, lambda *a: None, answers=lambda p: p["name"] != "gtx", pair=a_pair(calls))
    assert [(c[0], c[1]) for c in calls] == [("air", "m5"), ("air", "m5b")] and res["online"] == ["air", "m5", "m5b"] and not res["failed"]
    assert reg.get_links(["m5", "air"], by_path=True)["air -> m5"]["lan"]["_source"] == "refresh"


# ---- the review of part 1 (REVIEW_CODEX.md), H5: one name, one machine, whichever way it enrolled -------------------------------
def test_h5_a_name_belongs_to_one_machine(reg):
    from nocturne.registry.store import AliasConflict
    reg.put_host({"host": "gtx", "hostname": "DESKTOP-A", "device": "cuda:0"}, source="enroll")          # enrolled over ssh
    reg.put_profile("gtx", "k", "default", {"host": "DESKTOP-A", "decode_ms": 1.0})
    with pytest.raises(AliasConflict, match="the name gtx is the machine DESKTOP-A in the registry; this inventory is of the machine LAPTOP-B"):
        reg.put_host({"host": "gtx", "hostname": "LAPTOP-B", "device": "cpu"}, source="agent")           # another machine joins as an agent under the name
    with pytest.raises(AliasConflict, match="this profile is of the machine LAPTOP-B"):
        reg.put_profile("gtx", "k", "default", {"host": "LAPTOP-B", "decode_ms": 9.0})
    with pytest.raises(AliasConflict, match="this device summary is of the machine LAPTOP-B"):
        reg.put_device_summary("gtx", {"host": "LAPTOP-B", "types": {}})
    assert reg.hosts()["gtx"]["hostname"] == "DESKTOP-A" and reg.host_profiles("gtx")[("k", "default")]["decode_ms"] == 1.0 and reg.count() == 2
    reg.put_host({"host": "gtx", "hostname": "desktop-a", "device": "cuda:0", "agent_version": "1"}, source="agent")    # the same machine, through its agent
    reg.put_profile("gtx", "k", "default", {"decode_ms": 2.0})                                # a record that names no machine makes no claim here
    reg.put_profile("gtx", "k", "default", {"host": "LAPTOP-B", "decode_ms": 9.0}, valid=False, note="kept for the history")
    assert reg.host_profiles("gtx")[("k", "default")]["decode_ms"] == 2.0
    reg.release("gtx")                                                                        # the operator gives the name away
    assert reg.machine_of("gtx") is None and reg.hosts()["gtx"]["was"] == "desktop-a"
    reg.put_host({"host": "gtx", "hostname": "LAPTOP-B", "device": "cpu"}, source="agent")
    with pytest.raises(AliasConflict):
        reg.put_profile("gtx", "k", "default", {"host": "DESKTOP-A", "decode_ms": 1.0})
    reg.put_host({"host": "gtx", "hostname": "DESKTOP-A"}, source="enroll", new_machine=True)                           # or says so at enroll


def test_h5_lan_enroll_refuses_a_name_an_agent_of_another_machine_holds(reg):
    from nocturne.registry import enroll
    from nocturne.registry.store import AliasConflict
    reg.put_shape("k", {"hidden": 8, "intermediate": 8, "n_heads": 1, "n_kv_heads": 1, "head_dim": 8, "vocab": 8, "dtype": "bfloat16", "kinds": [{"layers": [0], "qtypes": None}],
                        "head_qtype": None, "embed_qtype": None})
    reg.put_host({"host": "pc", "hostname": "FAR-PC", "device": "cuda:0", "observed": "203.0.113.9"}, source="agent")
    calls = []

    def run(peer, module, args, mark, timeout):
        calls.append(module)
        return {"hostname": "NEAR-PC", "device": "cuda:0", "backend": "cuda", "torch": "2.14.1"}

    with pytest.raises(AliasConflict, match="the name pc is the machine FAR-PC"):
        enroll.enroll_shell(reg, "pc", {"host": "near", "ssh": "near", "backend": "cuda"}, lambda *a: None, run=run)
    assert calls == ["nocturne.net.hostside"] and reg.count() == 2 and reg.hosts()["pc"]["hostname"] == "FAR-PC"      # no benchmark ran, no row was written


def test_h4_a_failed_probe_is_kept_and_is_not_a_link(reg):
    reg.put_link("m5", "pc", {"rtt_ms": 1.0, "mb_per_s": 90.0, "time": time.time() - 60}, path="lan")
    reg.put_link("m5", "pc", {"rtt_ms": 30.0, "mb_per_s": 2.0, "time": time.time() - 60}, path="relay")
    assert reg.get_links(["m5", "pc"])["m5 -> pc"]["path"] == "lan"
    reg.put_link("m5", "pc", {"failed": "connection refused", "time": time.time()}, path="lan")
    assert reg.get_links(["m5", "pc"])["m5 -> pc"]["path"] == "relay"
    assert reg.get_links(["m5", "pc"], by_path=True)["m5 -> pc"]["lan"]["failed"] == "connection refused"
    st = reg.host_state("m5")
    assert [k["failed"] for k in st["links"]] == ["connection refused", None]


# ---- part 7, D1b 5: a profile that contradicts itself -----------------------------------------------------------------
GTX_32B_Q6K = {"host": "gtx-pc", "kinds": [{"layers": [0], "qtypes": None, "decode_ms": 50.85, "prefill_ms": 2.0,
                                            "raw_ms": {"decode_1": 406.7, "decode_3": 508.4, "prefill_1": 229.0, "prefill_3": 718.9}}],
               "step_ms": 355.83, "alone_ms": 178.5, "head_ms": 1.0, "embed_ms": 0.1}       # the row gtx holds; by hand the layer took 137 and 145 ms
M5_32B_Q6K = {"host": "M5-Mac", "kinds": [{"layers": [0], "qtypes": None, "decode_ms": 393.15, "prefill_ms": 2.0,
                                           "raw_ms": {"decode_1": 380.8, "decode_3": 1167.1, "prefill_1": 382.8, "prefill_3": 1143.2}}],
              "step_ms": 0.0, "alone_ms": 376.83, "head_ms": 1.0, "embed_ms": 0.1}
M5_05B_BF16 = {"kinds": [{"layers": [0], "decode_ms": 0.35, "prefill_ms": 0.1, "raw_ms": {"decode_1": 1.1, "decode_3": 1.9}}], "step_ms": 0.79, "alone_ms": 0.89}


def test_d1b5_a_profile_whose_slope_and_one_layer_time_disagree_contradicts_itself():
    from nocturne.registry import freshness
    why = freshness.contradictions(GTX_32B_Q6K)
    assert why == ["kind 1: one layer took 406.7 ms and the slope from one layer to three gives 50.9 ms per layer",
                   "the one layer step took 406.7 ms in the slope test and 178.5 ms alone"]
    assert freshness.contradictions(M5_32B_Q6K) == [] and freshness.contradictions(M5_05B_BF16) == []     # a small layer: the fixed part is most of the step
    assert freshness.contradictions({"kinds": [{"decode_ms": 5.0}], "alone_ms": 9.0}) == []                 # no raw times: no claim
    slow_first = dict(M5_32B_Q6K, kinds=[dict(M5_32B_Q6K["kinds"][0], decode_ms=196.59, raw_ms={"decode_1": 152.6, "decode_3": 545.8})], alone_ms=148.14)
    assert len(freshness.contradictions(slow_first)) == 1          # three layers cost more than three times one: the slope is above the layer


def test_d1b5_a_contradicting_profile_is_written_not_valid_and_never_read(reg):
    reg.put_profile("gtx", "k32", "default", dict(GTX_32B_Q6K, decode_note="older, sane", kinds=M5_32B_Q6K["kinds"], alone_ms=376.83, step_ms=0.0))
    reg.put_profile("gtx", "k32", "default", GTX_32B_Q6K, source="agent@x")
    row = reg.history("gtx")[0]
    assert row["valid"] is False and row["note"].startswith("not valid, the profile contradicts itself: kind 1: one layer took 406.7 ms")
    assert reg.host_profiles("gtx")[("k32", "default")]["decode_note"] == "older, sane"     # the older valid row is still the record


def test_d1b5_a_row_written_before_the_check_is_not_read_and_the_state_says_why(reg):
    reg.put_host({"host": "gtx", "hostname": "gtx-pc", "device": "cuda:0"})
    reg._put("profile", "gtx", "k32|default", GTX_32B_Q6K, "enroll")                       # as the registry holds it today: a valid row
    reg.put_profile("gtx", "k7|default".split("|")[0], "default", M5_32B_Q6K | {"host": "gtx-pc"})
    assert set(reg.host_profiles("gtx")) == {("k7", "default")} and reg.get_profiles(["gtx"], "k32") == {}
    said = {p["key"]: p["stale"] for p in reg.host_state("gtx")["profiles"]}
    assert said["k32|default"][0].startswith("not valid, the profile contradicts itself: kind 1") and not said["k7|default"]
