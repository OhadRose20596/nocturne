"""The paths of a plan and the link profile per path type: the pure parts. Run: .venv/bin/python -m pytest tests/net/test_paths.py"""
from nocturne.net import netlinks
from nocturne.placement import paths
from nocturne.placement.cost import Stage
from nocturne.placement.table import md_text

LINKS = {"m5 -> guest": {"rtt_ms": 30.0, "mb_per_s": 2.0, "path": "relay", "relay_local": True},
         "guest -> m5": {"rtt_ms": 30.0, "mb_per_s": 4.0, "path": "relay", "relay_local": True},
         "m5 -> pc": {"rtt_ms": 12.0, "mb_per_s": 3.0, "path": "mapped"}, "pc -> m5": {"rtt_ms": 12.0, "mb_per_s": 2.5, "path": "mapped"},
         "guest -> pc": {"rtt_ms": 50.0, "mb_per_s": 1.0, "path": "relay", "relay_local": False},
         "pc -> guest": {"rtt_ms": 50.0, "mb_per_s": 1.0, "path": "relay", "relay_local": False}}
STAGES = [Stage(("m5",), (0, 10), embed=True), Stage(("guest",), (10, 20)), Stage(("pc",), (20, 28), head=True)]
LAYER = tuple([100_000_000] * 28)


def test_a_lan_link_profile_adds_nothing_to_the_plan():
    assert paths.with_path({"a -> b": {"rtt_ms": 1.0, "mb_per_s": 90.0}}) == {}
    assert paths.with_path(None) == {}


def test_pairs_are_the_links_a_run_holds():
    assert paths.pairs_of(STAGES, "m5") == [("m5", "guest"), ("m5", "pc"), ("guest", "pc")]
    tp = [Stage(("m5", "gtx"), (0, 28), shares=(0.5, 0.5), embed=True, head=True)]
    assert paths.pairs_of(tp, "air") == [("air", "m5"), ("air", "gtx"), ("m5", "gtx")]
    assert paths.pairs_of([Stage(("m5",), (0, 28))], "m5") == []


def test_pair_table_gives_path_and_rate_each_way():
    t = paths.pair_table(STAGES, "m5", LINKS)
    assert [(p["a"], p["b"], p["path"], p["mb_per_s"]) for p in t] == [("m5", "guest", "relay", [2.0, 4.0]), ("m5", "pc", "mapped", [3.0, 2.5]),
                                                                    ("guest", "pc", "relay", [1.0, 1.0])]
    assert t[0]["relay_local"] is True and t[2]["relay_local"] is False
    assert paths.pair_table(STAGES, "m5", {})[0]["path"] is None


def test_ship_plan_is_bytes_over_the_probed_rate():
    s = {x["host"]: x for x in paths.ship_plan(STAGES, LAYER, 5e8, 5e8, False, "m5", LINKS)}
    assert s["m5"] == {"host": "m5", "bytes": 1_500_000_000, "path": "local", "mb_per_s": None, "s": 0.0}
    assert s["guest"]["bytes"] == 1_000_000_000 and s["guest"]["path"] == "relay" and s["guest"]["s"] == 500.0
    assert s["pc"]["bytes"] == 1_300_000_000 and round(s["pc"]["s"], 1) == 433.3
    tied = paths.ship_plan([Stage(("m5",), (0, 28), embed=True, head=True)], LAYER, 5e8, 5e8, True, "air", {})
    assert tied[0]["bytes"] == 2_800_000_000 + 500_000_000 and tied[0]["s"] is None           # tied head: counted once; no link: no time
    tp = paths.ship_plan([Stage(("m5", "gtx"), (0, 28), shares=(0.25, 0.75))], LAYER, 0, 0, False, "m5", {})
    assert [x["bytes"] for x in tp] == [700_000_000, 2_100_000_000]


def test_text_has_one_line_per_pair_the_shipping_and_the_warnings():
    lines = paths.text(paths.pair_table(STAGES, "m5", LINKS), paths.ship_plan(STAGES, LAYER, 5e8, 5e8, False, "m5", LINKS))
    assert lines[0] == "m5 - guest: relay (tracker on one end's host), 2.00 / 4.00 MB/s each way, round trip 30.0 ms"
    assert lines[1] == "m5 - pc: mapped, 3.00 / 2.50 MB/s each way, round trip 12.0 ms"
    assert "ship to guest: 1.00 GB over relay at 2.00 MB/s, about 8.3 min" in lines[3]
    assert lines[5].startswith("warning: 2 of 3 pairs are relayed through the tracker host")
    assert lines[6].startswith("warning: weights go through the relay to guest") and "--ship-only" in lines[6]
    assert not any("—" in x or "–" in x for x in lines)


def test_the_plan_table_shows_the_paths_only_when_there_are_any():
    s = {"model": "m", "requester": "m5", "hosts": {"m5": 16.0}, "n_min": 1, "k_asked": 1, "k": 1, "objective": "rate", "reason": "r", "notes": []}
    plain = md_text([], 1, s)
    assert "Paths of the chosen layout" not in plain
    with_paths = md_text([], 1, dict(s, path_lines=["m5 - guest: relay, 2.00 / 4.00 MB/s each way, round trip 30.0 ms"]))
    assert "Paths of the chosen layout" in with_paths and "- m5 - guest: relay" in with_paths
    assert with_paths.replace("\nPaths of the chosen layout (link profile per path type):\n- m5 - guest: relay, 2.00 / 4.00 MB/s each way, round trip 30.0 ms\n", "") == plain


# ---- the link profile per path type ------------------------------------------------------------------------------------
BY_PATH = {"a -> b": {"relay": {"rtt_ms": 30.0, "mb_per_s": 2.0, "relay_local": True}, "mapped": {"rtt_ms": 12.0, "mb_per_s": 3.0}},
           "b -> a": {"relay": {"rtt_ms": 30.0, "mb_per_s": 4.0, "relay_local": True}}}


def test_chosen_is_the_first_path_in_ladder_order():
    c = netlinks.chosen(BY_PATH)
    assert c["a -> b"] == {"rtt_ms": 12.0, "mb_per_s": 3.0, "path": "mapped"} and c["b -> a"]["path"] == "relay"
    assert netlinks.chosen(BY_PATH, steps=["relay"])["a -> b"]["path"] == "relay"         # only the steps the run will have on
    assert netlinks.chosen({"a -> b": {}}) == {}


def test_links_file_is_what_the_planner_reads():
    from nocturne.placement.cost import Link
    f = netlinks.links_file(BY_PATH, ["lan", "mapped", "reverse", "relay"], "probe of today")
    assert set(f) == {"links", "by_path", "source"} and f["links"]["a -> b"]["path"] == "mapped"
    link = Link(float(f["links"]["a -> b"]["rtt_ms"]), float(f["links"]["a -> b"]["mb_per_s"]))       # autoplan.links_of
    assert (link.rtt_ms, link.mb_per_s) == (12.0, 3.0)
    assert paths.with_path(f["links"]) == f["links"]


def test_table_text_and_pairs():
    assert netlinks.all_pairs(["a", "b", "c"]) == [("a", "b"), ("a", "c"), ("b", "c")]
    lines = netlinks.table_text(BY_PATH, {("a", "b", "lan"): "HandshakeError: no handshake in time"})
    assert lines[0].startswith("a -> b") and "mapped" in lines[0] and lines[0].endswith("<- a run takes this path")
    assert "relay" in lines[1] and "takes this path" not in lines[1] and "(tracker on one end's host)" in lines[1]
    assert lines[-1] == "a - b                    lan      no link: HandshakeError: no handshake in time"


def test_why_text_keeps_the_reason_of_the_step_that_was_on():
    e = "nocturne.net.connector.LinkFailed: link p8d49b77c: no path worked: lan: HandshakeError: no handshake in time; mapped: off; reverse: off; punch: off; relay: off"
    assert netlinks.why_text(e, "lan") == "HandshakeError: no handshake in time"
    assert netlinks.why_text("Traceback\nRuntimeError: boom", "lan") == "RuntimeError: boom"


# ---- the record of a run's paths and its text ---------------------------------------------------------------------------
def _network():
    from nocturne.net.pathrec import pair_paths
    step = lambda s, ok, t, why=None: {"step": s, "ok": ok, "s": t, **({"why": why} if why else {})}      # noqa: E731
    paths = {"s1/0": [{"link": "c1", "path": "relay", "dialed": False, "host": "guest", "peer": "m5", "bootstrap_s": 0.01, "total_s": 8.0,
                       "relay_local": True, "steps": [step("lan", False, 3.0, "no handshake in time"), step("mapped", False, 0.0, "off"),
                                                      step("reverse", False, 5.0, "timed out"), step("punch", False, 0.0, "not built"), step("relay", True, 0.0)]},
                      {"link": "d0.1", "path": "mapped", "dialed": True, "host": "guest", "peer": "m5", "bootstrap_s": 0.01, "total_s": 0.2,
                       "steps": [step("lan", False, 0.1, "refused"), step("mapped", True, 0.1)]}]}
    planned = [{"gid": 0, "name": "s0/0", "host": "m5"}, {"gid": 1, "name": "s1/0", "host": "guest"}]
    counters = {"s0/0": {"ctl:s1/0": {"sent_bytes": 1_777_000_000, "recv_bytes": 4000}, "s1/0": {"sent_bytes": 90_000, "recv_bytes": 70_000}}}
    relay = {"links": {"c1": {"bytes_ab": 1_777_000_100, "bytes_ba": 4100}}}
    return {"steps": ["lan", "reverse", "relay"], "paths": pair_paths(paths, planned, counters, relay)}


def test_pair_paths_has_path_steps_and_bytes_per_link():
    net = _network()
    c1, d = net["paths"]
    assert (c1["link"], c1["kind"], c1["hosts"], c1["path"], c1["relay_bytes"]) == ("c1", "control", ["m5", "guest"], "relay", 1_777_004_200)
    assert c1["bytes"] == {"sent": 1_777_000_000, "received": 4000, "from": "s0/0"} and [s["step"] for s in c1["steps"]][0] == "lan"
    assert (d["link"], d["kind"], d["path"], d["dialed_by"]) == ("d0.1", "data", "mapped", "guest") and "relay_bytes" not in d


def test_paths_text_and_warnings():
    from nocturne.net.pathrec import paths_text, warnings
    net = _network()
    lines = paths_text(net)
    assert lines[0].startswith("c1      m5 - guest: relay (tracker on one end's host); ladder 8.00 s (lan no 3.00 s, reverse no 5.00 s, relay ok 0.00 s)")
    assert "1777.00 MB sent" in lines[0] and lines[1].startswith("d0.1    m5 - guest: mapped")
    w = warnings(net)
    assert len(w) == 2 and w[0].startswith("1 of 2 links are relayed through the tracker host") and w[1].startswith("weights went through the relay to guest (1.78 GB)")
    net["paths"][0]["path"] = "lan"
    assert warnings(net) == []


def test_the_run_card_prints_the_paths_and_the_warning():
    from nocturne.engines.torch_tp import card
    html = card.paths_html({"network": _network()})
    assert "<h2>Paths</h2>" in html and "relay (tracker on one end&#x27;s host)" in html or "relay (tracker on one end's host)" in html
    assert "lan no 3.00 s, reverse no 5.00 s, relay ok 0.00 s" in html and "1,777,004,200" in html and "ADR-009" in html
    assert card.paths_html({}) == "" and card.paths_html({"network": {"error": "x"}}) == ""        # a run on one LAN: the card is the card of before


# ---- the moment a link took its final path, against the first request ---------------------------------------------------
def _timed(first_request_ns=20_000_000_000, c1_final=None):
    from nocturne.net.pathrec import finality, pair_paths
    walk = lambda link, path, dialed, relay_ns, final_ns: {"link": link, "path": path, "dialed": dialed, "host": "h", "peer": "p",      # noqa: E731
                                                           "bootstrap_s": 0.01, "total_s": 1.0, "steps": [], "relay_mono_ns": relay_ns,
                                                           "final_mono_ns": final_ns, "relay_wall_ns": 1_800_000_000_000_000_000,
                                                           "final_wall_ns": 1_800_000_003_250_000_000}
    paths = {"s0/0": [walk("c1", "relay", True, 9_000_000_000, c1_final or 12_000_000_000), walk("d0.1", "lan", False, 0, 0)],
             "s1/0": [walk("c1", "relay", False, 0, 0), walk("d0.1", "lan", True, 505_000_000_000, 505_400_000_000)]}
    planned = [{"gid": 0, "name": "s0/0", "host": "m5"}, {"gid": 1, "name": "s1/0", "host": "guest"}]
    clock = {"s0/0": {"start": {"offset_mono_ns": 0}}, "s1/0": {"start": {"offset_mono_ns": 490_000_000_000}}}
    net = {"steps": ["lan", "relay"], "paths": pair_paths(paths, planned, None, None, clock)}
    net["final"] = finality(net["paths"], [{"t0_mono_ns": first_request_ns + 5}, {"t0_mono_ns": first_request_ns}])
    return net


def test_the_moment_of_every_link_is_on_the_coordinators_clock():
    net = _timed()
    c1, d = net["paths"]
    assert (c1["moved"], c1["stamped_by"], c1["final_mono_ns"], c1["on_relay_s"]) == (False, "s0/0", 12_000_000_000, 3.0)
    assert (d["moved"], d["stamped_by"], d["final_mono_ns"]) == (True, "s1/0", 15_400_000_000) and abs(d["on_relay_s"] - 0.4) < 1e-9
    assert c1["final_wall_ns"] == 1_800_000_003_250_000_000
    f = net["final"]
    assert f["before_first_request"] is True and f["last_link"] == "d0.1" and abs(f["gap_s"] - 4.6) < 1e-9
    assert abs(c1["final_before_first_request_s"] - 8.0) < 1e-9 and f["links_without_moment"] == []


def test_a_link_that_is_final_after_the_first_request_fails_the_check():
    from nocturne.net.pathrec import paths_text, warnings
    net = _timed(c1_final=21_000_000_000)
    assert net["final"]["before_first_request"] is False and net["final"]["last_link"] == "c1"
    assert any(w.startswith("link c1 took its final path 1.00 s after the first request started") and "not valid" in w for w in warnings(net))
    assert any(x.startswith("warning: link c1") for x in paths_text(net))


def test_without_requests_or_without_moments_the_check_says_unknown():
    from nocturne.net.pathrec import final_text, finality, paths_text
    net = _timed()
    assert finality(net["paths"], [])["before_first_request"] is None and finality(net["paths"], None)["gap_s"] is None
    old = _network()                                        # a record made before the moments existed
    old["final"] = finality(old["paths"], [{"t0_mono_ns": 5}])
    assert old["final"]["before_first_request"] is None and old["final"]["links_without_moment"] == ["c1", "d0.1"]
    assert final_text(old) is None and not any("final path" in x for x in paths_text(old))
    net["paths"][1].pop("final_mono_ns")                    # a rank whose clock offset is unknown: the check cannot pass
    f = finality(net["paths"], [{"t0_mono_ns": 20_000_000_000}])
    assert f["before_first_request"] is False and f["links_without_moment"] == ["d0.1"]


def test_the_text_and_the_card_say_when_each_link_was_final():
    from nocturne.engines.torch_tp import card
    from nocturne.net.pathrec import paths_text
    net = _timed()
    lines = paths_text(net)
    assert "relay at 08:00:03.250 UTC, stayed on the relay" in lines[0].replace("(tracker on one end's host) ", "")
    assert "lan at 08:00:03.250 UTC, 0.40 s after its relayed connection came up" in lines[1]
    assert lines[2].startswith("every link was on its final path 4.60 s before the first request (the last one: d0.1); tokens per second count requests only")
    html = card.paths_html({"network": net})
    assert "final path at" in html and "08:00:03.250 UTC" in html and "Every link was on its final path 4.60 s before the first request" in html
    assert "never reopens it" in html and card.final_ok({"network": net}) and not card.final_ok({"network": _network()}) and not card.final_ok({})
    bad = card.paths_html({"network": _timed(c1_final=21_000_000_000)})
    assert '<p class="warn">Link c1 took its final path 1.00 s after the first request started' in bad


# ---- the router's table before and after a run ---------------------------------------------------------------------------
def _entry(port, desc="nocturne"):
    return {"outer": port, "proto": "TCP", "lan": "192.168.1.9", "inner": port, "desc": desc, "lease_s": 7200}


def _table(lst, held=(), why=None, status=None, ports=None, unresolved=()):
    return {"list": lst, "ours": None if lst is None else [e for e in lst if e.get("desc") == "nocturne"], "held": list(held), "why": why,
            "status": status or ("complete" if lst is not None else "unavailable"), "ports": ports or {}, "unresolved": list(unresolved)}


def _note(after, held=(), before=None, why=None, mapped=(50071, 50072), during="shown", **kw):
    """A host that mapped `mapped` and whose table showed them during the run (the control), unless `during` says otherwise."""
    before = before if before is not None else [_entry(6881, "console")]
    n = {"backend": "upnp", "run_ports": [50071, 50072], "router_before": _table(before),
         "ports": {str(p): (["84.228.10.20", p] if p in mapped else "no mapping: the router refused") for p in (50071, 50072)},
         "router_after": _table(after, held, why, **kw)}
    if during == "shown":
        n["router_during"] = _table(before + [_entry(p) for p in mapped], held=mapped)
    elif during is not None:
        n["router_during"] = during
    return n


def test_cleanup_check_passes_only_when_no_port_of_the_run_is_left():
    from nocturne.net.pathrec import cleanup_check
    ok = cleanup_check(_note([_entry(6881, "console")]))
    assert ok["clean"] is True and ok["left"] == [] and (ok["entries_before"], ok["entries_after"], ok["ours_after"]) == (1, 1, 0)
    assert ok["control"] is True and ok["mapped"] == [50071, 50072] and ok["status_after"] == "complete"
    left = cleanup_check(_note([_entry(6881, "console"), _entry(50072)]))
    assert left["clean"] is False and left["left"] == [50072]
    assert cleanup_check(_note([_entry(6881, "console")], held=[50071]))["clean"] is False          # the process still holds one
    other = cleanup_check(_note([_entry(50099)]))                # a mapping of another job on this router is not this run's
    assert other["clean"] is True and other["ours_after"] == 1
    nolist = cleanup_check(_note(None, why="NAT-PMP has no call that lists the router's mappings (RFC 6886)", during=None))
    assert nolist["clean"] is None and nolist["left"] == [] and nolist["why"].startswith("NAT-PMP")


def test_an_incomplete_table_never_certifies_a_cleanup():
    """The review of a17024d, H6: a timeout on the first entry, a clipped table, a rewritten description, a held port."""
    from nocturne.net.pathrec import cleanup_check, cleanup_text
    timeout = cleanup_check(_note([], status="unavailable", why="UPnP: reading entry 0 failed (timeout)"))
    assert timeout["clean"] is None and "reading entry 0 failed" in timeout["why"] and cleanup_text("a", timeout).startswith("warning: ")
    clipped = cleanup_check(_note([_entry(6881, "console")], status="partial", why="the table is longer than 256 entries: the rest was not read"))
    assert clipped["clean"] is None and "longer than 256" in clipped["why"]
    renamed = cleanup_check(_note([_entry(6881, "console"), _entry(50071, "router-renamed-it")]))        # known by its port and address, not its text
    assert renamed["clean"] is False and renamed["left"] == [50071]
    held = cleanup_check(_note(None, held=[50071], why="NAT-PMP has no call that lists the router's mappings (RFC 6886)", during=None))
    assert held["clean"] is False and held["held_after"] == [50071]                    # a held port fails the cleanup with no table at all
    text = cleanup_text("a", held)
    assert text.startswith("warning: host a still has a port mapping of this run on its router (ports [50071])") and "holds no mapping" not in text
    unresolved = cleanup_check(_note([_entry(6881, "console")], unresolved=[{"port": 50072, "outer": 50072, "why": "release failed", "until": 9.0}]))
    assert unresolved["clean"] is False and unresolved["unresolved_after"] == [50072]
    blind = cleanup_check(_note([_entry(6881, "console")], during=_table([_entry(6881, "console")], held=(50071, 50072))))
    assert blind["clean"] is None and blind["control"] is False and "did not show this run's mappings while the run held them" in blind["why"]
    nothing = cleanup_check(_note([_entry(6881, "console")], mapped=(), during=None))
    assert nothing["clean"] is True and nothing["mapped"] == [] and "(nothing was mapped)" in cleanup_text("a", nothing)


def test_one_call_per_port_can_stand_in_for_a_table_that_is_not_complete():
    from nocturne.net.pathrec import cleanup_check
    q = lambda e=None, why=None: {"outer": 50071, "entry": e, "why": why}      # noqa: E731
    each = {"50071": q(), "50072": dict(q(), outer=50072)}
    during = _table([_entry(6881, "console")], held=(50071, 50072), status="partial",
                    ports={"50071": q(_entry(50071)), "50072": dict(q(_entry(50072)), outer=50072)})
    ok = cleanup_check(_note([], status="partial", why="reading entry 3 failed", ports=each, during=during))
    assert ok["clean"] is True and ok["control"] is True
    one = cleanup_check(_note([], status="partial", why="reading entry 3 failed", ports=dict(each, **{"50072": q(why="timeout")}), during=during))
    assert one["clean"] is None
    still = cleanup_check(_note([], status="partial", why="x", ports=dict(each, **{"50071": q(_entry(50071))}), during=during))
    assert still["clean"] is False and still["left"] == [50071]


def test_a_request_without_an_answer_keeps_the_duty_and_is_never_called_clean():
    """H4: the operator never learned what was mapped. Every run port is watched, and absence proves nothing."""
    from nocturne.net.pathrec import cleanup_check
    n = {"run_ports": [50071, 50072], "error": "map_ports: no result within 90 s", "router_before": _table([_entry(6881, "console")]),
         "router_after": _table([_entry(6881, "console")])}
    c = cleanup_check(n)
    assert c["clean"] is None and c["unknown"] is True and "got no answer" in c["why"]
    n["router_after"] = _table([_entry(6881, "console"), _entry(50072, "other text")])
    assert cleanup_check(n)["clean"] is False and cleanup_check(n)["left"] == [50072]
    del n["router_after"]
    assert cleanup_check(n)["clean"] is None and "not read after the run" in cleanup_check(n)["why"]


def test_a_host_that_never_asks_its_router_is_clean_without_a_table():
    from nocturne.net.pathrec import cleanup_check, cleanup_text
    off = {"backend": None, "list": None, "status": "unavailable", "held": [], "asked": False, "why": "port mapping is off on this host (--no-map)"}
    c = cleanup_check({"run_ports": [50071], "ports": {"50071": "no mapping: port mapping is off on this host (--no-map)"},
                       "router_before": off, "router_after": off})
    assert c["clean"] is True and cleanup_text("guest", c) == "router of guest: never asked (port mapping is off on this host)"


def test_the_log_and_the_markdown_show_the_cleanup():
    from nocturne.net.pathrec import cleanup_check, paths_text, router_md, warnings
    good, bad = _note([_entry(6881, "console")]), _note([_entry(50071)])
    unknown, none = _note(None, why="NAT-PMP has no list", during=None), _note(None, why="no router answered", mapped=(), during=None)
    for n in (good, bad, unknown, none):
        n["cleanup"] = cleanup_check(n)
    net = {"paths": [], "mapping": {"a": good, "b": bad, "c": unknown, "d": {"note": "by hand"}, "e": none}}
    lines = paths_text(net)
    assert "router of a: 1 mappings before the run, 1 after, none of this run left" in lines
    assert any(x.startswith("warning: host b still has a port mapping of this run on its router (ports [50071])") for x in lines)
    assert ("warning: router of c: the removal of this run's mappings is not proven (NAT-PMP has no list); "
            "the process that asked holds no mapping and none is unresolved") in lines
    assert "router of e: no mapping was made, and its table could not be read (no router answered)" in lines
    assert len(warnings(net)) == 2
    md = "\n".join(router_md(net, "N1"))
    assert "**N1, host a** (upnp; run ports 50071, 50072): cleanup clean." in md and "**N1, host b**" in md and "cleanup NOT clean, still mapped: [50071]." in md
    assert "cleanup not proven (NAT-PMP has no list)." in md and "| after | no list: NAT-PMP has no list | | | | |" in md and "host d" not in md
    assert "| during | 50071 | TCP | 192.168.1.9:50071 | nocturne | 7200 |" in md
    assert "| before | 6881 | TCP | 192.168.1.9:6881 | console | 7200 |" in md


# ---- the review of a17024d, M9: the moment of a link is the later of its two ends, and both ends must be there ---------
def _two_ends(coordinator_end, rank_end):
    from nocturne.net.pathrec import pair_paths
    walk = lambda dialed, final: {"link": "d0.1", "path": "lan", "dialed": dialed, "host": "h", "peer": "p", "steps": [], "relay_mono_ns": 100,      # noqa: E731
                                  "final_mono_ns": final}
    planned = [{"gid": 0, "name": "s0/0", "host": "m5"}, {"gid": 1, "name": "s1/0", "host": "guest"}]
    clock = {"s1/0": {"start": {"offset_mono_ns": 0}}}
    paths = {k: [walk(d, v)] for k, d, v in (("s0/0", False, coordinator_end), ("s1/0", True, rank_end)) if v is not None}
    return pair_paths(paths, planned, None, None, clock)


def test_a_link_is_final_when_its_later_end_is():
    from nocturne.net.pathrec import final_text, finality
    paths = _two_ends(215, 200)                     # the dialing end was done at 200, the other end at 215, the first request at 210
    p = paths[0]
    assert (p["final_mono_ns"], p["stamped_by"], p["ends"], p["ends_timed"], p["dialed_by"]) == (215, "s0/0", 2, 2, "h")
    f = finality(paths, [{"t0_mono_ns": 210}])
    assert f["before_first_request"] is False and f["last_final_mono_ns"] == 215 and f["gap_s"] < 0
    assert "took its final path" in final_text({"final": f}) and "not valid" in final_text({"final": f})
    assert finality(_two_ends(200, 205), [{"t0_mono_ns": 210}])["before_first_request"] is True


def test_a_link_with_one_end_on_record_cannot_pass_the_check():
    from nocturne.net.pathrec import final_text, finality
    paths = _two_ends(None, 200)
    assert paths[0]["ends"] == 1
    f = finality(paths, [{"t0_mono_ns": 210}])
    assert f["before_first_request"] is False and f["links_with_one_end"] == ["d0.1"] and f["gap_s"] > 0
    text = final_text({"final": f})
    assert text.startswith("the moment of the final path is not known from both ends of d0.1") and "does not prove" in text


def test_the_relay_warning_of_a_plan_says_which_link_the_bytes_cross():
    """The review of a17024d, L4: a pair with one end on the tracker host crosses that host's link once, not twice."""
    lines = paths.text(paths.pair_table(STAGES, "m5", LINKS), [])
    w = next(x for x in lines if x.startswith("warning: 2 of 3 pairs"))
    assert "1 of them have both ends away from the tracker host: every byte of those crosses its link twice" in w
    near = {k: v for k, v in LINKS.items() if "pc" not in k}
    w = next(x for x in paths.text(paths.pair_table(STAGES[:2], "m5", near), []) if x.startswith("warning: 1 of 1 pairs"))
    assert "cross that host's link once" in w and "twice" not in w
