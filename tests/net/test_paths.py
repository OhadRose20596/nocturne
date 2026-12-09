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
