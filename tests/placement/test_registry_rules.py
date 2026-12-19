"""The pure rules of the registry (docs/PLANNER.md section 13): stale, catalog, estimate, checks at request time, path pick.
Run: .venv/bin/python -m pytest tests/placement/test_registry_rules.py"""
import pytest

from nocturne.placement.paths import pick_links
from nocturne.registry import catalog, checks, estimate, freshness

NOW = 1_800_000_000.0
DAY = 86400.0
COMP = "c" * 64


def shape(hidden=1536, inter=8960, heads=12, kv=2, layers=4, qtypes=None, dtype="bfloat16", **more):
    return dict({"arch": "qwen2", "hidden": hidden, "intermediate": inter, "n_heads": heads, "n_kv_heads": kv, "head_dim": hidden // heads,
                 "vocab": 1000, "dtype": dtype, "head_qtype": None, "embed_qtype": None,
                 "kinds": [{"layers": list(range(layers)), "qtypes": qtypes}]}, **more)


def q4(s):
    return {r: "Q4_K" for r in catalog.role_params(s)}


def profile_of(s, rates, fixed=0.0, **more):
    """A profile whose decode_ms is exactly linear in the weights of each stored type."""
    kinds = []
    for k in s["kinds"]:
        w = estimate.kind_weights(s, k)
        kinds.append({"layers": k["layers"], "qtypes": k.get("qtypes"), "decode_ms": sum(n * rates[t] / 1e6 for t, n in w.items()) + fixed,
                      "prefill_ms": 0.01})
    return dict({"kinds": kinds, "head_ms": 1.0, "step_ms": 0.3, "embed_ms": 0.2, "contention": 1.1, "time": NOW - 3600,
                 "compute_sha256": COMP, "torch": "2.14.1", "device": "mps", "hardware": "Apple M5"}, **more)


# ---- freshness -------------------------------------------------------------------------------------------------------------
REC = {"time": NOW - DAY, "compute_sha256": COMP, "torch": "2.14.1", "device": "mps", "hardware": "Apple M5"}
INV = {"torch": "2.14.1", "device": "mps", "hardware": "Apple M5"}


def test_a_record_that_breaks_no_rule_is_fresh():
    assert freshness.record_stale(REC, NOW, COMP, INV) == []
    assert freshness.state(REC, []) == "fresh" and freshness.state(None) == "missing"


def test_each_stale_rule_by_itself():
    assert freshness.record_stale(REC, NOW, "d" * 64, INV) == ["the compute code changed"]
    assert freshness.record_stale({k: v for k, v in REC.items() if k != "compute_sha256"}, NOW, COMP, INV) == \
        ["the compute code changed (the record has no compute code hash)"]
    assert freshness.record_stale(REC, NOW, COMP, dict(INV, torch="2.15.0")) == ["torch changed (2.14.1 to 2.15.0)"]
    assert freshness.record_stale(REC, NOW, COMP, dict(INV, device="cuda:0")) == ["the device changed (mps to cuda)"]
    assert freshness.record_stale(REC, NOW, COMP, dict(INV, hardware="Apple M3")) == ["the device changed (Apple M5 to Apple M3)"]
    assert freshness.record_stale(dict(REC, time=NOW - 30 * DAY - 1), NOW, COMP, INV) == ["older than 30 days"]
    assert freshness.record_stale(dict(REC, time=NOW - 30 * DAY + 1), NOW, COMP, INV) == []


def test_the_device_index_is_not_a_device_change_and_rules_add_up():
    assert freshness.record_stale(dict(REC, device="cuda:0"), NOW, COMP, dict(INV, device="cuda:1")) == []
    both = freshness.record_stale(dict(REC, time=NOW - 40 * DAY), NOW, "d" * 64, dict(INV, torch="2.15.0"))
    assert both == ["the compute code changed", "torch changed (2.14.1 to 2.15.0)", "older than 30 days"]


def test_a_rule_without_its_value_makes_no_claim_but_a_record_without_a_time_is_old():
    assert freshness.record_stale(REC, NOW) == []                       # no compute hash given, no inventory
    assert freshness.record_stale(REC, NOW, COMP, {"torch": None}) == []
    assert freshness.record_stale({"compute_sha256": COMP}, NOW, COMP) == ["older than 30 days"]
    assert freshness.record_stale({"compute_sha256": COMP, "_t": NOW - 5}, NOW, COMP) == []     # the time of its row


def test_a_link_is_stale_after_six_hours():
    assert freshness.link_stale({"time": NOW - 6 * 3600 + 1}, NOW) == []
    assert freshness.link_stale({"time": NOW - 6 * 3600 - 1}, NOW) == ["older than 6 hours"]
    assert freshness.link_stale({}, NOW) == ["older than 6 hours"]


def test_age_text_and_source_lines():
    assert [freshness.age_text(s) for s in (5, 600, 7200, 5 * DAY, None)] == ["5 s old", "10 minutes old", "2 hours old", "5 days old", "age unknown"]
    lines = freshness.source_lines({"hosts": {"m5": {"source": "registry", "age_s": 7200, "stale": []},
                                              "air": {"source": "estimated", "confidence": "estimated, low confidence", "basis": ["the device summary"]},
                                              "gtx": {"source": "registry", "age_s": 40 * DAY, "stale": ["older than 30 days"]},
                                              "pc": {"source": "file", "file": "p.json"}, "s": {"source": "fresh", "age_s": 0}},
                                    "links": {"m5 -> air": {"source": "registry", "path": "lan", "age_s": 600, "stale": []},
                                              "air -> m5": {"source": "registry", "path": "lan", "age_s": 600, "stale": []},
                                              "m5 -> gtx": {"source": "registry", "path": "relay", "age_s": 8 * 3600, "stale": ["older than 6 hours"]}}})
    assert lines == ["m5: profile from the registry, 2 hours old", "air: estimated, low confidence, from the device summary",
                     "gtx: profile from the registry, 40 days old; stale: older than 30 days", "pc: profile from the file p.json",
                     "s: profile measured now", "m5 - air: lan link from the registry, 10 minutes old",
                     "m5 - gtx: relay link from the registry, 8 hours old; stale: older than 6 hours"]


# ---- catalog ---------------------------------------------------------------------------------------------------------------
def test_modes_of_a_host_by_device_kind():
    plain, quant = shape(), shape(qtypes=q4(shape()))
    assert catalog.modes_for(plain, "mps") == catalog.modes_for(quant, "cuda:0") == [("bfloat16", None)]
    assert [catalog.mode_key(m) for m in catalog.modes_for(plain, "cpu")] == ["default", "float32+chunked"]
    assert [catalog.mode_key(m) for m in catalog.modes_for(quant, "xpu")] == ["default", "float32+chunked", "bfloat16+dense", "float32+dense"]
    for m in catalog.modes_for(quant, "cpu"):
        assert catalog.parse_mode(catalog.mode_key(m)) == m


def test_the_weights_of_a_layer_by_stored_type():
    s = shape()
    p = catalog.role_params(s)
    assert p["q"] == 1536 * 1536 and p["k"] == 2 * 128 * 1536 and p["gate"] == p["up"] == p["down"] == 8960 * 1536
    mixed = {"layers": [0], "qtypes": dict(q4(s), down="Q6_K")}
    w = catalog.kind_params(s, mixed)
    assert w == {"Q4_K": sum(p.values()) - p["down"], "Q6_K": p["down"]}
    assert catalog.kind_params(s, s["kinds"][0]) == {"BF16": sum(p.values())}
    assert catalog.layer_bytes(s, s["kinds"][0]) == sum(p.values()) * 2
    assert catalog.layer_bytes(s, mixed) == pytest.approx((w["Q4_K"] * 4.5 + w["Q6_K"] * 6.5625) / 8)
    assert catalog.layer_bytes(dict(s, resident="dense", dtype="float32"), mixed) == sum(p.values()) * 4


def test_items_of_a_host_and_the_shapes_that_do_not_fit():
    small, big = shape(), shape(5120, 27648, 40, 8)
    shapes = {"small": small, "big": big}
    items, skipped = catalog.items_for(shapes, "mps", None)
    assert [(i["shape_key"], i["mode"]) for i in items] == [("big", "default"), ("small", "default")] and not skipped
    need = catalog.bench_bytes(big) / 1e9
    items, skipped = catalog.items_for(shapes, "mps", need - 0.01)
    assert [i["shape_key"] for i in items] == ["small"] and skipped[0]["shape_key"] == "big" and "budget of the host" in skipped[0]["why"]
    items, _ = catalog.items_for({"small": small}, "cpu", None)
    assert [i["mode"] for i in items] == ["default", "float32+chunked"] and items[1]["shape"]["dtype"] == "float32"
    assert items[0]["shape"] == small       # the default mode is the shape itself: its key is the key a LAN profile carries


def test_cache_keys_map_a_profile_back_to_its_shape_and_mode():
    s = shape(qtypes=q4(shape()))
    names = catalog.cache_keys({"K": s})
    assert sorted(names.values()) == sorted([("K", "default"), ("K", "float32+chunked"), ("K", "bfloat16+dense"), ("K", "float32+dense")])
    assert names[catalog.shape_key(s)] == ("K", "default")


# ---- estimate --------------------------------------------------------------------------------------------------------------
RATES = {"BF16": 0.02, "Q4_K": 0.55, "Q6_K": 0.75}


def test_rates_from_profiles_recover_an_exact_line():
    a, b = shape(), shape(3584, 18944, 28, 4)
    qa = shape(qtypes=q4(shape()))
    known = [(a, profile_of(a, RATES)), (b, profile_of(b, RATES)), (qa, profile_of(qa, RATES))]
    got = estimate.rates_from_profiles(known)
    assert got == pytest.approx({"BF16": 0.02, "Q4_K": 0.55})


def test_an_estimate_from_other_shapes_alone():
    a, b, c = shape(), shape(3584, 18944, 28, 4), shape(896, 4864, 14, 2)
    e = estimate.estimate(c, None, [(a, profile_of(a, RATES)), (b, profile_of(b, RATES))])
    assert e["source"] == "estimated" and e["estimate"]["basis"] == ["the host's profiles of 2 other shapes"]
    assert e["kinds"][0]["decode_ms"] == pytest.approx(profile_of(c, RATES)["kinds"][0]["decode_ms"])
    assert e["step_ms"] == 0.3 and e["contention"] == 1.1 and e["device"] == "mps"
    assert [k["layers"] for k in e["kinds"]] == [k["layers"] for k in c["kinds"]]


def test_an_estimate_from_the_summary_is_scaled_by_what_the_host_measured():
    summ = {"types": {"BF16": {"ns_per_weight": 0.02, "layer_ms": 0.0, "prefill_layer_ms": 0.0, "prefill_ns_per_weight": 0.0001},
                      "Q4_K": {"ns_per_weight": 0.55, "layer_ms": 0.0}}, "step_ms": 0.4, "embed_ms": 0.5, "device": "mps", "torch": "2.14.1"}
    c = shape(896, 4864, 14, 2)
    alone = estimate.estimate(c, summ)
    assert alone["estimate"]["basis"] == ["the device summary"] and alone["estimate"]["factor"] == {"plain": 1.0, "quant": 1.0}
    assert alone["kinds"][0]["decode_ms"] == pytest.approx(profile_of(c, RATES)["kinds"][0]["decode_ms"]) and alone["step_ms"] == 0.4
    a = shape()
    slow = {t: 1.2 * r for t, r in RATES.items()}           # the host's real layers run 20 percent slower than the reference layers
    scaled = estimate.estimate(c, summ, [(a, profile_of(a, slow))])
    assert scaled["estimate"]["factor"]["plain"] == pytest.approx(1.2) and scaled["estimate"]["factor"]["quant"] == 1.0
    assert scaled["kinds"][0]["decode_ms"] == pytest.approx(1.2 * alone["kinds"][0]["decode_ms"])
    assert scaled["estimate"]["basis"] == ["the device summary", "the host's profiles of 1 other shape"]


def test_no_estimate_without_a_rate_for_a_stored_type():
    a, qa = shape(), shape(qtypes=q4(shape()))
    with pytest.raises(estimate.EstimateError, match="Q4_K"):
        estimate.estimate(qa, None, [(a, profile_of(a, RATES))])
    with pytest.raises(estimate.EstimateError, match="no device summary and no profile"):
        estimate.estimate(a, None, [])


def test_leave_one_out_and_the_gate():
    shapes = {"a": shape(), "b": shape(3584, 18944, 28, 4), "c": shape(896, 4864, 14, 2), "d": shape(5120, 27648, 40, 8)}
    exact = {k: (s, profile_of(s, RATES)) for k, s in shapes.items()}
    rows = estimate.leave_one_out(exact)
    assert [r["shape_key"] for r in rows] == ["a", "b", "c", "d"] and all(abs(r["decode_error"]) < 1e-9 for r in rows)
    g = estimate.gate(rows)
    assert g["ok"] and g["n"] == 4 and estimate.confidence(g) == "estimated"
    off = dict(exact, d=(shapes["d"], profile_of(shapes["d"], {t: 2 * r for t, r in RATES.items()})))      # one host shape off the line
    bad = estimate.gate(estimate.leave_one_out(off))
    assert not bad["ok"] and bad["median_abs_error"] > 0.15 and estimate.confidence(bad) == "estimated, low confidence"
    assert estimate.confidence(None) == "estimated, low confidence"


def test_two_estimates_are_not_a_check():
    shapes = {"a": shape(), "b": shape(3584, 18944, 28, 4)}
    g = estimate.gate(estimate.leave_one_out({k: (s, profile_of(s, RATES)) for k, s in shapes.items()}))
    assert g["n"] == 2 and g["median_abs_error"] < 1e-9 and not g["ok"]


def test_a_row_without_an_estimate_says_why():
    a, qa = shape(), shape(qtypes=q4(shape()))
    rows = estimate.leave_one_out({"a": (a, profile_of(a, RATES)), "qa": (qa, profile_of(qa, RATES))})
    assert all("error" in r and "decode_error" not in r for r in rows)
    assert estimate.gate(rows) == {"n": 0, "median_abs_error": None, "limit": 0.15, "min_n": 3, "family": None, "ok": False}


def test_the_gate_is_per_family_so_good_quantized_estimates_do_not_vouch_for_plain_ones():
    plain = {k: shape(*a) for k, a in (("a", ()), ("b", (3584, 18944, 28, 4)), ("c", (896, 4864, 14, 2)))}
    quant = {"q" + k: shape(*a, qtypes=q4(shape(*a))) for k, a in (("a", ()), ("b", (3584, 18944, 28, 4)), ("c", (896, 4864, 14, 2)), ("d", (5120, 27648, 40, 8)))}
    assert estimate.shape_family(plain["a"]) == "plain" and estimate.shape_family(quant["qa"]) == "quant"
    rec = {k: (s, profile_of(s, RATES)) for k, s in quant.items()}
    for k, s in plain.items():                                  # the plain shapes of this host do not follow one rate: each is off by its own factor
        rec[k] = (s, profile_of(s, {t: {"a": 1.0, "b": 0.6, "c": 1.6}[k] * r for t, r in RATES.items()}))
    rows = estimate.leave_one_out(rec)
    assert {r["shape_key"]: r["family"] for r in rows} == {**{k: "plain" for k in plain}, **{k: "quant" for k in quant}}
    whole, p, q = estimate.gate(rows), estimate.gate(rows, family="plain"), estimate.gate(rows, family="quant")
    assert whole["ok"] and whole["n"] == 7                      # the median over all seven hides the three plain ones
    assert q["ok"] and q["n"] == 4 and q["family"] == "quant" and estimate.confidence(q) == "estimated"
    assert not p["ok"] and p["n"] == 3 and p["median_abs_error"] > 0.15 and estimate.confidence(p) == "estimated, low confidence"


# ---- checks at request time ------------------------------------------------------------------------------------------------
LINK = {"rtt_ms": 4.0, "mb_per_s": 30.0, "time": NOW - 3600}


def test_a_link_is_kept_until_it_is_old_or_its_round_trip_moved():
    assert checks.link_action(LINK, 4.5, NOW) == ("keep", None)
    assert checks.link_action(LINK, 5.99, NOW) == ("keep", None) and checks.link_action(LINK, 2.01, NOW) == ("keep", None)
    assert checks.link_action(LINK, 6.1, NOW) == ("probe", "the round trip moved by 52 percent (4.00 to 6.10 ms)")
    assert checks.link_action(LINK, 1.9, NOW)[0] == "probe"
    assert checks.link_action(LINK, None, NOW) == ("keep", None)                    # no round trip now: the age decides
    assert checks.link_action(dict(LINK, time=NOW - 7 * 3600), 4.0, NOW) == ("probe", "older than 6 hours")
    assert checks.link_action(None, 4.0, NOW) == ("probe", "no link record")


def test_what_the_plan_keeps_of_a_host_probe_and_what_it_says():
    up = checks.host_result({"state": {"power": "battery"}, "ram": {"available_bytes": 8 << 30}}, seconds=0.4)
    assert up == {"reachable": True, "power": "battery", "free_bytes": 8 << 30, "s": 0.4}
    down = checks.host_result(None, "TimeoutExpired", 3.0)
    assert down == {"reachable": False, "error": "TimeoutExpired", "s": 3.0}
    lines = checks.notes({"m5": checks.host_result({"state": {"power": "ac"}}), "air": up, "gtx": down},
                         {"m5 - air": {"probed": True, "why": "older than 6 hours"}, "m5 - gtx": {"probed": False, "why": None}})
    assert lines == ["Left out, no answer at request time: gtx (TimeoutExpired).",
                     "On battery: air. The plan stands; the run record will mark the run not valid.",
                     "Links probed again before planning: m5 - air (older than 6 hours)."]
    assert checks.notes({"m5": checks.host_result({})}, {}) == []


# ---- the path the planner reads ----------------------------------------------------------------------------------------------
BY_PATH = {"a -> b": {"lan": {"rtt_ms": 1.0}, "relay": {"rtt_ms": 40.0}},
           "a -> c": {"relay": {"rtt_ms": 50.0}, "reverse": {"rtt_ms": 20.0}, "mapped": {"rtt_ms": 22.0}},
           "a -> d": {"relay": {"rtt_ms": 60.0}}}


def test_the_link_of_the_path_a_run_takes():
    every = pick_links(BY_PATH, ("lan", "mapped", "reverse", "relay"))
    assert {k: v["path"] for k, v in every.items()} == {"a -> b": "lan", "a -> c": "mapped", "a -> d": "relay"}
    assert every["a -> c"]["rtt_ms"] == 22.0
    assert {k: v["path"] for k, v in pick_links(BY_PATH, ("lan", "relay")).items()} == {"a -> b": "lan", "a -> c": "relay", "a -> d": "relay"}
    assert {k: v["path"] for k, v in pick_links(BY_PATH, ("reverse", "relay")).items()} == {"a -> b": "relay", "a -> c": "reverse", "a -> d": "relay"}


def test_a_lan_run_reads_lan_links_only():
    assert set(pick_links(BY_PATH)) == {"a -> b"} and pick_links(BY_PATH)["a -> b"] == {"rtt_ms": 1.0, "path": "lan"}
    assert pick_links({}) == {} and pick_links(None) == {}


# ---- the review of part 1 (REVIEW_CODEX.md) ------------------------------------------------------------------------------------
def test_h1_identity_names_what_is_wrong_and_what_could_not_be_compared():
    rec = dict(REC, host="M5-Mac", shape_key="k7", torch_threads=8)
    inv = dict(INV, hostname="m5-mac")
    assert freshness.identity(rec, "mps", {"k7"}, inv) == ([], [])                          # the machine name is compared without case
    assert freshness.identity(rec, "mps:0", {"k7", "k7t"}, inv) == ([], [])
    assert freshness.identity(rec, "cpu", {"k7"}, inv, 8)[0] == ["measured on mps, the run uses cpu"]
    assert freshness.identity(rec, "mps", {"k15"}, inv)[0] == ["measured for another shape (k7)"]
    assert freshness.identity(rec, "mps", {"k7"}, dict(inv, hostname="Air"))[0] == ["measured on the machine M5-Mac, the host is the machine Air"]
    cpu = dict(rec, device="cpu")
    assert freshness.identity(cpu, "cpu", {"k7"}, inv, 8) == ([], [])
    assert freshness.identity(cpu, "cpu", {"k7"}, inv, 4)[0] == ["measured with 8 threads, the run uses 4"]
    assert freshness.identity(cpu, "cpu", {"k7"}, inv, None) == ([], ["the thread count"])
    assert freshness.identity(rec, "mps", {"k7"}, inv, 4) == ([], [])                       # threads say nothing about a GPU record
    bare = {"time": NOW}
    assert freshness.identity(bare, "mps", {"k7"}, inv) == ([], ["the device", "the shape", "the machine", "torch"])
    assert freshness.identity(rec, "mps", {"k7"}, None) == ([], ["the machine", "torch"])
    assert freshness.identity(rec, "mps", None, inv) == ([], [])                            # a device summary has no shape


def test_h1_a_cpu_record_on_a_gpu_host_is_not_a_device_change():
    inv = {"torch": "2.14.1", "device": "cuda:0", "hardware": "GTX 1070", "device_kinds": ["cuda", "cpu"]}
    cpu = dict(REC, device="cpu", hardware="Intel i7")
    assert freshness.record_stale(cpu, NOW, COMP, inv) == []                                # the host still has a cpu; the hardware id is of the cuda device
    assert freshness.record_stale(dict(REC, device="mps"), NOW, COMP, inv) == ["the device changed (mps to cuda)"]
    assert freshness.record_stale(dict(REC, device="cuda:0", hardware="GTX 1060"), NOW, COMP, inv) == ["the device changed (GTX 1060 to GTX 1070)"]


def test_m5_a_clock_ahead_or_a_time_that_is_not_a_number_never_keeps_a_record_fresh():
    assert freshness.record_stale(dict(REC, time=NOW - 30 * DAY), NOW, COMP, INV) == []                 # the boundaries stay inclusive
    assert freshness.record_stale(dict(REC, time=NOW - 30 * DAY - 1), NOW, COMP, INV) == ["older than 30 days"]
    assert freshness.link_stale({"time": NOW - 6 * 3600}, NOW) == [] and freshness.link_stale({"time": NOW - 6 * 3600 - 1}, NOW) == ["older than 6 hours"]
    for bad in (float("nan"), float("inf"), "yesterday", True):
        assert freshness.record_stale(dict(REC, time=bad, _t=NOW - 5), NOW, COMP, INV) == ["the time of the record is not a number"], bad
        assert freshness.link_stale({"time": bad, "_t": NOW - 5}, NOW) == ["the time of the record is not a number"], bad
        assert freshness.measured_at({"time": bad, "_t": NOW - 5}) == NOW - 5
    assert freshness.measured_at({"time": float("nan")}) is None and freshness.record_stale({"compute_sha256": COMP, "_t": float("nan")}, NOW, COMP) == ["older than 30 days"]
    ahead = dict(REC, time=NOW + 90 * DAY, _t=NOW - 40 * DAY)                              # written 40 days ago by a host whose clock ran 90 days ahead
    assert freshness.measured_at(ahead) == NOW - 40 * DAY                                  # never later than its row
    assert freshness.record_stale(ahead, NOW, COMP, INV) == ["the clock of the host was 130 days ahead when it measured", "older than 30 days"]
    assert freshness.record_stale(dict(REC, time=NOW + 3600), NOW, COMP, INV) == ["the clock of the host was 60 minutes ahead when it measured"]
    assert freshness.link_stale({"time": NOW + 3600, "_t": NOW - 60}, NOW) == ["the clock of the host was 61 minutes ahead when it measured"]
    assert freshness.record_stale(dict(REC, time=NOW + 200, _t=NOW), NOW, COMP, INV) == []               # a few minutes of skew is not a rule
    assert freshness.record_stale(dict(REC, time=NOW - 100, _t=NOW - 50), NOW, COMP, INV) == []
    assert freshness.age_text(-5) == "0 s old"


def test_h4_a_pair_has_one_path_and_only_one_it_may_take_now():
    by = {"a -> b": {"lan": {"rtt_ms": 1.0, "mb_per_s": 100.0}, "relay": {"rtt_ms": 40.0, "mb_per_s": 2.0}},
          "b -> a": {"relay": {"rtt_ms": 41.0, "mb_per_s": 2.0}}}
    got = pick_links(by, ("lan", "relay"))
    assert {k: (v["path"], v["mb_per_s"]) for k, v in got.items()} == {"a -> b": ("relay", 2.0), "b -> a": ("relay", 2.0)}     # one connection, one path
    both = dict(by, **{"b -> a": dict(by["b -> a"], lan={"rtt_ms": 1.1, "mb_per_s": 90.0})})
    assert {v["path"] for v in pick_links(both, ("lan", "relay")).values()} == {"lan"}
    away = pick_links(both, ("lan", "relay"), lan_ok=lambda a, b: False)                    # not in one home now: the run's ladder skips the LAN step
    assert {v["path"] for v in away.values()} == {"relay"}
    assert pick_links(both, ("lan",), lan_ok=lambda a, b: False) == {}
    assert {v["path"] for v in pick_links(both, ("lan", "relay"), skip={("b", "a"): {"lan"}}).values()} == {"relay"}          # a probe just failed on lan
    dead = dict(both, **{"a -> b": dict(both["a -> b"], lan={"failed": "connection refused", "time": NOW})})
    assert {k: v["path"] for k, v in pick_links(dead, ("lan", "relay")).items()} == {"a -> b": "relay", "b -> a": "relay"}       # a failed probe is not a link
    one = {"a -> b": {"lan": {"rtt_ms": 1.0, "mb_per_s": 100.0}}, "b -> a": {"relay": {"rtt_ms": 41.0, "mb_per_s": 2.0}}}
    assert {k: v["path"] for k, v in pick_links(one, ("lan", "relay")).items()} == {"a -> b": "lan", "b -> a": "relay"}         # no common path: each its own


def test_h4_two_directions_on_two_paths_are_printed_apart():
    from types import SimpleNamespace
    from nocturne.placement import paths
    stages = [SimpleNamespace(hosts=["a"], shares=[1.0], layers=(0, 2), embed=True, head=False), SimpleNamespace(hosts=["b"], shares=[1.0], layers=(2, 4), embed=False, head=True)]
    links = {"a -> b": {"rtt_ms": 1.0, "mb_per_s": 100.0, "path": "lan"}, "b -> a": {"rtt_ms": 41.0, "mb_per_s": 2.0, "path": "relay"}}
    t = paths.pair_table(stages, "a", links)
    assert t[0]["path"] == "mixed" and t[0]["paths"] == ["lan", "relay"] and t[0]["mb_per_s"] == [100.0, 2.0]
    lines = paths.text(t, [])
    assert lines[:2] == ["a -> b: lan, 100.00 MB/s, round trip 1.0 ms", "b -> a: relay, 2.00 MB/s, round trip 41.0 ms"]
    assert any(x.startswith("warning: 1 of 1 pairs are relayed") for x in lines)
    src = {"links": {"a -> b": {"source": "registry", "path": "lan", "age_s": 60, "stale": []}, "b -> a": {"source": "registry", "path": "relay", "age_s": 60, "stale": []}}}
    assert freshness.source_lines(src) == ["a -> b: lan link from the registry, 60 s old", "b -> a: relay link from the registry, 60 s old"]
    same = paths.pair_table(stages, "a", {k: dict(v, path="lan") for k, v in links.items()})
    assert same[0]["path"] == "lan" and paths.text(same, []) == ["a - b: lan, 100.00 / 2.00 MB/s each way, round trip 1.0 ms"]


def test_h4_a_probe_that_wrote_no_link_is_not_called_probed():
    assert checks.probe_result(None) == {"probed": True}                                      # a LAN probe wrote its link, or raised
    ok = checks.probe_result({"by_path": {"a -> b": {"relay": {}}}, "failed": {("a", "b", "lan"): "not in the same home"}})
    assert ok == {"probed": True, "failed": {"lan": "not in the same home"}}
    none = checks.probe_result({"by_path": {}, "failed": {("a", "b", "lan"): "timed out", ("a", "b", "relay"): "no relay"}})
    assert none["probed"] is False and none["failed"] == {"lan": "timed out", "relay": "no relay"}
    assert none["error"] == "no path gave a link: lan: timed out; relay: no relay"
    assert checks.probe_result({"by_path": {}, "failed": {}})["error"] == "no path gave a link: the probe wrote nothing"


# ---- what the mutation check of part 7 left alive (experiments/session14_trust/VERIFY_DASHBOARD.md) ------------------------
def test_a_kept_probe_answer_is_young_has_a_time_and_carries_no_field_of_the_registry():
    row = {"ram": {"available_bytes": 5}, "_t": NOW - 30.0, "_source": "request", "_id": 7}
    assert checks.kept(row, NOW, keep_s=60.0) == ({"ram": {"available_bytes": 5}}, 30.0)
    assert checks.kept(dict(row, _t=NOW + 5.0), NOW, keep_s=60.0) is None          # written by a clock ahead of this one: not an answer of now
    assert checks.kept({"ram": {"available_bytes": 5}}, NOW, keep_s=60.0) is None   # no time: its age is not known
    assert checks.kept(dict(row, _t=NOW - 60.0), NOW, keep_s=60.0) is None and checks.kept(None, NOW) is None


def test_every_kind_of_a_profile_is_held_to_the_rule_and_two_timings_are_compared_by_the_smaller():
    ok = {"decode_ms": 20.0, "raw_ms": {"decode_1": 21.0, "decode_3": 61.0}}
    bad = {"decode_ms": 20.0, "raw_ms": {"decode_1": 160.0, "decode_3": 200.0}}
    assert freshness.contradictions({"kinds": [ok, ok]}) == []
    why = freshness.contradictions({"kinds": [ok, bad]})                              # the second kind alone contradicts itself
    assert len(why) == 1 and why[0].startswith("kind 2: one layer took 160.0 ms")
    # 40 ms in the slope test and 70 ms alone: 30 ms apart, more than half of the smaller (20 ms), less than half of the larger (35 ms)
    alone = freshness.contradictions({"kinds": [{"decode_ms": 39.0, "raw_ms": {"decode_1": 40.0, "decode_3": 118.0}}], "alone_ms": 70.0})
    assert alone == ["the one layer step took 40.0 ms in the slope test and 70.0 ms alone"]
    assert freshness.contradictions({"kinds": [{"decode_ms": 39.0, "raw_ms": {"decode_1": 40.0, "decode_3": 118.0}}], "alone_ms": 58.0}) == []
