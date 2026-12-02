import pytest

from nocturne.placement.auto import GB, Manifest, Peer, Policy, candidates, choose, proportional

# 10 layers of 1 GB, a 0.5 GB vocabulary matrix at each end, 0.5 GB of workspace per rank: one rank plans 11.5 GB
M = Manifest(model="~/m/M.gguf", n_layers=10, layer_bytes=0.9 * GB, kv_layer_bytes=0.1 * GB, vocab_bytes=0.5 * GB, workspace_bytes=0.5 * GB)
BIG, MID, CUDA, CUDA2 = Peer("big", "mps", 12.0), Peer("mid", "mps", 6.0), Peer("gpu", "cuda", 5.0), Peer("gpu2", "cuda", 5.0)


def by_mode(cands):
    return {c.mode: c for c in cands}


def layers_of(c):
    return [tuple(s["layers"]) for s in c.placement["stages"]]


def test_proportional_respects_caps_and_minimum():
    assert proportional(10, [2, 1], [100, 100]) == [7, 3]
    assert proportional(10, [2, 1], [4, 100]) == [4, 6]
    assert proportional(3, [9, 1, 1], [9, 9, 9]) == [1, 1, 1]
    assert proportional(10, [1, 1], [4, 5]) is None and proportional(1, [1, 1], [5, 5]) is None
    assert sum(proportional(64, [16.7, 10.6, 7.2, 7.2], [29, 18, 12, 11])) == 64


def test_one_rank_when_the_model_fits_on_the_requester():
    cands = candidates([BIG, MID, CUDA], M)
    i, why = choose(cands)
    assert cands[i].mode == "single" and cands[i].hosts == ["big"] and "no split is needed" in why
    assert cands[i].placement["coordinator"] == {"host": "big"} and layers_of(cands[i]) == [(0, 10)]


def test_auto_takes_the_fewest_machines_and_pp_when_nothing_is_measured():
    small = Peer("small", "mps", 8.0)
    cands = candidates([small, CUDA, MID, CUDA2], M)
    c = by_mode(cands)
    assert not c["single"].feasible and c["PP"].feasible and c["PP"].hosts == ["small", "mid"]
    assert layers_of(c["PP"])[0][0] == 0 and layers_of(c["PP"])[-1][1] == 10
    st = c["PP"].placement["stages"]
    assert st[0].get("embed") and st[-1].get("lm_head") and st[0]["ranks"][0]["host"] == "small"
    for host, gb in c["PP"].estimate_gb.items():
        assert gb <= {"small": 8.0, "mid": 6.0}[host]
    i, why = choose(cands)
    assert cands[i].mode == "PP" and "does not fit on small alone" in why and "fewest blocking waits" in why


def test_auto_follows_the_expected_time_among_the_splits_that_fit():
    small = Peer("small", "mps", 8.0)
    cands = candidates([small, MID, CUDA], M)
    assert by_mode(cands)["TP"].feasible and by_mode(cands)["TP"].hosts == ["small", "mid"]
    i, why = choose(cands, expected={"PP": 1.3, "TP": 1.1, "hybrid": 2.0})
    assert cands[i].mode == "TP" and "1.1x one rank" in why
    i, _ = choose(cands, expected={"PP": 1.3, "TP": 8.0})
    assert cands[i].mode == "PP"


def test_pp_stages_are_contiguous_and_within_budget():
    c = by_mode(candidates([Peer("a", "mps", 4.0), CUDA, CUDA2, MID], M, Policy(split="PP")))["PP"]
    assert c.feasible and c.hosts == ["a", "mid", "gpu", "gpu2"]
    spans = layers_of(c)
    assert all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1)) and spans[0][0] == 0 and spans[-1][1] == 10
    for st in c.placement["stages"]:
        r = st["ranks"][0]
        need = (st["layers"][1] - st["layers"][0]) * M.per_layer + M.workspace_bytes + M.vocab_bytes * (bool(st.get("embed")) + bool(st.get("lm_head")))
        assert need <= r["budget_gb"] * GB and r["port"] == 50070


def test_tp_needs_one_device_type_and_hybrid_needs_a_partner():
    forced = by_mode(candidates([BIG, MID, CUDA], M, Policy(split="TP")))
    assert not forced["TP"].feasible and "gpu is not mps" in forced["TP"].reason
    assert choose(list(forced.values()), "TP")[0] is None
    h = by_mode(candidates([BIG, MID, CUDA], M, Policy(split="hybrid")))["hybrid"]
    assert h.feasible and [len(s["ranks"]) for s in h.placement["stages"]] == [2, 1] and h.hosts == ["big", "mid", "gpu"]
    assert [r["host"] for r in h.placement["stages"][0]["ranks"]] == ["big", "mid"] and h.placement["stages"][-1]["lm_head"]
    lonely = by_mode(candidates([BIG, CUDA, CUDA2], M, Policy(split="hybrid")))["hybrid"]
    assert not lonely.feasible and "no second mps machine" in lonely.reason
    assert not by_mode(candidates([BIG, MID], M, Policy(split="hybrid")))["hybrid"].feasible


def test_nothing_fits_names_every_reason():
    tiny = [Peer("a", "mps", 3.0), Peer("b", "mps", 3.0), Peer("c", "cuda", 3.0)]
    cands = candidates(tiny, M)
    assert not any(c.feasible for c in cands)
    i, why = choose(cands)
    assert i is None and "no split fits" in why and "PP:" in why


def test_a_machine_with_no_room_for_one_layer_is_left_out():
    cands = candidates([Peer("a", "mps", 8.0), Peer("crumb", "mps", 1.2), MID], M)
    assert by_mode(cands)["PP"].hosts == ["a", "mid"]


def test_margin_shrinks_what_a_machine_takes():
    a = by_mode(candidates([Peer("a", "mps", 8.0), MID], M, Policy(split="PP")))["PP"]
    b = by_mode(candidates([Peer("a", "mps", 8.0), MID], M, Policy(split="PP", margin=0.2)))["PP"]
    assert a.feasible and not b.feasible
