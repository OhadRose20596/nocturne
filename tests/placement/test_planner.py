"""The partition planner (session 12), pure parts: cost.py, sim.py, search.py, table.py on synthetic hosts with known
answers. No torch: runs under either Python. The engine side is tests/bench/test_session12_planner.py."""
import dataclasses
import itertools
import random

import pytest

from nocturne.placement import table
from nocturne.placement.cost import (FRAME_HEADER, Constants, HostProfile, Link, Shape, Stage, World, allreduce_ms, allreduces, busy_ms,
                                     bytes_per_token, held_ms, hop_frames, hop_ms, hops_ms, layers_ms, link_ms, rank_compute_ms, rate, recommend_k,
                                     stage_ms, tau1_ms, ttft_ms)
from nocturne.placement.search import (GB, MORE_HOSTS, NO_GROUP, SLOWER, Host, ModelBytes, Options, brute_partition, choose, fits_one,
                                       group_heads, layout_candidate, partition, placement_of, rank_footprint, search, stage_bytes,
                                       subset_candidates)
from nocturne.placement.sim import simulate

ZERO = Constants(alpha=0.0, delta_ms=0.0, hop_rtt=0.0, hop_fixed_ms=0.0, tp_fixed_ms=0.0, pair_step=1.6)


def world(speeds: dict, rtt: float = 2.0, mb: float = 100.0, const: Constants = Constants(), hidden: int = 1000, n_layers: int = 12, **prof) -> World:
    """Hosts by their decode ms per layer; every link has the same round trip and rate."""
    profiles = {h: HostProfile(h, c, prof.get("prefill_ms", 0.0), prof.get("head_ms", 0.0), prof.get("embed_ms", 0.0),
                               prof.get("step_ms", 0.0), prof.get("contention", {}).get(h, 1.0)) for h, c in speeds.items()}
    links = {(a, b): Link(rtt, mb) for a in speeds for b in speeds if a != b}
    return World(profiles, links, Shape(n_layers, hidden), const)


# 12 layers of 1 GB, KV 0.01 GB per layer and slot, embedding and head 0.2 GB each, 0.1 GB of work space per rank
MB = ModelBytes(model="synthetic", layer_bytes=tuple([1.0 * GB] * 12), kv_layer_bytes=0.01 * GB, embed_bytes=0.2 * GB, head_bytes=0.2 * GB,
                workspace_bytes=0.1 * GB, n_heads=12, n_kv_heads=12)


def pp(*parts):
    """pp(("a", 0, 6), ("b", 6, 12)): a pipeline, the embedding on the first stage and the head on the last."""
    return [Stage((h,), (a, b), embed=i == 0, head=i == len(parts) - 1) for i, (h, a, b) in enumerate(parts)]


# ---- cost.py -------------------------------------------------------------------------------------------------------------
def test_a_pipeline_stage_costs_its_layers_the_head_the_embedding_and_the_fixed_time():
    w = world({"a": 2.0}, head_ms=5.0, embed_ms=1.0, step_ms=0.5)
    assert stage_ms(Stage(("a",), (0, 6)), w) == pytest.approx(6 * 2.0 + 0.5)
    assert stage_ms(Stage(("a",), (0, 6), embed=True), w) == pytest.approx(12.0 + 1.0 + 0.5)
    assert stage_ms(Stage(("a",), (0, 12), embed=True, head=True), w) == pytest.approx(24.0 + 1.0 + 5.0 + 0.5)


def test_layer_times_may_differ_per_layer_and_a_prefill_step_adds_a_time_per_further_token():
    p = HostProfile("a", (1.0, 2.0, 3.0, 4.0), (0.1, 0.1, 0.2, 0.2))
    assert layers_ms(p, 1, 3) == pytest.approx(5.0)
    assert layers_ms(p, 1, 3, tokens=11) == pytest.approx(5.0 + 10 * 0.3)
    assert layers_ms(HostProfile("b", 2.0, 0.5), 0, 4, tokens=1) == pytest.approx(8.0)


def test_an_all_reduce_costs_alpha_round_trips_its_bytes_on_the_slowest_link_and_delta():
    w = world({"a": 1.0, "b": 1.0, "c": 1.0}, const=Constants(alpha=0.7, delta_ms=0.4), hidden=1000)
    w.links[("a", "c")] = Link(10.0, 5.0)           # the slowest link of the group decides both terms
    frame = 1000 * 2 + FRAME_HEADER
    assert allreduce_ms(("a", "b"), w) == pytest.approx(0.7 * 2.0 + frame / (100.0 * 1e6) * 1e3 + 0.4)
    assert allreduce_ms(("a", "b", "c"), w) == pytest.approx(0.7 * 10.0 + 2 * frame / (5.0 * 1e6) * 1e3 + 0.4)
    assert allreduce_ms(("a",), w) == 0.0
    assert allreduces(Stage(("a", "b"), (0, 28), (0.5, 0.5), embed=True)) == 57 and allreduces(Stage(("a", "b"), (4, 10), (0.5, 0.5))) == 12
    assert allreduces(Stage(("a",), (0, 28), embed=True)) == 0


def test_a_tp_stage_waits_for_its_slowest_rank_and_pays_every_all_reduce():
    w = world({"a": 1.0, "b": 4.0}, const=Constants(alpha=1.0, delta_ms=0.0, tp_fixed_ms=0.0), hidden=1000)
    st = Stage(("a", "b"), (0, 10), (0.6, 0.4))
    a = allreduce_ms(("a", "b"), w)
    assert rank_compute_ms(st, 0, w) == pytest.approx(0.6 * 10 * 1.0) and rank_compute_ms(st, 1, w) == pytest.approx(0.4 * 10 * 4.0)
    assert stage_ms(st, w) == pytest.approx(16.0 + 20 * a)
    w.const = Constants(alpha=1.0, delta_ms=0.0, tp_fixed_ms=3.0)
    assert stage_ms(st, w) == pytest.approx(16.0 + 20 * 3.0 + 20 * a)        # the fixed time of an all-reduce is compute of the rank


def test_hops_follow_the_layout_and_one_rank_has_none():
    c = Constants(hop_rtt=0.5, hop_fixed_ms=0.1)
    w = world({"a": 1.0, "b": 1.0, "c": 1.0}, rtt=4.0, mb=10.0, const=c, hidden=1000)
    frame = 1000 * 2 + FRAME_HEADER
    assert hop_ms("a", "b", w, frame) == pytest.approx(0.5 * 4.0 + 0.1 + frame / 1e7 * 1e3)
    assert hops_ms(pp(("a", 0, 12)), w) == [0.0, 0.0]
    h = hops_ms(pp(("a", 0, 4), ("b", 4, 8), ("c", 8, 12)), w)
    assert h[0] == 0.0 and h[1] == h[2] == pytest.approx(hop_ms("a", "b", w, frame)) and h[3] == pytest.approx(hop_ms("c", "a", w, FRAME_HEADER))
    back = hops_ms(pp(("a", 0, 6), ("b", 6, 9), ("a", 9, 12)), w)[-1]       # the last stage is another process on the coordinator's host
    assert 0 < back < 0.5                                                     # a loopback hop: the fixed time and little else
    assert tau1_ms(pp(("a", 0, 4), ("b", 4, 8), ("c", 8, 12)), w) == pytest.approx(12.0 + sum(h))


def test_busy_time_counts_contention_only_for_a_host_with_two_stages():
    w = world({"a": 1.0, "b": 2.0}, contention={"a": 1.5, "b": 3.0})
    assert busy_ms(pp(("a", 0, 6), ("b", 6, 12)), w) == pytest.approx({"a": 6.0, "b": 12.0})
    il = pp(("a", 0, 3), ("b", 3, 6), ("a", 6, 9), ("b", 9, 12))
    assert busy_ms(il, w) == pytest.approx({"a": 6.0 * 1.5, "b": 12.0 * 3.0})
    tp = [Stage(("a", "b"), (0, 12), (0.5, 0.5), True, True)]
    assert held_ms(tp, w)["a"] == held_ms(tp, w)["b"] == pytest.approx(stage_ms(tp[0], w))       # a TP rank is held for the whole stage


def test_the_rate_is_the_smallest_of_three_terms_and_names_it():
    w = world({"a": 10.0, "b": 10.0}, rtt=0.0, mb=1000.0, const=ZERO)
    st = pp(("a", 0, 6), ("b", 6, 12))
    r1, r4 = rate(st, w, 1), rate(st, w, 4)
    assert r1.tokens_per_s == pytest.approx(1e3 / tau1_ms(st, w)) and r1.limit == "requests"
    assert r4.tokens_per_s == pytest.approx(1e3 / 60.0) and r4.limit in ("host a", "host b") and "computes 60 ms" in r4.why
    slow = world({"a": 1.0, "b": 1.0}, rtt=0.0, mb=0.001, const=ZERO, hidden=1000)        # 2024 bytes at 1 kB/s: 2 s per token on a -> b
    r = rate(st, slow, 8)
    assert r.limit == "link a -> b" and r.tokens_per_s == pytest.approx(1e3 / link_ms(st, slow)[("a", "b")])


def test_the_recommended_k_is_the_smallest_that_reaches_ninety_percent():
    w = world({"a": 10.0, "b": 10.0}, rtt=0.0, const=ZERO)
    st = pp(("a", 0, 6), ("b", 6, 12))
    rates = [rate(st, w, k) for k in range(1, 5)]
    assert [r.tokens_per_s for r in rates] == pytest.approx([8.33, 16.67, 16.67, 16.67], abs=0.02) and recommend_k(rates) == 2
    assert recommend_k([rates[0], None, None]) == 1 and recommend_k([None]) is None


def test_bytes_per_token_match_the_engine_numbers_of_session_11():
    w = world({"m5": 1, "gtx": 1, "air": 1}, hidden=3584, n_layers=28)
    assert bytes_per_token(pp(("m5", 0, 10), ("gtx", 10, 22), ("air", 22, 28)), w) == 14384          # P3: measured 14,400 with the head frame
    assert bytes_per_token([Stage(("m5", "gtx", "air"), (0, 28), (0.36, 0.39, 0.25), True, True)], w) == 2459664      # T3: measured 2,459,750


def test_time_to_first_token_is_one_prefill_step():
    w = world({"a": 2.0}, prefill_ms=0.1, const=ZERO)
    assert ttft_ms(pp(("a", 0, 12)), w, 51) == pytest.approx(12 * 2.0 + 50 * 12 * 0.1)


# ---- sim.py --------------------------------------------------------------------------------------------------------------
def test_one_request_on_one_rank_takes_a_prefill_step_and_its_decode_steps():
    w = world({"a": 2.0}, prefill_ms=0.1, const=ZERO)
    s = simulate(pp(("a", 0, 12)), w, [(51, 5)])
    assert s["wall_s"] * 1e3 == pytest.approx(84.0 + 4 * 24.0) and s["tokens"] == 5
    assert s["ttft_ms_mean"] == pytest.approx(84.0) and s["ms_per_decode_step"] == pytest.approx(24.0)


def test_requests_one_at_a_time_cost_tau1_per_step():
    w = world({"a": 2.0, "b": 3.0}, rtt=4.0, mb=50.0, const=Constants(hop_rtt=0.5, hop_fixed_ms=0.2))
    st = pp(("a", 0, 6), ("b", 6, 12))
    s = simulate(st, w, [(1, 4), (1, 3)])
    assert s["wall_s"] * 1e3 == pytest.approx(7 * tau1_ms(st, w)) and s["tokens_per_s"] == pytest.approx(1e3 / tau1_ms(st, w))


def test_a_long_workload_reaches_the_steady_rate_of_the_cost_model():
    w = world({"a": 5.0, "b": 5.0, "c": 5.0}, rtt=2.0, const=Constants(hop_rtt=0.5))
    st = pp(("a", 0, 4), ("b", 4, 8), ("c", 8, 12))
    for k in (1, 2, 3, 4, 6):
        s = simulate(st, w, [(1, 400)] * k, k)
        assert s["tokens_per_s"] == pytest.approx(rate(st, w, k).tokens_per_s, rel=0.03), k
    assert simulate(st, w, [(1, 400)] * 6, 6)["tokens_per_s"] == pytest.approx(1e3 / 20.0, rel=0.03)      # a host is the limit: 20 ms


def test_a_tp_stage_serves_one_request_at_a_time_unless_they_go_as_a_pair():
    w = world({"a": 1.0, "b": 1.0}, rtt=1.0, const=Constants(alpha=1.0, delta_ms=0.0, hop_rtt=0.0, pair_step=1.6))
    tp = [Stage(("a", "b"), (0, 12), (0.5, 0.5), True, True)]
    one, two = simulate(tp, w, [(1, 200)], 1), simulate(tp, w, [(1, 200)] * 2, 2)
    assert two["tokens_per_s"] == pytest.approx(one["tokens_per_s"], rel=0.02)
    pair = simulate(tp, w, [(1, 200)] * 2, 2, pair=True)
    assert pair["tokens_per_s"] == pytest.approx(one["tokens_per_s"] * 2 / 1.6, rel=0.03)
    assert rate(tp, w, 2, pair=True).tokens_per_s == pytest.approx(pair["tokens_per_s"], rel=0.03)


def test_two_stages_of_one_host_slow_each_other_by_its_contention_factor():
    il = pp(("a", 0, 3), ("b", 3, 6), ("a", 6, 9), ("b", 9, 12))
    free = simulate(il, world({"a": 5.0, "b": 5.0}, rtt=0.0, const=ZERO), [(1, 300)] * 4, 4)
    hard = simulate(il, world({"a": 5.0, "b": 5.0}, rtt=0.0, const=ZERO, contention={"a": 2.0, "b": 2.0}), [(1, 300)] * 4, 4)
    assert free["tokens_per_s"] == pytest.approx(1e3 / 30.0, rel=0.03)          # each host computes 30 ms per token
    assert hard["tokens_per_s"] == pytest.approx(free["tokens_per_s"] / 2.0, rel=0.05)      # every step finds its host busy: twice as long
    w = world({"a": 5.0, "b": 5.0}, rtt=0.0, const=ZERO, contention={"a": 2.5, "b": 2.5})
    assert rate(il, w, 1).tokens_per_s == pytest.approx(1e3 / tau1_ms(il, w)) and rate(il, w, 1).limit == "requests"      # one request never overlaps itself
    assert rate(il, w, 2).limit.startswith("host") and rate(il, w, 2).tokens_per_s == pytest.approx(1e3 / (2.5 * 30.0))
    assert held_ms(il, w, shared=False) == {"a": 30.0, "b": 30.0} and held_ms(il, w) == {"a": 75.0, "b": 75.0}
    alone = simulate(il, world({"a": 5.0, "b": 5.0}, rtt=0.0, const=ZERO, contention={"a": 2.0, "b": 2.0}), [(1, 300)], 1)
    assert alone["tokens_per_s"] == pytest.approx(1e3 / 60.0, rel=0.01)         # one request never meets itself: no contention


def test_the_simulation_ends_every_request_and_counts_every_token():
    rnd = random.Random(7)
    w = world({"a": 3.0, "b": 2.0, "c": 4.0}, rtt=3.0, prefill_ms=0.05)
    st = pp(("a", 0, 4), ("b", 4, 9), ("c", 9, 12))
    reqs = [(rnd.randint(1, 80), rnd.randint(1, 40)) for _ in range(17)]
    for k in (1, 2, 3, 5):
        s = simulate(st, w, reqs, k)
        assert s["tokens"] == sum(g for _, g in reqs) and len(s["requests"]) == 17
        assert all(r["start_ms"] <= r["first_token_ms"] <= r["end_ms"] for r in s["requests"])
        assert [(r["prompt_n"], r["n_gen"]) for r in s["requests"]] == reqs
    assert simulate(st, w, reqs, 3)["wall_s"] < simulate(st, w, reqs, 1)["wall_s"]
    with pytest.raises(ValueError):
        simulate(st, w, [], 1)
    with pytest.raises(ValueError):
        simulate(st, w, [(0, 3)], 1)


# ---- search.py: the split of the layers ---------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(12))
def test_the_dynamic_programme_finds_what_trying_every_split_finds(seed):
    rnd = random.Random(seed)
    n_layers, n_stages = rnd.randint(4, 10), rnd.randint(1, 4)
    speed = [rnd.uniform(0.5, 4.0) for _ in range(n_stages)]
    cap = [rnd.randint(2, n_layers) for _ in range(n_stages)]
    fixed = [rnd.uniform(0.0, 3.0) for _ in range(n_stages)]

    def cost(i, a, b):
        if b - a > cap[i]:
            return None
        t = (b - a) * speed[i] + fixed[i]
        return t, t + random.Random(seed * 1000 + i * 100 + a * 31 + b).uniform(0.0, 0.5)         # the sum term differs from the held term

    got, want = partition(n_layers, n_stages, cost), brute_partition(n_layers, n_stages, cost)
    assert [(round(m, 9), round(s, 9)) for m, s, _ in got] == [(round(m, 9), round(s, 9)) for m, s, _ in want]
    for m, s, cuts in got:
        cs = [cost(i, a, b) for i, (a, b) in enumerate(zip((0,) + cuts, cuts))]
        assert cuts[-1] == n_layers and max(c[0] for c in cs) == pytest.approx(m) and sum(c[1] for c in cs) == pytest.approx(s)
    if not want:
        assert sum(cap) < n_layers or n_stages > n_layers or got == []


def hosts(**budgets):
    return [Host(n, "cuda", gb) for n, gb in budgets.items()]


def layers_of(c):
    return [(s.hosts, s.layers) for s in c.stages]


def test_two_equal_hosts_get_an_even_split():
    w = world({"a": 5.0, "b": 5.0})
    for k in (1, 2, 3):
        res = search(hosts(a=8.0, b=8.0), "a", MB, w, Options(k=k))
        assert res.n_min == 2 and res.chosen.form == "PP" and layers_of(res.chosen) == [(("a",), (0, 6)), (("b",), (6, 12))], k
        assert res.chosen.stages[0].embed and res.chosen.stages[-1].head and res.chosen.chosen


def test_a_host_with_half_the_memory_gets_at_most_what_it_holds():
    w = world({"a": 5.0, "b": 1.0})                  # b is five times faster, and holds three layers
    res = search(hosts(a=10.0, b=3.5), "a", MB, w, Options(k=2))
    assert layers_of(res.chosen) == [(("a",), (0, 9)), (("b",), (9, 12))]
    assert res.chosen.memory_gb["b"][0] <= 3.5 and res.chosen.memory_gb["a"][0] <= 10.0


def test_a_faster_host_gets_more_layers_when_memory_allows():
    w = world({"a": 4.0, "b": 2.0}, rtt=0.5)
    res = search(hosts(a=11.0, b=11.0), "a", MB, w, Options(k=3))
    (_, la), (_, lb) = layers_of(res.chosen)
    assert la == (0, 4) and lb == (4, 12)             # 16 ms each: the largest held time is the smallest possible


def test_a_model_that_fits_on_the_requester_gives_one_rank_even_when_more_hosts_are_predicted_faster():
    w = world({"req": 10.0, "b": 1.0, "c": 1.0}, rtt=0.1)
    res = search(hosts(req=20.0, b=20.0, c=20.0), "req", MB, w, Options(k=3))
    assert res.n_min == 1 and res.chosen.form == "single" and res.chosen.hosts == ("req",) and len(res.chosen.stages) == 1
    assert res.chosen.bytes_per_token == 0 and res.chosen.placement["coordinator"] == {"host": "req"}
    faster = [c for c in res.candidates if c.feasible and c.n_hosts > 1 and c.objective > res.chosen.objective]
    assert faster and all(c.note == MORE_HOSTS and not c.chosen for c in faster)
    assert all(c.note == MORE_HOSTS for c in res.candidates if c.feasible and c.n_hosts > 1)


def test_the_chosen_group_has_n_min_hosts_with_the_requester_even_when_a_larger_group_is_predicted_faster():
    w = world({"req": 6.0, "b": 3.0, "c": 2.0}, rtt=0.2)
    res = search(hosts(req=5.0, b=9.6, c=9.6), "req", MB, w, Options(k=3))
    assert res.n_min == 2 and res.chosen.n_hosts == 2 and "req" in res.chosen.hosts
    assert res.chosen.hosts == ("req", "c")                               # the better partner
    assert res.chosen.stages[0].hosts[0] == "req" and res.chosen.stages[0].embed and res.requester == "req"
    three = [c for c in res.candidates if c.feasible and c.n_hosts == 3]
    assert three and max(c.objective for c in three) > res.chosen.objective        # more hosts would be faster: not chosen
    assert all(c.note == MORE_HOSTS for c in three)
    other = next(c for c in res.candidates if c.feasible and c.hosts == ("req", "b") and c.form == "PP")
    assert other.note == SLOWER and other.objective < res.chosen.objective
    assert all("req" in c.hosts and c.stages[0].hosts[0] == "req" for c in res.candidates if c.feasible)


def test_allow_extra_hosts_lifts_the_rule_and_says_so():
    w = world({"req": 6.0, "b": 3.0, "c": 2.0}, rtt=0.2)
    res = search(hosts(req=5.0, b=9.5, c=9.5), "req", MB, w, Options(k=3, allow_extra_hosts=True))
    assert res.n_min == 2 and res.chosen.n_hosts == 3 and res.allow_extra_hosts and "--allow-extra-hosts" in res.reason
    assert not any(c.note == MORE_HOSTS for c in res.candidates)
    off = search(hosts(req=5.0, b=9.5, c=9.5), "req", MB, w, Options(k=3))
    assert not off.allow_extra_hosts and "--allow-extra-hosts" not in off.reason and off.chosen.n_hosts == 2


def test_a_tp_group_is_chosen_only_when_no_pipeline_fits():
    w = world({"req": 2.0, "b": 2.0}, rtt=0.5)
    fits = search(hosts(req=8.0, b=8.0), "req", MB, w, Options(k=1))
    assert fits.chosen.form == "PP" and not fits.chosen.has_group
    grouped = [c for c in fits.candidates if c.feasible and c.has_group]
    assert grouped and all(c.note == NO_GROUP and not c.chosen for c in grouped)
    # the requester cannot hold the embedding and one layer, so no pipeline can start on it; a share of every layer fits
    big_embed = ModelBytes(model="e", layer_bytes=tuple([1.0 * GB] * 12), kv_layer_bytes=0.0, embed_bytes=3.0 * GB, head_bytes=0.2 * GB,
                           workspace_bytes=0.1 * GB, n_heads=12, n_kv_heads=12)
    res = search(hosts(req=3.0, b=20.0), "req", big_embed, w, Options(k=1))
    assert res.n_min == 2 and res.chosen.form == "TP" and res.chosen.has_group and res.chosen.hosts == ("req", "b")
    assert not any(c.feasible and not c.has_group for c in res.candidates)
    sh = res.chosen.stages[0].shares
    assert sh[0] < sh[1] and sum(sh) == pytest.approx(1.0) and res.chosen.memory_gb["req"][0] <= 3.0


def test_tp_shares_follow_speed_and_stop_at_memory():
    w = world({"a": 1.0, "b": 3.0})
    ha, hb = Host("a", "cuda", 20.0), Host("b", "cuda", 20.0)
    assert group_heads([ha, hb], 0, 12, True, True, MB, w, 1, 0.0) == [9, 3]            # three times faster: three times the heads
    tight = group_heads([Host("a", "cuda", 6.6), hb], 0, 12, True, True, MB, w, 1, 0.0)
    assert tight == [6, 6]                                                               # a holds half: 6.2 GB and the work space
    assert group_heads([Host("a", "cuda", 0.5), Host("b", "cuda", 0.5)], 0, 12, True, True, MB, w, 1, 0.0) is None
    k4 = ModelBytes(model="k", layer_bytes=MB.layer_bytes, kv_layer_bytes=MB.kv_layer_bytes, embed_bytes=MB.embed_bytes, head_bytes=MB.head_bytes,
                    workspace_bytes=MB.workspace_bytes, n_heads=12, n_kv_heads=12, head_unit=2)
    assert all(x % 2 == 0 for x in group_heads([ha, hb], 0, 12, True, True, k4, w, 1, 0.0))


def test_interleaving_loses_when_two_stages_on_one_gpu_cost_much():
    cheap = world({"a": 5.0, "b": 5.0}, rtt=0.0, const=ZERO)
    costly = world({"a": 5.0, "b": 5.0}, rtt=0.0, const=ZERO, contention={"a": 2.5, "b": 2.5})
    wl = [(1, 200)] * 4
    for w, loses in ((costly, True), (cheap, False)):
        res = search(hosts(a=8.0, b=8.0), "a", MB, w, Options(k=4), workload=wl)
        il = next(c for c in res.candidates if c.form == "interleaved")
        best_pp = max((c for c in res.candidates if c.form == "PP" and c.feasible), key=lambda c: c.objective)
        assert il.feasible and len(il.stages) == 4 and [s.hosts[0] for s in il.stages] == ["a", "b", "a", "b"]
        assert (il.objective < 0.8 * best_pp.objective) == loses
        if loses:
            assert res.chosen.form == "PP" and il.note == SLOWER


def test_k_is_lowered_to_what_the_kv_memory_of_the_group_holds():
    heavy = ModelBytes(model="kv", layer_bytes=tuple([1.0 * GB] * 12), kv_layer_bytes=0.12 * GB, embed_bytes=0.2 * GB, head_bytes=0.2 * GB,
                       workspace_bytes=0.1 * GB, n_heads=12, n_kv_heads=12)
    w = world({"a": 5.0, "b": 5.0})
    res = search(hosts(a=8.0, b=8.0), "a", heavy, w, Options(k=4))          # six layers: 6.3 GB and 0.72 GB per slot
    assert res.k_asked == 4 and res.k == 2 and res.chosen.k == 2 and "lowered from 4 to 2" in res.reason
    assert [r is not None for r in res.chosen.rates] == [True, True, False, False] and res.chosen.recommended_k == 2
    assert search(hosts(a=8.0, b=8.0), "a", MB, w, Options(k=4)).k == 4


def test_nothing_is_chosen_when_no_group_holds_the_model():
    res = search(hosts(a=3.0, b=3.0, c=3.0), "a", MB, world({"a": 1, "b": 1, "c": 1}), Options(k=1))
    assert res.chosen is None and res.n_min is None and "no group" in res.reason
    assert res.candidates and all(not c.feasible and c.note.startswith("not feasible") for c in res.candidates)
    with pytest.raises(ValueError):
        search(hosts(a=20.0), "zz", MB, world({"a": 1}), Options(k=1))
    with pytest.raises(ValueError):
        search(hosts(a=20.0), "a", MB, world({"a": 1}), Options(k=5, k_max=4))


def test_the_memory_check_has_the_last_word_and_a_margin_is_tried():
    w = world({"a": 5.0, "b": 5.0})
    hs = hosts(a=6.6, b=6.6)

    def strict(limit):
        def verify(stages, placement, k):
            tot = {}
            for st in stages:
                for h in st.hosts:
                    tot[h] = tot.get(h, 0.0) + stage_bytes(MB, st.layers[0], st.layers[1], st.embed, st.head, k)
            over = [h for h, v in tot.items() if v > limit * placement["host_budget_gb"][h] * GB]
            return {"ok": False, "error": f"over: {over}"} if over else {"ok": True, "hosts": {h: {"total": v, "budget": 6.6 * GB} for h, v in tot.items()}}
        return verify

    assert search(hs, "a", MB, w, Options(k=1)).chosen.margin == 0.0
    never = search(hs, "a", MB, w, Options(k=1), verify=strict(0.5))
    assert never.chosen is None and any("over: " in c.reason for c in never.candidates)
    # a six and six split plans 6.36 GB: the checker allows 97 percent of 6.6 GB, the byte model 100 percent; no margin helps here
    tight = search(hs, "a", MB, w, Options(k=1), verify=strict(0.96))
    assert tight.chosen is None and [c.margin for c in tight.candidates if c.form == "PP"] == [0.08]       # every margin was tried
    # a is five times faster, so with the whole budget it takes 7 layers (7.37 GB of 7.5). The checker allows 97 percent:
    # rejected. With 3 percent of every budget left free the split is six and six, and the checker accepts it.
    retry = search(hosts(a=7.5, b=8.0), "a", MB, world({"a": 1.0, "b": 5.0}), Options(k=1), verify=strict(0.97))
    assert retry.chosen.margin == 0.03 and [st.layers for st in retry.chosen.stages] == [(0, 6), (6, 12)]


def test_the_chosen_split_is_the_best_of_every_split_by_the_workload_rate():
    for speeds, budgets, workload in (({"a": 2.0, "b": 5.0}, {"a": 9.0, "b": 9.0}, [(40, 30), (20, 60), (64, 8)]),
                                      ({"a": 6.0, "b": 3.0}, {"a": 8.0, "b": 10.5}, [(30, 40)] * 5),
                                      ({"a": 4.0, "b": 4.0}, {"a": 7.5, "b": 9.5}, [(16, 50), (48, 20)])):
        w = world(speeds, rtt=3.0, prefill_ms=0.05, head_ms=2.0)
        hs = hosts(**budgets)
        res = search(hs, "a", MB, w, Options(k=2, interleave=False), workload)
        room = {h.name: h.budget_gb * GB for h in hs}
        best = max(simulate(pp(("a", 0, c), ("b", c, 12)), w, workload, 2)["tokens_per_s"] for c in range(1, 12)
                   if stage_bytes(MB, 0, c, True, False, 2) <= room["a"] and stage_bytes(MB, c, 12, False, True, 2) <= room["b"])
        assert res.chosen.form == "PP" and res.chosen.objective == pytest.approx(best)


def test_a_rank_costs_its_host_the_process_and_at_least_the_mps_heap():
    mbp = dataclasses.replace(MB, process_bytes={"cuda": 0.5 * GB, "mps": 0.3 * GB}, mps_floor=1.0 * GB)
    assert rank_footprint(mbp, "cuda:0", 5 * GB) == 5.5 * GB and rank_footprint(mbp, "mps", 0.5 * GB) == 1.3 * GB
    assert rank_footprint(mbp, "cpu", 2 * GB) == 2 * GB
    w = world({"a": 5.0, "b": 5.0})
    assert search(hosts(a=6.6, b=6.6), "a", MB, w).chosen is not None
    assert search(hosts(a=6.6, b=6.6), "a", mbp, w).chosen is None          # 6.36 GB planned and the process do not fit 6.6 GB


def test_a_pair_makes_a_tp_stage_longer_and_leaves_pipeline_stages_alone():
    w = world({"a": 4.0, "b": 4.0}, const=ZERO)
    tp = [Stage(("a", "b"), (0, 12), (0.5, 0.5), embed=True, head=True)]
    assert tau1_ms(tp, w, pair=True) - tau1_ms(tp, w) == pytest.approx(0.6 * stage_ms(tp[0], w))
    line = pp(("a", 0, 6), ("b", 6, 12))
    assert tau1_ms(line, w, pair=True) == pytest.approx(tau1_ms(line, w))


def test_a_markdown_row_has_as_many_cells_as_the_header():
    res = search(hosts(req=5.0, b=9.5, c=9.5), "req", MB, world({"req": 6.0, "b": 3.0, "c": 2.0}, rtt=0.2), Options(k=2))
    rs = table.rows(res, 12)
    md = table.md_text(rs, 4, {"model": "m", "requester": "req", "n_min": res.n_min, "k_asked": 2, "k": res.k, "objective": res.objective,
                               "reason": res.reason, "hosts": {"req": 5.0, "b": 9.5, "c": 9.5}})
    lines = [ln for ln in md.splitlines() if ln.startswith("|")]
    assert any(" | " in r["layout"] for r in rs) and len(lines) == len(rs) + 2 and len({ln.count("|") for ln in lines}) == 1


def test_the_placement_names_the_requester_the_budgets_and_the_group_weights():
    hs = {h.name: h for h in [Host("m5", "mps", 7.0), Host("gtx", "cuda", 6.5), Host("air", "mps", 6.0)]}
    y = placement_of([Stage(("m5",), (0, 4), embed=True), Stage(("air", "gtx"), (4, 12), (0.25, 0.75), head=True)], hs, MB, Options(max_seq_len=512))
    assert y["coordinator"] == {"host": "m5"} and y["host_budget_gb"] == {"air": 6.0, "gtx": 6.5, "m5": 7.0} and y["allow_mixed_devices"] is True
    assert y["max_seq_len"] == 512 and [s["layers"] for s in y["stages"]] == [[0, 4], [4, 12]]
    assert y["stages"][0]["embed"] and y["stages"][1]["lm_head"] and "weight" not in y["stages"][0]["ranks"][0]
    assert [(r["host"], r["weight"]) for r in y["stages"][1]["ranks"]] == [("air", 3), ("gtx", 9)]
    il = placement_of(pp(("m5", 0, 3), ("gtx", 3, 6), ("m5", 6, 9), ("gtx", 9, 12)), hs, MB, Options())
    ports = [(r["host"], r["port"]) for s in il["stages"] for r in s["ranks"]]
    assert len(set(ports)) == 4 and "allow_mixed_devices" not in il and il["host_budget_gb"] == {"gtx": 6.5, "m5": 7.0}


def test_choose_marks_one_row_and_gives_every_other_row_a_reason():
    w = world({"req": 6.0, "b": 3.0, "c": 2.0}, rtt=0.2)
    res = search(hosts(req=5.0, b=9.5, c=9.5), "req", MB, w, Options(k=2))
    assert sum(c.chosen for c in res.candidates) == 1 and res.candidates[0].chosen and res.candidates[0] is res.chosen
    assert all(c.note for c in res.candidates[1:]) and res.chosen.note == ""
    feas = [c for c in res.candidates[1:] if c.feasible]
    assert [c.objective for c in feas] == sorted((c.objective for c in feas), reverse=True)         # the table is sorted by the objective
    assert choose([], 1) is None


# ---- table.py ------------------------------------------------------------------------------------------------------------
def test_the_table_has_a_row_per_candidate_with_the_chosen_one_first():
    w = world({"req": 6.0, "b": 3.0, "c": 2.0}, rtt=0.2)
    res = search(hosts(req=5.0, b=9.5, c=9.5), "req", MB, w, Options(k=2, k_max=3), workload=[(20, 30)] * 5)
    rows = table.rows(res, MB.n_heads)
    assert len(rows) == len(res.candidates) and rows[0]["chosen"] and rows[0]["layout"] == table.layout_text(res.chosen.stages)
    assert rows[0]["rate"].keys() == {"1", "2"} and rows[0]["workload"]["tokens"] == 150          # the KV caches of K = 3 do not fit c and rows[0]["placement"]["model"] == "synthetic"
    assert table.layout_text([Stage(("a", "b"), (0, 12), (0.25, 0.75))], 12) == "TP(a 3h + b 9h) 0-12"
    csv_text = table.csv_text(rows, 3)
    assert csv_text.splitlines()[0].startswith("rank,chosen,form,hosts,layout,K,") and len(csv_text.splitlines()) == len(rows) + 1
    md = table.md_text(rows, 3, {"model": "synthetic", "requester": "req", "n_min": res.n_min, "k_asked": 2, "k": res.k, "objective": res.objective,
                                 "reason": res.reason, "allow_extra_hosts": False, "hosts": {"req": 5.0, "b": 9.5, "c": 9.5}})
    assert MORE_HOSTS in md and "Smallest group that holds the model: 2 hosts" in md and "| 1 | yes | PP |" in md
    assert "—" not in md and "–" not in md


# ---- after the Codex review (experiments/session12_planner/REVIEW_CODEX.md) ------------------------------------------------
def test_a_link_carries_one_frame_at_a_time_so_the_rate_stays_under_what_it_can_carry():
    # two stages of 1 ms, a hidden state of 10 kB, 1 MB/s: the link carries 99.76 tokens per second, whatever K is
    w = World({"a": HostProfile("a", 1.0, 0.0), "b": HostProfile("b", 1.0, 0.0)}, {("a", "b"): Link(0.0, 1.0), ("b", "a"): Link(0.0, 1.0)},
              Shape(2, 5000), ZERO)
    st = pp(("a", 0, 1), ("b", 1, 2))
    cap = rate(st, w, 4)
    assert cap.limit == "link a -> b" and cap.tokens_per_s == pytest.approx(1e6 / 10024)
    for k in (2, 4, 8):
        got = simulate(st, w, [(1, 50)] * k, k)["tokens_per_s"]
        assert 0.97 * cap.tokens_per_s < got <= cap.tokens_per_s
    alone = simulate(st, w, [(1, 50)], 1)["tokens_per_s"]                    # one request never waits for its own frames
    assert alone == pytest.approx(1e3 / tau1_ms(st, w), rel=1e-6)


def test_the_token_of_one_rank_is_with_the_coordinator_when_its_step_ends():
    w = World({"a": HostProfile("a", 10.0, 0.0)}, {}, Shape(1, 64), ZERO)
    r = simulate([Stage(("a",), (0, 1), embed=True, head=True)], w, [(1, 1)] * 2, 2)
    assert [x["first_token_ms"] for x in r["requests"]] == [10.0, 20.0] and r["ttft_ms_mean"] == 15.0 and r["wall_s"] == pytest.approx(0.020)


def test_a_pair_goes_through_pipeline_stages_one_frame_after_the_other():
    w = World({"a": HostProfile("a", 10.0, 0.0), "b": HostProfile("b", 10.0, 0.0)}, {("a", "b"): Link(0.0, 1e6), ("b", "a"): Link(0.0, 1e6)},
              Shape(2, 64), ZERO)
    r = simulate(pp(("a", 0, 1), ("b", 1, 2)), w, [(1, 1)] * 2, 2, pair=True)
    assert [x["end_ms"] for x in r["requests"]] == pytest.approx([20.0, 30.0], abs=1e-3)       # not 40 and 40
    # a pipeline stage in front of a TP group: the group waits for both frames and runs them as a pair
    w3 = world({"a": 10.0, "b": 10.0, "c": 10.0}, rtt=0.0, mb=1e6, const=ZERO, n_layers=2)
    hy = [Stage(("a",), (0, 1), embed=True), Stage(("b", "c"), (1, 2), (0.5, 0.5), head=True)]
    r = simulate(hy, w3, [(1, 1)] * 2, 2, pair=True)
    assert [x["end_ms"] for x in r["requests"]] == pytest.approx([20.0 + 1.6 * 5.0] * 2, abs=1e-3)


def test_the_first_step_of_a_request_brings_the_first_logits_back():
    w = world({"a": 1.0, "b": 1.0, "c": 1.0}, rtt=0.0, mb=1.0, const=ZERO, hidden=100)
    w.shape = Shape(12, 100, first_logits_bytes=300_000)
    st = pp(("a", 0, 6), ("b", 6, 12))
    assert hop_frames(st, w, 1)[-1] == [("b", "a", FRAME_HEADER)]                                  # a decode step: the header
    assert hop_frames(st, w, 8)[-1] == [("b", "a", FRAME_HEADER + 300_000)] == hop_frames(st, w, 1, first=True)[-1]
    assert hops_ms(st, w, 8)[-1] - hops_ms(st, w, 8, first=False)[-1] == pytest.approx(300.0)      # 300 kB at 1 MB/s
    assert ttft_ms(st, w, 8) - tau1_ms(st, w, 8) == 0.0 and tau1_ms(st, w) == pytest.approx(12.0 + (224 + 24) / 1e3)
    grp = [Stage(("a",), (0, 6), embed=True), Stage(("b", "c"), (6, 12), (0.25, 0.75), head=True)]
    assert hop_frames(grp, w, 8)[-1] == [("b", "a", FRAME_HEADER + 75_000), ("c", "a", FRAME_HEADER + 225_000)]      # every rank its rows
    assert hop_frames([Stage(("a",), (0, 12), embed=True, head=True)], w, 8)[-1] == []             # one rank sends nothing
    one = simulate(st, w, [(8, 3)], 1)["requests"][0]
    assert one["first_token_ms"] == pytest.approx(tau1_ms(st, w, 8)) and one["end_ms"] - one["first_token_ms"] == pytest.approx(2 * tau1_ms(st, w))


def test_a_cut_that_is_best_for_long_prompts_survives_the_cut_search():
    # a decodes fast and is slow per prompt token, b the other way. By decode time alone only the split 3 and 1 was kept.
    w = World({"a": HostProfile("a", 1.0, 1.0), "b": HostProfile("b", 2.0, 0.01)}, {("a", "b"): Link(1.0, 100.0), ("b", "a"): Link(1.0, 100.0)},
              Shape(4, 64))
    mb = ModelBytes(model="four", layer_bytes=tuple([1.0 * GB] * 4), kv_layer_bytes=0.0, embed_bytes=0.0, head_bytes=0.0, workspace_bytes=0.0)
    hs = {h.name: h for h in hosts(a=100.0, b=100.0)}
    ok = lambda *a: {"ok": True, "hosts": {}}                                # noqa: E731
    for workload in ([(64, 1)], [(64, 4), (8, 30)], [(2, 200)]):
        c = layout_candidate([(hs["a"],), (hs["b"],)], hs, mb, w, Options(k=1), 1, workload, ok)
        best = max((simulate(pp(("a", 0, cut), ("b", cut, 4)), w, workload, 1)["tokens_per_s"], cut) for cut in (1, 2, 3))
        assert c.objective == pytest.approx(best[0]) and c.stages[0].layers == (0, best[1]), workload
    long_prompt = layout_candidate([(hs["a"],), (hs["b"],)], hs, mb, w, Options(k=1), 1, [(64, 1)], ok)
    assert long_prompt.stages[0].layers == (0, 1) and long_prompt.objective == pytest.approx(13.70, abs=0.01)


@pytest.mark.parametrize("seed", range(6))
def test_the_dynamic_programme_with_three_numbers_finds_what_trying_every_split_finds(seed):
    rnd = random.Random(500 + seed)
    n_layers, n_stages = rnd.randint(4, 9), rnd.randint(2, 4)
    tab = {(i, a, b): (rnd.uniform(1, 9) * (b - a), rnd.uniform(1, 9) * (b - a), rnd.uniform(0, 1) * (b - a)) if rnd.random() > 0.1 else None
           for i in range(n_stages) for a in range(n_layers) for b in range(a + 1, n_layers + 1)}
    cost = lambda i, a, b: tab[(i, a, b)]                                    # noqa: E731
    got, want = partition(n_layers, n_stages, cost), brute_partition(n_layers, n_stages, cost)
    assert [(round(x, 9), round(y, 9), round(z, 9), cuts) for x, y, z, cuts in got] == [(round(x, 9), round(y, 9), round(z, 9), cuts) for x, y, z, cuts in want]
    for pt in want:                                                          # nothing on the front is beaten in all three
        assert not any(q is not pt and all(q[j] <= pt[j] for j in range(3)) and q[:3] != pt[:3] for q in want)


def test_every_member_of_a_middle_tp_group_leads_it_once():
    # a, then the group of b and c, then d. The leader of the group sends the hidden state to d, and the link b to d is bad.
    w = world({"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0}, rtt=1.0, mb=10.0, hidden=100, n_layers=4)
    w.links[("b", "d")] = Link(100.0, 1.0)
    mb = ModelBytes(model="four", layer_bytes=tuple([1.0 * GB] * 4), kv_layer_bytes=0.0, embed_bytes=0.0, head_bytes=0.0, workspace_bytes=0.0,
                    n_heads=4, n_kv_heads=2)
    hs = {h.name: h for h in hosts(a=100.0, b=100.0, c=100.0, d=100.0)}
    ok = lambda *a: {"ok": True, "hosts": {}}                                # noqa: E731
    cands = subset_candidates(("a", "b", "c", "d"), hs, mb, w, Options(k=1, interleave=False), 1, None, ok, 720)
    mid = {c.stages[1].hosts: c for c in cands if len(c.stages) == 3 and c.stages[1].group and c.stages[2].hosts == ("d",)}
    assert set(mid) == {("b", "c"), ("c", "b")}                              # both leaders, where only the first was built
    assert mid[("b", "c")].tau1_ms - mid[("c", "b")].tau1_ms > 40.0          # c leads: the bad link is not used
    last = [c.stages[2].hosts for c in cands if len(c.stages) == 3 and c.stages[2].group and c.stages[2].hosts in (("c", "d"), ("d", "c"))
            and c.stages[1].hosts == ("b",)]
    assert len(last) == 1                                                    # the last stage sends nothing on: one order is enough
    assert all(c.stages[0].hosts[0] == "a" for c in cands if c.stages)       # the requester leads the first stage in every layout


def test_with_extra_hosts_allowed_k_is_capped_by_the_group_that_is_chosen():
    mb = dataclasses.replace(MB, kv_layer_bytes=0.1 * GB)                    # the KV caches of one request: 1.2 GB over the model
    w = world({"a": 5.0, "b": 5.0, "c": 5.0})
    hs = hosts(a=7.0, b=7.0, c=7.0)
    two = search(hs, "a", mb, w, Options(k=4))
    assert two.n_min == 2 and two.k == 1 and two.chosen.n_hosts == 2 and "do not fit this group" in two.reason
    three = search(hs, "a", mb, w, Options(k=4, allow_extra_hosts=True))
    assert three.n_min == 2 and three.k == 4 and three.chosen.n_hosts == 3 and three.chosen.k == 4 and "lowered" not in three.reason
    assert three.chosen.rates[3] is not None
    tight = search(hosts(a=7.0, b=7.0, c=3.0), "a", mb, w, Options(k=4, allow_extra_hosts=True))
    assert tight.k == 3 and tight.chosen.n_hosts == 3 and "do not fit any group of these hosts" in tight.reason


def test_the_compute_of_a_host_with_two_stages_has_no_contention_at_one_request():
    w = world({"a": 5.0, "b": 5.0}, rtt=0.0, const=ZERO, contention={"a": 2.0, "b": 2.0})
    il = pp(("a", 0, 2), ("b", 2, 4), ("a", 4, 6), ("b", 6, 12))
    assert busy_ms(il, w, shared=False) == {"a": 20.0, "b": 40.0} and busy_ms(il, w) == {"a": 40.0, "b": 80.0}
    one = search(hosts(a=7.5, b=7.5), "a", MB, w, Options(k=1))
    il1 = next(c for c in one.candidates if c.form == "interleaved" and c.feasible)
    assert il1.busy_ms == busy_ms(il1.stages, w, shared=False)               # what the table and the run card show for K = 1
    two = search(hosts(a=7.5, b=7.5), "a", MB, w, Options(k=2))
    il2 = next(c for c in two.candidates if c.form == "interleaved" and c.feasible)
    assert il2.busy_ms == busy_ms(il2.stages, w)


def test_tp_shares_with_the_engines_bytes_lower_a_cap_and_then_try_every_allocation():
    # the bytes of a rank as an engine would count them: 0.2 GB per head, and 0.5 GB more for both ranks when the cut
    # is not at a KV head boundary (every second head)
    def rank_bytes(l0, l1, embed, head, k, heads, devices):
        cut_bad = len(heads) > 1 and heads[0] % 2 == 1
        return tuple(0.2 * GB * h + (0.5 * GB if cut_bad else 0.0) for h in heads)
    mb = ModelBytes(model="six", layer_bytes=(1.2 * GB,), kv_layer_bytes=0.0, embed_bytes=0.0, head_bytes=0.0, workspace_bytes=0.0, n_heads=6,
                    n_kv_heads=3, rank_bytes=rank_bytes)
    w = world({"a": 1.0, "b": 1.0}, n_layers=1)
    args = (0, 1, True, True, mb, w, 1, 0.0)
    assert group_heads(hosts(a=9.0, b=9.0), *args) == [3, 3]                 # by speed, memory allows it
    assert group_heads(hosts(a=0.9, b=9.0), *args) == [2, 4]                 # a is over with 3 heads: its cap goes down
    # 3 and 3 is over on both sides (1.1 GB each), so both caps go down and no share by speed is left; 2 and 4 fits
    assert group_heads(hosts(a=1.06, b=1.06), *args) == [2, 4]
    assert group_heads(hosts(a=0.5, b=0.5), *args) is None                   # far over: not tried one by one
    assert group_heads(hosts(a=0.9, b=0.7), *args) is None
    assert fits_one(Host("x", "cuda", 1.3), mb) and not fits_one(Host("x", "cuda", 1.1), mb)


def test_a_split_the_memory_check_rejects_gives_way_to_the_next_best_split():
    # a is faster, so by R(1) it should take 11 of 12 layers, then 10, then 9. The checker refuses 11 and nothing else.
    w = world({"a": 2.0, "b": 5.0})
    seen = []

    def no_eleven(stages, placement, k):
        seen.append(stages[0].n_layers)
        return {"ok": False, "error": "eleven"} if stages[0].n_layers == 11 else {"ok": True, "hosts": {}}
    res = search(hosts(a=12.0, b=8.0), "a", MB, w, Options(k=1, interleave=False), verify=no_eleven)
    pp_c = next(c for c in res.candidates if c.form == "PP")
    assert layers_of(pp_c) == [(("a",), (0, 10)), (("b",), (10, 12))] and pp_c.margin == 0.0 and pp_c.feasible      # the next split at the full budget
    assert seen[:2] == [11, 10]

