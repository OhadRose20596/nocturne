"""Search of the partition planner (session 12). Pure: no I/O, no torch, no engine import. docs/PLANNER.md.
search(hosts, requester, bytes, world, k, ...) builds the candidate layouts, predicts each with cost.py and sim.py, and
chooses one. The rule of 2026-12-03 (Ohad): group size first, then speed.
  n_min is the smallest number of hosts, the requester among them, whose budgets hold the model with one KV slot.
  Only groups of n_min hosts with the requester can be chosen. The requester holds the first stage and the embedding.
  Inside them the highest predicted rate at the K asked wins; K is lowered when the KV caches of K requests do not fit.
  Larger groups are computed for the table only ("not chosen: more hosts than needed").
  A TP group is chosen only where no pipeline fits on the same number of hosts.
Candidates per group of hosts: a pipeline for every order (layer counts by dynamic programming), every layout with one
or more TP groups of two or three hosts (shares by speed under memory), and the best pipeline with two stages per host.
Memory: the byte model here places the cuts; `verify` (the engine planner, plan.plan with kv_slots = K) has the last
word. A candidate it rejects is built again with a margin on every budget, and listed with its reason if that fails."""
from dataclasses import dataclass, field
from itertools import combinations, permutations

from .auto import proportional
from .cost import Stage, World, allreduces, busy_ms, bytes_per_token, layers_ms, rate, recommend_k, stage_ms, tau1_ms, ttft_ms
from .sim import simulate

GB = 1e9
MARGINS = (0.0, 0.03, 0.08)
MORE_HOSTS = "not chosen: more hosts than needed"
NO_GROUP = "not chosen: a pipeline fits on these hosts, so no TP group is needed"
SLOWER = "not chosen: predicted no faster than the chosen layout"
TABLE_ORDERS = 24            # pipeline orders per group of hosts that is computed for the table only


@dataclass(frozen=True)
class Host:
    name: str
    device: str                  # mps, cuda, cpu
    budget_gb: float             # all rank processes of the host together


@dataclass(frozen=True)
class ModelBytes:
    """Bytes of one model as the engine planner counts them for a rank (nocturne/engines/torch_tp/autoplan.py builds it)."""
    model: str
    layer_bytes: tuple           # weights of every layer
    kv_layer_bytes: float        # KV cache of one layer, one slot, all KV heads
    embed_bytes: float
    head_bytes: float
    workspace_bytes: float       # transient tensors of a rank that holds layers
    head_extra_bytes: float = 0.0        # what a rank with the output head needs on top: logits, final norm
    tied: bool = False
    n_heads: int = 1
    n_kv_heads: int = 1
    head_unit: int = 1           # query heads per cut that a row split layer allows (K quants: 2 for Qwen2.5)
    process_bytes: dict = field(default_factory=dict)        # device type -> bytes of one more rank process
    mps_floor: float = 0.0

    @property
    def n_layers(self) -> int:
        return len(self.layer_bytes)


@dataclass(frozen=True)
class Options:
    k: int = 1
    k_max: int = 4
    max_seq_len: int = 4096
    prefill_max: int = 256
    granule: int = 128
    reduce_dtype: str = "float32"
    port: int = 50070
    allow_extra_hosts: bool = False      # experiments only: a larger group may win on speed
    mixed_groups: bool = True            # a TP group may hold MPS and CUDA ranks (allow_mixed_devices in the placement)
    interleave: bool = True              # also build the pipeline with two stages per host
    max_orders: int = 720


@dataclass
class Candidate:
    hosts: tuple
    form: str                    # single, PP, interleaved, hybrid, TP
    stages: list
    feasible: bool
    reason: str
    placement: dict | None = None
    k: int = 1
    margin: float = 0.0
    tau1_ms: float | None = None
    ttft_ms: float | None = None
    busy_ms: dict = field(default_factory=dict)
    rates: list = field(default_factory=list)        # Rate for K = 1 .. k_max, None where the KV caches do not fit
    recommended_k: int | None = None
    workload: dict | None = None
    objective: float | None = None
    bytes_per_token: int | None = None
    bottleneck: str = ""
    memory_gb: dict = field(default_factory=dict)    # host -> (planned, budget)
    chosen: bool = False
    note: str = ""

    @property
    def n_hosts(self) -> int:
        return len(set(self.hosts))

    @property
    def has_group(self) -> bool:
        return any(s.group for s in self.stages)


@dataclass
class Result:
    candidates: list             # sorted: the chosen one, then feasible by the objective, then the others
    chosen: Candidate | None
    n_min: int | None
    k_asked: int
    k: int                       # the K the choice was made at
    requester: str
    reason: str
    allow_extra_hosts: bool = False
    objective: str = "R(K)"


# ---- the byte model ----------------------------------------------------------------------------------------------------
def _dev(device: str) -> str:
    return device.split(":")[0]


def stage_bytes(mb: ModelBytes, l0: int, l1: int, embed: bool, head: bool, k: int, share: float = 1.0) -> float:
    """Planned bytes of one rank that holds `share` of the layers [l0, l1) and of the vocabulary rows of its stage."""
    kv_share = 1.0 if share >= 1.0 else min(1.0, share + 1.0 / mb.n_kv_heads)      # a KV head at a cut is held twice
    b = share * sum(mb.layer_bytes[l0:l1]) + k * (l1 - l0) * mb.kv_layer_bytes * kv_share + mb.workspace_bytes
    if embed:
        b += share * mb.embed_bytes
    if head:
        b += (0.0 if embed and mb.tied else share * mb.head_bytes) + mb.head_extra_bytes
    return b


def rank_footprint(mb: ModelBytes, device: str, planned: float) -> float:
    """What a rank process costs its host: the planned bytes (at least the MPS heap) and the process itself."""
    return max(planned, mb.mps_floor if _dev(device) == "mps" else 0.0) + mb.process_bytes.get(_dev(device), 0.0)


def room(h: Host, margin: float = 0.0) -> float:
    return h.budget_gb * GB * (1.0 - margin)


def fits_one(h: Host, mb: ModelBytes, margin: float = 0.0) -> bool:
    """Can the host hold one layer at all (as a middle stage, one slot)?"""
    return rank_footprint(mb, h.device, stage_bytes(mb, 0, 1, False, False, 1)) <= room(h, margin)


# ---- layer counts: dynamic programming over the cuts ---------------------------------------------------------------------
def _prune(pts: list) -> list:
    """Keep the points no other point beats in both numbers (largest held time, sum of stage times)."""
    out = []
    for p in sorted(pts, key=lambda p: (p[0], p[1])):
        if not out or p[1] < out[-1][1] - 1e-12:
            out.append(p)
    return out


def partition(n_layers: int, n_stages: int, cost) -> list:
    """Every split of layers [0, n_layers) into n_stages contiguous ranges that no other split beats in both the
    largest held time of a stage and the sum of the stage times. cost(i, a, b) gives (held, time) of stage i with
    layers [a, b), or None when it does not fit. Returns [(largest held, sum, cuts)], cuts being the end of every
    stage. Every stage gets one layer or more."""
    front = {0: [(0.0, 0.0, ())]}
    for i in range(n_stages):
        nxt: dict = {}
        left = n_stages - i - 1
        for a, pts in front.items():
            for b in range(a + 1, n_layers - left + 1):
                if left == 0 and b != n_layers:
                    continue
                c = cost(i, a, b)
                if c is None:
                    continue
                nxt.setdefault(b, []).extend((max(mx, c[0]), sm + c[1], cuts + (b,)) for mx, sm, cuts in pts)
        front = {b: _prune(pts) for b, pts in nxt.items()}
    return front.get(n_layers, [])


def brute_partition(n_layers: int, n_stages: int, cost) -> list:
    """The same answer by trying every split (for the tests)."""
    pts = []
    for cuts in combinations(range(1, n_layers), n_stages - 1):
        ends = cuts + (n_layers,)
        cs = [cost(i, a, b) for i, (a, b) in enumerate(zip((0,) + cuts, ends))]
        if all(c is not None for c in cs):
            pts.append((max(c[0] for c in cs), sum(c[1] for c in cs), ends))
    return _prune(pts)


# ---- TP shares -----------------------------------------------------------------------------------------------------------
def group_heads(hosts: list, l0: int, l1: int, embed: bool, head: bool, mb: ModelBytes, w: World, k: int, margin: float,
                used: dict | None = None) -> list | None:
    """Query heads per rank of a TP group over layers [l0, l1): in proportion to speed, no rank above what its memory
    holds. None when the group cannot hold the stage. `used`: bytes a host already spends on other stages."""
    unit = mb.head_unit if mb.n_heads % mb.head_unit == 0 else 1
    units = mb.n_heads // unit
    if units < len(hosts):
        return None
    speed = [1.0 / max(1e-9, layers_ms(w.profiles[h.name], l0, l1)) for h in hosts]
    caps = []
    for h in hosts:
        free = room(h, margin) - (used or {}).get(h.name, 0.0) - mb.process_bytes.get(_dev(h.device), 0.0)
        lo, hi = 0, units
        while lo < hi:              # the most units whose bytes fit
            mid = (lo + hi + 1) // 2
            if stage_bytes(mb, l0, l1, embed, head, k, mid / units) <= free:
                lo = mid
            else:
                hi = mid - 1
        caps.append(lo)
    parts = proportional(units, speed, caps)
    return [p * unit for p in parts] if parts else None


# ---- building candidates -------------------------------------------------------------------------------------------------
def _layout_cost(groups: list, mb: ModelBytes, w: World, k: int, margin: float):
    """cost(i, a, b) for partition(): stage i is one host or a TP group. Also keeps the heads it chose per range."""
    n = len(groups)
    heads: dict = {}

    def cost(i, a, b):
        g = groups[i]
        embed, head = i == 0, i == n - 1
        if len(g) == 1:
            h = g[0]
            if rank_footprint(mb, h.device, stage_bytes(mb, a, b, embed, head, k)) > room(h, margin):
                return None
            st = Stage((h.name,), (a, b), embed=embed, head=head)
        else:
            hd = group_heads(g, a, b, embed, head, mb, w, k, margin)
            if hd is None:
                return None
            heads[(i, a, b)] = hd
            st = Stage(tuple(h.name for h in g), (a, b), tuple(x / mb.n_heads for x in hd), embed, head)
        t = stage_ms(st, w)
        return t, t

    return cost, heads


def _stages_of(groups: list, cuts: tuple, heads: dict, mb: ModelBytes) -> list:
    out, a = [], 0
    n = len(groups)
    for i, (g, b) in enumerate(zip(groups, cuts)):
        if len(g) == 1:
            out.append(Stage((g[0].name,), (a, b), embed=i == 0, head=i == n - 1))
        else:
            out.append(Stage(tuple(h.name for h in g), (a, b), tuple(x / mb.n_heads for x in heads[(i, a, b)]), i == 0, i == n - 1))
        a = b
    return out


def placement_of(stages: list, hosts: dict, mb: ModelBytes, opt: Options) -> dict:
    """The placement file content of a layout (the planner's input, docs/ENGINE_DESIGN.md section 3.3)."""
    seen: dict = {}
    out = []
    for i, st in enumerate(stages):
        ranks = []
        for j, h in enumerate(st.hosts):
            r = {"host": h, "device": hosts[h].device, "port": opt.port + seen.get(h, 0)}
            seen[h] = seen.get(h, 0) + 1
            if st.group:
                r["weight"] = round(st.shares[j] * mb.n_heads)
            ranks.append(r)
        d = {"name": f"s{i}", "layers": [st.layers[0], st.layers[1]], "ranks": ranks}
        if st.embed:
            d["embed"] = True
        if st.head:
            d["lm_head"] = True
        out.append(d)
    y = {"model": mb.model, "coordinator": {"host": stages[0].hosts[0]}, "reduce_dtype": opt.reduce_dtype, "max_seq_len": opt.max_seq_len,
         "prefill_max": opt.prefill_max, "granule": opt.granule,
         "host_budget_gb": {h: round(hosts[h].budget_gb, 3) for h in sorted({x for st in stages for x in st.hosts})}, "stages": out}
    if any(len({_dev(hosts[h].device) for h in st.hosts}) > 1 for st in stages):
        y["allow_mixed_devices"] = True
    return y


def estimate_memory(stages: list, hosts: dict, mb: ModelBytes, k: int) -> dict:
    """host -> planned bytes of all its rank processes, by the byte model of this file."""
    out: dict = {}
    for st in stages:
        for j, h in enumerate(st.hosts):
            b = stage_bytes(mb, st.layers[0], st.layers[1], st.embed, st.head, k, st.shares[j] if st.group else 1.0)
            out[h] = out.get(h, 0.0) + rank_footprint(mb, hosts[h].device, b)
    return out


def _own_verify(hosts: dict, mb: ModelBytes):
    """Without an engine planner (tests on synthetic hosts): the byte model of this file decides."""
    def verify(stages, placement, k):
        est = estimate_memory(stages, hosts, mb, k)
        over = [f"{h}: {v / GB:.2f} GB > {hosts[h].budget_gb:.2f} GB" for h, v in sorted(est.items()) if v > room(hosts[h])]
        if over:
            return {"ok": False, "error": "over budget: " + "; ".join(over)}
        return {"ok": True, "hosts": {h: {"total": v, "budget": room(hosts[h])} for h, v in est.items()}}
    return verify


def _form(stages: list) -> str:
    if len(stages) == 1:
        return "TP" if stages[0].group else "single"
    if any(s.group for s in stages):
        return "hybrid"
    names = [s.hosts[0] for s in stages]
    return "interleaved" if len(set(names)) < len(names) else "PP"


def _objective(stages: list, w: World, k: int, workload: list | None) -> tuple:
    if workload:
        s = simulate(stages, w, workload, k)
        return s["tokens_per_s"], s
    return rate(stages, w, k).tokens_per_s, None


def _fill(c: Candidate, w: World, hosts: dict, mb: ModelBytes, opt: Options, k: int, workload: list | None, verify) -> Candidate:
    """Predictions of a candidate whose memory was accepted at K = k."""
    c.k = k
    c.tau1_ms = tau1_ms(c.stages, w)
    c.busy_ms = busy_ms(c.stages, w)
    c.bytes_per_token = bytes_per_token(c.stages, w)
    c.rates = []
    for kk in range(1, opt.k_max + 1):
        ok = kk == k or verify(c.stages, c.placement, kk)["ok"]
        c.rates.append(rate(c.stages, w, kk) if ok else None)
    c.recommended_k = recommend_k(c.rates)
    r = rate(c.stages, w, k)
    c.bottleneck = r.why
    c.objective, c.workload = _objective(c.stages, w, k, workload)
    if workload:
        c.ttft_ms = c.workload["ttft_ms_mean"]
        c.workload = {x: c.workload[x] for x in ("k", "wall_s", "tokens", "tokens_per_s", "ms_per_decode_step", "ttft_ms_mean")}
    else:
        c.ttft_ms = ttft_ms(c.stages, w, 64)
    return c


def _accept(stages: list, hosts: dict, mb: ModelBytes, opt: Options, k: int, verify) -> tuple:
    y = placement_of(stages, hosts, mb, opt)
    v = verify(stages, y, k)
    mem = {h: (x["total"] / GB, (x.get("budget") or hosts[h].budget_gb * GB) / GB) for h, x in (v.get("hosts") or {}).items()}
    return y, v, mem


def layout_candidate(groups: list, hosts: dict, mb: ModelBytes, w: World, opt: Options, k: int, workload: list | None, verify) -> Candidate:
    """The best split of the layers for one order of stages (each a host or a TP group), accepted by `verify`."""
    names = tuple(h.name for g in groups for h in g)
    form = "single" if len(names) == 1 else ("PP" if all(len(g) == 1 for g in groups) else ("TP" if len(groups) == 1 else "hybrid"))
    last, best, y = None, None, None
    for margin in MARGINS:
        cost, heads = _layout_cost(groups, mb, w, k, margin)
        front = partition(mb.n_layers, len(groups), cost)
        if not front:
            if last:            # the byte model found a split, the memory check refused it, and a margin leaves none
                break
            cap = sum(h.budget_gb for g in groups for h in g)
            return Candidate(names, form, [], False, f"no split of the {mb.n_layers} layers fits these budgets ({cap:.1f} GB together) "
                                                     f"with {k} KV slot{'s' if k > 1 else ''}", k=k, margin=margin)
        best = None
        for _, _, cuts in front:
            st = _stages_of(groups, cuts, heads, mb)
            obj, _ = _objective(st, w, k, workload)
            if best is None or obj > best[0] + 1e-12:
                best = (obj, st)
        y, v, mem = _accept(best[1], hosts, mb, opt, k, verify)
        if v["ok"]:
            c = Candidate(names, form, best[1], True, "fits", y, k, margin, memory_gb=mem)
            return _fill(c, w, hosts, mb, opt, k, workload, verify)
        last = "the memory check rejects it: " + v["error"]
    return Candidate(names, form, best[1], False, last, y, k, MARGINS[-1])


def interleaved_candidate(base: Candidate, hosts: dict, mb: ModelBytes, w: World, opt: Options, k: int, workload: list | None,
                          verify) -> Candidate:
    """Two stages per host in a repeating order, with the layers per host of the pipeline `base`."""
    counts = [s.n_layers for s in base.stages]
    order = [s.hosts[0] for s in base.stages]
    if min(counts) < 2:
        return Candidate(base.hosts, "interleaved", [], False, "a host with one layer cannot hold two stages", k=k)
    parts = [(-(-n // 2)) for n in counts] + [n // 2 for n in counts]
    stages, a = [], 0
    for i, (h, n) in enumerate(zip(order + order, parts)):
        stages.append(Stage((h,), (a, a + n), embed=i == 0, head=i == len(parts) - 1))
        a += n
    y, v, mem = _accept(stages, hosts, mb, opt, k, verify)
    if not v["ok"]:
        return Candidate(base.hosts, "interleaved", stages, False, "the memory check rejects it: " + v["error"], y, k)
    return _fill(Candidate(base.hosts, "interleaved", stages, True, "fits", y, k, memory_gb=mem), w, hosts, mb, opt, k, workload, verify)


def _group_layouts(order: tuple) -> list:
    """Every way to cut an order of hosts into consecutive stages of one, two or three hosts, with a group in it."""
    out = []

    def rec(i, acc):
        if i == len(order):
            if any(len(g) > 1 for g in acc):
                out.append(list(acc))
            return
        for n in (1, 2, 3):
            if i + n <= len(order):
                rec(i + n, acc + [order[i:i + n]])

    rec(0, [])
    return out


def subset_candidates(subset: tuple, hosts: dict, mb: ModelBytes, w: World, opt: Options, k: int, workload: list | None, verify,
                      max_orders: int) -> list:
    """Every candidate on one group of hosts. subset[0] is the requester: it is rank 0 of the first stage."""
    req, others = subset[0], subset[1:]
    out, seen = [], set()
    orders = [(req,) + p for p in permutations(others)][:max_orders]
    for order in orders:
        out.append(layout_candidate([(hosts[h],) for h in order], hosts, mb, w, opt, k, workload, verify))
    for order in orders:
        for lay in _group_layouts(order):
            # inside a group the rank order does not change the layout, except that the requester leads its group
            key = tuple(frozenset(g) for g in lay)
            if key in seen:
                continue
            seen.add(key)
            groups = [tuple(hosts[h] for h in ([req] if req in g else []) + sorted(x for x in g if x != req)) for g in lay]
            if not opt.mixed_groups and any(len({_dev(h.device) for h in g}) > 1 for g in groups):
                names = tuple(h.name for g in groups for h in g)
                out.append(Candidate(names, "TP" if len(groups) == 1 else "hybrid", [], False,
                                     "a TP group of two device types is not allowed here", k=k))
                continue
            out.append(layout_candidate(groups, hosts, mb, w, opt, k, workload, verify))
    pps = [c for c in out if c.form == "PP" and c.feasible]
    if opt.interleave and pps:
        out.append(interleaved_candidate(max(pps, key=lambda c: c.objective), hosts, mb, w, opt, k, workload, verify))
    return out


def _subsets(names: list, requester: str, n: int) -> list:
    rest = [h for h in names if h != requester]
    return [(requester,) + c for c in combinations(rest, n - 1)]


def _rank_key(c: Candidate) -> tuple:
    """The highest objective first; of equal objectives the fewer hosts, then the shorter time per token, then fewer stages."""
    return (-round(c.objective or 0.0, 6), c.n_hosts, round(c.tau1_ms or 0.0, 6), len(c.stages), c.hosts)


def choose(cands: list, n_min: int, allow_extra_hosts: bool = False) -> Candidate | None:
    """The rule. Among the feasible candidates on n_min hosts: a pipeline (or one rank) when one fits, else a layout
    with a TP group; the highest objective wins, then fewer stages. Marks the chosen one and says why the others lost.
    allow_extra_hosts lifts the limit on the number of hosts (experiments only)."""
    for c in cands:
        c.chosen = False
        c.note = ""
    pool = [c for c in cands if c.feasible and (allow_extra_hosts or c.n_hosts == n_min)]
    plain = [c for c in pool if not c.has_group]
    if plain:
        for c in pool:
            if c.has_group:
                c.note = NO_GROUP
        pool = plain
    best = min(pool, key=_rank_key) if pool else None
    for c in cands:
        if not c.feasible:
            c.note = "not feasible: " + c.reason
        elif c is best:
            c.chosen = True
        elif c.n_hosts != n_min and not allow_extra_hosts:
            c.note = MORE_HOSTS
        elif not c.note:
            c.note = SLOWER
    return best


def search(host_list: list, requester: str, mb: ModelBytes, w: World, opt: Options = Options(), workload: list | None = None,
           verify=None) -> Result:
    """host_list: Host objects, the requester among them. workload: [(prompt tokens, generated tokens)] for the
    workload rate (the objective when given), else the objective is the steady rate R(K).
    verify(stages, placement, k) -> {"ok": True, "hosts": {host: {"total", "budget"}}} or {"ok": False, "error"}."""
    hosts = {h.name: h for h in host_list}
    if requester not in hosts:
        raise ValueError(f"the requester {requester} is not among the hosts {sorted(hosts)}")
    if opt.k < 1 or opt.k_max < opt.k:
        raise ValueError(f"k must be 1 to k_max ({opt.k_max}), got {opt.k}")
    verify = verify or _own_verify(hosts, mb)
    usable = [requester] + sorted(h for h in hosts if h != requester and fits_one(hosts[h], mb))
    objective = "workload rate" if workload else "R(K)"
    n_min, by_size = None, {}
    for n in range(1, len(usable) + 1):             # the smallest group that holds the model with one KV slot
        one = [c for s in _subsets(usable, requester, n) for c in subset_candidates(s, hosts, mb, w, opt, 1, workload, verify, opt.max_orders)]
        by_size[n] = one
        if any(c.feasible for c in one):
            n_min = n
            break
    if n_min is None:
        cands = [c for n in sorted(by_size) for c in by_size[n]]
        for c in cands:
            c.note = "not feasible: " + c.reason
        return Result(cands, None, None, opt.k, 1, requester, "no group of these hosts holds the model within the budgets",
                      opt.allow_extra_hosts, objective)
    k, cands = 1, by_size[n_min]
    for kk in range(opt.k, 1, -1):                  # K is capped by the KV memory of the n_min groups
        at = [c for s in _subsets(usable, requester, n_min) for c in subset_candidates(s, hosts, mb, w, opt, kk, workload, verify, opt.max_orders)]
        if any(c.feasible for c in at):
            k, cands = kk, at
            break
    for n in range(n_min + 1, len(usable) + 1):     # for the table: what more hosts would give
        for s in _subsets(usable, requester, n):
            cands += subset_candidates(s, hosts, mb, w, opt, k, workload, verify, min(opt.max_orders, TABLE_ORDERS))
    best = choose(cands, n_min, opt.allow_extra_hosts)
    cands.sort(key=lambda c: (not c.chosen, not c.feasible, _rank_key(c)))
    why = (f"the smallest group that holds the model has {n_min} host{'s' if n_min > 1 else ''} with the requester {requester}; "
           + (f"{best.form} over {', '.join(dict.fromkeys(best.hosts))} has the highest predicted {objective} at K = {k}" if best else "nothing fits"))
    if k < opt.k:
        why += f"; K was lowered from {opt.k} to {k}: the KV caches of {opt.k} requests do not fit this group"
    if opt.allow_extra_hosts:
        why += "; --allow-extra-hosts was on, so a larger group could win"
    return Result(cands, best, n_min, opt.k, k, requester, why, opt.allow_extra_hosts, objective)
