"""Automatic placement v1 for our engine: choose the stages and the hosts for one model on the machines given.
Pure: no I/O, no engine import. candidates(peers, manifest, policy) builds one placement per split (one rank, PP,
hybrid, TP), each memory-feasible by the manifest's byte model or marked not feasible with the reason.
choose(candidates, split, expected) picks one. The engine planner has the last word (nocturne/placement/check.py).
peers[0] is the requester: it holds the model file, so it is the coordinator and rank 0 of the first stage.
Policy (docs/DASHBOARD.md, "Automatic placement"): one rank when the model fits on the requester; else the fewest
machines, and among the splits that fit there, the one with the lowest expected time per decode step."""
from dataclasses import dataclass, field

GB = 1e9
ORDER = ("single", "PP", "hybrid", "TP")          # the tie-break when nothing is measured: fewer blocking waits first
NAMES = {"single": "one rank", "PP": "PP", "hybrid": "hybrid", "TP": "TP"}


@dataclass(frozen=True)
class Peer:
    name: str
    device: str
    budget_gb: float


@dataclass(frozen=True)
class Manifest:
    """Bytes of one model as the engine planner counts them: per layer (weights, KV cache), one vocabulary matrix
    (the embedding or the output head), and the workspace every rank needs."""
    model: str
    n_layers: int
    layer_bytes: float
    kv_layer_bytes: float
    vocab_bytes: float
    workspace_bytes: float
    tied: bool = False

    @property
    def per_layer(self) -> float:
        return self.layer_bytes + self.kv_layer_bytes

    @property
    def one_rank_bytes(self) -> float:
        return self.n_layers * self.per_layer + (1 if self.tied else 2) * self.vocab_bytes + self.workspace_bytes


@dataclass(frozen=True)
class Policy:
    split: str = "auto"               # auto, single, PP, hybrid, TP
    max_seq_len: int = 4096
    prefill_max: int = 256
    granule: int = 128
    reduce_dtype: str = "float32"
    port: int = 50070
    margin: float = 0.0               # share of every budget left unused; raised when the planner rejects a candidate


@dataclass
class Candidate:
    mode: str
    hosts: list
    feasible: bool
    reason: str
    placement: dict | None = None
    estimate_gb: dict = field(default_factory=dict)


def _room(p: Peer, policy: Policy) -> float:
    return p.budget_gb * GB * (1.0 - policy.margin)


def proportional(total: int, weights: list, caps: list) -> list | None:
    """Split `total` units in proportion to `weights`. No part above its cap, every part at least 1. None if impossible."""
    n = len(weights)
    if n == 0 or total < n or min(caps) < 1 or sum(caps) < total:
        return None
    parts, left = [1] * n, total - n
    while left > 0:
        open_ = [i for i in range(n) if parts[i] < caps[i]]
        w = sum(weights[i] for i in open_)
        ideal = {i: left * weights[i] / w for i in open_}
        add = {i: min(int(ideal[i]), caps[i] - parts[i]) for i in open_}
        if not any(add.values()):
            add = {max(open_, key=lambda i: (ideal[i] - int(ideal[i]), weights[i], -i)): 1}
        for i, a in add.items():
            parts[i] += a
            left -= a
    return parts


def _base(m: Manifest, policy: Policy, coordinator: str, stages: list) -> dict:
    return {"model": m.model, "coordinator": {"host": coordinator}, "reduce_dtype": policy.reduce_dtype,
            "max_seq_len": policy.max_seq_len, "prefill_max": policy.prefill_max, "granule": policy.granule, "stages": stages}


def _rank(p: Peer, policy: Policy) -> dict:
    return {"host": p.name, "device": p.device, "port": policy.port, "budget_gb": round(p.budget_gb, 2)}


def single(peers: list, m: Manifest, policy: Policy) -> Candidate:
    p = peers[0]
    need = m.one_rank_bytes
    if need > _room(p, policy):
        return Candidate("single", [p.name], False, f"the model plans {need / GB:.1f} GB and {p.name} has a budget of {p.budget_gb:.1f} GB")
    st = [{"name": "s0", "layers": [0, m.n_layers], "embed": True, "lm_head": True, "ranks": [_rank(p, policy)]}]
    return Candidate("single", [p.name], True, f"fits on {p.name}: {need / GB:.1f} GB planned of {p.budget_gb:.1f} GB",
                     _base(m, policy, p.name, st), {p.name: need / GB})


def pp(peers: list, m: Manifest, policy: Policy) -> Candidate:
    k, hosts = len(peers), [p.name for p in peers]
    if k < 2:
        return Candidate("PP", hosts, False, "PP needs two machines or more")
    fixed = [m.workspace_bytes + (m.vocab_bytes if i == 0 else 0) + (m.vocab_bytes if i == k - 1 else 0) for i in range(k)]
    caps = [int((_room(p, policy) - fixed[i]) // m.per_layer) for i, p in enumerate(peers)]
    short = [p.name for p, c in zip(peers, caps) if c < 1]
    if short:
        return Candidate("PP", hosts, False, f"no room for one layer on {', '.join(short)}")
    parts = proportional(m.n_layers, [p.budget_gb for p in peers], caps)
    if parts is None:
        return Candidate("PP", hosts, False, f"these machines hold {min(sum(caps), m.n_layers)} of {m.n_layers} layers within their budgets")
    stages, a, est = [], 0, {}
    for i, (p, n) in enumerate(zip(peers, parts)):
        st = {"name": f"s{i}", "layers": [a, a + n], "ranks": [_rank(p, policy)]}
        if i == 0:
            st["embed"] = True
        if i == k - 1:
            st["lm_head"] = True
        stages.append(st)
        est[p.name] = (n * m.per_layer + fixed[i]) / GB
        a += n
    return Candidate("PP", hosts, True, f"{k} pipeline stages, layers in proportion to the budgets", _base(m, policy, hosts[0], stages), est)


def tp(peers: list, m: Manifest, policy: Policy) -> Candidate:
    k, hosts = len(peers), [p.name for p in peers]
    if k < 2:
        return Candidate("TP", hosts, False, "TP needs two machines or more")
    odd = [p.name for p in peers if p.device != peers[0].device]
    if odd:
        return Candidate("TP", hosts, False, f"one group needs one device type; {', '.join(odd)} is not {peers[0].device}")
    work = m.n_layers * m.per_layer + (1 if m.tied else 2) * m.vocab_bytes
    tot = sum(p.budget_gb for p in peers)
    est = {p.name: (work * p.budget_gb / tot + m.workspace_bytes) / GB for p in peers}
    over = [p.name for p in peers if est[p.name] * GB > _room(p, policy)]
    if over:
        return Candidate("TP", hosts, False, f"the shares do not fit on {', '.join(over)}: the model plans {work / GB:.1f} GB "
                                             f"and the group has {tot:.1f} GB")
    st = [{"name": "s0", "layers": [0, m.n_layers], "embed": True, "lm_head": True, "ranks": [_rank(p, policy) for p in peers]}]
    return Candidate("TP", hosts, True, f"one group of {k}, heads and rows in proportion to the budgets", _base(m, policy, hosts[0], st), est)


def hybrid(peers: list, m: Manifest, policy: Policy) -> Candidate:
    hosts = [p.name for p in peers]
    if len(peers) < 3:
        return Candidate("hybrid", hosts, False, "hybrid needs three machines or more: a group of two and one more stage")
    partner = next((p for p in peers[1:] if p.device == peers[0].device), None)
    if partner is None:
        return Candidate("hybrid", hosts, False, f"no second {peers[0].device} machine to form the group with {peers[0].name}")
    group = [peers[0], partner]
    tail = [p for p in peers[1:] if p is not partner]
    g_room = sum(_room(p, policy) - m.workspace_bytes for p in group) - m.vocab_bytes
    fixed = [m.workspace_bytes + (m.vocab_bytes if i == len(tail) - 1 else 0) for i in range(len(tail))]
    caps = [int(g_room // m.per_layer)] + [int((_room(p, policy) - fixed[i]) // m.per_layer) for i, p in enumerate(tail)]
    if min(caps) < 1:
        return Candidate("hybrid", hosts, False, "no room for one layer on every stage")
    parts = proportional(m.n_layers, [sum(p.budget_gb for p in group)] + [p.budget_gb for p in tail], caps)
    if parts is None:
        return Candidate("hybrid", hosts, False, f"these machines hold {min(sum(caps), m.n_layers)} of {m.n_layers} layers within their budgets")
    g_bytes = parts[0] * m.per_layer + m.vocab_bytes
    g_tot = sum(p.budget_gb for p in group)
    est = {p.name: (g_bytes * p.budget_gb / g_tot + m.workspace_bytes) / GB for p in group}
    stages = [{"name": "s0", "layers": [0, parts[0]], "embed": True, "ranks": [_rank(p, policy) for p in group]}]
    a = parts[0]
    for i, (p, n) in enumerate(zip(tail, parts[1:])):
        st = {"name": f"s{i + 1}", "layers": [a, a + n], "ranks": [_rank(p, policy)]}
        if i == len(tail) - 1:
            st["lm_head"] = True
        stages.append(st)
        est[p.name] = (n * m.per_layer + fixed[i]) / GB
        a += n
    order = [p.name for p in group + tail]
    return Candidate("hybrid", order, True, f"a group of {group[0].name} and {group[1].name}, then {len(tail)} pipeline "
                                             f"stage{'s' if len(tail) > 1 else ''}", _base(m, policy, hosts[0], stages), est)


def order_peers(peers: list) -> list:
    """The requester first, the others by budget, largest first."""
    return [peers[0]] + sorted(peers[1:], key=lambda p: (-p.budget_gb, p.name))


def candidates(peers: list, m: Manifest, policy: Policy = Policy()) -> list:
    """One candidate per split, in ORDER. With split "auto" every candidate uses the fewest machines that fit it:
    machines are added by budget until the split fits. A forced split uses every machine given."""
    ps = order_peers(peers)
    usable = [ps[0]] + [p for p in ps[1:] if _room(p, policy) >= m.workspace_bytes + m.per_layer]
    same = [p for p in usable if p.device == ps[0].device]

    def fewest(build, pool, start):
        last = None
        for k in range(start, len(pool) + 1):
            last = build(pool[:k], m, policy)
            if last.feasible:
                return last
        return last or build(pool, m, policy)

    if policy.split == "auto":
        return [single(ps, m, policy), fewest(pp, usable, 2), fewest(hybrid, usable, 3), fewest(tp, same, 2)]
    return [single(ps, m, policy), pp(usable, m, policy), hybrid(usable, m, policy), tp(usable, m, policy)]


def choose(cands: list, split: str = "auto", expected: dict | None = None) -> tuple:
    """(index or None, reason). `expected` maps a mode to its expected time per decode step relative to one rank
    (measured, or typical for that split); a missing mode falls back to ORDER."""
    expected = expected or {}
    by = {c.mode: i for i, c in enumerate(cands)}
    if split != "auto":
        i = by.get(split)
        if i is None:
            return None, f"unknown split {split}"
        c = cands[i]
        return (i, f"{NAMES[split]} was asked for") if c.feasible else (None, f"{NAMES[split]} is not possible: {c.reason}")
    one = cands[by["single"]]
    if one.feasible:
        return by["single"], f"the model {one.reason}, so no split is needed"
    fits = [c for c in cands if c.feasible]
    if not fits:
        return None, "no split fits these machines within their budgets: " + "; ".join(f"{NAMES[c.mode]}: {c.reason}" for c in cands)
    best = min(fits, key=lambda c: (expected.get(c.mode, float("inf")), ORDER.index(c.mode)))
    known = expected.get(best.mode)
    why = (f"lowest expected time per decode step among the splits that fit ({known:.1f}x one rank)" if known is not None
           else "nothing is measured for these splits yet, so the split with the fewest blocking waits is taken")
    return by[best.mode], f"the model does not fit on {one.hosts[0]} alone ({one.reason}); {NAMES[best.mode]} over {', '.join(best.hosts)}: {why}"
