"""Cost model of the partition planner (session 12). Pure: no I/O, no torch, no engine import. docs/PLANNER.md.
A layout is a list of stages. A stage is a layer range on one host (a pipeline stage) or on a TP group of hosts with
shares. From the profile of every host, the two directions of every link and the model shape it gives: the time of a
stage, of an all-reduce, of a hop, of one token of one request (tau1), the compute per token of every host (U_h), the
time a host is held per token, and the steady rate R(K) with the name of what limits it.
Times are milliseconds, rates are tokens per second, link rates are MB/s (10^6 bytes per second)."""
from dataclasses import dataclass, field

FRAME_HEADER = 24       # bytes of a frame header (transport.py)
TOKEN_BYTES = 8         # one token id on the wire


@dataclass(frozen=True)
class HostProfile:
    """One host for one model shape. decode_ms: one layer, one token. prefill_ms: what every further token of a
    prefill step adds to a layer. A tuple gives one value per layer of the model (a GGUF file may mix quant types).
    step_ms is the fixed time of one step of a rank process.
    contention: the time of two rank processes of this host that compute at once, over the sum of their times alone."""
    name: str
    decode_ms: float | tuple
    prefill_ms: float | tuple
    head_ms: float = 0.0
    embed_ms: float = 0.0
    step_ms: float = 0.0
    contention: float = 1.0


@dataclass(frozen=True)
class Link:
    rtt_ms: float
    mb_per_s: float


LOOPBACK = Link(0.1, 1000.0)


@dataclass(frozen=True)
class Shape:
    """What the model puts on the wire: a hidden state of `hidden` values of `act_bytes` each, per token.
    first_logits_bytes: what the output head sends back with the first token of a request (a recorded run asks for
    the logits of the whole vocabulary); 0 when the run does not ask for them."""
    n_layers: int
    hidden: int
    act_bytes: int = 2
    first_logits_bytes: int = 0

    def frame_bytes(self, tokens: int = 1) -> int:
        return tokens * self.hidden * self.act_bytes + FRAME_HEADER


@dataclass(frozen=True)
class Constants:
    """Fitted on recorded runs (docs/PLANNER.md, "The fit"). An all-reduce costs alpha round trips of the slowest link
    of its group, its bytes over the slowest rate, and delta_ms. A hop costs hop_rtt round trips, its bytes over the
    rate, and hop_fixed_ms (a frame through two processes; it is there on one host too).
    tp_fixed_ms: what every all-reduce adds to the compute of a rank of a TP group (wait for the device, copy the
    partial to the host, hand it to the sockets). 0 in the model that was backtested first (BACKTEST.md).
    pair_step: a TP step that carries two requests in lockstep (--tp-interleave 2) over a step that carries one."""
    alpha: float = 1.0
    delta_ms: float = 1.0
    hop_rtt: float = 0.5
    hop_fixed_ms: float = 0.0
    tp_fixed_ms: float = 0.0
    pair_step: float = 1.6


@dataclass(frozen=True)
class Stage:
    hosts: tuple                 # one host: a pipeline stage. Two or three: a TP group, rank order
    layers: tuple                # [l0, l1)
    shares: tuple = (1.0,)       # the part of the stage's work on each host; sums to 1
    embed: bool = False
    head: bool = False

    @property
    def n_layers(self) -> int:
        return self.layers[1] - self.layers[0]

    @property
    def group(self) -> bool:
        return len(self.hosts) > 1


@dataclass
class World:
    """Everything the model needs besides the layout."""
    profiles: dict               # host -> HostProfile
    links: dict                  # (a, b) -> Link, directed
    shape: Shape
    const: Constants = field(default_factory=Constants)

    def link(self, a: str, b: str) -> Link:
        if a == b:
            return self.links.get((a, b), LOOPBACK)
        return self.links[(a, b)]


def _per_layer(v, l0: int, l1: int) -> float:
    return float(sum(v[l0:l1])) if isinstance(v, (tuple, list)) else float(v) * (l1 - l0)


def layers_ms(p: HostProfile, l0: int, l1: int, tokens: int = 1) -> float:
    """Layers [l0, l1) on one host for a step of `tokens` tokens: a decode step for one token; a prefill step is a
    decode step and prefill_ms for every further token."""
    dec = _per_layer(p.decode_ms, l0, l1)
    return dec if tokens <= 1 else dec + (tokens - 1) * _per_layer(p.prefill_ms, l0, l1)


def rank_compute_ms(st: Stage, i: int, w: World, tokens: int = 1) -> float:
    """Compute of rank i of a stage for one step: its share of the layers, of the embedding and of the head, the
    fixed time of a step, and in a TP group the fixed time of every all-reduce."""
    p = w.profiles[st.hosts[i]]
    sh = st.shares[i] if st.group else 1.0
    t = sh * layers_ms(p, st.layers[0], st.layers[1], tokens)
    if st.embed:
        t += sh * p.embed_ms
    if st.head:
        t += sh * p.head_ms
    return t + p.step_ms + allreduces(st) * w.const.tp_fixed_ms


def allreduce_ms(hosts: tuple, w: World, tokens: int = 1) -> float:
    """A(G): one all-reduce of a group. Every rank sends its partial to the |G| - 1 others and waits for theirs."""
    if len(hosts) < 2:
        return 0.0
    pairs = [(a, b) for a in hosts for b in hosts if a != b]
    r = max(w.link(a, b).rtt_ms for a, b in pairs)
    rate = min(w.link(a, b).mb_per_s for a, b in pairs)
    wire = w.shape.frame_bytes(tokens) * (len(hosts) - 1) / (rate * 1e6) * 1e3
    return w.const.alpha * r + wire + w.const.delta_ms


def allreduces(st: Stage) -> int:
    """All-reduces of one step of a TP stage: two per layer, and one for the embedding."""
    return (2 * st.n_layers + (1 if st.embed else 0)) if st.group else 0


def stage_ms(st: Stage, w: World, tokens: int = 1) -> float:
    """T_s. A pipeline stage: its compute. A TP stage: the slowest rank's compute and the all-reduces."""
    comp = max(rank_compute_ms(st, i, w, tokens) for i in range(len(st.hosts)))
    return comp + allreduces(st) * allreduce_ms(st.hosts, w, tokens)


def hop_ms(a: str, b: str, w: World, nbytes: int) -> float:
    ln = w.link(a, b)
    return w.const.hop_rtt * ln.rtt_ms + w.const.hop_fixed_ms + nbytes / (ln.mb_per_s * 1e6) * 1e3


def hop_frames(stages: list, w: World, tokens: int = 1, first: bool | None = None) -> list:
    """Per stage boundary the frames of one step as (from, to, bytes): the token ids to the other ranks of a first
    stage that is a group (index 0), the hidden state from the leader of stage s to every rank of stage s + 1, and the
    head results back to the coordinator (last; every rank of the last stage is another process than the coordinator,
    except rank 0 of a layout of one stage). first: the first step of a request, whose head result carries the rank's
    share of the first logits; by default a step of more than one token."""
    first = tokens > 1 if first is None else first
    coord, last = stages[0].hosts[0], stages[-1]
    out = [[(coord, h, tokens * TOKEN_BYTES + FRAME_HEADER) for h in stages[0].hosts[1:]]]
    for a, b in zip(stages, stages[1:]):
        out.append([(a.hosts[0], h, w.shape.frame_bytes(tokens)) for h in b.hosts])
    logits = w.shape.first_logits_bytes if first else 0
    out.append([(h, coord, FRAME_HEADER + round((last.shares[i] if last.group else 1.0) * logits))
                for i, h in enumerate(last.hosts) if i or len(stages) > 1])
    return out


def hops_ms(stages: list, w: World, tokens: int = 1, first: bool | None = None) -> list:
    """Per stage boundary the time of its slowest frame on an idle link (hop_frames says which frames)."""
    return [max([hop_ms(a, b, w, n) for a, b, n in fr], default=0.0) for fr in hop_frames(stages, w, tokens, first)]


def tau1_ms(stages: list, w: World, tokens: int = 1, pair: bool = False) -> float:
    """Time of one step of one request with nothing else in flight: the stages, the hops, the way back.
    pair: the step shares every TP stage with a second request, so a TP stage takes pair_step times as long."""
    f = w.const.pair_step if pair else 1.0
    return sum(stage_ms(s, w, tokens) * (f if s.group else 1.0) for s in stages) + sum(hops_ms(stages, w, tokens))


def busy_ms(stages: list, w: World, shared: bool = True) -> dict:
    """U_h: compute per token of every host, summed over its stages, times its contention factor when it holds
    more than one stage. shared=False leaves the factor out: with one request in flight its stages never overlap."""
    u, n = {}, {}
    for st in stages:
        for i, h in enumerate(st.hosts):
            u[h] = u.get(h, 0.0) + rank_compute_ms(st, i, w)
            n[h] = n.get(h, 0) + 1
    return {h: v * (w.profiles[h].contention if n[h] > 1 and shared else 1.0) for h, v in u.items()}


def held_ms(stages: list, w: World, pair: bool = False, shared: bool = True) -> dict:
    """Time per token in which a host can take no other request. A pipeline stage: its compute. A TP stage: the whole
    stage, because a rank blocks in every all-reduce; with pairs, half of the longer step. shared=False leaves the
    contention factor out: with one request in flight two stages of a host never compute at once."""
    f = w.const.pair_step / 2 if pair else 1.0
    out, n = {}, {}
    for st in stages:
        t = stage_ms(st, w) * f if st.group else None
        for i, h in enumerate(st.hosts):
            out[h] = out.get(h, 0.0) + (t if st.group else rank_compute_ms(st, i, w))
            n[h] = n.get(h, 0) + 1
    return {h: v * (w.profiles[h].contention if n[h] > 1 and shared else 1.0) for h, v in out.items()}


def link_ms(stages: list, w: World) -> dict:
    """Send time per token on every directed link between two hosts: bytes over the rate."""
    out = {}

    def add(a, b, nbytes):
        if a != b:
            out[(a, b)] = out.get((a, b), 0.0) + nbytes / (w.link(a, b).mb_per_s * 1e6) * 1e3

    coord = stages[0].hosts[0]
    for h in stages[0].hosts[1:]:
        add(coord, h, TOKEN_BYTES + FRAME_HEADER)
    for st in stages:
        for a in st.hosts:
            for b in st.hosts:
                add(a, b, allreduces(st) * w.shape.frame_bytes())
    for a, b in zip(stages, stages[1:]):
        for h in b.hosts:
            add(a.hosts[0], h, w.shape.frame_bytes())
    for h in stages[-1].hosts:
        add(h, coord, FRAME_HEADER)
    return out


def bytes_per_token(stages: list, w: World) -> int:
    """Hidden state bytes of one decode step between processes: every all-reduce frame and every hop."""
    n = sum(allreduces(st) * len(st.hosts) * (len(st.hosts) - 1) for st in stages)
    n += sum(len(b.hosts) for b in stages[1:])
    return n * w.shape.frame_bytes()


@dataclass(frozen=True)
class Rate:
    k: int
    tokens_per_s: float
    limit: str               # "requests", "host <name>", "link <a> -> <b>"
    why: str


def rate(stages: list, w: World, k: int = 1, pair: bool = False) -> Rate:
    """R(K) = min(K / tau1, 1 / max_h held_h, 1 / max link time per token), and which term is the minimum.
    The host term holds the contention factor from K = 2 on. It is the rate of a host whose stages always overlap, so
    for a factor above 1 the simulated workload rate can lie above it at a small K."""
    pair = pair and k >= 2 and any(s.group for s in stages)
    tau = tau1_ms(stages, w, pair=pair)
    held = held_ms(stages, w, pair, shared=k > 1)
    hh = max(held, key=lambda h: (held[h], h))
    lk = link_ms(stages, w)
    terms = [(k * 1e3 / tau, "requests", f"{k} request{'s' if k > 1 else ''} in flight, {tau:.0f} ms per token each")]
    grp = next((s for s in stages if s.group and hh in s.hosts), None)
    what = (f"the TP group of {', '.join(grp.hosts)} is held {held[hh]:.0f} ms per token" if grp
            else f"{hh} computes {held[hh]:.0f} ms per token")
    terms.append((1e3 / held[hh], f"host {hh}", what))
    if lk:
        a, b = max(lk, key=lambda x: (lk[x], x))
        if lk[(a, b)] > 0:
            terms.append((1e3 / lk[(a, b)], f"link {a} -> {b}", f"the link {a} to {b} sends {lk[(a, b)]:.1f} ms per token"))
    r, limit, why = min(terms, key=lambda t: t[0])
    return Rate(k, r, limit, why)


def recommend_k(rates: list, share: float = 0.9) -> int | None:
    """The smallest K that reaches `share` of the best rate of the list. rates: Rate objects, None where K does not fit."""
    ok = [r for r in rates if r is not None]
    if not ok:
        return None
    best = max(r.tokens_per_s for r in ok)
    return min(r.k for r in ok if r.tokens_per_s >= share * best)


def ttft_ms(stages: list, w: World, prompt_tokens: int) -> float:
    """Time to the first token of one request alone: one prefill step of the whole prompt."""
    return tau1_ms(stages, w, tokens=prompt_tokens)
