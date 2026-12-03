"""Event simulation of one workload on one layout (session 12). Pure: no I/O, no torch. docs/PLANNER.md, "The workload rate".
R(K) of cost.py is a steady rate. A measured tokens per second also holds the prefill of every prompt and the end of
the workload, when fewer than K requests are left. This follows the engine's scheduler (hybrid.Coordinator.generate_many):
K slots, first ready first served, the coordinator runs the first stage itself and reads head results between steps,
every later stage serves the frames in the order they arrive, one at a time. A host that holds several stages serves
one of them at a time; a step that found the host busy with another of its stages takes `contention` times as long.
A directed link between two hosts carries one frame at a time: a frame waits for the bytes of the frames sent before
it, so the rate never exceeds what the link can carry. The head result of a layout of one rank is with the coordinator
when the step ends; every other head result travels back and carries the first logits on the first step of a request.
With pair=True two ready slots go through as a pair: a pipeline stage takes them in turn and sends each on when it is
done, a TP stage waits for both and takes pair_step times the longer of the two steps."""
import heapq
from collections import deque

from .cost import World, hop_frames, rank_compute_ms, stage_ms


def simulate(stages: list, w: World, requests: list, k: int = 1, pair: bool = False) -> dict:
    """requests: [(prompt tokens, tokens to generate)], served in this order with up to k in flight.
    Returns the wall time, the tokens, tokens per second, the pooled ms per decode step, and per request the time to
    its first token and to its end (ms from the start)."""
    if k < 1 or not requests or any(n < 1 or g < 1 for n, g in requests):
        raise ValueError("simulate needs k >= 1 and requests of at least one prompt token and one generated token")
    pair = pair and k >= 2
    n_st = len(stages)
    local_head = n_st == 1 and not stages[0].group
    key = [st.hosts[0] if not st.group else ("group", i) for i, st in enumerate(stages)]
    shared = {h for h in key if isinstance(h, str) and key.count(h) > 1}
    busy, queue = {q: False for q in key}, {q: deque() for q in key}
    frame_cache: dict = {}
    link_free: dict = {}
    hold: dict = {}             # (stage, slot) -> the unit of a pair that waits at a TP stage for its partner
    events: list = []
    seq = [0]
    now = [0.0]
    waiting = deque(enumerate(requests))
    table: list = [None] * k
    ready: deque = deque()
    inbox: deque = deque()
    coord = {"busy": False}
    out = [None] * len(requests)

    def push(t, kind, *a):
        seq[0] += 1
        heapq.heappush(events, (t, seq[0], kind, a))

    def send(i, unit) -> float:
        """The frames of boundary i for one unit (slot, tokens, first step, partner); when the last one has arrived."""
        _, tokens, first, _ = unit
        if (tokens, first) not in frame_cache:
            frame_cache[(tokens, first)] = hop_frames(stages, w, tokens, first)
        t = now[0]
        for a, b, nbytes in frame_cache[(tokens, first)][i]:
            ln = w.link(a, b)
            wire = nbytes / (ln.mb_per_s * 1e6) * 1e3
            t0 = now[0]
            if a != b:                  # the link is a queue: these bytes leave after the bytes sent before them
                t0 = max(t0, link_free.get((a, b), 0.0))
                link_free[(a, b)] = t0 + wire
            t = max(t, t0 + wire + w.const.hop_rtt * ln.rtt_ms + w.const.hop_fixed_ms)
        return t

    def service(i, units, contended):
        st = stages[i]
        if st.group:
            t = max(stage_ms(st, w, u[1]) for u in units)
            return t * (w.const.pair_step if len(units) > 1 else 1.0)
        return rank_compute_ms(st, 0, w, units[0][1]) * (w.profiles[st.hosts[0]].contention if contended else 1.0)

    def enqueue(i, units):
        q = key[i]
        contended = q in shared and ((busy[q] is not False and busy[q] != i) or any(j != i for j, _, _ in queue[q]))
        queue[q].append((i, units, contended))
        pump(q)

    def arrive(i, unit):
        mate = unit[3]
        if not stages[i].group or mate is None:
            enqueue(i, (unit,))                 # a stage of one rank takes the frames of a pair in turn
        elif (i, mate) in hold:
            enqueue(i, (hold.pop((i, mate)), unit))
        else:
            hold[(i, unit[0])] = unit

    def pump(q):
        if busy[q] is False and queue[q]:
            i, units, contended = queue[q].popleft()
            busy[q] = i
            push(now[0] + service(i, units, contended), "done", i, units)

    def start(s):
        if not waiting:
            table[s] = None
            return
        i, (n, g) = waiting.popleft()
        table[s] = {"i": i, "left": g, "tokens": n, "t0": now[0], "first": None}
        ready.append(s)

    def complete(s):
        st = table[s]
        st["left"] -= 1
        if st["first"] is None:
            st["first"] = now[0]
        if st["left"] == 0:
            n, g = requests[st["i"]]
            out[st["i"]] = {"prompt_n": n, "n_gen": g, "start_ms": st["t0"], "first_token_ms": st["first"], "end_ms": now[0]}
            start(s)
        else:
            st["tokens"] = 1
            ready.append(s)

    def loop():
        """The coordinator between two steps: take the head results that arrived, then run the first stage for the
        next ready slot (or pair), or wait."""
        while inbox:
            complete(inbox.popleft())
        if not ready:
            return
        slots = [ready.popleft() for _ in range(2 if pair and len(ready) >= 2 else 1)]
        coord["busy"] = True
        for j, s in enumerate(slots):
            unit = (s, table[s]["tokens"], table[s]["first"] is None, slots[1 - j] if len(slots) == 2 else None)
            push(send(0, unit), "arrive", 0, unit)

    def forward(i, units):
        if i + 1 < n_st:
            for u in units:
                push(send(i + 1, u), "arrive", i + 1, u)
        elif local_head:
            inbox.extend(u[0] for u in units)   # the coordinator computed the token itself
        else:                                   # the head results of a pair leave back to back and are read together
            push(max(send(n_st, u) for u in units), "head", tuple(u[0] for u in units))

    for s in range(k):
        start(s)
    loop()
    while events:
        t, _, kind, a = heapq.heappop(events)
        now[0] = t
        if kind == "arrive":
            arrive(*a)
        elif kind == "done":
            i, units = a
            busy[key[i]] = False
            pump(key[i])
            forward(i, units)
            serving = busy[key[0]] is not False and busy[key[0]] == 0
            if i == 0 and not serving and not any(j == 0 for j, _, _ in queue[key[0]]):
                coord["busy"] = False           # the first stage has nothing left of what the coordinator started
                loop()
        elif kind == "head":
            inbox.extend(a[0])
            if not coord["busy"]:
                loop()
    if any(x is None for x in out):
        raise RuntimeError("the simulation ended with requests left: a scheduling state it does not handle")
    tokens = sum(g for _, g in requests)
    steps = sum(r["n_gen"] - 1 for r in out)
    return {"k": k, "pair": pair, "wall_s": now[0] / 1e3, "tokens": tokens, "tokens_per_s": tokens * 1e3 / now[0],
            "ms_per_decode_step": sum(r["end_ms"] - r["first_token_ms"] for r in out) / steps if steps else None,
            "ttft_ms_mean": sum(r["first_token_ms"] - r["start_ms"] for r in out) / len(out), "requests": out}
