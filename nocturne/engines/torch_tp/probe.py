"""Link probe (session 11, M3): round trip and bulk speed of every link of a run, measured on the engine's own sockets
after the links are up and before any weight or data frame. Off unless the run asks for it (--link-probe).
One link at a time, so two probes never share the network. The coordinator probes its own links (the control link of
every rank, and the data links of its rank). For a link between two other ranks it tells the lower rank, on that rank's
control link, to probe it. Every rank sits in serve() meanwhile and answers on all its links.
One probe, from the active end: one round that is not counted (the far end may not be in serve() yet), then PINGS round
trips of a small frame (min and median), then `mib` MiB out in 1 MiB frames, timed until the far end's answer, then the
same amount back, timed from the request. Each bulk time holds one small frame trip besides the bulk itself. The payload
is random bytes, so nothing on the path can shrink it. MB/s is 10^6 bytes per second of frame bytes.
PROBE frames (transport.KIND_PROBE): aux0 is the operation below, aux1 its argument (round number, last chunk flag, MiB).
docs/MEASUREMENT.md section 11. Security: nothing new is opened; the links are the run's own (ADR-009 still deferred)."""
import contextlib
import json
import os
import select

from . import transport
from .clock import now_ns
from .recorder import CH_CTL, CH_GROUP, CH_PIPE

OP_PING, OP_PONG, OP_BULK, OP_BULK_ACK, OP_BULK_REQ, OP_CMD, OP_RESULT, OP_DONE = range(1, 9)
PINGS = 16
PING_BYTES = 64
CHUNK = 1 << 20
DEFAULT_MIB = 8
MAX_MIB = 1024
OP_TIMEOUT_S = 120.0        # one socket operation of the probe (the data links have no time limit otherwise)
SERVE_IDLE_S = 1800.0       # a rank in serve() with nothing arriving on any link


@contextlib.contextmanager
def deadline(links: list, seconds: float | None):
    """Give every link this time limit per socket operation, and put back what each had."""
    old = [(l, l.sock.gettimeout()) for l in links]
    try:
        for l, _ in old:
            l.sock.settimeout(seconds)
        yield
    finally:
        for l, t in old:
            try:
                l.sock.settimeout(t)
            except OSError:
                pass


def _expect(link: transport.Link, op: int, arg: int | None = None):
    kind, payload, _, _, aux0, aux1 = link.recv()
    if kind == transport.KIND_ERROR:
        raise RuntimeError(f"the far end failed: {bytes(payload).decode(errors='replace')}")
    if kind != transport.KIND_PROBE or aux0 != op or (arg is not None and aux1 != arg):
        raise RuntimeError(f"link probe: expected operation {op}, got {transport.KIND_NAMES.get(kind, kind)} {aux0} {aux1}")
    return payload


def _rate(nbytes: int, ns: int) -> dict:
    return {"bytes": nbytes, "s": ns / 1e9, "mb_per_s": nbytes / 1e6 / (ns / 1e9) if ns > 0 else None}


def summarize_rtts(rtts: list[int]) -> dict:
    """min and median of the counted round trips (the upper median for an even count, as clock.estimate does)."""
    s = sorted(rtts)
    return {"rtt_min_ns": s[0], "rtt_median_ns": s[len(s) // 2], "rounds": len(s)}


def active(link: transport.Link, mib: int = DEFAULT_MIB, timeout_s: float = OP_TIMEOUT_S) -> dict:
    """Probe one link from this end. The far end must be in serve(), or reach it within `timeout_s`: a far end that
    stays silent ends the probe with an error instead of holding the run for good."""
    if not 0 <= mib <= MAX_MIB:
        raise ValueError(f"link probe size must be 0 to {MAX_MIB} MiB, got {mib}")
    try:
        with deadline([link], timeout_s):
            return _active(link, mib)
    except TimeoutError as e:
        raise RuntimeError(f"link probe: no answer from the far end of a link in {timeout_s:.0f} s") from e


def _active(link: transport.Link, mib: int) -> dict:
    ping = bytes(PING_BYTES)
    rtts = []
    for i in range(PINGS + 1):          # round 0 only waits for the far end
        t0 = now_ns()
        link.send(transport.KIND_PROBE, ping, "uint8", aux0=OP_PING, aux1=i)
        _expect(link, OP_PONG, i)
        if i:
            rtts.append(now_ns() - t0)
    out = summarize_rtts(rtts)
    if mib:
        chunk = os.urandom(CHUNK)
        wire = mib * transport.frame_bytes(CHUNK)
        t0 = now_ns()
        for k in range(mib):
            link.send(transport.KIND_PROBE, chunk, "uint8", aux0=OP_BULK, aux1=1 if k == mib - 1 else 0)
        _expect(link, OP_BULK_ACK)
        out["out"] = _rate(wire, now_ns() - t0)
        t0 = now_ns()
        link.send(transport.KIND_PROBE, aux0=OP_BULK_REQ, aux1=mib)
        for k in range(mib):
            if len(_expect(link, OP_BULK, 1 if k == mib - 1 else 0)) != CHUNK:
                raise RuntimeError("link probe: a bulk frame came back short")
        out["back"] = _rate(wire, now_ns() - t0)
    return out


def serve(ctl: transport.Link, answering: list[transport.Link], probing: dict[int, transport.Link],
          timeout_s: float = OP_TIMEOUT_S, idle_s: float = SERVE_IDLE_S) -> None:
    """A rank during the probe: answer on the control link and on every link in `answering` (its links to lower ranks),
    probe a link of `probing` (its links to higher ranks, by gid) when the coordinator says so, return at DONE.
    Every socket operation has the time limit `timeout_s` meanwhile, and `idle_s` with no frame on any link is an error."""
    try:
        with deadline([ctl] + list(answering), timeout_s):
            _serve(ctl, answering, probing, timeout_s, idle_s)
    except TimeoutError as e:
        raise RuntimeError(f"link probe: a link stayed silent for {timeout_s:.0f} s in the middle of a frame") from e


def _serve(ctl: transport.Link, answering: list, probing: dict, timeout_s: float, idle_s: float) -> None:
    socks = {l.sock: l for l in [ctl] + list(answering)}
    chunk = None
    while True:
        ready = select.select(list(socks), [], [], idle_s)[0]
        if not ready:
            raise RuntimeError(f"link probe: no frame on any link in {idle_s:.0f} s")
        for sock in ready:
            link = socks[sock]
            kind, payload, _, _, aux0, aux1 = link.recv()
            if kind != transport.KIND_PROBE:
                raise RuntimeError(f"link probe: unexpected frame {transport.KIND_NAMES.get(kind, kind)}")
            if aux0 == OP_PING:
                link.send(transport.KIND_PROBE, payload, "uint8", aux0=OP_PONG, aux1=aux1)
            elif aux0 == OP_BULK:
                if aux1:
                    link.send(transport.KIND_PROBE, aux0=OP_BULK_ACK)
            elif aux0 == OP_BULK_REQ:
                if not 0 < aux1 <= MAX_MIB:
                    raise RuntimeError(f"link probe: asked for {aux1} MiB")
                chunk = chunk or os.urandom(CHUNK)
                for k in range(aux1):
                    link.send(transport.KIND_PROBE, chunk, "uint8", aux0=OP_BULK, aux1=1 if k == aux1 - 1 else 0)
            elif aux0 == OP_CMD and link is ctl:
                cmd = json.loads(bytes(payload).decode())
                res = active(probing[int(cmd["gid"])], int(cmd["mib"]), timeout_s)
                ctl.send(transport.KIND_PROBE, json.dumps(res).encode(), "uint8", aux0=OP_RESULT)
            elif aux0 == OP_DONE and link is ctl:
                return
            else:
                raise RuntimeError(f"link probe: unexpected operation {aux0}")


def link_list(specs: list) -> list[tuple]:
    """(lower rank, higher rank, channel) of every link of the run: the control link of every rank, then every data
    link (a group link or a pipeline link), each once."""
    from .plan import needed_peers
    out = [(specs[0], s, CH_CTL) for s in specs[1:]]
    for a in specs:
        for gid, role in sorted(needed_peers(a, specs).items()):
            if gid > a.gid:
                out.append((a, specs[gid], CH_GROUP if role == "grp" else CH_PIPE))
    return out


def run_all(specs: list, ctl: dict[int, transport.Link], own: dict[int, transport.Link], mib: int = DEFAULT_MIB) -> dict:
    """Coordinator side: probe every link, one at a time, then release the ranks. `ctl`: the control links by gid.
    `own`: the data links of the coordinator's rank by gid."""
    t0 = now_ns()
    links = []
    try:
        for a, b, ch in link_list(specs):
            if a.gid == 0:
                r = active(ctl[b.gid] if ch == CH_CTL else own[b.gid], mib)
            else:
                ctl[a.gid].send(transport.KIND_PROBE, json.dumps({"gid": b.gid, "mib": mib}).encode(), "uint8", aux0=OP_CMD)
                try:
                    r = json.loads(bytes(_expect(ctl[a.gid], OP_RESULT)).decode())
                except TimeoutError as e:
                    raise RuntimeError(f"link probe: {a.name} sent no result for its link to {b.name}") from e
            links.append({"a": a.name, "b": b.name, "a_host": a.host, "b_host": b.host, "ch": ch, **r})
    finally:
        for link in ctl.values():       # a rank left in serve() would wait for good
            try:
                link.send(transport.KIND_PROBE, aux0=OP_DONE)
            except OSError:
                pass
    return {"mib": mib, "pings": PINGS, "links": links, "probe_s": (now_ns() - t0) / 1e9}


def directed(probe: dict | None) -> dict:
    """{"A -> B": {"mb_per_s", "rtt_min_ns", "ch"}} for both directions of every probed link. Two ranks with two
    sockets (a group link and a control link) keep the data link."""
    out: dict[str, dict] = {}
    order = {CH_GROUP: 0, CH_PIPE: 0, CH_CTL: 1}
    for l in sorted((probe or {}).get("links") or [], key=lambda l: order.get(l.get("ch"), 2)):
        for key, side in ((f"{l['a']} -> {l['b']}", "out"), (f"{l['b']} -> {l['a']}", "back")):
            out.setdefault(key, {"mb_per_s": (l.get(side) or {}).get("mb_per_s"), "rtt_min_ns": l.get("rtt_min_ns"),
                                 "rtt_median_ns": l.get("rtt_median_ns"), "ch": l.get("ch")})
    return out
