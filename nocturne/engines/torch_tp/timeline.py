"""Timeline of one recorded run (session 10, A3): reads timeline_<rank>.jsonl.gz and samples_rank_<rank>.jsonl.gz of a run
folder, puts every time on the coordinator's monotonic clock (clock.py), and writes trace.json.gz (Trace Event Format,
opens in ui.perfetto.dev as it is), breakdown.csv (per step and rank: ms per kind, bytes per peer), samples_<host>.jsonl (aligned), and
timeline.html (per rank one compute row and one communication row, colors by peer; bytes per link).
Overlap (session 10 part 3): a frame is in flight from the start of its send until the receiver has read it; the k-th
send on a socket belongs to the k-th receive on it (two ranks can share two sockets, told apart by the channel column). Per rank and per device: the busy share (computing) and
the overlap share (computing while a frame it sent, or one addressed to it, is in flight). docs/MEASUREMENT.md.
Session 11 (docs/MEASUREMENT.md sections 9 and 10): phases() puts the setup and teardown spans of every process and the
prefill and decode interval of every request on the coordinator clock. partition() gives every instant of the inference
window exactly one state per device: compute, transfer, net_wait, peer_wait, idle. Warm-up requests are left out of
every summary.
Usage: python -m nocturne.engines.torch_tp.timeline <run_dir> [--req N] [--from-step K] [--steps 3]
The clock offsets and the request list come from record.json (keys `clock`, `requests`) in the run folder."""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

from . import clock
from .recorder import ASYNC_KINDS, COLS, KINDS
from .runconfig import device_key

WAITS = ("recv_wait", "allreduce_wait")
SENDS = ("send", "tx_send")            # a frame leaves: on the compute thread, or on a sending thread (--async-send, or an
                                       # all-reduce frame too large to send inline)
ASYNC_MARK = "tx_wait"                 # only the sender thread of --async-send records it, and only when it waits for a copy
ALL_KINDS = KINDS + ASYNC_KINDS
TEMPLATE = Path(__file__).with_name("timeline_page.html")


# ---- loading and alignment -----------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> tuple[dict, list]:
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        head = json.loads(f.readline())
        return head, [json.loads(l) for l in f if l.strip()]


def load(run_dir: str | Path, clocks: dict | None = None) -> dict:
    """{ranks: [{meta, events}], samples: [{meta, rows}]} with times converted to the coordinator clock (float ns)."""
    d = Path(run_dir)
    clocks = clocks or {}
    ranks, samples = [], []
    for p in sorted(d.glob("timeline_*.jsonl*")):
        meta, ev = read_jsonl(p)
        c = clocks.get(meta["rank"]) or {}
        st, en = c.get("start") or clock.ZERO, c.get("end")
        events = [dict(zip(COLS, e)) for e in ev]
        for e in events:
            e["t0"] = clock.to_coordinator(e.pop("t0_ns"), st, en)
            e["t1"] = clock.to_coordinator(e.pop("t1_ns"), st, en)
        ph = [{"name": n, "t0": clock.to_coordinator(a, st, en), "t1": clock.to_coordinator(b, st, en), "info": info or {}}
              for n, a, b, info in meta.get("phases") or []]
        ranks.append({"meta": meta, "events": events, "aligned": bool(c.get("start")) or meta["gid"] == 0, "phases": ph})
    ranks.sort(key=lambda r: r["meta"]["gid"])
    for p in sorted(d.glob("samples_rank_*.jsonl*")):
        meta, rows = read_jsonl(p)
        c = clocks.get(meta["rank"]) or {}
        st, en = c.get("start") or clock.ZERO, c.get("end")
        for r in rows:
            r["t"] = clock.to_coordinator(r["t"], st, en)
        samples.append({"meta": meta, "rows": rows})
    return {"ranks": ranks, "samples": samples}


# ---- per step breakdown ----------------------------------------------------------------------------------------------------
def warmup_reqs(requests: list[dict] | None) -> set:
    """Request numbers of the warm-up requests (session 11): recorded, and left out of every summary."""
    return {r["req"] for r in requests or [] if r.get("warmup")}


def breakdown(run: dict, requests: list[dict] | None = None) -> list[dict]:
    rid = {r["req"]: r["rid"] for r in requests or []}
    warm = warmup_reqs(requests)
    rows = []
    for rk in run["ranks"]:
        m = rk["meta"]
        steps: dict[int, dict] = {}
        for e in rk["events"]:
            if e["step"] < 0:
                continue
            s = steps.setdefault(e["step"], {"req": e["req"], "rid": rid.get(e["req"], ""), "step": e["step"], "tokens": e["tokens"],
                                             "phase": "decode" if e["tokens"] == 1 else "prefill", "rank": m["rank"], "host": m["host"], "slot": e.get("slot", 0),
                                             "warmup": e["req"] in warm,
                                             "device": m["device"], "t0": e["t0"], "t1": e["t1"], "sent": {}, "recv": {},
                                             **{k: 0.0 for k in ALL_KINDS}})
            s[e["kind"]] += e["t1"] - e["t0"]
            s["t0"], s["t1"] = min(s["t0"], e["t0"]), max(s["t1"], e["t1"])
            if e["bytes"]:
                side = "sent" if e["kind"] in SENDS else "recv"
                s[side][e["peer"]] = s[side].get(e["peer"], 0) + e["bytes"]
        rows.extend(steps[k] for k in sorted(steps))
    return rows


def write_breakdown(rows: list[dict], path: Path) -> None:
    cols = ["req", "rid", "step", "tokens", "phase", "rank", "host", "device", "total_ms"] + [f"{k}_ms" for k in KINDS] + \
           ["sent_bytes", "recv_bytes", "sent_by_peer", "recv_by_peer", "slot"] + [f"{k}_ms" for k in ASYNC_KINDS] + ["warmup"]
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            fmt = lambda d: ";".join(f"{k}={v}" for k, v in sorted(d.items()))
            w.writerow([r["req"], r["rid"], r["step"], r["tokens"], r["phase"], r["rank"], r["host"], r["device"],
                        f"{(r['t1'] - r['t0']) / 1e6:.4f}"] + [f"{r[k] / 1e6:.4f}" for k in KINDS] +
                       [sum(r["sent"].values()), sum(r["recv"].values()), fmt(r["sent"]), fmt(r["recv"]), r["slot"]] +
                       [f"{r[k] / 1e6:.4f}" for k in ASYNC_KINDS] + [int(bool(r.get("warmup")))])


def summary(rows: list[dict]) -> dict:
    """Decode steps of the counted requests only. Per rank: steps and mean ms per step by kind. Per directed link: bytes per step and total."""
    dec = [r for r in rows if r["phase"] == "decode" and not r.get("warmup")]
    per_rank, links = {}, {}
    for r in dec:
        a = per_rank.setdefault(r["rank"], {"host": r["host"], "device": r["device"], "steps": 0, "total_ms": 0.0, **{k: 0.0 for k in KINDS}})
        a["steps"] += 1
        a["total_ms"] += (r["t1"] - r["t0"]) / 1e6
        for k in KINDS:
            a[k] += r[k] / 1e6
        for peer, b in r["sent"].items():
            l = links.setdefault(f"{r['rank']} -> {peer}", {"from": r["rank"], "to": peer, "bytes": 0})
            l["bytes"] += b
    steps = max((a["steps"] for a in per_rank.values()), default=0)
    for a in per_rank.values():
        n = a.pop("steps")
        a["decode_steps"] = n
        for k in ("total_ms",) + KINDS:
            a[k] = a[k] / n if n else None
    for l in links.values():
        l["bytes_per_step"] = l["bytes"] / steps if steps else None
    total = sum(l["bytes"] for l in links.values())
    return {"decode_steps": steps, "per_rank_ms_per_step": per_rank, "links": links, "decode_bytes_total": total,
            "decode_bytes_per_step": total / steps if steps else None}


def all_bytes(run: dict, skip_reqs: set | None = None) -> dict:
    """Bytes sent per directed link over the whole run (prefill and decode), from the send events. `skip_reqs`: request
    numbers to leave out (the warm-up requests)."""
    out: dict[str, int] = {}
    skip = skip_reqs or ()
    for rk in run["ranks"]:
        for e in rk["events"]:
            if e["kind"] in SENDS and e["bytes"] and e["req"] not in skip:
                k = f"{rk['meta']['rank']} -> {e['peer']}"
                out[k] = out.get(k, 0) + e["bytes"]
    return out


# ---- overlap: compute while data is in flight ------------------------------------------------------------------------------
def union(iv: list) -> list:
    """Sorted, disjoint intervals covering the same points as `iv` (a list of (a, b))."""
    out = []
    for a, b in sorted(x for x in iv if x[1] > x[0]):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def intersect(x: list, y: list) -> list:
    """Intersection of two sorted disjoint interval lists."""
    out, i, j = [], 0, 0
    while i < len(x) and j < len(y):
        a, b = max(x[i][0], y[j][0]), min(x[i][1], y[j][1])
        if b > a:
            out.append([a, b])
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return out


def length(iv: list) -> float:
    return sum(b - a for a, b in iv)


def socket_pairs(run: dict) -> dict:
    """{(sender, receiver, channel): (send spans by start, wait spans by end)}: the frames of every socket in its order."""
    sends, recvs = {}, {}
    for rk in run["ranks"]:
        me = rk["meta"]["rank"]
        for e in rk["events"]:
            if not e["bytes"] or not e["peer"]:
                continue
            if e["kind"] in SENDS:
                sends.setdefault((me, e["peer"], e.get("ch")), []).append(e)
            elif e["kind"] in WAITS:
                recvs.setdefault((e["peer"], me, e.get("ch")), []).append(e)
    return {k: (sorted(sends.get(k, []), key=lambda e: e["t0"]), sorted(recvs.get(k, []), key=lambda e: e["t1"]))
            for k in set(sends) | set(recvs)}


def in_flight(run: dict) -> dict:
    """{"A -> B": {"frames": [[t0, t1, bytes, req, slot], ...], "sends": [[t0, bytes, req], ...], "sent": n,
    "received": n, "bytes_match": bool}}. `sends` is every frame the sender recorded, matched or not: what a byte
    total must be made of. A
    frame is in flight from the start of its send at A until B has read it (the end of B's wait for it). The k-th send
    on a socket is the k-th receive on it: a socket keeps its order and each side records its frames in that order. Two
    ranks can share two sockets (a first stage rank with head rows has a group link and a control link to the
    coordinator), so the match is per socket: the channel column of the span (`ch`). Files from before the channel
    column match per pair of ranks."""
    pairs = socket_pairs(run)
    out = {}
    for key in sorted(pairs, key=lambda k: (k[0], k[1], k[2] or "")):
        s, r = pairs[key]
        frames = [[a["t0"], max(a["t0"], b["t1"]), a["bytes"], a["req"], a.get("slot", 0)] for a, b in zip(s, r)]
        o = out.setdefault(f"{key[0]} -> {key[1]}", {"from": key[0], "to": key[1], "frames": [], "sends": [], "sent": 0, "received": 0,
                                                     "bytes_match": True})
        o["frames"] += frames
        o["sends"] += [[a["t0"], a["bytes"], a["req"]] for a in s]
        o["sent"] += len(s)
        o["received"] += len(r)
        o["bytes_match"] = o["bytes_match"] and len(s) == len(r) and all(a["bytes"] == b["bytes"] for a, b in zip(s, r))
    for o in out.values():
        o["frames"].sort()
        o["sends"].sort()
    return out


def sent_in_background(run: dict, async_send: bool | None = None) -> bool:
    """Did the run send off the compute thread (--async-send)? The record says so (`async_send`). The spans alone show
    it only when the sender waited for a copy (tx_wait); with the copy made inline (MPS, CPU) they do not."""
    return bool(async_send) or any(e["kind"] == ASYNC_MARK for rk in run["ranks"] for e in rk["events"])


def overlap(run: dict, requests: list[dict] | None = None, flights: dict | None = None, async_send: bool | None = None) -> dict | None:
    """Busy share and overlap share per rank and per device, over the time in which at least one request is in work
    (the union of the requests' intervals on the coordinator clock; without a request list, the coordinator's steps).
    busy: computing. overlap: computing while a frame the rank sent (out), or one addressed to it (in), is in flight."""
    flights = in_flight(run) if flights is None else flights
    win = union([(r["t0_mono_ns"], r["t1_mono_ns"]) for r in requests or [] if r.get("t1_mono_ns") and not r.get("warmup")])
    if not win and run["ranks"]:
        ev = [e for e in run["ranks"][0]["events"] if e["step"] >= 0]
        win = [[min(e["t0"] for e in ev), max(e["t1"] for e in ev)]] if ev else []
    total = length(win)
    if not total:
        return None
    # One send without its receive shifts every later match on that socket, so the in flight intervals of the run are not
    # known: the run then has a busy share and no overlap share (None).
    unmatched = sorted(k for k, l in flights.items() if l["sent"] != l["received"] or not l["bytes_match"])

    def shares(comp: list, out_iv: list, in_iv: list) -> dict:
        comp = intersect(union(comp), win)
        c = length(comp)
        if unmatched:
            return {"busy_share": c / total, "overlap_share": None, "overlap_out_share": None, "overlap_in_share": None,
                    "in_flight_share": None, "compute_ms": c / 1e6}
        o, i = intersect(union(out_iv), win), intersect(union(in_iv), win)
        both = union(o + i)
        return {"busy_share": c / total, "overlap_share": length(intersect(comp, both)) / total,
                "overlap_out_share": length(intersect(comp, o)) / total, "overlap_in_share": length(intersect(comp, i)) / total,
                "in_flight_share": length(both) / total, "compute_ms": c / 1e6}

    per_rank, dev = {}, {}
    for rk in run["ranks"]:
        m = rk["meta"]
        comp = [(e["t0"], e["t1"]) for e in rk["events"] if e["kind"] == "compute"]
        o = [(f[0], f[1]) for l in flights.values() if l["from"] == m["rank"] for f in l["frames"]]
        i = [(f[0], f[1]) for l in flights.values() if l["to"] == m["rank"] for f in l["frames"]]
        per_rank[m["rank"]] = dict(shares(comp, o, i), host=m["host"], device=m["device"])
        d = dev.setdefault(device_key(m["host"], m["device"]), {"ranks": [], "comp": [], "out": [], "in": []})
        d["ranks"].append(m["rank"])
        d["comp"] += comp
        d["out"] += o
        d["in"] += i
    per_device = {k: dict(shares(d["comp"], d["out"], d["in"]), ranks=d["ranks"]) for k, d in dev.items()}
    warm = warmup_reqs(requests)        # `sent` and `received` count every frame of the socket (the match needs them all);
    links = {}                          # `frames` and the mean are of the counted requests only
    for k, l in flights.items():
        fr = [f for f in l["frames"] if f[3] not in warm]
        links[k] = {"frames": len(fr), "warmup_frames": len(l["frames"]) - len(fr), "sent": l["sent"], "received": l["received"],
                    "bytes_match": l["bytes_match"],
                    "in_flight_ms_mean": sum(f[1] - f[0] for f in fr) / len(fr) / 1e6 if fr and k not in unmatched else None}
    return {"window_ms": total / 1e6, "per_rank": per_rank, "per_device": per_device, "links": links,
            "unmatched_links": unmatched,
            "async_send": sent_in_background(run, async_send)}


# ---- phases: setup, requests, teardown (session 11, M1) --------------------------------------------------------------------
def request_intervals(run: dict, requests: list[dict] | None) -> dict:
    """{req: {"prefill": (t0, t1), "decode": (t0, t1) | None}} on the coordinator clock, from the step spans of the
    coordinator's rank (they carry the request and the tokens of the step: one token is a decode step). A request with
    no span there falls back to its own stamps (start, first token, end)."""
    out: dict[int, dict] = {}
    if run["ranks"] and run["ranks"][0]["meta"]["gid"] == 0:
        for e in run["ranks"][0]["events"]:
            if e["step"] < 0:
                continue
            ph = "decode" if e["tokens"] == 1 else "prefill"
            iv = out.setdefault(e["req"], {"prefill": None, "decode": None})
            iv[ph] = (e["t0"], e["t1"]) if iv[ph] is None else (min(iv[ph][0], e["t0"]), max(iv[ph][1], e["t1"]))
    for r in requests or []:
        iv = out.setdefault(r["req"], {"prefill": None, "decode": None})
        if iv["prefill"] is None and r.get("first_token_mono_ns"):
            iv["prefill"] = (r["t0_mono_ns"], r["first_token_mono_ns"])
            if iv["decode"] is None and r.get("t1_mono_ns") and r.get("n_gen", 0) > 1:
                iv["decode"] = (r["first_token_mono_ns"], r["t1_mono_ns"])
    return out


def inference_window(run: dict, requests: list[dict] | None) -> tuple | None:
    """(t0, t1): from the start of the first counted request to the last token of the last one. Without a request
    list (a file from before the list existed), the first to the last step span of the coordinator's rank."""
    done = [r for r in requests or [] if r.get("t1_mono_ns") and not r.get("warmup")]
    if done:
        return min(r["t0_mono_ns"] for r in done), max(r["t1_mono_ns"] for r in done)
    ev = [e for e in run["ranks"][0]["events"] if e["step"] >= 0] if run["ranks"] else []
    return (min(e["t0"] for e in ev), max(e["t1"] for e in ev)) if ev else None


def phases(run: dict, requests: list[dict] | None = None) -> dict:
    """The time line of the run in phases, every time in ns on the coordinator clock.
    spans: what each process recorded outside the steps (recorder phases). requests: the prefill and the decode
    interval of every request, warm-up requests marked. inference: the window of the counted requests. setup: from the
    first recorded span to the start of the inference window, so the warm-up requests are inside it. teardown: as
    recorded by the coordinator. post: from the last token to the start of the teardown (the counters, the frame checks,
    the logits file, the end clock measurement), so setup, inference, post and teardown follow each other with no gap.
    A file from before session 11 has no spans: `recorded` is False and only the requests and the window are given."""
    spans = []
    for rk in run["ranks"]:
        m = rk["meta"]
        for ph in rk.get("phases") or []:
            spans.append({**ph["info"], "name": ph["name"], "rank": m["rank"], "host": m["host"], "start_ns": ph["t0"], "end_ns": ph["t1"],
                          "ms": (ph["t1"] - ph["t0"]) / 1e6})
    spans.sort(key=lambda x: (x["start_ns"], x["rank"]))
    iv = request_intervals(run, requests)
    reqs = []
    for r in sorted(requests or [], key=lambda r: r["req"]):
        v = iv.get(r["req"]) or {}
        item = {"req": r["req"], "rid": r.get("rid"), "slot": r.get("slot", 0), "warmup": bool(r.get("warmup")),
                "prompt_n": r.get("prompt_n"), "n_gen": r.get("n_gen")}
        for k in ("prefill", "decode"):
            item[k] = {"start_ns": v[k][0], "end_ns": v[k][1], "ms": (v[k][1] - v[k][0]) / 1e6} if v.get(k) else None
        reqs.append(item)
    win = inference_window(run, requests)
    out = {"clock": "coordinator monotonic ns", "recorded": bool(spans), "spans": spans, "requests": reqs,
           "inference": {"start_ns": win[0], "end_ns": win[1], "ms": (win[1] - win[0]) / 1e6} if win else None,
           "setup": None, "post": None, "teardown": None}
    first = [r[k]["start_ns"] for r in reqs for k in ("prefill",) if r[k]]
    if spans and (first or win):
        a, b = min(x["start_ns"] for x in spans), win[0] if win else min(first)
        out["setup"] = {"start_ns": a, "end_ns": b, "ms": (b - a) / 1e6}
    td = [x for x in spans if x["name"] == "teardown"]
    if td:
        out["teardown"] = {"start_ns": td[0]["start_ns"], "end_ns": td[0]["end_ns"], "ms": td[0]["ms"]}
    after = [x["end_ns"] for x in spans if win and x["start_ns"] >= win[1] and x["name"] != "teardown"]
    if spans and win and (td or after):
        b = max(td[0]["start_ns"] if td else max(after), win[1])
        out["post"] = {"start_ns": win[1], "end_ns": b, "ms": (b - win[1]) / 1e6}
    lo = min([x["start_ns"] for x in spans] + ([win[0]] if win else []) + first, default=None)
    hi = max([x["end_ns"] for x in spans] + ([win[1]] if win else []), default=None)
    out["run"] = {"start_ns": lo, "end_ns": hi, "ms": (hi - lo) / 1e6} if lo is not None else None
    return out


# ---- device state partition (session 11, M2) ---------------------------------------------------------------------------------
STATES = ("compute", "transfer", "net_wait", "peer_wait", "idle")
GROUPS = {"compute": ("compute",), "communication": ("transfer", "net_wait"), "idle": ("peer_wait", "idle")}
TRANSFER_KINDS = ("host_copy", "send", "tx_send", "tx_wait")


def subtract(x: list, y: list) -> list:
    """The points of x that are not in y (two sorted disjoint interval lists)."""
    out, j = [], 0
    for a, b in x:
        while j < len(y) and y[j][1] <= a:
            j += 1
        k = j
        while k < len(y) and y[k][0] < b:
            if y[k][0] > a:
                out.append([a, y[k][0]])
            a = max(a, y[k][1])
            k += 1
        if a < b:
            out.append([a, b])
    return out


def clock_bounds(run: dict, clocks: dict | None) -> dict:
    """{rank: ns}: how far a time of that rank may be off on the coordinator clock: half the larger round trip of its
    two clock measurements. 0 for the coordinator's rank; None for a rank with no measurement."""
    out = {}
    for rk in run["ranks"]:
        name = rk["meta"]["rank"]
        c = (clocks or {}).get(name) or {}
        rtts = [m["rtt_ns"] for m in (c.get("start"), c.get("end")) if m and m.get("rounds")]
        out[name] = 0 if rk["meta"]["gid"] == 0 else (max(rtts) / 2 if rtts else None)
    return out


def mark_waits(run: dict) -> list:
    """Give every wait span the start of the send it waited for (`s0`), by the order of the frames on each socket.
    A socket whose send and receive counts or bytes differ gets no marks: its waits cannot be split. Returns the
    names of those links."""
    bad = []
    for (a, b, ch), (sends, waits) in sorted(socket_pairs(run).items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or "")):
        if len(sends) != len(waits) or any(x["bytes"] != y["bytes"] for x, y in zip(sends, waits)):
            bad.append(f"{a} -> {b}")
            for w in waits:
                w.pop("s0", None)
            continue
        for x, w in zip(sends, waits):
            w["s0"] = x["t0"]
    return sorted(set(bad))


def _ns(t: float) -> int:
    return int(round(t))


def device_states(events: list, win: list, bounds: dict | None = None, own_flights: list | None = None) -> dict:
    """The partition of `win` (sorted disjoint intervals, integer ns) for one device, from the spans of all its ranks
    (after mark_waits). Every instant gets one state, the first that holds:
      compute    inside a compute span
      transfer   inside a host_copy, send, tx_send or tx_wait span
      net_wait   inside a wait span, after the sender started to send the frame it waits for
      peer_wait  inside a wait span, before that: the sender had not started to send (it computes, or it waits itself)
      idle       no span, or the coordinator's Python between steps
    Returns the interval lists per state and: `near_split` (time within one clock bound of a split point), `unsplit`
    (wait time on a link whose frames could not be matched; counted as net_wait), `hidden_comm` (compute time during
    which the device's own frames were being copied, sent or in flight; None without `own_flights`)."""
    bounds = bounds or {}
    comp_raw, tr_raw, net_raw, peer_raw, unsplit_raw, near_raw = [], [], [], [], [], []
    for e in events:
        a, b = _ns(e["t0"]), _ns(e["t1"])
        if b <= a:
            continue
        k = e["kind"]
        if k == "compute":
            comp_raw.append((a, b))
        elif k in TRANSFER_KINDS:
            tr_raw.append((a, b))
        elif k in WAITS:
            if "s0" not in e:
                unsplit_raw.append((a, b))
                continue
            s0 = _ns(e["s0"])
            cut = min(max(s0, a), b)
            peer_raw.append((a, cut))
            net_raw.append((cut, b))
            bd = (bounds.get(e["peer"]) or 0) + (bounds.get(e.get("rank")) or 0)
            if bd and s0 - bd < b and s0 + bd > a:
                near_raw.append((max(a, _ns(s0 - bd)), min(b, _ns(s0 + bd))))
    comp = intersect(union(comp_raw), win)
    tr = subtract(intersect(union(tr_raw), win), comp)
    busy = union(comp + tr)
    net = subtract(intersect(union(net_raw + unsplit_raw), win), busy)
    taken = union(busy + net)
    peer = subtract(intersect(union(peer_raw), win), taken)
    idle = subtract(win, union(taken + peer))
    out = {"intervals": {"compute": comp, "transfer": tr, "net_wait": net, "peer_wait": peer, "idle": idle},
           "near_split": length(intersect(union(near_raw), union(net + peer))),
           "unsplit": length(intersect(union(unsplit_raw), net)), "hidden_comm": None}
    if own_flights is not None:
        out["hidden_comm"] = length(intersect(comp, union(tr_raw + [(_ns(a), _ns(b)) for a, b in own_flights])))
    return out


SPLIT_LIMIT = 0.20      # more of the two waits than this near their split point: the split is not read


def split_reliable(row: dict) -> bool:
    """Can the two waits of a state row be told apart? Not when more than SPLIT_LIMIT of their time lies within one
    clock bound of the point that divides them. A row with no wait has nothing to tell apart. Compute and transfer
    do not depend on it."""
    s = row.get("near_split_share_of_wait")
    return s is None or s <= SPLIT_LIMIT


def pair_bound_ns(part: dict, dev: str) -> float:
    """The largest clock bound a wait of this device can have: the bound of one of its ranks plus that of another rank."""
    b = part.get("bounds_ns") or {}
    return max(((b.get(r) or 0) + (b.get(q) or 0) for r in part["per_device"][dev]["ranks"] for q in b if q != r), default=0)


def _state_row(st: dict, win: list) -> dict:
    total = length(win)
    ns = {k: length(st["intervals"][k]) for k in STATES}
    grp = {g: sum(ns[k] for k in ks) for g, ks in GROUPS.items()}
    return {"window_ns": total, "ns": ns, "sum_ns": sum(ns.values()), "exact": sum(ns.values()) == total,
            "share": {k: ns[k] / total if total else None for k in STATES}, "groups_ns": grp,
            "groups_share": {g: v / total if total else None for g, v in grp.items()},
            "utilization": ns["compute"] / total if total else None,
            "hidden_comm_ns": st["hidden_comm"], "near_split_ns": st["near_split"], "unsplit_wait_ns": st["unsplit"],
            # the share of the two waits that lies within one clock bound of their split point: how far the split can be read
            "wait_ns": ns["net_wait"] + ns["peer_wait"],
            "near_split_share_of_wait": st["near_split"] / (ns["net_wait"] + ns["peer_wait"]) if ns["net_wait"] + ns["peer_wait"] else None}


def partition(run: dict, requests: list[dict] | None = None, clocks: dict | None = None, flights: dict | None = None,
              intervals: bool = False, async_send: bool | None = None) -> dict | None:
    """Per device (the union of its ranks): the five states over the inference window, and the same over the prefill
    time and the decode time of the counted requests. The five parts of each add up to their window exactly: all
    times are rounded to whole ns first and the lists are disjoint by construction; `exact` says the sum was checked.
    The prefill (decode) window is the union of the requests' prefill (decode) intervals, which come from the step
    tag of the coordinator's spans. Inside it a device has the state it has in the whole window: a device that waits
    for its next decode frame while a later stage still works on the prefill is waiting for a peer, not idle. With
    several requests in flight the two windows overlap. `tagged_compute_ns` is the compute time of the prefill
    (decode) steps alone, by the step tag of each compute span, wherever it falls in the inference window.
    `intervals`: also return the interval lists of the window partition (for a chart)."""
    w = inference_window(run, requests)
    if not w or not run["ranks"]:
        return None
    win = [[_ns(w[0]), _ns(w[1])]]
    if win[0][1] <= win[0][0]:
        return None
    unmatched = mark_waits(run)
    flights = in_flight(run) if flights is None else flights
    bounds = clock_bounds(run, clocks)
    warm = warmup_reqs(requests)
    iv = request_intervals(run, requests)
    ph_win = {}
    for ph in ("prefill", "decode"):
        ph_win[ph] = intersect(union([(_ns(v[ph][0]), _ns(v[ph][1])) for r, v in iv.items() if v.get(ph) and r not in warm]), win)
    dev: dict[str, dict] = {}
    for rk in run["ranks"]:
        m = rk["meta"]
        d = dev.setdefault(device_key(m["host"], m["device"]), {"host": m["host"], "device": m["device"], "ranks": [], "events": []})
        d["ranks"].append(m["rank"])
        for e in rk["events"]:
            e["rank"] = m["rank"]
        d["events"] += rk["events"]
    out = {"states": list(STATES), "groups": {g: list(k) for g, k in GROUPS.items()},
           "window": {"start_ns": win[0][0], "end_ns": win[0][1], "ms": length(win) / 1e6},
           "phase_window_ms": {ph: length(v) / 1e6 for ph, v in ph_win.items()},
           "bounds_ns": bounds, "unmatched_links": unmatched, "per_device": {},
           "async_send": sent_in_background(run, async_send)}
    for name, d in dev.items():
        own = None
        if not any(l["from"] in d["ranks"] for k, l in flights.items() if k in unmatched):
            own = [(f[0], f[1]) for l in flights.values() if l["from"] in d["ranks"] for f in l["frames"]]
        st = device_states(d["events"], win, bounds, own)
        row = {"host": d["host"], "device": d["device"], "ranks": d["ranks"], "window": _state_row(st, win)}
        for ph in ("prefill", "decode"):
            row[ph] = _state_row(device_states(d["events"], ph_win[ph], bounds, own), ph_win[ph])
            tag = [(_ns(e["t0"]), _ns(e["t1"])) for e in d["events"] if e["kind"] == "compute" and e["step"] >= 0 and e["req"] not in warm
                   and (e["tokens"] == 1) == (ph == "decode")]
            row[ph]["tagged_compute_ns"] = length(intersect(union(tag), win))
        if intervals:
            row["intervals"] = st["intervals"]
        out["per_device"][name] = row
    out["exact"] = all(r[k]["exact"] for r in out["per_device"].values() for k in ("window", "prefill", "decode"))
    return out


# ---- samples ---------------------------------------------------------------------------------------------------------------
def write_host_samples(run: dict, d: Path) -> dict:
    """samples_<host>.jsonl: every sampler row of the host's ranks on the coordinator clock. Returns per host means."""
    by_host: dict[str, list] = {}
    for s in run["samples"]:
        for r in s["rows"]:
            by_host.setdefault(s["meta"]["host"], []).append(dict(r, rank=s["meta"]["rank"]))
    out = {}
    for host, rows in by_host.items():
        rows.sort(key=lambda r: r["t"])
        with (d / f"samples_{host}.jsonl").open("w") as f:
            f.write(json.dumps({"host": host, "clock": "coordinator monotonic ns", "rows": len(rows)}) + "\n")
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
    for s in run["samples"]:
        m, rows = s["meta"], [r for r in s["rows"] if "pc" in r]
        h = out.setdefault(m["host"], {"ranks": {}, "notes": []})
        h["notes"] += m.get("notes", [])
        if len(rows) >= 2:
            dt = (rows[-1]["t"] - rows[0]["t"]) / 1e9
            h["ranks"][m["rank"]] = {"process_cpu_cores": (rows[-1]["pc"] - rows[0]["pc"]) / dt if dt else None, "samples": len(rows),
                                     "interval_ms_mean": dt / (len(rows) - 1) * 1000}
            rss = [r["rss"] for r in rows if "rss" in r]
            if rss:                 # a cpu or xpu rank (session 13): its memory is the resident memory of the process
                h["ranks"][m["rank"]].update(rss_peak_bytes=max(rss), rss_last_bytes=rss[-1])
            avail = [r["ma"] for r in rows if "ma" in r]
            if avail:
                h["ram_available_min_bytes"] = min(avail)
                h["ram_available_first_bytes"] = avail[0]
            if m.get("host_level") and "hb" in rows[0]:
                h["host_cpu_busy_fraction"] = (rows[-1]["hb"] - rows[0]["hb"]) / dt / (m.get("ncpu") or 1) if dt else None
                net = {}
                for n, (rx, tx) in (rows[-1].get("net") or {}).items():
                    rx0, tx0 = rows[0]["net"][n]
                    net[n] = {"rx_bytes": rx - rx0, "tx_bytes": tx - tx0}
                h["net"] = net
        gpu = [r for r in s["rows"] if "gu" in r]
        if gpu:
            per = {}
            for r in gpu:
                per.setdefault(str(r.get("gi", 0)), []).append(r)
            h["gpu"] = {i: {"util_mean_percent": sum(r["gu"] for r in rs) / len(rs), "mem_used_max_mib": max(r["gm"] for r in rs),
                            "samples": len(rs)} for i, rs in sorted(per.items())}
            h["gpu_util_mean_percent"] = sum(v["util_mean_percent"] for v in h["gpu"].values()) / len(h["gpu"])
            h["gpu_mem_used_max_mib"] = max(v["mem_used_max_mib"] for v in h["gpu"].values())
            h["gpu_samples"] = len(gpu)
    return out


# ---- trace.json ------------------------------------------------------------------------------------------------------------
def trace(run: dict) -> dict:
    hosts = []
    for rk in run["ranks"]:
        if rk["meta"]["host"] not in hosts:
            hosts.append(rk["meta"]["host"])
    ev = [{"ph": "M", "name": "process_name", "pid": i, "args": {"name": h}} for i, h in enumerate(hosts)]
    for rk in run["ranks"]:
        m = rk["meta"]
        pid = hosts.index(m["host"])
        for row, tid in (("compute", 2 * m["gid"]), ("communication", 2 * m["gid"] + 1)):
            ev.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": f"{m['rank']} {row}"}})
        for e in rk["events"]:
            comm = e["kind"] in SENDS + WAITS + ("host_copy", "tx_wait")
            name = e["kind"] + (f" {e['peer']}" if e["peer"] else "")
            ev.append({"ph": "X", "name": name, "cat": e["kind"], "pid": pid, "tid": 2 * m["gid"] + (1 if comm else 0),
                       "ts": e["t0"] / 1000, "dur": max(0.0, (e["t1"] - e["t0"]) / 1000),
                       "args": {"step": e["step"], "req": e["req"], "peer": e["peer"], "bytes": e["bytes"], "tokens": e["tokens"],
                                "slot": e.get("slot", 0)}})
    for s in run["samples"]:
        m = s["meta"]
        if m["host"] not in hosts:
            continue
        pid, prev = hosts.index(m["host"]), None
        for r in s["rows"]:
            if "gu" in r:
                ev.append({"ph": "C", "name": f"gpu {r.get('gi', 0)} util % ({m['host']})", "pid": pid, "ts": r["t"] / 1000, "args": {"util": r["gu"]}})
            elif prev is not None and r["t"] > prev["t"]:
                dt = (r["t"] - prev["t"]) / 1e9
                ev.append({"ph": "C", "name": f"cpu cores {m['rank']}", "pid": pid, "ts": r["t"] / 1000, "args": {"process": (r["pc"] - prev["pc"]) / dt}})
                if "rss" in r:
                    ev.append({"ph": "C", "name": f"rss GB {m['rank']}", "pid": pid, "ts": r["t"] / 1000, "args": {"rss": r["rss"] / 1e9}})
            if "pc" in r:
                prev = r
    return {"traceEvents": ev, "displayTimeUnit": "ms"}


# ---- timeline.html -----------------------------------------------------------------------------------------------------------
def pick_window(rows: list[dict], req: int | None, from_step: int | None, steps: int) -> tuple[int, int] | None:
    """(first step, last step) of `steps` consecutive decode steps: by default from the request with the most decode
    steps, starting 8 steps in (the first steps of a request are not typical)."""
    co = [r for r in rows if r["rank"] == rows[0]["rank"] and r["phase"] == "decode" and not r.get("warmup")] if rows else []
    if not co:
        return None
    by_req: dict[int, list[int]] = {}
    for r in co:
        by_req.setdefault(r["req"], []).append(r["step"])
    if req is None:
        req = max(by_req, key=lambda k: len(by_req[k]))
    lst = sorted(by_req.get(req, []))
    if not lst:
        return None
    a = from_step if from_step is not None else lst[min(8, max(0, len(lst) - steps))]
    win = [s for s in lst if s >= a][:steps]
    return (win[0], win[-1]) if win else None


def page_data(run: dict, rows: list[dict], summ: dict, clocks: dict, hosts: dict, info: dict, window: tuple[int, int] | None,
              flights: dict | None = None, over: dict | None = None) -> dict:
    names = [rk["meta"]["rank"] for rk in run["ranks"]]
    ranks = [{"name": rk["meta"]["rank"], "host": rk["meta"]["host"], "device": rk["meta"]["device"], "aligned": rk["aligned"]} for rk in run["ranks"]]
    spans, fl, w = [], [], None
    if window:
        co = run["ranks"][0]
        in_win = [e for e in co["events"] if window[0] <= e["step"] <= window[1]]
        t0, t1 = min(e["t0"] for e in in_win), max(e["t1"] for e in in_win)
        w = {"first_step": window[0], "last_step": window[1], "ms": (t1 - t0) / 1e6, "req": in_win[0]["req"]}
        marks = sorted({min(e["t0"] for e in in_win if e["step"] == s) for s in range(window[0], window[1] + 1)})
        w["step_starts_ms"] = [(m - t0) / 1e6 for m in marks]
        for i, rk in enumerate(run["ranks"]):
            for e in rk["events"]:
                if e["t1"] <= t0 or e["t0"] >= t1 or e["kind"] == "other":
                    continue
                a, b = max(e["t0"], t0), min(e["t1"], t1)
                spans.append([i, ALL_KINDS.index(e["kind"]), names.index(e["peer"]) if e["peer"] in names else -1,
                              round((a - t0) / 1e6, 4), round((b - t0) / 1e6, 4), e["bytes"], e["step"], e["req"], e.get("slot", 0)])
        for l in (flights or {}).values():
            if l["from"] not in names or l["to"] not in names:
                continue
            for a, b, nb, rq, sl in l["frames"]:
                if b > t0 and a < t1:
                    fl.append([names.index(l["from"]), names.index(l["to"]), round((max(a, t0) - t0) / 1e6, 4),
                               round((min(b, t1) - t0) / 1e6, 4), nb, rq, sl])
    per_step = []
    dec = [r for r in rows if r["phase"] == "decode" and not r.get("warmup")]
    warm = {r["req"] for r in rows if r.get("warmup")}
    for i, n in enumerate(names):
        mine = [r for r in dec if r["rank"] == n]
        k = len(mine) or 1
        seg = {"compute": sum(r["compute"] for r in mine) / k / 1e6, "host_copy": sum(r["host_copy"] for r in mine) / k / 1e6,
               "other": sum(r["other"] for r in mine) / k / 1e6, "send": {}, "wait": {}}
        for rk in run["ranks"][i:i + 1]:
            for e in rk["events"]:
                if e["tokens"] == 1 and e["req"] not in warm and e["kind"] in ("send",) + WAITS and e["peer"] in names:      # the sender thread's spans overlap these: not in the bar
                    side = "send" if e["kind"] == "send" else "wait"
                    seg[side][e["peer"]] = seg[side].get(e["peer"], 0.0) + (e["t1"] - e["t0"]) / k / 1e6
        per_step.append(seg)
    links = [{"from": l["from"], "to": l["to"], "bytes_per_step": l["bytes_per_step"], "bytes": l["bytes"]} for l in summ["links"].values()]
    return {"info": info, "ranks": ranks, "kinds": list(ALL_KINDS), "window": w, "spans": spans, "flights": fl, "overlap": over,
            "per_step": per_step, "links": links,
            "decode_steps": summ["decode_steps"], "decode_bytes_per_step": summ["decode_bytes_per_step"],
            "decode_bytes_total": summ["decode_bytes_total"], "all_bytes": all_bytes(run, warm), "clock": clocks, "hosts": hosts}


def write_html(data: dict, path: Path) -> None:
    page = TEMPLATE.read_text()
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    path.write_text(page.replace("/*DATA*/null", blob))


# ---- entry -------------------------------------------------------------------------------------------------------------------
def build(run_dir: str | Path, clocks: dict | None = None, requests: list[dict] | None = None, info: dict | None = None,
          req: int | None = None, from_step: int | None = None, steps: int = 3, async_send: bool | None = None) -> dict | None:
    """Write the four outputs into the run folder; returns the summary that goes into record.json (None without events).
    `async_send`: whether the run had --async-send, from its record."""
    d = Path(run_dir)
    run = load(d, clocks)
    if not run["ranks"]:
        return None
    rows = breakdown(run, requests)
    write_breakdown(rows, d / "breakdown.csv")
    summ = summary(rows)
    hosts = write_host_samples(run, d)
    with gzip.open(d / "trace.json.gz", "wt") as f:
        json.dump(trace(run), f, separators=(",", ":"))
    window = pick_window(rows, req, from_step, steps)
    flights = in_flight(run)
    over = overlap(run, requests, flights, async_send)
    write_html(page_data(run, rows, summ, clocks or {}, hosts, info or {}, window, flights, over), d / "timeline.html")
    summ["overlap"] = over
    summ["phases"] = phases(run, requests)
    summ["partition"] = partition(run, requests, clocks, flights, async_send=async_send)
    summ.update({"hosts": hosts, "events": {rk["meta"]["rank"]: len(rk["events"]) for rk in run["ranks"]},
                 "all_bytes": all_bytes(run, warmup_reqs(requests)),
                 "files": ["trace.json.gz", "breakdown.csv", "timeline.html"] + sorted(p.name for p in d.glob("timeline_*.jsonl*")) +
                          sorted(p.name for p in d.glob("samples_*.jsonl*")),
                 "not_aligned": [rk["meta"]["rank"] for rk in run["ranks"] if not rk["aligned"]]})
    return summ


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--req", type=int)
    ap.add_argument("--from-step", type=int)
    ap.add_argument("--steps", type=int, default=3)
    a = ap.parse_args(argv)
    rec_path = Path(a.run_dir) / "record.json"
    rec = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    info = {"run_id": rec.get("run_id"), "model": (rec.get("model") or {}).get("key"), "placement": (rec.get("placement") or {}).get("file"),
            "date": rec.get("date")}
    asyn = bool((rec.get("overlap") or {}).get("async_send") or (rec.get("args") or {}).get("async_send"))
    s = build(a.run_dir, rec.get("clock"), rec.get("requests"), info, a.req, a.from_step, a.steps, async_send=asyn)
    if s is None:
        print(f"no timeline_*.jsonl.gz in {a.run_dir}")
        return 1
    print(f"decode steps {s['decode_steps']}, bytes per decode step {s['decode_bytes_per_step']}, wrote {', '.join(s['files'][:3])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
