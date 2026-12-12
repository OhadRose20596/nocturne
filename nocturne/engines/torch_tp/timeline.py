"""Timeline of one recorded run (session 10, A3): reads timeline_<rank>.jsonl.gz and samples_rank_<rank>.jsonl.gz of a run
folder, puts every time on the coordinator's monotonic clock (clock.py), and writes trace.json.gz (Trace Event Format,
opens in ui.perfetto.dev as it is), breakdown.csv (per step and rank: ms per kind, bytes per peer), samples_<host>.jsonl (aligned), and
timeline.html (per device a compute lane and a communication lane, drawn by lanes.js; bytes per link).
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

from . import clock, palette
from .recorder import ASYNC_KINDS, CH_SYNC, COLS, KINDS
from .runconfig import device_key

WAITS = ("recv_wait", "allreduce_wait")
SENDS = ("send", "tx_send")            # a frame leaves: on the compute thread, or on a sending thread (--async-send, or an
                                       # all-reduce frame too large to send inline)
ASYNC_MARK = "tx_wait"                 # only the sender thread of --async-send records it, and only when it waits for a copy
ALL_KINDS = KINDS + ASYNC_KINDS
TEMPLATE = Path(__file__).with_name("timeline_page.html")
LANES_JS = Path(__file__).with_name("lanes.js")


# ---- loading and alignment -----------------------------------------------------------------------------------------------
def read_jsonl(path: Path) -> tuple[dict, list]:
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as f:
        head = json.loads(f.readline())
        return head, [json.loads(l) for l in f if l.strip()]


_INTS, _TEXTS = ("step", "req", "bytes", "tokens", "slot"), ("peer", "ch")


def row_fault(e: dict) -> str | None:
    """Pure. What is wrong with the types of one event row, or None. A page writes these fields into its text, so a
    file from elsewhere is held to the types the recorder writes: whole numbers, text or nothing, times as numbers."""
    if not isinstance(e.get("kind"), str):
        return "the kind is not text"
    for k in _INTS:
        if e.get(k) is not None and type(e[k]) is not int:
            return f"{k} is not a whole number"
    for k in _TEXTS:
        if e.get(k) is not None and not isinstance(e[k], str):
            return f"{k} is not text"
    for k in ("t0_ns", "t1_ns", "r0_ns"):
        v = e.get(k)
        if (v is None and k != "r0_ns") or (v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)))):
            return f"{k} is not a number"
    return None


def contained(f: str | Path, root: str | Path) -> bool:
    """Does the file, with every link followed, lie inside the folder? A run folder that came from elsewhere may hold a
    link that leads out of it; nothing reads through one."""
    try:
        return Path(root).resolve() in Path(f).resolve().parents
    except OSError:
        return False


def run_files(d: Path, pattern: str) -> list:
    """The files of a run folder that match, sorted. A file that leads outside the folder is an error, before any is opened."""
    out = sorted(d.glob(pattern))
    for p in out:
        if not contained(p, d):
            raise ValueError(f"{p.name} leads outside the run folder: not read")
    return out


def load(run_dir: str | Path, clocks: dict | None = None) -> dict:
    """{ranks: [{meta, events}], samples: [{meta, rows}]} with times converted to the coordinator clock (float ns).
    Raises ValueError for a file that leads outside the run folder and for an event row of the wrong types."""
    d = Path(run_dir)
    clocks = clocks or {}
    ranks, samples = [], []
    for p in run_files(d, "timeline_*.jsonl*"):
        meta, ev = read_jsonl(p)
        c = clocks.get(meta["rank"]) or {}
        st, en = c.get("start") or clock.ZERO, c.get("end")
        events = [dict(zip(COLS, e)) for e in ev]
        for i, e in enumerate(events):
            bad = row_fault(e)
            if bad:
                raise ValueError(f"{p.name}, event {i + 1}: {bad}")
            e["t0"] = clock.to_coordinator(e.pop("t0_ns"), st, en)
            e["t1"] = clock.to_coordinator(e.pop("t1_ns"), st, en)
            r0 = e.pop("r0_ns", None)           # the start of the read of an awaited frame (session 14)
            if r0 is not None:
                at = clock.to_coordinator(r0, st, en)
                e["r0_at"] = min(at, e["t1"])                    # as recorded: before the span when another thread read the frame
                e["r0"] = max(e["r0_at"], e["t0"])               # clamped into its wait span, for a block
        ph = [{"name": n, "t0": clock.to_coordinator(a, st, en), "t1": clock.to_coordinator(b, st, en), "info": info or {}}
              for n, a, b, info in meta.get("phases") or []]
        ranks.append({"meta": meta, "events": events, "aligned": bool(c.get("start")) or meta["gid"] == 0, "phases": ph})
    ranks.sort(key=lambda r: r["meta"]["gid"])
    for p in run_files(d, "samples_rank_*.jsonl*"):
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


def prefill_step_count(tokens: list, prompt_n) -> int | None:
    """Pure. How many of the first steps of a request are prefill: the steps whose token counts add up to the prompt.
    None when the prompt length is not known or the steps do not add up to it (a file with no request list)."""
    if not prompt_n:
        return None
    acc = 0
    for k, t in enumerate(tokens):
        acc += t
        if acc == prompt_n:
            return k + 1
        if acc > prompt_n:
            return None
    return None


def mark_phases(run: dict, requests: list[dict] | None) -> None:
    """A prefill step can carry one token: a prompt of one token, or the last chunk of a longer one. The engine counts
    it as prefill by its scheduler; the token count alone would call it decode. With the prompt length of the request
    list, every such span gets `prefill` here, once. Without it the token count decides, as before (decode_step)."""
    pn = {r["req"]: r.get("prompt_n") for r in requests or [] if r.get("prompt_n")}
    if not pn or run.get("_phases"):
        return
    run["_phases"] = True
    for rk in run["ranks"]:
        by: dict = {}
        for e in rk["events"]:
            if e["step"] >= 0 and e["req"] in pn:
                by.setdefault(e["req"], {}).setdefault(e["step"], []).append(e)
        for req, steps in by.items():
            order = sorted(steps)
            n = prefill_step_count([max(e["tokens"] for e in steps[k]) for k in order], pn[req])
            for k in order[:n or 0]:
                for e in steps[k]:
                    if e["tokens"] == 1:
                        e["prefill"] = True


def decode_step(e: dict) -> bool:
    """Is this span part of a decode step: one token, and not a prefill step of one token (mark_phases)."""
    return e["tokens"] == 1 and not e.get("prefill")


def breakdown(run: dict, requests: list[dict] | None = None) -> list[dict]:
    rid = {r["req"]: r["rid"] for r in requests or []}
    warm = warmup_reqs(requests)
    mark_phases(run, requests)
    rows = []
    for rk in run["ranks"]:
        m = rk["meta"]
        steps: dict[int, dict] = {}
        for e in rk["events"]:
            if e["step"] < 0:
                continue
            s = steps.setdefault(e["step"], {"req": e["req"], "rid": rid.get(e["req"], ""), "step": e["step"], "tokens": e["tokens"],
                                             "phase": "decode" if decode_step(e) else "prefill", "rank": m["rank"], "host": m["host"], "slot": e.get("slot", 0),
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


STEP_FRAME_KINDS = ("token", "hidden", "allreduce", "head")      # the frames a step span records; every other kind is setup or control


def frame_check(run: dict, skip_reqs: set | None = None) -> dict:
    """Bytes at both ends of every recorded frame (session 14, B3; docs/MEASUREMENT.md section 19). The k-th send span
    of a socket and its k-th wait span are one frame: the sender recorded the bytes it handed to the kernel, the
    receiver the bytes it read. Per directed link and for the run: `checked` (frames with both ends), `differ` (their
    bytes are not equal), `tags_differ` (the two ends name another request or slot), `unpaired` (a send with no
    receive, or a receive with no send), `no_bytes` (a wait span on a data socket that carries no byte count), and the
    byte totals of the two ends. `ok`: nothing differs, no tag differs, nothing is unpaired, no wait lacks its bytes.
    What this proves: the two ends recorded the same count of frames per socket, in the same order, with equal sizes
    and equal request and slot tags. What it cannot see: a frame missing at both ends, or two frames of equal size
    and tags swapped (that needs a frame number from the sender, which is not on the wire). Frames outside a step
    span (hello, plan, weights, clocks, metrics) are not recorded: counters_check sets the count against the
    transport counters. Every recorded frame is checked, warm-up requests included, unless skip_reqs names them."""
    skip = skip_reqs or ()
    links: dict = {}
    for (a, b, ch), (sends, waits) in sorted(socket_pairs(run).items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or "")):
        l = links.setdefault(f"{a} -> {b}", {"from": a, "to": b, "checked": 0, "differ": 0, "tags_differ": 0, "unpaired": 0, "bytes_sent": 0, "bytes_received": 0,
                                             "first_differ": None})
        for k, (x, y) in enumerate(zip(sends, waits)):
            if x["req"] in skip:
                continue
            l["checked"] += 1
            l["bytes_sent"] += x["bytes"]
            l["bytes_received"] += y["bytes"]
            tags = x["req"] != y["req"] or x.get("slot", 0) != y.get("slot", 0)
            l["tags_differ"] += tags
            if x["bytes"] != y["bytes"]:
                l["differ"] += 1
            if (tags or x["bytes"] != y["bytes"]) and l["first_differ"] is None:
                l["first_differ"] = dict({"frame": k, "channel": ch, "sent": x["bytes"], "received": y["bytes"], "req": x["req"]},
                                         **({"req_received": y["req"], "slots": [x.get("slot", 0), y.get("slot", 0)]} if tags else {}))
        n = min(len(sends), len(waits))
        tail_s, tail_r = [x for x in sends[n:] if x["req"] not in skip], [y for y in waits[n:] if y["req"] not in skip]
        l["unpaired"] += len(tail_s) + len(tail_r)
        l["bytes_sent"] += sum(x["bytes"] for x in tail_s)
        l["bytes_received"] += sum(y["bytes"] for y in tail_r)
    no_bytes = sum(1 for rk in run["ranks"] for e in rk["events"] if e["kind"] in WAITS and e["peer"] and not e["bytes"] and e["t1"] > e["t0"]
                   and e["req"] not in skip)
    tot = {k: sum(l[k] for l in links.values()) for k in ("checked", "differ", "tags_differ", "unpaired", "bytes_sent", "bytes_received")}
    return dict(tot, no_bytes=no_bytes, ok=not tot["differ"] and not tot["tags_differ"] and not tot["unpaired"] and not no_bytes, links=links)


def counters_check(link_counters: dict | None, frames: dict | None) -> dict | None:
    """The frames of the check against the transport counters of the record (`link_counters`, sent frames by kind).
    The counters count every frame of every socket; the check sees the frames of step spans. `in_scope` is the count
    of the step kinds (token, hidden, allreduce, head), `out_of_scope` the rest by kind (hello, plan, weights, clock,
    probe, metrics, ready). `ok`: the check saw exactly the step frames the transports sent. None when the record has
    no counters by kind (a run of before session 11)."""
    kinds: dict = {}
    for peers in (link_counters or {}).values():
        for c in peers.values():
            for k, v in (c.get("by_kind_sent") or {}).items():
                kinds[k] = kinds.get(k, 0) + int(v)
    if not kinds or not frames:
        return None
    inside = sum(v for k, v in kinds.items() if k in STEP_FRAME_KINDS)
    return {"sent": sum(kinds.values()), "in_scope": inside, "checked": frames["checked"] + frames["unpaired"],
            "out_of_scope": {k: v for k, v in sorted(kinds.items()) if k not in STEP_FRAME_KINDS}, "ok": inside == frames["checked"] and not frames["unpaired"]}


def frame_numbers(run: dict) -> None:
    """Give every send span and every wait span its place on its socket (`frame`, from 0) and the bytes the other end
    recorded for it (`far_bytes`), so a page can show that a send block and a receive block are one frame."""
    for (a, b, ch), (sends, waits) in socket_pairs(run).items():
        for k, x in enumerate(sends):
            x["frame"], x["far_bytes"] = k, waits[k]["bytes"] if k < len(waits) else None
        for k, y in enumerate(waits):
            y["frame"], y["far_bytes"] = k, sends[k]["bytes"] if k < len(sends) else None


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
    mark_phases(run, requests)
    if run["ranks"] and run["ranks"][0]["meta"]["gid"] == 0:
        for e in run["ranks"][0]["events"]:
            if e["step"] < 0:
                continue
            ph = "decode" if decode_step(e) else "prefill"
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


def unrelated(run: dict) -> list:
    """The ranks whose clock has no measured relation to the coordinator clock (after mark_waits). A wait with such a
    rank at either end loses the start of its send and is marked `no_clock`: a time of one end says nothing at the other."""
    off = sorted(rk["meta"]["rank"] for rk in run["ranks"] if not rk.get("aligned", True))
    for rk in run["ranks"]:
        for e in rk["events"]:
            if e["kind"] in WAITS:
                if off and (rk["meta"]["rank"] in off or e["peer"] in off):
                    e.pop("s0", None)
                    e["no_clock"] = True
                else:
                    e.pop("no_clock", None)
    return off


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
    Returns the interval lists per state and: `near_split` (time within one clock bound of a split point; all of a wait
    whose two ends have no clock relation), `unsplit` (wait time on a link whose frames could not be matched, or with no
    clock relation; counted as net_wait), `no_clock` (the part of it with no clock relation), `hidden_comm` (compute time during
    which the device's own frames were being copied, sent or in flight; None without `own_flights`)."""
    bounds = bounds or {}
    comp_raw, tr_raw, net_raw, peer_raw, unsplit_raw, near_raw, noclock_raw = [], [], [], [], [], [], []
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
            if e.get("no_clock"):               # the two ends have no clock relation: no split, and the whole wait is in doubt
                noclock_raw.append((a, b))
                near_raw.append((a, b))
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
           "unsplit": length(intersect(union(unsplit_raw), net)), "no_clock": length(intersect(union(noclock_raw), net)), "hidden_comm": None}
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
    """The largest clock bound a wait of this device can have: the bound of one of its ranks plus that of another rank.
    Only measured bounds count. A rank with no clock measurement has no bound at all: its waits are not split, and
    `no_clock_wait_ns` of the row says how much wait that is."""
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
            "no_clock_wait_ns": st["no_clock"],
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
    no_clock = unrelated(run)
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
           "bounds_ns": bounds, "unmatched_links": unmatched, "no_clock_ranks": no_clock, "per_device": {},
           "async_send": sent_in_background(run, async_send)}
    for name, d in dev.items():
        own = None
        if not any(l["from"] in d["ranks"] for k, l in flights.items() if k in unmatched or l["from"] in no_clock or l["to"] in no_clock):
            own = [(f[0], f[1]) for l in flights.values() if l["from"] in d["ranks"] for f in l["frames"]]
        st = device_states(d["events"], win, bounds, own)
        row = {"host": d["host"], "device": d["device"], "ranks": d["ranks"], "window": _state_row(st, win)}
        for ph in ("prefill", "decode"):
            row[ph] = _state_row(device_states(d["events"], ph_win[ph], bounds, own), ph_win[ph])
            tag = [(_ns(e["t0"]), _ns(e["t1"])) for e in d["events"] if e["kind"] == "compute" and e["step"] >= 0 and e["req"] not in warm
                   and decode_step(e) == (ph == "decode")]
            row[ph]["tagged_compute_ns"] = length(intersect(union(tag), win))
        if intervals:
            row["intervals"] = st["intervals"]
        out["per_device"][name] = row
    out["exact"] = all(r[k]["exact"] for r in out["per_device"].values() for k in ("window", "prefill", "decode"))
    return out


# ---- compute on the critical path (session 14, B1; docs/MEASUREMENT.md section 17) -----------------------------------------
def stage_of(rank: str) -> str:
    """The stage of a rank named s<stage>/<index>; a coordinator that is no rank of a stage is a stage of its own."""
    return rank.split("/")[0]


def segments(events: list) -> list:
    """The compute of one rank in one step per segment (ns): the compute spans up to the first all-reduce wait, between
    two all-reduces, and after the last one. The waits of one all-reduce (one per peer) follow each other with no compute
    span between them and close one segment. Always one more entry than the step has all-reduces."""
    out, acc, waiting = [], 0.0, False
    for e in sorted(events, key=lambda e: e["t0"]):
        if e["kind"] == "compute":
            acc += e["t1"] - e["t0"]
            waiting = False
        elif e["kind"] == "allreduce_wait" and not waiting:
            out.append(acc)
            acc, waiting = 0.0, True
    out.append(acc)
    return out


def stage_critical(per_rank: dict) -> tuple:
    """Pure. per_rank: {rank: [segment ns]} of one stage in one step. Returns (critical ns, {rank: ns it held the path},
    matched). One rank: its compute. A group: per segment the longest among the ranks. Ranks whose segment counts differ
    cannot be matched: the stage then gets the compute of its slowest rank, a lower bound, and matched is False."""
    if len(per_rank) == 1:
        (rank, seg), = per_rank.items()
        return sum(seg), {rank: sum(seg)}, True
    if len({len(seg) for seg in per_rank.values()}) != 1:
        rank = max(per_rank, key=lambda r: sum(per_rank[r]))
        return sum(per_rank[rank]), {rank: sum(per_rank[rank])}, False
    held = dict.fromkeys(per_rank, 0.0)
    for j in range(len(next(iter(per_rank.values())))):
        rank = max(per_rank, key=lambda r: per_rank[r][j])
        held[rank] += per_rank[rank][j]
    return sum(held.values()), held, True


def critical_compute(run: dict, requests: list[dict] | None = None) -> dict | None:
    """The compute on the path of every step of the counted requests, per request and for the run (section 17).
    A step of a request is matched across the ranks by its order on each rank. Times in seconds.
    The run value is the sum over the timed requests over their mean number in flight: the same requests above and
    below the line. A request with compute spans and no time of its own (no stamp in the request list, no span on the
    coordinator's rank) is left out and named (`untimed_requests`); with no timed request at all the value is the
    plain sum. `missing_ranks`: requests that some rank of the run has no span for. `over_window`: the value is longer
    than the inference window, which a complete trace cannot give. `incomplete` lists every such finding as text; an
    empty list means the trace covers every counted request on every rank."""
    warm = warmup_reqs(requests)
    mark_phases(run, requests)
    steps: dict = {}                        # {req: {rank: {step: [events]}}}
    devices = {}
    for rk in run["ranks"]:
        m = rk["meta"]
        devices[m["rank"]] = device_key(m["host"], m["device"])
        for e in rk["events"]:
            if e["step"] >= 0 and e["req"] not in warm:
                steps.setdefault(e["req"], {}).setdefault(m["rank"], {}).setdefault(e["step"], []).append(e)
    if not steps:
        return None
    iv = request_intervals(run, requests)
    stamps = {r["req"]: (r["t0_mono_ns"], r["t1_mono_ns"]) for r in requests or [] if r.get("t1_mono_ns") and not r.get("warmup")}
    everyone = {name for by in steps.values() for name in by}       # the ranks that computed in some counted request
    reqs = []
    for req in sorted(steps):
        ranks = {name: [by[k] for k in sorted(by)] for name, by in steps[req].items()}
        n = max(len(v) for v in ranks.values())
        row = {"req": req, "steps": n, "prefill_ns": 0.0, "decode_ns": 0.0, "decode_steps": 0, "uneven_steps": len({len(v) for v in ranks.values()}) > 1,
               "missing_ranks": sorted(everyone - set(ranks)), "held": {}, "per_stage": {}, "unmatched": 0, "compute_sum": 0.0}
        for k in range(n):
            here = {name: v[k] for name, v in ranks.items() if k < len(v)}
            decode = all(decode_step(e) for ev in here.values() for e in ev)
            by_stage: dict = {}
            for name, ev in here.items():
                seg = segments(ev)
                row["compute_sum"] += sum(seg)
                by_stage.setdefault(stage_of(name), {})[name] = seg
            total = 0.0
            for st, per_rank in by_stage.items():
                c, who, ok = stage_critical(per_rank)
                total += c
                row["per_stage"][st] = row["per_stage"].get(st, 0.0) + c
                row["unmatched"] += not ok
                for name, v in who.items():
                    row["held"][name] = row["held"].get(name, 0.0) + v
            row["decode_ns" if decode else "prefill_ns"] += total
            row["decode_steps"] += decode
        a, b = stamps.get(req) or (None, None)
        v = iv.get(req) or {}
        if a is None:
            spans = [x for x in (v.get("prefill"), v.get("decode")) if x]
            a, b = (min(x[0] for x in spans), max(x[1] for x in spans)) if spans else (None, None)
        row.update(critical_ns=row["prefill_ns"] + row["decode_ns"], t0=a, t1=b, time_ns=(b - a) if a is not None else None,
                   decode_time_ns=(v["decode"][1] - v["decode"][0]) if v.get("decode") else None)
        reqs.append(row)
    timed = [r for r in reqs if r["time_ns"]]
    untimed = [r["req"] for r in reqs if not r["time_ns"]]
    counted = timed or reqs                 # the same requests in the sum and in the number in flight
    total = sum(r["critical_ns"] for r in counted)
    in_work = length(union([(r["t0"], r["t1"]) for r in timed]))
    req_time = sum(r["time_ns"] for r in timed)
    flight = req_time / in_work if in_work else 1.0
    win = inference_window(run, requests)
    window = (win[1] - win[0]) if win else None
    dec, dec_steps = sum(r["decode_ns"] for r in counted), sum(r["decode_steps"] for r in counted)
    dec_time = sum(r["decode_time_ns"] for r in counted if r["decode_time_ns"])
    held = dict.fromkeys(devices, 0.0)
    per_stage: dict = {}
    for r in counted:
        for name, v in r["held"].items():
            held[name] += v
        for st, v in r["per_stage"].items():
            per_stage[st] = per_stage.get(st, 0.0) + v
    per_device: dict = {}
    for name, v in held.items():
        per_device[devices[name]] = per_device.get(devices[name], 0.0) + v / 1e9
    s = lambda x: None if x is None else x / 1e9
    crit = total / flight
    unmatched, compute_sum = sum(r["unmatched"] for r in counted), sum(r["compute_sum"] for r in counted)
    uneven = [r["req"] for r in reqs if r["uneven_steps"]]
    missing = {r["req"]: r["missing_ranks"] for r in reqs if r["missing_ranks"]}
    over_req = [r["req"] for r in counted if r["time_ns"] and r["critical_ns"] > r["time_ns"]]
    over_window = window is not None and crit > window * (1 + 1e-9)
    some = lambda xs: ", ".join(str(x) for x in list(xs)[:6]) + (" and more" if len(xs) > 6 else "")   # noqa: E731
    incomplete = []
    if untimed:
        incomplete.append(f"{len(untimed)} request{'s' if len(untimed) != 1 else ''} with compute spans and no time of their own "
                          f"({some(untimed)}): " + ("left out of the value" if timed else "no request is timed, the value is the plain sum"))
    if missing:
        incomplete.append(f"{len(missing)} request{'s' if len(missing) != 1 else ''} with no span from some rank ({some(missing)})")
    if uneven:
        incomplete.append(f"the ranks recorded different step counts for request {some(uneven)}")
    if unmatched:
        incomplete.append(f"{unmatched} steps could not be matched across their group: a lower bound")
    if over_req:
        incomplete.append(f"more compute on the path of request {some(over_req)} than the request lasted")
    if over_window:
        incomplete.append("the value is longer than the inference window")
    return {"critical_compute_s": s(crit), "sum_over_requests_s": s(total), "per_request_mean_s": s(total / len(counted)),
            "requests_in_flight_mean": flight, "window_s": s(window), "share_of_window": crit / window if window else None,
            "share_of_request_time": total / req_time if req_time else None,
            "prefill_s": s(sum(r["prefill_ns"] for r in counted)), "decode_s": s(dec), "decode_steps": dec_steps,
            "critical_compute_s_per_token": s(dec / dec_steps) if dec_steps else None,
            "decode_share_of_decode_time": dec / dec_time if dec_time else None,
            "compute_sum_s": s(compute_sum), "per_stage_s": {k: s(v) for k, v in sorted(per_stage.items())},
            "per_rank_s": {k: s(v) for k, v in held.items()}, "per_device_s": per_device,
            "steps": sum(r["steps"] for r in counted), "unmatched_steps": unmatched, "uneven_requests": uneven,
            "over_request": over_req, "untimed_requests": untimed, "missing_ranks": missing, "over_window": over_window,
            "incomplete": incomplete, "complete": not incomplete,
            "requests": [{"req": r["req"], "steps": r["steps"], "decode_steps": r["decode_steps"], "critical_compute_s": s(r["critical_ns"]),
                          "prefill_s": s(r["prefill_ns"]), "decode_s": s(r["decode_ns"]), "time_s": s(r["time_ns"]), "counted": r in counted,
                          "share_of_time": r["critical_ns"] / r["time_ns"] if r["time_ns"] else None} for r in reqs]}


# ---- seconds beside every share (session 14, B2; docs/MEASUREMENT.md section 18) ----------------------------------------------
def fmt_s(v: float | None) -> str:
    """Seconds with four significant places at most: 341.7 s, 12.41 s, 1.234 s, 0.0412 s."""
    if v is None:
        return "-"
    return f"{v:,.1f} s" if v >= 100 else f"{v:.2f} s" if v >= 10 else f"{v:.3f} s" if v >= 1 else f"{v:.4f} s"


def s_share(seconds: float | None, share: float | None) -> str:
    """Seconds first, the share in brackets: 12.41 s (36.2%)."""
    return fmt_s(seconds) + (f" ({share * 100:.1f}%)" if share is not None else "")


CRITICAL_KEYS = ("critical_compute_s", "compute_sum_s", "share_of_window", "critical_compute_s_per_token", "requests_in_flight_mean",
                 "per_request_mean_s", "sum_over_requests_s", "prefill_s", "decode_s", "decode_steps", "unmatched_steps", "over_request",
                 "uneven_requests", "untimed_requests", "missing_ranks", "over_window", "incomplete", "complete")
FRAME_KEYS = ("checked", "differ", "tags_differ", "unpaired", "no_bytes", "bytes_sent", "bytes_received", "ok")


def device_table(part: dict | None, critical: dict | None = None, frames: dict | None = None) -> dict | None:
    """Pure. One table for every view: per device the seconds of the five states of the inference window with their
    shares, the window, and the seconds the device held the critical path; the totals over the devices with the critical
    compute beside the sum of compute; per directed link the frames checked and the bytes at both ends."""
    if not part:
        return None
    win = part["window"]["ms"] / 1e3
    rows = []
    for dev, row in part["per_device"].items():
        r = row["window"]
        sec = {st: r["ns"][st] / 1e9 for st in STATES}
        rows.append({"device": dev, "host": row["host"], "ranks": list(row["ranks"]), "seconds": sec, "share": {st: r["share"][st] for st in STATES},
                     "window_s": r["window_ns"] / 1e9, "split_reliable": split_reliable(r), "wait_s": sec["net_wait"] + sec["peer_wait"],
                     "wait_share": (r["share"]["net_wait"] or 0) + (r["share"]["peer_wait"] or 0) if r["window_ns"] else None,
                     "on_path_s": ((critical or {}).get("per_device_s") or {}).get(dev)})
    dev_s = sum(r["window_s"] for r in rows)
    tot = {st: sum(r["seconds"][st] for r in rows) for st in STATES}
    out = {"window_s": win, "devices": rows,
           "totals": {"seconds": tot, "share": {st: tot[st] / dev_s if dev_s else None for st in STATES}, "device_s": dev_s,
                      "wait_s": tot["net_wait"] + tot["peer_wait"], "split_reliable": all(r["split_reliable"] for r in rows)},
           "critical": {k: critical.get(k) for k in CRITICAL_KEYS} if critical else None,
           "frames": {k: frames.get(k) for k in FRAME_KEYS} if frames else None,
           "links": [{"link": name, **{k: l[k] for k in ("from", "to", "checked", "differ", "unpaired", "bytes_sent", "bytes_received")}}
                     for name, l in ((frames or {}).get("links") or {}).items()]}
    return out


def table_text(tab: dict) -> list:
    """The table as rows of text cells (head first), for a page, a card or a terminal: seconds first, the share in brackets."""
    head = ["device", "compute", "transfer", "wait, data in flight", "wait, peer has not started to send", "idle", "window", "on the critical path"]
    rows = [head]
    for r in tab["devices"]:
        if r["split_reliable"]:
            waits = [s_share(r["seconds"]["net_wait"], r["share"]["net_wait"]), s_share(r["seconds"]["peer_wait"], r["share"]["peer_wait"])]
        else:
            waits = [s_share(r["wait_s"], r["wait_share"]) + " for the two waits", "not separable"]
        rows.append([r["device"], s_share(r["seconds"]["compute"], r["share"]["compute"]), s_share(r["seconds"]["transfer"], r["share"]["transfer"])] + waits +
                    [s_share(r["seconds"]["idle"], r["share"]["idle"]), fmt_s(r["window_s"]), fmt_s(r["on_path_s"])])
    t, c = tab["totals"], tab.get("critical")
    if t["split_reliable"]:
        waits = [s_share(t["seconds"]["net_wait"], t["share"]["net_wait"]), s_share(t["seconds"]["peer_wait"], t["share"]["peer_wait"])]
    else:
        waits = [s_share(t["wait_s"], t["wait_s"] / t["device_s"] if t["device_s"] else None) + " for the two waits", "not separable"]
    rows.append([f"all {len(tab['devices'])} device{'s' if len(tab['devices']) != 1 else ''} (sum)", s_share(t["seconds"]["compute"], t["share"]["compute"]),
                 s_share(t["seconds"]["transfer"], t["share"]["transfer"])] + waits +
                [s_share(t["seconds"]["idle"], t["share"]["idle"]), fmt_s(t["device_s"]) + " of device time",
                 (s_share(c["critical_compute_s"], c["share_of_window"]) + " of the window" + (", trace not complete" if c.get("incomplete") else "")) if c else "-"])
    return rows


def critical_words(c: dict | None, compute_sum_s: float | None = None) -> str:
    """One line: the critical compute beside the sum of compute (section 17)."""
    if not c:
        return ""
    out = f"Compute on the critical path: {s_share(c['critical_compute_s'], c['share_of_window'])} of the window"
    if compute_sum_s is not None:
        out += f", beside {fmt_s(compute_sum_s)} of compute summed over the devices"
    if c.get("critical_compute_s_per_token") is not None:
        out += f"; {c['critical_compute_s_per_token'] * 1e3:.2f} ms per decode token"
    if (c.get("requests_in_flight_mean") or 1) > 1.005:
        out += (f". {c['requests_in_flight_mean']:.2f} requests were in flight on average: the value is the sum over the requests "
                f"({fmt_s(c['sum_over_requests_s'])}) over that number; one request has {fmt_s(c['per_request_mean_s'])} on its path")
    if c.get("incomplete"):
        out += ". The trace is not complete, so this is not the value of the whole run: " + "; ".join(c["incomplete"])
    elif c.get("unmatched_steps"):          # a table saved before the `incomplete` list existed
        out += f". {c['unmatched_steps']} steps could not be matched across their group: a lower bound"
    return out + "."


def frames_words(f: dict | None) -> str:
    """One line: the check of the bytes at both ends of every frame (section 19)."""
    if not f:
        return ""
    out = f"Frames checked at both ends: {f['checked']:,}, differ: {f['differ']:,}"
    if f.get("tags_differ"):
        out += f", with another request or slot at the two ends: {f['tags_differ']:,}"
    if f.get("unpaired"):
        out += f", with one end only: {f['unpaired']:,}"
    if f.get("no_bytes"):
        out += f", waits with no byte count: {f['no_bytes']:,} (the check is not complete)"
    return out + f". Bytes sent {f['bytes_sent']:,}, bytes received {f['bytes_received']:,}."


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


# ---- two lanes per device (session 14, C1 to C4; docs/MEASUREMENT.md section 23) ---------------------------------------------
LANE_KINDS = ("copy", "send", "read", "wait", "net_wait", "peer_wait")      # the order lanes.js knows
LANES_MAX = 12000           # spans a timeline.html embeds; a longer request is shown by its window of steps


def lanes_data(run: dict, part: dict | None, requests: list[dict] | None = None, window: tuple | None = None, origin: str | None = None,
               presets: list | None = None) -> dict | None:
    """What lanes.js draws, in ms from the start of `window` ((t0, t1) on the coordinator clock; default the inference
    window). `part` is partition(..., intervals=True) of the same run, so the waits carry the start of their send.
      compute  [rank, t0, t1, request, step, 1 for the wait for the device before an all-reduce]
      comm     [rank, kind, t0, t1, request, peer rank or -1, bytes, bytes at the other end, frame number, step, read], kind in LANE_KINDS:
               a send block is the send call, a read block runs from the start of the read to its end, the wait before
               it is split in two where the split of its device can be read (split_reliable) and the two ends have a
               clock relation, else it is one block. `read` is 1 on a wait block that also holds the read of its frame
               (the start of that read was not recorded)
      flights  [from rank, to rank, end of the send call, end of the flight, bytes sent, request, frame number, bytes received, end kind]:
               end kind 0: the flight ends at the start of the read, which was recorded; 1: it was not recorded, the
               flight ends when the receiver's wait and read end. A frame between two ranks with no clock relation has no flight
    Times are ms with six decimals: whole ns.
      states   [device, state, t0, t1] for the one lane view: 0 to 4 in the order of STATES, 5 the two waits as one
      requests [request, t0, t1, 1 for a warm-up request, slot]
    A run recorded before the start of a read was recorded has no read block: the wait and the read are one block, and
    a frame is in flight until that block ends."""
    if not part or not run["ranks"]:
        return None
    frame_numbers(run)
    w0, w1 = window or (part["window"]["start_ns"], part["window"]["end_ns"])
    ms = lambda v: round((min(max(v, w0), w1) - w0) / 1e6, 6)
    names = [rk["meta"]["rank"] for rk in run["ranks"]]
    off = set(part.get("no_clock_ranks") or [])
    devices, split_of = [], {}
    for name, row in part["per_device"].items():
        ok = split_reliable(row["window"])
        devices.append({"name": name, "host": row["host"], "ranks": list(row["ranks"]), "split": ok,
                        "aligned": all(rk["aligned"] for rk in run["ranks"] if rk["meta"]["rank"] in row["ranks"])})
        split_of.update({r: ok for r in row["ranks"]})
    compute, comm, reads, waits = [], [], 0, 0
    for i, rk in enumerate(run["ranks"]):
        for e in rk["events"]:
            if e["t1"] <= w0 or e["t0"] >= w1 or e["t1"] <= e["t0"]:
                continue
            k = e["kind"]
            if k == "compute":
                compute.append([i, ms(e["t0"]), ms(e["t1"]), e["req"], e["step"], 1 if e.get("ch") == CH_SYNC else 0])
                continue
            tail = [e["req"], names.index(e["peer"]) if e["peer"] in names else -1, e["bytes"] or None, e.get("far_bytes"), e.get("frame"), e["step"]]
            if k in TRANSFER_KINDS:
                comm.append([i, 1 if k in SENDS else 0, ms(e["t0"]), ms(e["t1"])] + tail + [0])
            elif k in WAITS:
                waits += 1
                r0 = e.get("r0")
                end = e["t1"] if r0 is None else r0
                held = [1 if r0 is None else 0]
                if split_of.get(names[i]) and "s0" in e:
                    cut = min(max(e["s0"], e["t0"]), end)
                    comm += [[i, kind, ms(a), ms(b)] + tail + (held if kind == 4 else [0])
                             for kind, a, b in ((5, e["t0"], cut), (4, cut, end)) if min(b, w1) > max(a, w0)]
                elif min(end, w1) > max(e["t0"], w0):
                    comm.append([i, 3, ms(e["t0"]), ms(end)] + tail + held)
                if r0 is not None:
                    reads += 1
                    if min(e["t1"], w1) > max(r0, w0):
                        comm.append([i, 2, ms(r0), ms(e["t1"])] + tail + [0])
    flights, untimed, blind = [], 0, {}
    for (a, b, ch), (sends, got) in socket_pairs(run).items():
        if a not in names or b not in names:
            continue
        for k, (x, y) in enumerate(zip(sends, got)):
            if a in off or b in off:                 # a time of one end says nothing at the other: no flight
                untimed += 1 if y["t1"] >= w0 and y["t0"] <= w1 else 0
                continue
            f0, at = x["t1"], y.get("r0_at", y.get("r0"))
            f1 = max(f0, y["t1"] if at is None else at)
            if f1 >= w0 and f0 <= w1:
                flights.append([names.index(a), names.index(b), ms(f0), ms(f1), x["bytes"], x["req"], k, y["bytes"], 1 if at is None else 0])
                if at is None:
                    blind[f"{a} -> {b}"] = blind.get(f"{a} -> {b}", 0) + 1
    flights.sort(key=lambda f: f[2])
    states = []
    for di, d in enumerate(devices):
        iv = part["per_device"][d["name"]].get("intervals") or {}
        for si, st in enumerate(STATES):
            code = 5 if st in ("net_wait", "peer_wait") and not d["split"] else si
            states += [[di, code, ms(a), ms(b)] for a, b in iv.get(st, []) if min(b, w1) > max(a, w0)]
    warm, slot = warmup_reqs(requests), {r["req"]: r.get("slot", 0) for r in requests or []}
    reqs = []
    for q, iv in sorted(request_intervals(run, requests).items()):
        ends = [v for v in (iv.get("prefill"), iv.get("decode")) if v]
        if ends and max(v[1] for v in ends) > w0 and min(v[0] for v in ends) < w1:
            reqs.append([q, ms(min(v[0] for v in ends)), ms(max(v[1] for v in ends)), 1 if q in warm else 0, slot.get(q, 0)])
    notes = []
    if waits and not reads:
        notes.append("This run was recorded before the start of a read was recorded (session 14): the read of a frame is part of the wait block "
                     "before it (where the wait is split in two, of its part with the data in flight), and a frame is in flight until that block ends.")
    elif blind:
        notes.append("The start of the read was not recorded for " + ", ".join(f"{n} of the frames on {l}" for l, n in sorted(blind.items())) +
                     ": there the read is part of the wait block before it, and the frame is in flight until that block ends.")
    if off:
        notes.append(f"The clock of {', '.join(sorted(off))} has no measured relation to the coordinator clock: its blocks keep their lengths, their "
                     f"place on the time axis is not known, a wait with it at either end is one block, and {untimed} frames to and from it "
                     f"have no line in flight.")
    bad = [d["name"] for d in devices if not d["split"]]
    if bad:
        notes.append(f"On {', '.join(bad)} the two kinds of wait cannot be told apart at the clock bound of the run, or with no clock relation "
                     f"(docs/MEASUREMENT.md section 10): one wait block.")
    if part.get("unmatched_links"):
        notes.append("Sends and receives do not match on: " + ", ".join(part["unmatched_links"]) + ". The waits on these links are one block.")
    return {"domain": [0, round((w1 - w0) / 1e6, 6)], "origin": origin or "time since the start of the inference window", "ranks": names,
            "devices": devices, "kinds": list(LANE_KINDS), "compute": compute, "comm": comm, "flights": flights, "states": states, "requests": reqs,
            "presets": presets or [], "notes": notes, "has_read": bool(reads), "blocks": len(compute) + len(comm), "colors": palette.js_colors()}


def lanes_scope(run: dict, requests: list[dict] | None, req: int | None, limit: int) -> tuple | None:
    """(t0, t1, words): the whole interval of request `req` when the run has at most `limit` spans in it, else None
    (the caller then shows fewer steps)."""
    iv = request_intervals(run, requests).get(req) if req is not None else None
    ends = [v for v in (iv or {}).values() if v]
    if not ends:
        return None
    t0, t1 = min(v[0] for v in ends), max(v[1] for v in ends)
    n = sum(1 for rk in run["ranks"] for e in rk["events"] if e["t1"] > t0 and e["t0"] < t1)
    return (t0, t1, f"time since the start of request {req}") if n <= limit else None


def table_page(tab: dict | None) -> dict | None:
    """The table under a timeline (C4), as text cells: per device the seconds of the five states and the seconds on the
    critical path, per directed link the frames checked and the bytes at both ends, and the two lines above them."""
    if not tab:
        return None
    links = [["link, sender to receiver", "frames checked", "differ", "one end only", "bytes sent", "bytes received"]] + \
            [[l["link"].replace(" -> ", " to "), f"{l['checked']:,}", f"{l['differ']:,}", f"{l['unpaired']:,}", f"{l['bytes_sent']:,}", f"{l['bytes_received']:,}"]
             for l in tab["links"]]
    lines = [x for x in (critical_words(tab.get("critical"), tab["totals"]["seconds"]["compute"]), frames_words(tab.get("frames"))) if x]
    return {"rows": table_text(tab), "links": links, "lines": lines}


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
              over: dict | None = None, part: dict | None = None, requests: list[dict] | None = None, table: dict | None = None) -> dict:
    """The data of timeline.html. The timeline itself is the two lanes per device of lanes_data: the whole request of
    the window when it has at most LANES_MAX spans, with the window of steps as a zoom, else that window alone. A run
    with no decode step shows its whole inference window."""
    names = [rk["meta"]["rank"] for rk in run["ranks"]]
    ranks = [{"name": rk["meta"]["rank"], "host": rk["meta"]["host"], "device": rk["meta"]["device"], "aligned": rk["aligned"]} for rk in run["ranks"]]
    w, lanes = None, None
    if window:
        co = run["ranks"][0]
        in_win = [e for e in co["events"] if window[0] <= e["step"] <= window[1]]
        t0, t1 = min(e["t0"] for e in in_win), max(e["t1"] for e in in_win)
        w = {"first_step": window[0], "last_step": window[1], "ms": (t1 - t0) / 1e6, "req": in_win[0]["req"]}
        marks = sorted({min(e["t0"] for e in in_win if e["step"] == s) for s in range(window[0], window[1] + 1)})
        w["step_starts_ms"] = [(m - t0) / 1e6 for m in marks]
        scope = lanes_scope(run, requests, w["req"], LANES_MAX)
        if scope:
            ms = lambda v: round((v - scope[0]) / 1e6, 6)
            presets = [[f"steps {window[0]} to {window[1]}", ms(t0), ms(t1)]] + \
                      [[f"step {window[0] + k}", ms(a), ms(b)] for k, (a, b) in enumerate(zip(marks, marks[1:] + [t1]))]
            lanes = lanes_data(run, part, requests, scope[:2], scope[2], presets)
            w["scope"] = f"request {w['req']}"
        else:
            presets = [[f"step {window[0] + k}", (a - t0) / 1e6, (b - t0) / 1e6] for k, (a, b) in enumerate(zip(marks, marks[1:] + [t1]))]
            lanes = lanes_data(run, part, requests, (t0, t1), f"time since the start of step {window[0]}", presets)
            w["scope"] = f"decode steps {window[0]} to {window[1]} of request {w['req']}"
    elif part:                               # no decode step (a run that ended in its prefill): the whole inference window
        lanes = lanes_data(run, part, requests)
        w = {"first_step": None, "last_step": None, "ms": part["window"]["ms"], "req": None, "step_starts_ms": [],
             "scope": "the inference window (no decode step was recorded)"}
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
                if decode_step(e) and e["req"] not in warm and e["kind"] in ("send",) + WAITS and e["peer"] in names:      # the sender thread's spans overlap these: not in the bar
                    side = "send" if e["kind"] == "send" else "wait"
                    seg[side][e["peer"]] = seg[side].get(e["peer"], 0.0) + (e["t1"] - e["t0"]) / k / 1e6
        per_step.append(seg)
    links = [{"from": l["from"], "to": l["to"], "bytes_per_step": l["bytes_per_step"], "bytes": l["bytes"]} for l in summ["links"].values()]
    return {"info": info, "ranks": ranks, "window": w, "lanes": lanes, "table": table, "overlap": over,
            "per_step": per_step, "links": links,
            "decode_steps": summ["decode_steps"], "decode_bytes_per_step": summ["decode_bytes_per_step"],
            "decode_bytes_total": summ["decode_bytes_total"], "all_bytes": all_bytes(run, warm), "clock": clocks, "hosts": hosts}


def fill_page(template: str, data) -> str:
    """A page template with the colors of palette.py, the lanes renderer and the data in their places."""
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return (template.replace("/*PALETTE*/", palette.page_css()).replace("/*PATTERNS*/", palette.svg_patterns())
            .replace("/*LANES*/", LANES_JS.read_text()).replace("/*DATA*/null", blob))


def write_html(data: dict, path: Path) -> None:
    path.write_text(fill_page(TEMPLATE.read_text(), data))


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
    summ["overlap"] = over
    summ["phases"] = phases(run, requests)
    part = partition(run, requests, clocks, flights, intervals=True, async_send=async_send)
    summ["critical"] = critical_compute(run, requests)                 # session 14: sections 17 to 19 of docs/MEASUREMENT.md
    summ["frames"] = frame_check(run)
    summ["table"] = device_table(part, summ["critical"], summ["frames"])
    write_html(page_data(run, rows, summ, clocks or {}, hosts, info or {}, window, over, part, requests, table_page(summ["table"])), d / "timeline.html")
    for row in (part or {}).get("per_device", {}).values():            # the interval lists are for the page, not for the record
        row.pop("intervals", None)
    summ["partition"] = part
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
