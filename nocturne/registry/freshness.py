"""When a record of the registry is stale, and whether it is a record of this run at all (docs/PLANNER.md section 13.3).
Pure: no I/O, no torch. A profile or a device summary is stale when the compute code changed, torch changed, the device
changed, or it is older than 30 days. A link is stale after 6 hours. A record whose own time is not a number, or is ahead
of the clock that wrote its row, is stale too. COMPUTE_FILES are the engine files that set the time of a layer; their
hash (nocturne.registry.compute_hash) replaces the whole engine hash for profiles only.
Identity (`identity`) is a different question: a record measured on another machine, another device kind, another shape
or another thread count is not a record of this run. The planner never reads it."""
import math

MAX_AGE_S = 30 * 86400
LINK_MAX_AGE_S = 6 * 3600
MAX_AHEAD_S = 300.0
COMPUTE_FILES = ("arch.py", "config.py", "devices.py", "model.py", "profile.py", "quant.py", "shard.py")


def _kind(device) -> str:
    return str(device or "").split(":")[0]


def _num(v) -> float | None:
    """A finite number, or None. True and False are not times."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def _same_device(inv: dict, rec: dict) -> bool:
    """The hardware id of an inventory is of its default device: it says something about a record of that device kind only."""
    return bool(inv.get("hardware") and rec.get("hardware") and _kind(inv.get("device")) == _kind(rec.get("device")))


def measured_at(rec: dict) -> float | None:
    """When the numbers were measured: the record's own time, else the time of its row. The row is written after the
    measurement by the clock of the registry, so an own time later than the row is cut to the row."""
    own, row = _num(rec.get("time")), _num(rec.get("_t"))
    if own is None:
        return row
    return own if row is None else min(own, row)


def time_rules(rec: dict, now: float) -> list:
    """The rules the time of a record breaks, apart from its age: it is not a number, or it is ahead of the clock that
    wrote its row (of `now` for a record with no row time) by more than MAX_AHEAD_S."""
    out = []
    if rec.get("time") is not None and _num(rec.get("time")) is None:
        out.append("the time of the record is not a number")
        return out
    own, row = _num(rec.get("time")), _num(rec.get("_t"))
    ahead = 0.0 if own is None else own - (now if row is None else row)
    if ahead > MAX_AHEAD_S:
        out.append(f"the clock of the host was {age_span(ahead)} ahead when it measured")
    return out


def record_stale(rec: dict, now: float, compute_sha256: str | None = None, inventory: dict | None = None,
                 max_age_s: float = MAX_AGE_S) -> list:
    """The rules a profile or a device summary breaks, as text. Empty: fresh. `inventory` is the newest inventory of
    the host; a rule that needs a value the record or the inventory does not hold makes no claim here (identity()
    lists what could not be compared)."""
    out = []
    if compute_sha256:
        have = rec.get("compute_sha256")
        if not have:
            out.append("the compute code changed (the record has no compute code hash)")
        elif have != compute_sha256:
            out.append("the compute code changed")
    inv = inventory or {}
    if inv.get("torch") and rec.get("torch") and str(inv["torch"]) != str(rec["torch"]):
        out.append(f"torch changed ({rec['torch']} to {inv['torch']})")
    kinds = [_kind(k) for k in inv.get("device_kinds") or ([inv["device"]] if inv.get("device") else [])]      # what torch can use on the host now
    if kinds and rec.get("device") and _kind(rec["device"]) not in kinds:
        out.append(f"the device changed ({_kind(rec['device'])} to {_kind(inv.get('device') or kinds[0])})")
    elif _same_device(inv, rec) and str(inv["hardware"]) != str(rec["hardware"]):
        out.append(f"the device changed ({rec['hardware']} to {inv['hardware']})")
    out += time_rules(rec, now)
    t = measured_at(rec)
    if t is None or now - t > max_age_s:
        out.append(f"older than {max_age_s / 86400:.0f} days")
    return out


def identity(rec: dict, device: str | None = None, shape_keys=None, inventory: dict | None = None, threads: int | None = None) -> tuple:
    """(wrong, unknown) of a profile or a device summary against the run that would read it. `wrong`: it was measured
    on another device kind than the run uses on this host, for another shape, on another machine than the inventory
    of the host names, or with another thread count (cpu). A record with a wrong field is not a record of this run.
    `unknown`: what the record, or the inventory, does not say, so it could not be compared. device: the device of the
    run on this host. shape_keys: the keys the record may carry (profile.shape_key of the mode shape); None for a
    device summary. threads: the thread count the run uses on a cpu host, None when it is not known."""
    wrong, unknown = [], []
    inv = inventory or {}
    if device:
        if not rec.get("device"):
            unknown.append("the device")
        elif _kind(rec["device"]) != _kind(device):
            wrong.append(f"measured on {_kind(rec['device'])}, the run uses {_kind(device)}")
    if shape_keys:
        if not rec.get("shape_key"):
            unknown.append("the shape")
        elif rec["shape_key"] not in shape_keys:
            wrong.append(f"measured for another shape ({rec['shape_key']})")
    if not rec.get("host") or not inv.get("hostname"):
        unknown.append("the machine")
    elif str(rec["host"]).lower() != str(inv["hostname"]).lower():
        wrong.append(f"measured on the machine {rec['host']}, the host is the machine {inv['hostname']}")
    if not rec.get("torch") or not inv.get("torch"):
        unknown.append("torch")
    if device and _kind(device) == "cpu":
        if not rec.get("torch_threads") or not threads:
            unknown.append("the thread count")
        elif int(rec["torch_threads"]) != int(threads):
            wrong.append(f"measured with {int(rec['torch_threads'])} threads, the run uses {int(threads)}")
    return wrong, unknown


def link_stale(rec: dict, now: float, max_age_s: float = LINK_MAX_AGE_S) -> list:
    t = measured_at(rec)
    return time_rules(rec, now) + ([f"older than {max_age_s / 3600:.0f} hours"] if t is None or now - t > max_age_s else [])


SELF_TOL = 0.15             # the slope of a kind and its one layer time may differ by this part of the layer
FIXED_MS = 5.0              # and by this much: the fixed part of a step was under 4 ms on every device measured
ALONE_TOL = 0.5             # two timings of the same one layer step may differ by this part of the smaller


def contradictions(profile: dict) -> list:
    """What a profile says against itself, as text. Empty: nothing, or it holds no raw times to compare.
    The benchmark times one layer (raw_ms decode_1) and three (decode_3). decode_ms is the slope, and the fixed part of
    a step is what is left of decode_1: the same small code for every kind. A kind whose one layer time and slope
    differ by more than SELF_TOL of the layer and by more than FIXED_MS was timed while something else moved (memory
    that did not fit, another process): the slope is then not the time of a layer. alone_ms is a second timing of the
    one layer step of the first kind. A row that contradicts itself is written not valid and is not read (store.py)."""
    out = []
    kinds = profile.get("kinds") if isinstance(profile.get("kinds"), list) else []
    for i, k in enumerate(kinds):
        raw = k.get("raw_ms") if isinstance(k, dict) and isinstance(k.get("raw_ms"), dict) else {}
        t1, per = _num(raw.get("decode_1")), _num(k.get("decode_ms")) if isinstance(k, dict) else None
        if t1 is None or per is None or t1 <= 0:
            continue
        if abs(t1 - per) > max(SELF_TOL * t1, FIXED_MS):
            out.append(f"kind {i + 1}: one layer took {t1:.1f} ms and the slope from one layer to three gives {per:.1f} ms per layer")
    first = kinds[0].get("raw_ms") if kinds and isinstance(kinds[0], dict) and isinstance(kinds[0].get("raw_ms"), dict) else {}
    t1, alone = _num(first.get("decode_1")), _num(profile.get("alone_ms"))
    if t1 and alone and abs(t1 - alone) > max(ALONE_TOL * min(t1, alone), FIXED_MS):
        out.append(f"the one layer step took {t1:.1f} ms in the slope test and {alone:.1f} ms alone")
    return out


def state(rec: dict | None, reasons: list | None = None) -> str:
    """fresh, stale or missing."""
    return "missing" if rec is None else ("stale" if reasons else "fresh")


def age_span(seconds: float) -> str:
    s = max(0.0, float(seconds))
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.0f} minutes"
    if s < 2 * 86400:
        return f"{s / 3600:.0f} hours"
    return f"{s / 86400:.0f} days"


def age_text(seconds: float | None) -> str:
    if seconds is None:
        return "age unknown"
    return age_span(seconds) + " old"


def source_lines(sources: dict) -> list:
    """One line per host and per pair: where its numbers come from, their age, the stale rule that applies, what could
    not be compared with the run, and the records that were not used. A pair whose two directions take different paths
    gets one line per direction."""
    out = []
    for h, s in (sources.get("hosts") or {}).items():
        mode = f" in the mode {s['mode']}" if s.get("mode") not in (None, "default") else ""
        if s["source"] == "estimated":
            line = f"{h}: {s['confidence']}, from " + " and ".join(s.get("basis") or [])
        elif s["source"] == "file":
            line = f"{h}: profile from the file {s.get('file')}" + (", a hand entry" if s.get("legacy") else "") + \
                   (f", {age_text(s['age_s'])}" if s.get("age_s") is not None else "")
        elif s["source"] == "fresh":
            line = f"{h}: profile measured now" + (f" ({s['why']})" if s.get("why") else "")
        elif s["source"] == "cache":
            line = f"{h}: profile from the cache file of this machine, {age_text(s['age_s'])}" + (f" ({s['why']})" if s.get("why") else "")
        else:
            line = f"{h}: profile{mode} from the registry, {age_text(s['age_s'])}"
        out.append(line + _marks(s))
    links = sources.get("links") or {}
    done = set()
    for k, s in links.items():
        a, b = (x.strip() for x in k.split("->"))
        if (b, a) in done:
            continue
        done.add((a, b))
        back = links.get(f"{b} -> {a}")
        if back is not None and (back.get("path"), back["source"]) != (s.get("path"), s["source"]):      # each direction on its own path
            out += [_link_line(f"{a} -> {b}", s), _link_line(f"{b} -> {a}", back)]
        else:
            out.append(_link_line(f"{a} - {b}", s))
    return out


def _marks(s: dict) -> str:
    out = f"; stale: {'; '.join(s['stale'])}" if s.get("stale") else ""
    if s.get("unverified"):
        out += f"; not verified: {', '.join(s['unverified'])}"
    if s.get("not_used"):
        out += f"; not used: {'; '.join(s['not_used'])}"
    if s.get("left_out"):
        out += "; left out of the estimate: " + "; ".join(f"{k} ({', '.join(v)})" for k, v in s["left_out"].items())
    if s.get("note"):
        out += f"; {s['note']}"
    return out


def _link_line(name: str, s: dict) -> str:
    if s["source"] == "file":
        line = f"{name}: {s['path'] + ' ' if s.get('path') else ''}link from the file {s.get('file')}" + \
               (", from before the paths" if s.get("legacy") else "") + (f", {age_text(s['age_s'])}" if s.get("age_s") is not None else "")
    elif s["source"] == "fresh":
        line = f"{name}: link probed now"
    else:
        line = f"{name}: {s.get('path')} link from the registry, {age_text(s['age_s'])}"
    return line + _marks(s)
