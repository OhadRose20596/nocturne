"""When a record of the registry is stale (docs/PLANNER.md section 13.3). Pure: no I/O, no torch.
A profile or a device summary is stale when the compute code changed, torch changed, the device changed, or it is older
than 30 days. A link is stale after 6 hours. COMPUTE_FILES are the engine files that set the time of a layer; their hash
(nocturne.registry.compute_hash) replaces the whole engine hash for profiles only."""
MAX_AGE_S = 30 * 86400
LINK_MAX_AGE_S = 6 * 3600
COMPUTE_FILES = ("arch.py", "config.py", "devices.py", "model.py", "profile.py", "quant.py", "shard.py")


def _kind(device) -> str:
    return str(device or "").split(":")[0]


def measured_at(rec: dict) -> float | None:
    """When the numbers were measured: the record's own time, else the time of its row."""
    t = rec.get("time") if isinstance(rec.get("time"), (int, float)) else rec.get("_t")
    return float(t) if isinstance(t, (int, float)) else None


def record_stale(rec: dict, now: float, compute_sha256: str | None = None, inventory: dict | None = None,
                 max_age_s: float = MAX_AGE_S) -> list:
    """The rules a profile or a device summary breaks, as text. Empty: fresh. `inventory` is the newest inventory of
    the host; a rule that needs a value the record or the inventory does not hold makes no claim."""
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
    if inv.get("device") and rec.get("device") and _kind(inv["device"]) != _kind(rec["device"]):
        out.append(f"the device changed ({_kind(rec['device'])} to {_kind(inv['device'])})")
    elif inv.get("hardware") and rec.get("hardware") and str(inv["hardware"]) != str(rec["hardware"]):
        out.append(f"the device changed ({rec['hardware']} to {inv['hardware']})")
    t = measured_at(rec)
    if t is None or now - t > max_age_s:
        out.append(f"older than {max_age_s / 86400:.0f} days")
    return out


def link_stale(rec: dict, now: float, max_age_s: float = LINK_MAX_AGE_S) -> list:
    t = measured_at(rec)
    return [f"older than {max_age_s / 3600:.0f} hours"] if t is None or now - t > max_age_s else []


def state(rec: dict | None, reasons: list | None = None) -> str:
    """fresh, stale or missing."""
    return "missing" if rec is None else ("stale" if reasons else "fresh")


def age_text(seconds: float | None) -> str:
    if seconds is None:
        return "age unknown"
    s = max(0.0, float(seconds))
    if s < 90:
        return f"{s:.0f} s old"
    if s < 5400:
        return f"{s / 60:.0f} minutes old"
    if s < 2 * 86400:
        return f"{s / 3600:.0f} hours old"
    return f"{s / 86400:.0f} days old"


def source_lines(sources: dict) -> list:
    """One line per host and per pair: where its numbers come from, their age, the stale rule that applies."""
    out = []
    for h, s in (sources.get("hosts") or {}).items():
        if s["source"] == "estimated":
            line = f"{h}: {s['confidence']}, from " + " and ".join(s.get("basis") or [])
        elif s["source"] == "file":
            line = f"{h}: profile from the file {s.get('file')}"
        elif s["source"] == "fresh":
            line = f"{h}: profile measured now" + (f" ({s['why']})" if s.get("why") else "")
        else:
            line = f"{h}: profile from the registry, {age_text(s['age_s'])}"
        out.append(line + (f"; stale: {'; '.join(s['stale'])}" if s.get("stale") else ""))
    done = set()
    for k, s in (sources.get("links") or {}).items():
        a, b = (x.strip() for x in k.split("->"))
        if (b, a) in done:
            continue
        done.add((a, b))
        if s["source"] == "file":
            line = f"{a} - {b}: link from the file {s.get('file')}"
        elif s["source"] == "fresh":
            line = f"{a} - {b}: link probed now"
        else:
            line = f"{a} - {b}: {s.get('path')} link from the registry, {age_text(s['age_s'])}"
        out.append(line + (f"; stale: {'; '.join(s['stale'])}" if s.get("stale") else ""))
    return out
