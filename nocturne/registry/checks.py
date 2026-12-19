"""The rules of the checks at request time (docs/PLANNER.md section 13.5). Pure: no I/O, no torch.
The I/O around them is autoplan.request_checks: one light probe per host and one round trip per pair, in parallel."""
from .freshness import link_stale

MOVED = 0.5                 # a round trip that moved by more than this share of the registry's value: probe the pair again
TARGET_S = 3.0              # the wall time the checks of four hosts should stay under; the limit of one round trip
PROBE_LIMIT_S = 8.0         # the limit of one light probe. A WSL2 host answers in 3.5 to 4.2 s; at 3 s such a host was left out
KEEP_S = 60.0               # the last good answer of a host is used for this long with no new probe


def link_action(rec: dict | None, rtt_now_ms: float | None, now: float) -> tuple:
    """("keep" | "probe", why) for one pair. rec: the registry's link of the path the run takes, or None.
    rtt_now_ms: the round trip measured now, or None when it was not measured."""
    if rec is None:
        return "probe", "no link record"
    stale = link_stale(rec, now)
    if stale:
        return "probe", stale[0]
    base = rec.get("rtt_ms")
    if rtt_now_ms is not None and base:
        moved = abs(rtt_now_ms - base) / base
        if moved > MOVED:
            return "probe", f"the round trip moved by {moved * 100:.0f} percent ({base:.2f} to {rtt_now_ms:.2f} ms)"
    return "keep", None


def probe_result(res) -> dict:
    """What the plan keeps of a link probe at request time. A prober of several steps answers {"by_path", "failed"}:
    the pair counts as probed only when some step wrote a link, and every step that gave none is kept with its reason,
    so the plan does not read an older record of that path. A probe that answers nothing wrote its link or raised."""
    if not isinstance(res, dict) or "by_path" not in res:
        return {"probed": True}
    failed = {str(k[2] if isinstance(k, (tuple, list)) else k): str(why) for k, why in (res.get("failed") or {}).items()}
    out = {"probed": bool(res["by_path"])}
    if failed:
        out["failed"] = failed
    if not out["probed"]:
        out["error"] = "no path gave a link: " + ("; ".join(f"{s}: {w}" for s, w in failed.items()) or "the probe wrote nothing")
    return out


def kept(row: dict | None, now: float, keep_s: float = KEEP_S) -> tuple | None:
    """(the answer, its age in s) when the newest light probe the registry holds of a host is young enough to stand in for
    a new one, else None. row: Registry.probe(host), with the time it was written as _t."""
    if not isinstance(row, dict) or row.get("_t") is None:
        return None
    age = now - float(row["_t"])
    if not 0.0 <= age < keep_s:
        return None
    return {k: v for k, v in row.items() if not k.startswith("_")}, age


def decided(what: str, limit_s: float = PROBE_LIMIT_S, keep_s: float = KEEP_S, seconds: float | None = None, age_s: float | None = None) -> str:
    """Which of the two decided about a host: the answer that was kept, or the limit of the probe."""
    if what == "kept":
        return f"the answer of {age_s:.0f} s ago is kept (an answer is kept for {keep_s:.0f} s)"
    if what == "probe":
        return f"answered in {seconds:.1f} s (limit {limit_s:.0f} s)"
    return f"no answer in {limit_s:.0f} s, and its last answer is older than {keep_s:.0f} s"


def host_result(light: dict | None, error: str | None = None, seconds: float | None = None, decided: str | None = None,
                kept_s: float | None = None) -> dict:
    """What the plan keeps of one host's light probe: reachable, the power state, the free RAM, and what decided
    (`decided`, the text of the function above; kept_s: the age of a kept answer)."""
    extra = ({"decided": decided} if decided else {}) | ({"kept_s": kept_s} if kept_s is not None else {})
    if light is None:
        return {"reachable": False, "error": error or "no answer", "s": seconds, **extra}
    return {"reachable": True, "power": ((light.get("state") or {}).get("power")), "free_bytes": ((light.get("ram") or {}).get("available_bytes")),
            "s": seconds, **extra}


def notes(hosts: dict, pairs: dict) -> list:
    """The lines the plan says about the checks: hosts left out, hosts on battery, pairs probed again."""
    out = []
    gone = sorted(h for h, r in hosts.items() if not r["reachable"])
    if gone:
        out.append("Left out, no answer at request time: " + ", ".join(
            f"{h} ({hosts[h].get('error')}" + (f"; {hosts[h]['decided']}" if hosts[h].get("decided") else "") + ")" for h in gone) + ".")
    again_not = sorted(h for h, r in hosts.items() if r.get("kept_s") is not None)
    if again_not:
        out.append(f"Not probed again, the answer of the last {KEEP_S:.0f} s is kept: " + ", ".join(f"{h} ({hosts[h]['kept_s']:.0f} s old)" for h in again_not) + ".")
    batt = sorted(h for h, r in hosts.items() if r.get("power") == "battery")
    if batt:
        out.append(f"On battery: {', '.join(batt)}. The plan stands; the run record will mark the run not valid.")
    again = sorted(k for k, p in pairs.items() if p.get("probed"))
    if again:
        out.append("Links probed again before planning: " + "; ".join(f"{k} ({pairs[k]['why']})" for k in again) + ".")
    return out
