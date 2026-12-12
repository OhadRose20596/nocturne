"""The rules of the checks at request time (docs/PLANNER.md section 13.5). Pure: no I/O, no torch.
The I/O around them is autoplan.request_checks: one light probe per host and one round trip per pair, in parallel."""
from .freshness import link_stale

MOVED = 0.5                 # a round trip that moved by more than this share of the registry's value: probe the pair again
TARGET_S = 3.0              # the wall time the checks of four hosts should stay under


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


def host_result(light: dict | None, error: str | None = None, seconds: float | None = None) -> dict:
    """What the plan keeps of one host's light probe: reachable, the power state, the free RAM."""
    if light is None:
        return {"reachable": False, "error": error or "no answer", "s": seconds}
    return {"reachable": True, "power": ((light.get("state") or {}).get("power")), "free_bytes": ((light.get("ram") or {}).get("available_bytes")),
            "s": seconds}


def notes(hosts: dict, pairs: dict) -> list:
    """The lines the plan says about the checks: hosts left out, hosts on battery, pairs probed again."""
    out = []
    gone = sorted(h for h, r in hosts.items() if not r["reachable"])
    if gone:
        out.append("Left out, no answer at request time: " + ", ".join(f"{h} ({hosts[h].get('error')})" for h in gone) + ".")
    batt = sorted(h for h, r in hosts.items() if r.get("power") == "battery")
    if batt:
        out.append(f"On battery: {', '.join(batt)}. The plan stands; the run record will mark the run not valid.")
    again = sorted(k for k, p in pairs.items() if p.get("probed"))
    if again:
        out.append("Links probed again before planning: " + "; ".join(f"{k} ({pairs[k]['why']})" for k in again) + ".")
    return out
