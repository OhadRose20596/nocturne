"""The record of the paths of a run in net mode (record.json `network.paths`) and its text for the log and the run card.
Pure: no I/O, no engine import. docs/INTERNET.md section 9.
A link takes its final path inside the connect phase and keeps it (net/connector.py). `final` in the record says how long
before the first request the last link was final: tokens per second count requests only, so every counted token ran on
final paths."""
from datetime import datetime, timezone


SHIP_WARN_BYTES = 5e8


def pair_paths(paths: dict | None, planned: list | None, counters: dict | None, relay: dict | None, clock: dict | None = None) -> list:
    """record.json network.paths: one entry per link of the run with the path it took, the time of every ladder step,
    the moment it took its final path, and its bytes. `paths`: {rank name: [ladder records]} as the coordinator collected
    them. `clock`: the coordinator's {rank name: {"start": offsets}}; with it the moment is also on the coordinator's clock."""
    ends: dict = {}             # link -> [(rank, record)]: each end of a link reports its own record
    for rank, recs in (paths or {}).items():
        for r in recs:
            ends.setdefault(r["link"], []).append((rank, r))
    by_link = {link: next((r for _, r in both if r.get("dialed")), both[0][1]) for link, both in ends.items()}     # the dialing end names the steps
    name = {s["gid"]: s["name"] for s in planned or []}
    host = {s["gid"]: s["host"] for s in planned or []}
    out = []
    for link in sorted(by_link, key=lambda k: (k[0], [int(x) for x in k[1:].split(".")])):
        r = by_link[link]
        gids = [int(x) for x in link[1:].split(".")]
        lo, hi = (0, gids[0]) if link[0] == "c" else gids
        key = f"ctl:{name.get(hi)}" if link[0] == "c" else name.get(hi)
        c = ((counters or {}).get(name.get(lo)) or {}).get(key) or {}
        e = {"link": link, "kind": "control" if link[0] == "c" else "data", "ranks": [name.get(lo), name.get(hi)], "hosts": [host.get(lo), host.get(hi)],
             "path": r["path"], "relay_local": r.get("relay_local"), "dialed_by": r.get("host") if r.get("dialed") else r.get("peer"),
             "bootstrap_s": r.get("bootstrap_s"), "total_s": r.get("total_s"),
             "steps": [{k: s.get(k) for k in ("step", "ok", "s", "why", "addr") if s.get(k) is not None} for s in r.get("steps") or []],
             "bytes": {"sent": c.get("sent_bytes"), "received": c.get("recv_bytes"), "from": name.get(lo)} if c else None}
        rl = ((relay or {}).get("links") or {}).get(link)
        if rl:
            e["relay_bytes"] = rl["bytes_ab"] + rl["bytes_ba"]
        e["ends"] = len(ends[link])
        timed = []              # (the moment on the coordinator's clock, rank, record) of every end that stamped one
        for rank, x in ends[link]:
            if x.get("final_mono_ns") is not None:
                off = 0 if rank == name.get(0) else (((clock or {}).get(rank) or {}).get("start") or {}).get("offset_mono_ns")
                timed.append((int(x["final_mono_ns"] - off) if off is not None else None, rank, x))
        if timed:               # a link is final when its later end is: the moment is the later of the two
            known = all(t[0] is not None for t in timed)
            when, rank, x = max(timed, key=lambda t: t[0]) if known else timed[0]
            e.update({"moved": r["path"] != "relay", "stamped_by": rank, "ends_timed": len(timed), "relay_up_wall_ns": x.get("relay_wall_ns"),
                      "final_wall_ns": x.get("final_wall_ns"),
                      "on_relay_s": (x["final_mono_ns"] - x["relay_mono_ns"]) / 1e9 if x.get("relay_mono_ns") is not None else None,
                      "final_mono_ns": when if known else None})
        out.append(e)
    return out


def finality(paths: list, requests: list | None) -> dict:
    """record.json network.final: was every link on its final path before the first request (warm-up included)?
    `paths`: the output of pair_paths. Times are on the coordinator's clock; a rank's moment is converted with the clock
    offset measured right after READY, so its error is half that round trip plus the drift since the link came up."""
    out = {"first_request_mono_ns": None, "last_final_mono_ns": None, "last_link": None, "gap_s": None, "before_first_request": None,
           "links_without_moment": [p["link"] for p in paths if p.get("final_mono_ns") is None],
           "links_with_one_end": [p["link"] for p in paths if p.get("ends_timed", p.get("ends", 2)) < 2],
           "rule": "a link takes its final path inside the connect phase and never changes it; tokens per second count requests only"}
    t0s = [q["t0_mono_ns"] for q in requests or [] if q.get("t0_mono_ns")]
    timed = [p for p in paths if p.get("final_mono_ns") is not None]
    if timed:
        last = max(timed, key=lambda p: p["final_mono_ns"])
        out.update(last_final_mono_ns=last["final_mono_ns"], last_link=last["link"])
    if t0s:
        out["first_request_mono_ns"] = min(t0s)
    if timed and t0s:
        for p in timed:
            p["final_before_first_request_s"] = (min(t0s) - p["final_mono_ns"]) / 1e9
        out["gap_s"] = (min(t0s) - out["last_final_mono_ns"]) / 1e9
        out["before_first_request"] = out["gap_s"] > 0 and not out["links_without_moment"] and not out["links_with_one_end"]
    return out


def wall_text(ns) -> str:
    return datetime.fromtimestamp(ns / 1e9, timezone.utc).strftime("%H:%M:%S.%f")[:-3] + " UTC" if ns else "?"


def final_text(network: dict) -> str | None:
    """One sentence for the log and the card: when the last link was final, against the first request."""
    f = network.get("final") or {}
    if f.get("before_first_request") is None:
        return None
    if f["before_first_request"]:
        return (f"every link was on its final path {f['gap_s']:.2f} s before the first request (the last one: {f['last_link']}); "
                "tokens per second count requests only, so no counted token ran while a link was still moving off the relay")
    if f.get("gap_s") is not None and f["gap_s"] > 0:
        part = sorted(set(f.get("links_without_moment") or []) | set(f.get("links_with_one_end") or []))
        return (f"the moment of the final path is not known from both ends of {', '.join(part)}: this run does not prove that its "
                f"rates were measured on final paths")
    return (f"link {f['last_link']} took its final path {-f['gap_s']:.2f} s after the first request started"
            + (f"; no moment for {', '.join(f['links_without_moment'])}" if f.get("links_without_moment") else "")
            + ": the rates of this run are not valid")


def _tcp(e: dict) -> bool:
    return str(e.get("proto", "TCP")).upper() == "TCP"


def _ident(e: dict) -> tuple:
    return (e.get("outer"), str(e.get("proto", "TCP")).upper(), e.get("lan"), e.get("inner"))


def cleanup_check(note: dict) -> dict:
    """Did the mappings of a run leave the router? `note`: network.mapping[host] with router_before, router_during and
    router_after (portmap.router_list), `ports` (what each run port got) and `error` (the outcome of the request is unknown).
    A mapping is known by its outside port, protocol, address and inside port, not by its description.
    clean False: a port is still held or unresolved by the process that asked, or the router still shows a run port.
    clean True: nothing of that, the table after is complete or every run port was read on its own, and the same reading
    showed the mappings while the run held them (the control). clean None: not proven either way; `why` says what is missing."""
    ports = {int(p) for p in note.get("run_ports") or []}
    before, during, after = (note.get(k) or {} for k in ("router_before", "router_during", "router_after"))
    got = {int(p): v[1] for p, v in (note.get("ports") or {}).items() if isinstance(v, (list, tuple)) and len(v) == 2}     # port -> outside port
    unknown = bool(note.get("error"))                       # the request may have mapped any of the run ports
    watch = set(got.values()) | ports
    not_asked = before.get("asked") is False and after.get("asked") is False and not got       # --no-map: the router never heard of the run
    known_before = {_ident(e) for e in before.get("list") or []}

    def status(t: dict) -> str:
        return t.get("status") or ("complete" if t.get("list") is not None else "unavailable")

    def rows(t: dict) -> list:
        """The table's entries on a run port of this run, from the list and from the call per port."""
        out = [e for e in t.get("list") or [] if _tcp(e) and (e.get("outer") in watch or (e.get("desc") == "nocturne" and e.get("inner") in ports))]
        out += [dict(q["entry"], outer=q["entry"].get("outer", q.get("outer"))) for q in (t.get("ports") or {}).values() if q.get("entry")]
        return [e for e in out if e.get("outer") in got.values() or unknown or _ident(e) not in known_before]

    left = sorted({e.get("outer") for e in rows(after)})
    held = sorted(after.get("held") or [])
    unresolved = sorted(u["port"] if isinstance(u, dict) else u for u in after.get("unresolved") or [])
    asked = {int(p): q for p, q in (after.get("ports") or {}).items()}
    read_each = bool(ports) and all(p in asked and asked[p].get("why") is None for p in ports)
    shown = {e.get("outer") for e in rows(during)}
    control = None if not got else all(o in shown for o in got.values())
    why = None
    if held or unresolved or left:
        clean = False
    elif not_asked:
        clean = True
    elif "router_after" not in note:
        clean, why = None, "the router's table was not read after the run"
    elif status(after) != "complete" and not read_each:
        clean, why = None, after.get("why") or f"the router's table after the run is {status(after)}"
    elif unknown:
        clean, why = None, "the request for the mappings got no answer, so the table was never seen to show them: their absence proves nothing"
    elif got and not control:
        clean, why = None, "the router's table did not show this run's mappings while the run held them: their absence after proves nothing"
    else:
        clean = True
    return {"entries_before": None if before.get("list") is None else len(before["list"]),
            "entries_after": None if after.get("list") is None else len(after["list"]),
            "ours_before": None if before.get("ours") is None else len(before["ours"]),
            "ours_after": None if after.get("ours") is None else len(after["ours"]),
            "status_before": status(before), "status_after": status(after), "mapped": sorted(got), "control": control,
            "unknown": unknown, "asked": not not_asked,
            "left": left, "held_after": held, "unresolved_after": unresolved, "clean": clean, "why": why}


def cleanup_text(host: str, c: dict) -> str:
    """One line per host that asked its router. A line that starts with "warning: " is a cleanup that is not proven."""
    if c.get("clean") is False:
        ports = sorted(set(c.get("left") or []) | set(c.get("held_after") or []) | set(c.get("unresolved_after") or []))
        return (f"warning: host {host} still has a port mapping of this run on its router (ports {ports}): "
                f"it ends with its lease; remove it by hand")
    if c.get("clean") and c.get("asked") is False:
        return f"router of {host}: never asked (port mapping is off on this host)"
    if c.get("clean"):
        return (f"router of {host}: {c.get('entries_before')} mappings before the run, {c.get('entries_after')} after, none of this run left"
                + ("" if c.get("mapped", True) else " (nothing was mapped)"))
    if c.get("mapped") == [] and not c.get("unknown"):
        return f"router of {host}: no mapping was made, and its table could not be read ({c.get('why')})"
    return (f"warning: router of {host}: the removal of this run's mappings is not proven ({c.get('why')}); "
            f"the process that asked holds no mapping and none is unresolved")


def router_md(network: dict, run_id: str = "") -> list:
    """Markdown lines for VERIFY_INTERNET.md: per host that asked its router, the router's table before the run, while the
    run held its mappings, and after. The router's outside address is left out."""
    out = []
    for host, note in sorted((network.get("mapping") or {}).items()):
        if "router_before" not in note:
            continue
        c = note.get("cleanup") or {}
        verdict = {True: "clean", False: "NOT clean", None: "not proven"}[c.get("clean")]
        still = sorted(set(c.get("left") or []) | set(c.get("held_after") or []) | set(c.get("unresolved_after") or []))
        out.append(f"**{run_id + ', ' if run_id else ''}host {host}** ({note.get('backend') or 'no router answered'}; run ports "
                   f"{', '.join(str(p) for p in note.get('run_ports') or [])}): cleanup {verdict}"
                   + (f", still mapped: {still}" if still else "") + (f" ({c['why']})" if c.get("why") else "") + ".")
        out.append("")
        out.append("| when | outside port | protocol | to | description | lease s |")
        out.append("|---|---|---|---|---|---|")
        for when in ("before", "during", "after"):
            t = note.get(f"router_{when}")
            if t is None and when == "during":
                continue
            t = t or {}
            lst, st = t.get("list"), t.get("status")
            if lst is None:
                out.append(f"| {when} | no list: {t.get('why') or 'not recorded'} | | | | |")
            elif not lst:
                out.append(f"| {when} | the table is empty | | | | |")
            for e in lst or []:
                out.append(f"| {when} | {e.get('outer', '?')} | {e.get('proto', '?')} | {e.get('lan', '?')}:{e.get('inner', '?')} | {e.get('desc', e.get('raw', ''))} "
                           f"| {e.get('lease_s') if e.get('lease_s') is not None else ''} |")
            if lst is not None and st and st != "complete":
                out.append(f"| {when} | the table is {st}: {t.get('why')} | | | | |")
            for p, q in sorted((t.get("ports") or {}).items()):
                e = q.get("entry")
                out.append(f"| {when}, port {p} read alone | " + (f"{e.get('outer', q.get('outer'))} | {e.get('proto', 'TCP')} | {e.get('lan', '?')}:{e.get('inner', '?')} | "
                                                                 f"{e.get('desc', e.get('raw', ''))} | {e.get('lease_s') if e.get('lease_s') is not None else ''} |" if e
                                                                 else f"{'no entry' if q.get('why') is None else 'not read: ' + str(q['why'])} | | | | |"))
        out.append("")
    return out


def paths_text(network: dict) -> list:
    """The lines the log and the run card print: one per link, then the warning of the relayed ones."""
    out = []
    for p in network.get("paths") or []:
        tried = ", ".join(f"{s['step']} {'ok' if s.get('ok') else 'no'} {s.get('s', 0):.2f} s" for s in p["steps"] if s.get("why") not in ("off", "not built"))
        b = p.get("bytes") or {}
        when = ""
        if p.get("final_wall_ns"):
            when = (f" at {wall_text(p['final_wall_ns'])}, " + (f"{p['on_relay_s']:.2f} s after its relayed connection came up" if p.get("moved")
                                                               else "stayed on the relay"))
        out.append(f"{p['link']:<7} {p['hosts'][0]} - {p['hosts'][1]}: {p['path']}" + (" (tracker on one end's host)" if p.get("relay_local") else "")
                   + when + f"; ladder {p.get('total_s') or 0:.2f} s ({tried})"
                   + (f"; {b['sent'] / 1e6:.2f} MB sent, {b['received'] / 1e6:.2f} MB received" if b.get("sent") is not None else ""))
    ft = final_text(network)
    if ft:
        out.append(ft if (network.get("final") or {}).get("before_first_request") else "warning: " + ft)
    for host, note in sorted((network.get("mapping") or {}).items()):
        if note.get("cleanup"):
            out.append(cleanup_text(host, note["cleanup"]))
    relayed = [p for p in network.get("paths") or [] if p["path"] == "relay"]
    if relayed:
        far = [p["link"] for p in relayed if not p.get("relay_local")]
        out.append(f"warning: {len(relayed)} of {len(network['paths'])} links are relayed through the tracker host: their rate is the tracker host's "
                   f"upload and download, not the pair's own" + (f" (both ends away from the tracker: {', '.join(far)})" if far else ""))
    shipped = [p for p in relayed if p["kind"] == "control" and ((p.get("bytes") or {}).get("sent") or 0) >= SHIP_WARN_BYTES]
    if shipped:
        out.append("warning: weights went through the relay to " + ", ".join(f"{p['hosts'][1]} ({p['bytes']['sent'] / 1e9:.2f} GB)" for p in shipped)
                   + ": ship them once with --ship-only before a measured run, or use a direct path")
    return out


def warnings(network: dict) -> list:
    """The warnings of a run with relayed links, without the word warning."""
    return [x[len("warning: "):] for x in paths_text(network) if x.startswith("warning: ")]
