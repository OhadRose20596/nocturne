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
    by_link: dict = {}
    stamped: dict = {}
    for rank, recs in (paths or {}).items():
        for r in recs:
            if r["link"] not in by_link or r.get("dialed"):
                by_link[r["link"]], stamped[r["link"]] = r, rank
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
        if r.get("final_mono_ns") is not None:
            rank = stamped[link]
            off = 0 if rank == name.get(0) else (((clock or {}).get(rank) or {}).get("start") or {}).get("offset_mono_ns")
            e.update({"moved": r["path"] != "relay", "stamped_by": rank, "relay_up_wall_ns": r.get("relay_wall_ns"),
                      "final_wall_ns": r.get("final_wall_ns"),
                      "on_relay_s": (r["final_mono_ns"] - r["relay_mono_ns"]) / 1e9 if r.get("relay_mono_ns") is not None else None,
                      "final_mono_ns": int(r["final_mono_ns"] - off) if off is not None else None})
        out.append(e)
    return out


def finality(paths: list, requests: list | None) -> dict:
    """record.json network.final: was every link on its final path before the first request (warm-up included)?
    `paths`: the output of pair_paths. Times are on the coordinator's clock; a rank's moment is converted with the clock
    offset measured right after READY, so its error is half that round trip plus the drift since the link came up."""
    out = {"first_request_mono_ns": None, "last_final_mono_ns": None, "last_link": None, "gap_s": None, "before_first_request": None,
           "links_without_moment": [p["link"] for p in paths if p.get("final_mono_ns") is None],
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
        out["before_first_request"] = out["gap_s"] > 0 and not out["links_without_moment"]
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
    return (f"link {f['last_link']} took its final path {-f['gap_s']:.2f} s after the first request started"
            + (f"; no moment for {', '.join(f['links_without_moment'])}" if f.get("links_without_moment") else "")
            + ": the rates of this run are not valid")


def cleanup_check(note: dict) -> dict:
    """Did the mappings of a run leave the router? `note`: network.mapping[host] with router_before and router_after
    (portmap.router_list). `clean` is None when the router has no call that lists its table (NAT-PMP)."""
    ports = {int(p) for p in note.get("run_ports") or []}
    after, before = note.get("router_after") or {}, note.get("router_before") or {}
    left = None if after.get("list") is None else sorted({e["outer"] for e in after["list"] if e.get("desc") == "nocturne" and
                                                          (e.get("inner") in ports or e.get("outer") in ports)})
    return {"entries_before": None if before.get("list") is None else len(before["list"]),
            "entries_after": None if after.get("list") is None else len(after["list"]),
            "ours_before": None if before.get("ours") is None else len(before["ours"]),
            "ours_after": None if after.get("ours") is None else len(after["ours"]),
            "left": left, "held_after": after.get("held") or [],
            "clean": None if left is None else not left and not after.get("held"),
            "why": after.get("why") if left is None else None}


def router_md(network: dict, run_id: str = "") -> list:
    """Markdown lines for VERIFY_INTERNET.md: per host that asked its router, the router's table before and after the run.
    The router's outside address is left out."""
    out = []
    for host, note in sorted((network.get("mapping") or {}).items()):
        if "router_before" not in note:
            continue
        c = note.get("cleanup") or {}
        verdict = {True: "clean", False: "NOT clean", None: "unknown"}[c.get("clean")]
        out.append(f"**{run_id + ', ' if run_id else ''}host {host}** ({note.get('backend') or 'no router answered'}; run ports "
                   f"{', '.join(str(p) for p in note.get('run_ports') or [])}): cleanup {verdict}"
                   + (f", still mapped: {c['left']}" if c.get("left") else "") + (f" ({c['why']})" if c.get("why") else "") + ".")
        out.append("")
        out.append("| when | outside port | protocol | to | description | lease s |")
        out.append("|---|---|---|---|---|---|")
        for when in ("before", "after"):
            lst = (note.get(f"router_{when}") or {}).get("list")
            if lst is None:
                out.append(f"| {when} | no list: {(note.get(f'router_{when}') or {}).get('why') or 'not recorded'} | | | | |")
            elif not lst:
                out.append(f"| {when} | the table is empty | | | | |")
            for e in lst or []:
                out.append(f"| {when} | {e.get('outer', '?')} | {e.get('proto', '?')} | {e.get('lan', '?')}:{e.get('inner', '?')} | {e.get('desc', e.get('raw', ''))} "
                           f"| {e.get('lease_s') if e.get('lease_s') is not None else ''} |")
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
        c = note.get("cleanup")
        if c and c["clean"] is False:
            out.append(f"warning: host {host} still has a port mapping of this run on its router (ports {c['left'] or c['held_after']}): "
                       f"it ends with its lease; remove it by hand")
        elif c:
            out.append(f"router of {host}: " + (f"{c['entries_before']} mappings before the run, {c['entries_after']} after, none of this run left"
                                                 if c["clean"] else f"its table cannot be listed ({c['why']}); this process holds no mapping"))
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
