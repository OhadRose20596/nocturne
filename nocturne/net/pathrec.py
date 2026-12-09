"""The record of the paths of a run in net mode (record.json `network.paths`) and its text for the log and the run card.
Pure: no I/O, no engine import. docs/INTERNET.md section 9."""


SHIP_WARN_BYTES = 5e8


def pair_paths(paths: dict | None, planned: list | None, counters: dict | None, relay: dict | None) -> list:
    """record.json network.paths: one entry per link of the run with the path it took, the time of every ladder step,
    and its bytes. `paths`: {rank name: [ladder records]} as the coordinator collected them."""
    by_link: dict = {}
    for recs in (paths or {}).values():
        for r in recs:
            if r["link"] not in by_link or r.get("dialed"):
                by_link[r["link"]] = r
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
        out.append(e)
    return out


def paths_text(network: dict) -> list:
    """The lines the log and the run card print: one per link, then the warning of the relayed ones."""
    out = []
    for p in network.get("paths") or []:
        tried = ", ".join(f"{s['step']} {'ok' if s.get('ok') else 'no'} {s.get('s', 0):.2f} s" for s in p["steps"] if s.get("why") not in ("off", "not built"))
        b = p.get("bytes") or {}
        out.append(f"{p['link']:<7} {p['hosts'][0]} - {p['hosts'][1]}: {p['path']}" + (" (tracker on one end's host)" if p.get("relay_local") else "")
                   + f"; ladder {p.get('total_s') or 0:.2f} s ({tried})"
                   + (f"; {b['sent'] / 1e6:.2f} MB sent, {b['received'] / 1e6:.2f} MB received" if b.get("sent") is not None else ""))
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
