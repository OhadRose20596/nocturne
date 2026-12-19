"""The paths of a plan (docs/INTERNET.md section 9). For the layout the planner chose: the path type and the rate of every
pair of hosts that exchange data, and per host the weight bytes to ship and the time at the probed rate. Pure: no I/O.
The link profile is the file of nocturne.net.netlinks: every link carries the `path` a run would take."""

MB = 1e6


LADDER = ("lan", "mapped", "reverse", "relay")


def pick_links(by_path: dict, steps=("lan",), lan_ok=None, skip=None) -> dict:
    """{"a -> b": {path: link}} -> {"a -> b": link with its "path"}: the link of the path a run with these steps on
    takes. A link of a run is one connection, so a pair has one path: the first in ladder order that is usable in
    both directions. That is the LAN link for two hosts in one home, else the first direct path that was measured
    (mapped, then reverse), else the relay link. A path is usable when its step is on for the run, a link record
    exists and is not the record of a failed probe, the pair may take it now (lan_ok(a, b) is False for two hosts
    that are not in one home: the ladder of a run skips the LAN step for them), and no probe of this plan just failed
    on it (skip: {(a, b): steps}). A pair with no path that has both directions keeps, per direction, its first usable
    path: the table then prints each direction."""
    def usable(key: str, s: str) -> bool:
        rec = (by_path.get(key) or {}).get(s)
        if s not in steps or rec is None or rec.get("failed"):
            return False
        a, b = (x.strip() for x in key.split("->"))
        if s == "lan" and lan_ok is not None and not lan_ok(a, b):
            return False
        return s not in ((skip or {}).get((a, b)) or (skip or {}).get((b, a)) or ())

    out = {}
    for key in by_path or {}:
        a, b = (x.strip() for x in key.split("->"))
        p = next((s for s in LADDER if usable(key, s) and usable(f"{b} -> {a}", s)), None)
        if p is None:
            p = next((s for s in LADDER if usable(key, s)), None)
        if p is not None:
            out[key] = dict(by_path[key][p], path=p)
    return out


def homes(hosts: list, known: dict, inventory: dict, who: dict | None = None, own_lan=()) -> dict:
    """{host: its home as the ladder of a run sees it (nocturne.net.ladder.net_id)}. Pure. Two hosts share a home when
    the tracker saw them at the same public address. known: the peers of peers.yaml. inventory: the hosts of the
    registry. A host behind an agent is where the tracker saw it at its last announcement. A host of peers.yaml is in
    the operator's home, and the operator is where the tracker sees it now (who, the answer of /api/whoami): the
    operator itself, and an ssh host whose address is on a network this machine is on now (own_lan: the operator's own
    addresses). The operator may sit on another machine than the tracker (ADR-011), so its home is not the tracker's.
    who None: a plan with no tracker, every host of peers.yaml is in one home, named as the tracker's own.
    None for a host: not known, so no LAN path is planned for it."""
    import ipaddress
    from ..net.ladder import net_id

    def near(a, b) -> bool:
        try:
            return ipaddress.ip_network(f"{a}/24", strict=False) == ipaddress.ip_network(f"{b}/24", strict=False)
        except ValueError:
            return False

    op = "tracker-lan" if who is None else net_id({"observed": who.get("observed")})
    out = {}
    for h in hosts:
        p = known.get(h) or {}
        if p.get("agent"):
            out[h] = net_id({"observed": (inventory.get(h) or {}).get("observed")})
        else:
            out[h] = op if who is None or not p.get("ssh") or any(near(str(p.get("bind")), a) for a in own_lan) else None
    return out


def home_groups(home: dict) -> str:
    """The homes of a plan as names, with no address: "m5, lior | air | not known: gtx"."""
    by: dict = {}
    for h, v in home.items():
        by.setdefault(v, []).append(h)
    out = [", ".join(v) for k, v in by.items() if k is not None]
    return " | ".join(out + (["not known: " + ", ".join(by[None])] if None in by else []))


def with_path(links: dict) -> dict:
    """The links that say which path they were measured on. Empty for a LAN link profile: nothing is added to the plan."""
    return {k: v for k, v in (links or {}).items() if isinstance(v, dict) and v.get("path")}


def pairs_of(stages: list, requester: str) -> list:
    """The pairs of hosts that hold a link in a run of these stages: the requester (coordinator) with every host, each
    host of a stage with each host of the next stage, the members of a TP group with each other, and the last stage back to the first."""
    out = []

    def add(a, b):
        if a != b and (a, b) not in out and (b, a) not in out:
            out.append((a, b))

    hosts = [h for st in stages for h in st.hosts]
    for h in hosts:
        add(requester, h)
    for st in stages:
        for i, a in enumerate(st.hosts):
            for b in st.hosts[i + 1:]:
                add(a, b)
    ring = list(stages) + ([stages[0]] if len(stages) > 1 else [])
    for s0, s1 in zip(ring, ring[1:]):
        for a in s0.hosts:
            for b in s1.hosts:
                add(a, b)
    return out


def pair_table(stages: list, requester: str, links: dict) -> list:
    """[{"a", "b", "path", "paths": [a to b, b to a], "rtt_ms", "mb_per_s": [a to b, b to a], "relay_local"}] for every
    pair that holds a link. `path` is the path of the pair; None when it has no link, "mixed" when the two directions
    were read from different paths (each rate then belongs to its own path, `paths`)."""
    out = []
    for a, b in pairs_of(stages, requester):
        ab, ba = links.get(f"{a} -> {b}"), links.get(f"{b} -> {a}")
        v = ab or ba
        each = [ab.get("path") if ab else None, ba.get("path") if ba else None]
        mixed = ab is not None and ba is not None and each[0] != each[1]
        out.append({"a": a, "b": b, "path": "mixed" if mixed else (v.get("path") if v else None), "paths": each, "rtt_ms": v.get("rtt_ms") if v else None,
                    "rtt_ms_each": [ab.get("rtt_ms") if ab else None, ba.get("rtt_ms") if ba else None],
                    "mb_per_s": [ab.get("mb_per_s") if ab else None, ba.get("mb_per_s") if ba else None],
                    "relay_local": bool(v.get("relay_local")) if v else None})
    return out


def ship_plan(stages: list, layer_bytes, embed_bytes: float, head_bytes: float, tied: bool, source: str, links: dict) -> list:
    """Per host: the weight bytes its ranks hold, and the time to ship them from `source` at the probed rate. An estimate
    for the plan: the run prints the exact bytes of every rank, and a host that has the slices in its cache receives nothing."""
    need: dict = {}
    for st in stages:
        body = float(sum(layer_bytes[st.layers[0]:st.layers[1]]))
        for i, (h, share) in enumerate(zip(st.hosts, st.shares)):
            b = body * share
            if i == 0 and st.embed:
                b += embed_bytes
            if i == 0 and st.head and not (tied and st.embed):
                b += head_bytes
            need[h] = need.get(h, 0.0) + b
    out = []
    for h, b in need.items():
        if h == source:
            out.append({"host": h, "bytes": int(b), "path": "local", "mb_per_s": None, "s": 0.0})
            continue
        v = links.get(f"{source} -> {h}")
        rate = float(v["mb_per_s"]) if v and v.get("mb_per_s") else None
        out.append({"host": h, "bytes": int(b), "path": v.get("path") if v else None, "mb_per_s": rate,
                    "s": b / MB / rate if rate else None})
    return out


def _dur(s: float) -> str:
    return f"{s:.0f} s" if s < 120 else (f"{s / 60:.1f} min" if s < 7200 else f"{s / 3600:.1f} h")


def text(pairs: list, ship: list) -> list:
    """The lines of the plan: one per pair, one per host that receives weights, then the warnings."""
    out = []
    for p in pairs:
        if p["path"] is None:
            out.append(f"{p['a']} - {p['b']}: no link profile")
            continue
        if p["path"] == "mixed":            # each direction was measured on its own path: never one label over both rates
            for (x, y), path, rate, rtt in zip(((p["a"], p["b"]), (p["b"], p["a"])), p["paths"], p["mb_per_s"], p["rtt_ms_each"]):
                out.append(f"{x} -> {y}: {path}, " + ("?" if rate is None else f"{rate:.2f}") + " MB/s, round trip " + ("?" if rtt is None else f"{rtt:.1f}") + " ms")
            continue
        r = " / ".join("?" if x is None else f"{x:.2f}" for x in p["mb_per_s"])
        out.append(f"{p['a']} - {p['b']}: {p['path']}" + (" (tracker on one end's host)" if p["path"] == "relay" and p["relay_local"] else "")
                   + f", {r} MB/s each way, round trip {p['rtt_ms']:.1f} ms")
    for s in ship:
        if s["path"] == "local":
            continue
        gb = s["bytes"] / 1e9
        if s["s"] is None:
            out.append(f"ship to {s['host']}: {gb:.2f} GB, no rate known for the link from the requester")
        else:
            out.append(f"ship to {s['host']}: {gb:.2f} GB over {s['path']} at {s['mb_per_s']:.2f} MB/s, about {_dur(s['s'])} "
                       f"(nothing when its slice cache holds them)")
    relayed = [p for p in pairs if "relay" in (p.get("paths") or [p["path"]])]
    if relayed:
        far = [p for p in relayed if not p.get("relay_local")]
        out.append(f"warning: {len(relayed)} of {len(pairs)} pairs are relayed through the tracker host: the rate above is that host's "
                   f"link, not the pair's own. "
                   + (f"{len(far)} of them have both ends away from the tracker host: every byte of those crosses its link twice"
                      if far else "Each has one end on the tracker host itself: its bytes cross that host's link once, as on a direct path"))
    slow = [s for s in ship if s["path"] == "relay" and s["bytes"] >= 5e8]
    if slow:
        out.append("warning: weights go through the relay to " + ", ".join(s["host"] for s in slow)
                   + ": ship them once with --ship-only before the measured run, or use a direct path")
    return out
