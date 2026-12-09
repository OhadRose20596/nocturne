"""The planner's side of the registry (docs/PLANNER.md section 13): the profiles and links a plan reads from it, the
checks at request time, what a host with no record gets, and the observation a run writes back.
The rules are pure and live in nocturne/registry (freshness.py, estimate.py, checks.py) and nocturne/placement/paths.py;
this file does the I/O around them. A probe it starts listens on the far host's own address of peers.yaml, port 50070 to
50078, for one connection, without authentication: security is deferred by ADR-009."""
import subprocess
import sys
import threading
import time

from ...placement import paths as plan_paths
from ...registry import catalog, checks, compute_hash, freshness
from ...registry import estimate as est
from . import profile as prof
from .devices import shared_ram

PING_PORTS = tuple(range(50070, 50079))


# ---- the checks at request time ------------------------------------------------------------------------------------------
def light_probe(name: str, peer: dict, timeout_s: float, tracker=None) -> dict:
    """The light host probe of one host: this machine directly, an agent host through its agent, else over ssh."""
    from . import hostprobe
    if peer.get("agent"):
        from ...net.client import Tracker
        return Tracker(*tracker, timeout=timeout_s + 2.0).run(name, "host_probe", {"light": True}, timeout_s=timeout_s, ttl_s=timeout_s)
    if not peer.get("ssh"):
        return hostprobe.light()

    def run(p, cmd, t):
        return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", f"ConnectTimeout={max(1, int(timeout_s))}", p["ssh"], cmd],
                              capture_output=True, text=True, timeout=t, stdin=subprocess.DEVNULL)
    return hostprobe.run_remote(dict(peer, name=name), peer.get("python") or sys.executable, ["--light"], run=run, timeout=timeout_s + 1.0)


def ping_pair(a: str, b: str, peers: dict, port: int, timeout_s: float) -> float:
    """One round trip of a small frame between two LAN hosts, in ms (the median of the probe's 16 rounds, no bulk)."""
    from . import linkprofile
    return linkprofile.measure_pair(a, b, peers, port, 0, lambda *x: None, start_s=timeout_s + 5.0)["rtt_median_ns"] / 1e6


def request_checks(hosts: list, peers: dict, reg, requester: str, steps=("lan",), log=print, timeout_s: float = checks.TARGET_S,
                   tracker=None, peers_path: str | None = None, light=None, ping=None, probe=None, links: bool = True,
                   agent_steps=("lan", "relay"), now=None) -> dict:
    """Reachable now, power and free RAM of every host (in parallel), one round trip per LAN pair (in parallel), then a
    2 MiB probe, one pair at a time, of every pair the rule of checks.link_action names. The probe writes the registry.
    light(host), ping(a, b) and probe(a, b) can be given (tests with stand-in hosts)."""
    from ...registry import enroll
    known, t0 = peers.get("peers") or {}, time.time()
    light = light or (lambda h: light_probe(h, known[h], timeout_s, tracker))
    res: dict = {}

    def one(h):
        t1 = time.time()
        try:
            res[h] = checks.host_result(light(h), seconds=time.time() - t1)
        except Exception as e:      # noqa: BLE001 - a host that does not answer is a result
            res[h] = checks.host_result(None, f"{type(e).__name__}: {str(e)[-160:]}", time.time() - t1)

    ts = [threading.Thread(target=one, args=(h,), daemon=True) for h in hosts]
    [t.start() for t in ts]
    [t.join(timeout_s + 3.0) for t in ts]
    for h in hosts:
        res.setdefault(h, checks.host_result(None, f"no answer in {timeout_s:.0f} s", timeout_s))
    up = [h for h in hosts if res[h]["reachable"]]
    out = {"hosts": res, "pairs": {}, "host_s": time.time() - t0}
    if not links:
        out["s"] = out["check_s"] = time.time() - t0
        return out
    lan = set(enroll.lan_pairs(up, peers))
    every = [(a, b) for i, a in enumerate(up) for b in up[i + 1:] if known[a].get("host") != known[b].get("host")
             or known[a].get("agent") or known[b].get("agent")]
    rtt: dict = {}
    ping = ping or (lambda a, b, port: ping_pair(a, b, peers, port, timeout_s))

    def rt(i, a, b):
        try:
            rtt[(a, b)] = ping(a, b, PING_PORTS[i % len(PING_PORTS)])
        except Exception as e:      # noqa: BLE001 - no round trip now: the age of the record decides
            log(f"[plan] round trip {a} - {b}: {type(e).__name__}: {str(e)[-120:]}")

    todo = [p for p in every if p in lan]
    for w in range(0, len(todo), len(PING_PORTS)):          # one port per pair that is probed at the same time
        ts = [threading.Thread(target=rt, args=(i, a, b), daemon=True) for i, (a, b) in enumerate(todo[w:w + len(PING_PORTS)])]
        [t.start() for t in ts]
        [t.join(timeout_s + 10.0) for t in ts]
    out["check_s"] = time.time() - t0
    now = now or time.time()
    picked = plan_paths.pick_links(reg.get_links(up, by_path=True), steps)
    for a, b in every:
        action, why = checks.link_action(picked.get(f"{a} -> {b}"), rtt.get((a, b)), now)
        if action == "keep":                                 # the other direction decides too
            action, why = checks.link_action(picked.get(f"{b} -> {a}"), rtt.get((a, b)), now)
        row = {"rtt_ms": rtt.get((a, b)), "action": action, "why": why, "probed": False}
        if action == "probe":
            try:
                if probe is not None:
                    probe(a, b)
                elif (a, b) in lan:
                    enroll.link_pair(reg, a, b, peers, log=log, source="request")
                else:
                    from ...net.netlinks import Prober
                    Prober(tracker, peers_path, [a, b], log=log).run([s for s in steps if s in agent_steps], 2)
                row["probed"] = True
            except Exception as e:      # noqa: BLE001 - the plan then reads what the registry has, or says the pair has no link
                row["error"] = f"{type(e).__name__}: {str(e)[-160:]}"
                log(f"[plan] link {a} - {b}: {row['error']}")
        out["pairs"][f"{a} - {b}"] = row
    out["s"] = time.time() - t0
    return out


# ---- what a plan reads ---------------------------------------------------------------------------------------------------
def _source(rec: dict, source: str, stale: list, now: float, **extra) -> dict:
    t = freshness.measured_at(rec)
    return dict({"source": source, "age_s": None if t is None else max(0.0, now - t), "stale": stale, "row": rec.get("_source")}, **extra)


def registry_profiles(reg, hosts: list, devices: dict, shape: dict, model: str, now: float, modes: bool = True, measure=None, log=print) -> tuple:
    """({host: profile of the default mode}, {host: {mode: profile}} for cpu and xpu hosts, {host: source}).
    A fresh or stale record is used as it is. A host without one gets an estimate; a host with nothing at all is
    measured now by measure(host), and the result is written. The shape goes to the catalog when it is new."""
    comp, key, wire = compute_hash(), prof.shape_key(shape), shape["dtype"]
    shapes = reg.shapes()
    raw, by_mode, src = {}, {}, {}
    for h in hosts:
        inv, have = reg.hosts().get(h), reg.host_profiles(h)
        want = catalog.modes_for(shape, devices[h], wire) if modes else [(wire, None)]
        got = {m: have[(key, catalog.mode_key(m, wire))] for m in want if (key, catalog.mode_key(m, wire)) in have}
        if want[0] in got:
            raw[h] = got[want[0]]
            src[h] = _source(raw[h], "registry", freshness.record_stale(raw[h], now, comp, inv), now)
        else:
            recorded = {k: (shapes[k], p) for (k, m), p in have.items() if m == catalog.DEFAULT_MODE and k in shapes and k != key}
            summ = reg.device_summary(h)
            try:
                e = est.estimate(shape, summ, list(recorded.values()))
            except est.EstimateError as why:
                if measure is None:
                    raise RuntimeError(f"host {h} has no record for this shape and nothing to estimate it from ({why}): enroll it "
                                       f"(python -m nocturne.registry enroll {h}), or plan with --fresh") from why
                log(f"[plan] {h}: no record and no estimate ({why}); measuring now")
                raw[h] = measure(h)
                reg.put_profile(h, key, catalog.DEFAULT_MODE, {k: v for k, v in raw[h].items() if k != "cache"}, source="request")
                src[h] = {"source": "fresh", "age_s": 0.0, "stale": [], "why": f"no record and no estimate: {why}"}
            else:
                g = est.gate(est.leave_one_out(recorded, summ), family=est.shape_family(shape))      # by the check of shapes of its kind
                raw[h] = dict(e, time=now)
                src[h] = {"source": "estimated", "confidence": est.confidence(g), "gate": g, "basis": e["estimate"]["basis"], "age_s": None, "stale": []}
            got = {want[0]: raw[h]}
        if modes and shared_ram(devices[h]):
            by_mode[h] = {m: got[m] for m in want if m in got}
    if key not in shapes:               # a new shape: every host profiles it in the background from now on
        reg.put_shape(key, shape, models=[model], source="request")
    return raw, by_mode, src


def registry_links(reg, hosts: list, peers: dict, steps, now: float) -> tuple:
    """({"a -> b": link with its path}, {"a -> b": source}) for every ordered pair of different machines, on the path
    a run with these steps takes. RuntimeError names the pairs that have no record."""
    known = peers.get("peers") or {}
    picked = plan_paths.pick_links(reg.get_links(hosts, by_path=True), steps)
    links, src, missing = {}, {}, []
    lan_only = tuple(steps) == ("lan",)         # a LAN plan reads link numbers alone, as a link file of a LAN probe gives them
    for a in hosts:
        for b in hosts:
            if a == b:
                continue
            v = picked.get(f"{a} -> {b}")
            if v is None:
                if known.get(a, {}).get("host") != known.get(b, {}).get("host") or known.get(a, {}).get("agent") or known.get(b, {}).get("agent"):
                    missing.append(f"{a} -> {b}")
                continue
            links[f"{a} -> {b}"] = {k: x for k, x in v.items() if not k.startswith("_") and (k != "path" or not lan_only)}
            src[f"{a} -> {b}"] = _source(v, "registry", freshness.link_stale(v, now), now, path=v["path"])
    if missing:
        raise RuntimeError(f"no link record on the paths {','.join(steps)} for {', '.join(missing)}: enroll the hosts "
                           f"(python -m nocturne.registry enroll HOST), or give --links FILE")
    return links, src


source_lines = freshness.source_lines


# ---- what a run writes back ----------------------------------------------------------------------------------------------
def observation(planned: list, per_rank: dict) -> dict:
    """{host: {"ms_per_layer", "ranks": [...]}} from a run with --timeline. planned: the rank specs of the record;
    per_rank: timeline `per_rank_ms_per_step`. ms_per_layer of a rank is its compute per decode step over its layers
    and its share of the stage (its part of the MLP rows): what decode_ms of a profile would be if a run were a
    benchmark. It holds the fixed time of a step and the work around the all-reduce, so it is an observation: no plan
    reads it."""
    width: dict = {}
    for r in planned:
        width[r["stage"]] = width.get(r["stage"], 0) + (r["m1"] - r["m0"])
    out: dict = {}
    for r in planned:
        got, n = per_rank.get(r["name"]), r["layers"][1] - r["layers"][0]
        share = (r["m1"] - r["m0"]) / width[r["stage"]] if width.get(r["stage"]) else None
        if not got or n <= 0 or not share:
            continue
        h = out.setdefault(r["host"], {"ranks": []})
        h["ranks"].append({"name": r["name"], "device": r["device"], "layers": list(r["layers"]), "share": share, "decode_steps": got.get("decode_steps"),
                           "compute_ms_per_step": got["compute"], "host_copy_ms_per_step": got.get("host_copy"),
                           "ms_per_layer": got["compute"] / n / share})
    for h in out.values():
        w = [r["share"] * (r["layers"][1] - r["layers"][0]) for r in h["ranks"]]
        h["ms_per_layer"] = sum(r["compute_ms_per_step"] for r in h["ranks"]) / sum(w)
    return out


def write_observation(rec: dict, registry: str | None = None, shape_key: str | None = None) -> dict | None:
    """After a run with --timeline: one observation row per host. Only on a machine that has a registry (or with a
    path given): a run does not create one. None when there is nothing to write."""
    import os
    from ...registry.store import DEFAULT_PATH, Registry
    path = os.path.expanduser(registry or DEFAULT_PATH)
    tl = rec.get("timeline") if isinstance(rec.get("timeline"), dict) else {}
    if not (registry or os.path.exists(path)) or not tl.get("per_rank_ms_per_step") or not rec.get("planned"):
        return None
    obs = observation(rec["planned"], tl["per_rank_ms_per_step"])
    key = shape_key or (rec.get("profile") or {}).get("shape_key") or "model:" + str((rec.get("model") or {}).get("key"))
    reg = Registry(path)
    for h, body in obs.items():
        reg.put_observation(h, key, rec["run_id"], dict(body, model=(rec.get("model") or {}).get("key"), date=rec.get("date"),
                                                        tokens=(rec.get("throughput") or {}).get("tokens")))
    return {"registry": reg.path, "shape_key": key, "hosts": {h: b["ms_per_layer"] for h, b in obs.items()}}
