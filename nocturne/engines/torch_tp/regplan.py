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


def request_checks(hosts: list, peers: dict, reg, requester: str, steps=("lan",), log=print, timeout_s: float = checks.PROBE_LIMIT_S,
                   tracker=None, peers_path: str | None = None, light=None, ping=None, probe=None, links: bool = True,
                   agent_steps=("lan", "relay"), now=None, who=None, own_lan=None, keep_s: float = checks.KEEP_S,
                   ping_s: float = checks.TARGET_S) -> dict:
    """Reachable now, power and free RAM of every host (in parallel), one round trip per LAN pair (in parallel), then a
    2 MiB probe, one pair at a time, of every pair the rule of checks.link_action names. The probe writes the registry.
    A far host whose last good answer is younger than keep_s is not asked again; every other host gets one light probe with
    the limit timeout_s, and a good answer is written to the registry for the next plan. `decided` of a host says which
    of the two it was. who: the tracker's whoami answer for this machine (the home rule, `homes`).
    light(host), ping(a, b) and probe(a, b) can be given (tests with stand-in hosts)."""
    from ...registry import enroll
    known, t0 = peers.get("peers") or {}, time.time()
    light = light or (lambda h: light_probe(h, known[h], timeout_s, tracker))
    if who is None and tracker is not None:
        who = operator_who(tracker)
    res, fresh = {}, {}
    for h in hosts:
        far = (known.get(h) or {}).get("ssh") or (known.get(h) or {}).get("agent")       # this machine answers at once: always asked
        got = checks.kept(reg.probe(h), time.time(), keep_s) if far else None
        if got:
            res[h] = checks.host_result(got[0], seconds=0.0, decided=checks.decided("kept", timeout_s, keep_s, age_s=got[1]), kept_s=got[1])

    def one(h):
        t1 = time.time()
        try:
            ans = light(h)
            s = time.time() - t1
            fresh[h], res[h] = ans, checks.host_result(ans, seconds=s, decided=checks.decided("probe", timeout_s, keep_s, seconds=s))
        except Exception as e:      # noqa: BLE001 - a host that does not answer is a result
            res[h] = checks.host_result(None, f"{type(e).__name__}: {str(e)[-160:]}", time.time() - t1, checks.decided("limit", timeout_s, keep_s))

    ts = [threading.Thread(target=one, args=(h,), daemon=True) for h in hosts if h not in res]
    [t.start() for t in ts]
    [t.join(timeout_s + 3.0) for t in ts]
    for h in hosts:
        res.setdefault(h, checks.host_result(None, f"no answer in {timeout_s:.0f} s", timeout_s, checks.decided("limit", timeout_s, keep_s)))
    for h, ans in list(fresh.items()):
        try:
            reg.put_probe(h, ans, source="request")
        except Exception as e:      # noqa: BLE001 - a registry that cannot be written: the next plan probes again
            log(f"[plan] {h}: the answer was not kept ({type(e).__name__}: {e})")
    for h in hosts:
        log(f"[plan] {h}: {res[h]['decided']}")
    up = [h for h in hosts if res[h]["reachable"]]
    out = {"hosts": res, "pairs": {}, "host_s": time.time() - t0}
    if who is not None:
        out["homes"] = home_groups(homes(up, peers, reg, who, own_lan))
        log(f"[plan] homes as the tracker sees them: {out['homes']}")
    if not links:
        out["s"] = out["check_s"] = time.time() - t0
        return out
    lan = set(enroll.lan_pairs(up, peers))
    every = [(a, b) for i, a in enumerate(up) for b in up[i + 1:] if known[a].get("host") != known[b].get("host")
             or known[a].get("agent") or known[b].get("agent")]
    rtt: dict = {}
    ping = ping or (lambda a, b, port: ping_pair(a, b, peers, port, ping_s))

    def rt(i, a, b):
        try:
            rtt[(a, b)] = ping(a, b, PING_PORTS[i % len(PING_PORTS)])
        except Exception as e:      # noqa: BLE001 - no round trip now: the age of the record decides
            log(f"[plan] round trip {a} - {b}: {type(e).__name__}: {str(e)[-120:]}")

    todo = [p for p in every if p in lan]
    for w in range(0, len(todo), len(PING_PORTS)):          # one port per pair that is probed at the same time
        ts = [threading.Thread(target=rt, args=(i, a, b), daemon=True) for i, (a, b) in enumerate(todo[w:w + len(PING_PORTS)])]
        [t.start() for t in ts]
        [t.join(ping_s + 10.0) for t in ts]
    out["check_s"] = time.time() - t0
    now = now or time.time()
    picked = plan_paths.pick_links(reg.get_links(up, by_path=True), steps, lan_ok(up, peers, reg, who, own_lan))
    for a, b in every:
        action, why = checks.link_action(picked.get(f"{a} -> {b}"), rtt.get((a, b)), now)
        if action == "keep":                                 # the other direction decides too
            action, why = checks.link_action(picked.get(f"{b} -> {a}"), rtt.get((a, b)), now)
        row = {"rtt_ms": rtt.get((a, b)), "action": action, "why": why, "probed": False}
        if action == "probe":
            try:
                if probe is not None:
                    res = probe(a, b)
                elif (a, b) in lan:
                    res = None
                    enroll.link_pair(reg, a, b, peers, log=log, source="request")
                else:
                    from ...net.netlinks import Prober
                    res = Prober(tracker, peers_path, [a, b], log=log).run([s for s in steps if s in agent_steps], 2)
                # a prober answers with what every step gave: probed means a link was written, and a step that gave none is kept
                row.update(checks.probe_result(res))
                if row.get("error"):
                    log(f"[plan] link {a} - {b}: {row['error']}")
            except Exception as e:      # noqa: BLE001 - the plan then reads what the registry has, or says the pair has no link
                row["error"] = f"{type(e).__name__}: {str(e)[-160:]}"
                log(f"[plan] link {a} - {b}: {row['error']}")
        out["pairs"][f"{a} - {b}"] = row
    if any(r["action"] == "probe" for r in out["pairs"].values()):
        read_again(reg)
    out["s"] = time.time() - t0
    return out


def read_again(reg) -> None:
    """After an order of this plan made an agent write the tracker's registry: a copy of that registry reads the tracker
    now, not after its gap between reads. A registry that is a plain file has nothing to read."""
    pull = getattr(reg, "pull", None)
    if pull is not None:
        pull(force=True)


# ---- what a plan reads ---------------------------------------------------------------------------------------------------
def _source(rec: dict, source: str, stale: list, now: float, **extra) -> dict:
    t = freshness.measured_at(rec)
    return dict({"source": source, "age_s": None if t is None else max(0.0, now - t), "stale": stale, "row": rec.get("_source")}, **extra)


def run_threads(peer: dict | None, inventory: dict | None, device: str) -> int | None:
    """The thread count a run uses on a cpu host: the `threads` of its peers.yaml entry, else what torch starts with
    there (the inventory). None on another device, or when neither says."""
    if str(device).split(":")[0] != "cpu":
        return None
    n = (peer or {}).get("threads") or (inventory or {}).get("torch_threads")
    return int(n) if n else None


def payload_keys(shape: dict, mode: tuple, wire: str, threads: int | None = None) -> set:
    """The shape keys a profile of this shape in this mode may carry: without a thread count (the fixed test of a host
    with no `threads` entry) and with the thread count of the entry."""
    cd, res = (mode[0] if mode[0] != wire else None), mode[1]
    return {prof.shape_key(prof.mode_shape(shape, cd, res, t)) for t in {None, threads}}


def registry_profiles(reg, hosts: list, devices: dict, shape: dict, model: str, now: float, modes: bool = True, measure=None, log=print,
                      peers: dict | None = None) -> tuple:
    """({host: profile of the default mode}, {host: {mode: profile}} for cpu and xpu hosts, {host: source}).
    A record is read only when it is a record of this run: measured on the device kind the run uses on the host, for
    this shape and mode, on the machine the inventory names, with the thread count of the run (freshness.identity).
    A record of the run is used fresh or stale, and the source says which rules it breaks and what could not be
    compared. A stale record of another mode does not compete with a fresh default. A host without a usable record
    gets an estimate from its fresh records of other shapes; a host with nothing to estimate from is measured now by
    measure(host), and the result is written. The shape goes to the catalog first, so an agent can be asked for it."""
    comp, key, wire = compute_hash(), prof.shape_key(shape), shape["dtype"]
    known = (peers or {}).get("peers") or {}
    shapes = reg.shapes()
    if key not in shapes:               # a new shape: every host profiles it in the background from now on
        reg.put_shape(key, shape, models=[model], source="request")
    raw, by_mode, src = {}, {}, {}
    for h in hosts:
        inv, have = reg.hosts().get(h), reg.host_profiles(h)
        conf = known.get(h, {}).get("threads") if devices[h].split(":")[0] == "cpu" else None
        thr = run_threads(known.get(h), inv, devices[h])
        want = catalog.modes_for(shape, devices[h], wire) if modes else [(wire, None)]
        got, info, not_used = {}, {}, []
        for m in want:
            rec = have.get((key, catalog.mode_key(m, wire)))
            if rec is None:
                continue
            wrong, unknown = freshness.identity(rec, devices[h], payload_keys(shape, m, wire, conf), inv, thr)
            if wrong:
                not_used.append(f"the {catalog.mode_key(m, wire)} record ({'; '.join(wrong)})")
                continue
            got[m] = rec
            info[m] = _source(rec, "registry", freshness.record_stale(rec, now, comp, inv), now, mode=catalog.mode_key(m, wire), unverified=unknown)
        if want[0] in got and not info[want[0]]["stale"]:
            for m in [m for m in got if info[m]["stale"]]:
                not_used.append(f"the {catalog.mode_key(m, wire)} record (stale: {'; '.join(info.pop(m)['stale'])})")
                del got[m]
        if want[0] in got:
            raw[h] = got[want[0]]
            src[h] = dict(info[want[0]])
        else:
            recorded, left = {}, {}
            for (k, mk), p in have.items():
                if mk != catalog.DEFAULT_MODE or k not in shapes or k == key:
                    continue
                bad = freshness.identity(p, devices[h], payload_keys(shapes[k], (wire, None), wire, conf), inv, thr)[0] + freshness.record_stale(p, now, comp, inv)
                if bad:
                    left[k] = bad
                else:
                    recorded[k] = (shapes[k], p)
            summ = reg.device_summary(h)
            if summ is not None:
                bad = freshness.identity(summ, devices[h], None, inv, None)[0] + freshness.record_stale(summ, now, comp, inv)
                if bad:
                    left["the device summary"], summ = bad, None
            out_text = (("; not used: " + "; ".join(not_used)) if not_used else "") + (
                ("; left out: " + "; ".join(f"{k} ({', '.join(v)})" for k, v in left.items())) if left else "")
            try:
                e = est.estimate(shape, summ, list(recorded.values()))
            except est.EstimateError as why:
                reason = f"{why}{out_text}"
                if measure is None:
                    raise RuntimeError(f"host {h} has no record for the shape {key} on {devices[h]} and nothing to estimate it from ({reason}): "
                                       f"enroll it (python -m nocturne.registry enroll {h}), or plan with --fresh") from why
                log(f"[plan] {h}: no record and no estimate ({reason}); measuring now")
                kept = lambda p: reg.put_profile(h, key, catalog.DEFAULT_MODE, {k: v for k, v in p.items() if k != "cache"}, source="request")    # noqa: E731
                raw[h], again = valid_measurement(h, measure(h), lambda: measure(h, again=True), log, kept)
                src[h] = measured_source(raw[h], now, f"no record and no estimate: {reason}" + (f"; {again}" if again else ""))
            else:
                g = est.gate(est.leave_one_out(recorded, summ), family=est.shape_family(shape))      # by the check of shapes of its kind
                raw[h] = dict(e, time=now)
                src[h] = {"source": "estimated", "confidence": est.confidence(g), "gate": g, "basis": e["estimate"]["basis"], "age_s": None, "stale": []}
                if left:
                    src[h]["left_out"] = left
            got = {want[0]: raw[h]}
            info = {}
        if not_used:
            src[h]["not_used"] = not_used
        if modes and shared_ram(devices[h]):
            by_mode[h] = {m: got[m] for m in want if m in got}
            if info:
                src[h]["modes"] = {catalog.mode_key(m, wire): info[m] for m in want if m in info}
    return raw, by_mode, src


def file_profile_source(entry: dict, file: str, host: str, device: str, shape: dict, now: float, inventory: dict | None = None,
                        peer: dict | None = None) -> dict:
    """The source of a profile that came from a --profiles file. The file wins over the registry, and it is held to the
    same identity rule: an entry measured on another device kind, for another shape, on another machine or with
    another thread count is refused (ValueError). What it does not say is listed as not verified, and its stale rules
    are named. A hand entry (no kinds) says nothing that can be compared: it is labeled as one."""
    src = {"source": "file", "file": file, "age_s": None, "stale": []}
    if "kinds" not in entry:
        return dict(src, legacy=True, unverified=["a hand entry, nothing in it can be compared with the run"])
    conf = (peer or {}).get("threads") if device.split(":")[0] == "cpu" else None
    wrong, unknown = freshness.identity(entry, device, payload_keys(shape, (shape["dtype"], None), shape["dtype"], conf), inventory,
                                        run_threads(peer, inventory, device))
    if wrong:
        raise ValueError(f"the profile of {host} in the file {file} is not a profile of this run ({'; '.join(wrong)}): "
                         f"give a file measured for this run, or leave --profiles out and plan from the registry")
    t = freshness.measured_at(entry)
    return dict(src, age_s=None if t is None else max(0.0, now - t), stale=freshness.record_stale(entry, now, compute_hash(), inventory),
                unverified=unknown)


def file_link_sources(links: dict, file: str, steps, now: float) -> dict:
    """The sources of the links of a --links file. An entry on a path the run may not take is refused (ValueError). An
    entry with no path is from before the paths: it is labeled, and it is priced as the LAN link it was."""
    out = {}
    for k, v in links.items():
        path = v.get("path")
        if path is not None and path not in steps:
            raise ValueError(f"the link {k} in the file {file} was measured on the path {path}, which this run may not take "
                             f"(its paths: {', '.join(steps)}): give --paths with it, or a file measured on a path of the run")
        t = freshness.measured_at(v) if v.get("time") is not None else None
        src = {"source": "file", "file": file, "age_s": None if t is None else max(0.0, now - t), "path": path,
               "stale": freshness.link_stale(v, now) if t is not None else []}
        if path is None:
            src.update(legacy=True, unverified=["the path"])
        if t is None:
            src["unverified"] = src.get("unverified", []) + ["the time it was measured"]
        out[k] = src
    return out


def valid_measurement(h: str, first: dict, again, log=print, keep=None) -> tuple:
    """(the profile a plan may use, what happened before it or None). A profile measured for a plan is held to the rule
    every stored record is held to (freshness.contradictions) before it prices anything. One that contradicts itself is
    measured once more by again(), which does not read the cache. A second contradiction ends the plan with its reason.
    keep(profile) stores each measurement: the registry writes a contradicting one not valid, with the reason."""
    if keep:
        keep(first)
    why = freshness.contradictions(first)
    if not why:
        return first, None
    log(f"[plan] {h}: the profile measured now contradicts itself ({'; '.join(why)}); measuring once more, without the cache")
    second = again()
    if keep:
        keep(second)
    why2 = freshness.contradictions(second)
    if why2:
        raise RuntimeError(f"host {h}: two measurements of its profile contradict themselves ({'; '.join(why2)}), so the plan has no layer time "
                           f"for it. Something else ran on it, or the layers did not fit its memory. Free the host and plan again, or leave it out")
    return second, "a first measurement contradicted itself (" + "; ".join(why) + ") and the host was measured again"


def valid_measured(profiles: dict, modes: dict, again, log=print) -> tuple:
    """What `measure_profiles` gave, held to the same rule: ({host: profile, or {mode: profile}}, {host: [what was not used]}).
    modes: {host: [mode, ...]} for the hosts measured in several modes; the first is the default one. A default mode
    that contradicts itself is measured once more (again(host): no cache); a second contradiction ends the plan.
    Another mode that contradicts itself is left out of the search."""
    out, said = {}, {}
    for h, p in profiles.items():
        if h not in modes:
            out[h], note = valid_measurement(h, p, lambda h=h: again(h), log)
            if note:
                said[h] = [note]
            continue
        first = modes[h][0]
        if freshness.contradictions(p[first]):
            log(f"[plan] {h}: the profile measured now contradicts itself ({'; '.join(freshness.contradictions(p[first]))}); measuring once more, without the cache")
            said[h] = ["a first measurement contradicted itself and the host was measured again"]
            p = again(h)
            if freshness.contradictions(p[first]):
                raise RuntimeError(f"host {h}: two measurements of its profile contradict themselves ({'; '.join(freshness.contradictions(p[first]))}), so the "
                                   f"plan has no layer time for it. Something else ran on it, or the layers did not fit its memory. Free the host and plan again, or leave it out")
        bad = {m: freshness.contradictions(x) for m, x in p.items() if m != first and freshness.contradictions(x)}
        for m, why in bad.items():
            said.setdefault(h, []).append(f"the profile of the mode {m[0]}{' resident' if m[1] else ''} contradicts itself ({'; '.join(why)}) and is not used")
            log(f"[plan] {h}: {said[h][-1]}")
        out[h] = {m: x for m, x in p.items() if m not in bad}
    return out, said


def measured_source(profile: dict, now: float, why: str | None = None) -> dict:
    """The source of a profile that was asked for now. profile.cached answers from its file when the file is still
    good: that is a cache hit with the time of the file, never "measured now"."""
    cache = profile.get("cache") or {}
    out = {"source": "fresh", "age_s": 0.0, "stale": []}
    if cache.get("used"):
        t = freshness.measured_at(profile)
        out = {"source": "cache", "age_s": None if t is None else max(0.0, now - t), "stale": [], "file": cache.get("path")}
    if why:
        out["why"] = why
    return out


def chosen_mode_source(source: dict, mode_key: str) -> dict:
    """The source of a cpu or xpu host after the search picked its compute mode: the record of that mode, with its own
    age, stale rules and what could not be compared."""
    by = source.get("modes") or {}
    if mode_key not in by:
        return source
    return dict({k: v for k, v in source.items() if k in ("not_used", "modes")}, **by[mode_key])


def operator_who(tracker: tuple) -> dict:
    """What the tracker answers this machine at /api/whoami: the address it sees the operator at."""
    from ...net.client import Tracker
    return Tracker(*tracker, timeout=10.0).whoami()


def homes(hosts: list, peers: dict, reg, who: dict | None = None, own_lan: list | None = None) -> dict:
    """{host: its home}: the rule of nocturne.placement.paths.homes on the peers file, the registry and the operator's
    own addresses (own_lan; read here when not given: the `bind` of an entry of this machine that it can listen on now,
    the rule of netrun.host_candidate)."""
    known = peers.get("peers") or {}
    if who is not None and own_lan is None:
        from ...net.ladder import address_kind
        from ...net.netrun import is_own_address
        own_lan = [p["bind"] for p in known.values() if not p.get("agent") and not p.get("ssh") and p.get("bind")
                   and address_kind(p["bind"]) != "loopback" and is_own_address(p["bind"])]
    return plan_paths.homes(hosts, known, reg.hosts(), who, own_lan or ())


home_groups = plan_paths.home_groups


def lan_ok(hosts: list, peers: dict, reg, who: dict | None = None, own_lan: list | None = None):
    """lan_ok(a, b): may this pair take the LAN step now. The rule of the run's ladder (same_home), on what the plan knows."""
    home = homes(hosts, peers, reg, who, own_lan)
    return lambda a, b: a != b and home.get(a) is not None and home.get(a) == home.get(b)


def failed_steps(check: dict | None) -> dict:
    """{(a, b): steps a probe of this plan just failed on} out of the result of request_checks."""
    out = {}
    for k, row in ((check or {}).get("pairs") or {}).items():
        if row.get("failed"):
            a, b = (x.strip() for x in k.split(" - "))
            out[(a, b)] = set(row["failed"])
    return out


def registry_links(reg, hosts: list, peers: dict, steps, now: float, check: dict | None = None, who: dict | None = None,
                   own_lan: list | None = None) -> tuple:
    """({"a -> b": link with its path}, {"a -> b": source}) for every ordered pair of different machines, on the path
    a run with these steps takes now (paths.pick_links): a pair that is not in one home has no LAN path, and a path a
    probe of this plan just failed on is not read. RuntimeError names the pairs that have no record."""
    known = peers.get("peers") or {}
    by_path = reg.get_links(hosts, by_path=True)
    ok, skip = lan_ok(hosts, peers, reg, who, own_lan), failed_steps(check)
    picked = plan_paths.pick_links(by_path, steps, ok, skip)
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
            passed = [f"{s}: {why}" for s, why in path_notes(by_path.get(f"{a} -> {b}") or {}, v["path"], steps, ok(a, b), skip.get((a, b)) or skip.get((b, a)) or ())]
            if passed:
                src[f"{a} -> {b}"]["note"] = "not on " + "; ".join(passed)
    if missing:
        raise RuntimeError(f"no link record on the paths {','.join(steps)} for {', '.join(missing)}: enroll the hosts "
                           f"(python -m nocturne.registry enroll HOST), or give --links FILE")
    return links, src


def path_notes(paths: dict, taken: str, steps, same_home: bool, failed) -> list:
    """Why a pair is not planned on a path that comes before the one it takes and has a link record."""
    out = []
    for s in plan_paths.LADDER:
        if s == taken:
            break
        if s not in steps or s not in paths:
            continue
        if s == "lan" and not same_home:
            out.append((s, "the two hosts are not in one home now"))
        elif s in failed:
            out.append((s, "a probe just now gave no link"))
        elif paths[s].get("failed"):
            out.append((s, f"the last probe gave no link ({paths[s]['failed']})"))
        else:
            out.append((s, "measured in one direction only"))
    return out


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
