"""A host in the registry (docs/PLANNER.md section 13.2). The join is cold: the inventory, the memory that is free now
and the links, no benchmark (join_shell, join_agent, enroll_links). The fixed test is the benchmarks, run only when the
operator asks: the device summary and the profiles of the catalog (enroll_shell, enroll_agent).
A LAN host is reached over a shell (ssh, or this machine), an agent host through the orders of its agent.
Both run the same code on the host and write the same rows. Run it with the engine Python on the coordinator host.
The link probe opens port 50078 on the far host of a pair for one connection, without authentication: security is
deferred by ADR-009. The listener binds the host's own address of peers.yaml, never 0.0.0.0."""
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

from . import catalog, compute_hash, freshness
from .store import Registry

LINK_PORT = 50078           # inside the run port range of every host (50070 to 50078): a firewall that allows the run allows the probe
ANSWER_S = 3.0
BATCH = 16                  # the order fixed_test takes 16 items at most (nocturne/net/orders.py)
BUDGET_S = 300.0            # the fixed test stops starting new benchmarks after this; the rest stays owed and runs later
PROBE_S = 30.0              # the light probe of the join: the memory that is free now, the power state
AGENT_PATHS = "lan,relay"   # mapped and reverse ask a router for a port mapping: never by default (docs/INTERNET.md section 6)
ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = "~/.nocturne/profile"
OLD_FILES = ("experiments/session12_planner/phase_a/profile_*_r*.json", "experiments/session13_igpu_cpu/records/m1_surface.jsonl")
OLD_LINKS = ("experiments/session12_planner/phase_a/links_median.json",)


def marked(text: str, mark: str):
    for line in reversed((text or "").splitlines()):
        if line.startswith(mark):
            return json.loads(line[len(mark):])
    return None


def on_host(peer: dict, module: str, args: list, mark: str, timeout: float = 900.0) -> dict:
    """Run one module of the package with the engine Python of a LAN host and read its one line."""
    from ..engines.torch_tp.operate import shell_argv, shell_path
    cmd = f"{shell_path(peer.get('python') or 'python3')} -u -m {module} " + " ".join(shlex.quote(str(a)) for a in args)
    r = subprocess.run(shell_argv(peer, cmd), capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
    got = marked(r.stdout, mark)
    if got is None:
        raise RuntimeError(f"{module} on {peer.get('name')} gave no result: {((r.stderr or '') + (r.stdout or '')).strip()[-300:]}")
    return got


def stand_in(t: str, types: dict) -> str | None:
    """The measured stored type whose rate prices a type the summary did not measure: the one of its own family (plain
    or quantized) nearest in bits per weight. None: the summary measured no type of that family."""
    from .estimate import PLAIN
    same = [m for m in types if (m in PLAIN) == (t in PLAIN)]
    bits = lambda x: catalog.BITS.get(x, 16.0)
    return min(same, key=lambda m: (abs(bits(m) - bits(t)), m)) if same else None


def cheapest_first(items: list, summary: dict | None = None) -> list:
    """The order of the fixed test: the shortest benchmark first. With the device summary of the host: by the decode
    time of the layer kinds of the shape at the summary's rate per weight. A stored type the summary did not measure
    takes the rate of its stand-in (`stand_in`); this prices the order only, the profile itself is measured. Without a
    summary, or when it holds no type of the family of some stored type: by the memory the benchmark holds."""
    types = (summary or {}).get("types") or {}

    def by_rate(i):
        total = 0.0
        for kind in i["shape"]["kinds"]:
            for t, n in catalog.kind_params(i["shape"], kind).items():
                r = types.get(t) or types.get(stand_in(t, types))
                if r is None:
                    return None
                total += r["layer_ms"] + n * r["ns_per_weight"] / 1e6
        return total

    by_bytes = lambda i: catalog.bench_bytes(i["shape"]) * (len(i["shape"]["kinds"]) if catalog.quantized(i["shape"]) else 1)
    rates = [by_rate(i) for i in items]
    cost = rates if items and all(r is not None for r in rates) else [by_bytes(i) for i in items]
    return [i for _, i in sorted(zip(cost, items), key=lambda x: (x[0], x[1]["shape_key"], x[1]["mode"]))]


def configured_device(peer: dict | None) -> str | None:
    """The device a host is configured to run on: the backend of its peers.yaml entry. None: the entry names none, so
    the fixed test takes the default device of the inventory."""
    from ..placement.budget import DEVICE
    return DEVICE.get(str((peer or {}).get("backend") or "").lower())


def light_probe(peer: dict, timeout: float = PROBE_S) -> dict:
    """The light host probe of a LAN host (hostprobe.light): the RAM that is free now, the CPU, the power state."""
    from ..engines.torch_tp import hostprobe
    from ..engines.torch_tp.operate import shell_argv

    def sh(p, cmd, t):
        return subprocess.run(shell_argv(p, cmd), capture_output=True, text=True, timeout=t, stdin=subprocess.DEVNULL)
    return hostprobe.run_remote(peer, peer.get("python") or "python3", ["--light"], run=sh, timeout=timeout)


def join_shell(reg: Registry, name: str, peer: dict, log=print, run=on_host, probe=light_probe, clock=time.time, new_machine: bool = False) -> dict:
    """The join of a LAN host: its inventory and the memory that is free now. No benchmark runs. The links follow
    (enroll_links). A probe that fails is said and the join goes on: the inventory is the record a plan needs."""
    t0 = clock()
    peer = dict(peer, name=name)
    inv = dict(run(peer, "nocturne.net.hostside", ["inventory"], "HOSTSIDE_JSON ", 180.0), host=name)
    reg.put_host(inv, source="enroll", new_machine=new_machine)      # AliasConflict: the name is another machine's; nothing is written
    out = {"host": name, "how": "shell", "inventory_s": clock() - t0, "memory": None, "probe_error": None}
    try:
        got = probe(peer)
        reg.put_probe(name, got, source="enroll")
        out["memory"] = got.get("ram")
    except Exception as e:      # noqa: BLE001 - the memory is a note of the join, not a condition
        out["probe_error"] = f"{type(e).__name__}: {str(e)[-200:]}"
        log(f"[enroll] {name}: the light probe failed: {out['probe_error']}")
    out["s"] = clock() - t0
    return out


def join_agent(tr, reg: Registry, name: str, log=print, timeout_s: float = PROBE_S, clock=time.time) -> dict:
    """The join of an agent host. Its inventory came with its announce. This asks its agent for the light probe and
    writes it. No benchmark runs. `reg` must be the tracker's file."""
    t0 = clock()
    out = {"host": name, "how": "agent", "inventory_s": 0.0, "memory": None, "probe_error": None}
    if name not in reg.hosts():
        raise RuntimeError(f"{name} has not announced to the tracker: start its agent first")
    try:
        got = tr.run(name, "host_probe", {"light": True}, timeout_s=timeout_s, ttl_s=timeout_s)
        reg.put_probe(name, got, source="agent")
        out["memory"] = got.get("ram")
    except Exception as e:      # noqa: BLE001
        out["probe_error"] = f"{type(e).__name__}: {str(e)[-200:]}"
        log(f"[enroll] {name}: the light probe failed: {out['probe_error']}")
    out["s"] = clock() - t0
    return out


def enroll_shell(reg: Registry, name: str, peer: dict, log=print, only=None, contend: bool = True, run=on_host,
                 budget_s: float | None = None, clock=time.time, new_machine: bool = False) -> dict:
    """The fixed test of a LAN host, on the operator's word and never at join: the inventory, the device summary, then
    every owed profile, the cheapest first.
    The benchmarks run on the device of the host's peers.yaml entry, with its thread count: what a run uses.
    With budget_s no benchmark starts after that many seconds; what is left stays owed (`left`) and an estimate serves
    it until a later enroll measures it. Returns the time of each part."""
    comp, t0 = compute_hash(), clock()
    peer = dict(peer, name=name)
    inv = dict(run(peer, "nocturne.net.hostside", ["inventory"], "HOSTSIDE_JSON ", 180.0), host=name)
    reg.put_host(inv, source="enroll", new_machine=new_machine)      # AliasConflict: the name is another machine's; nothing is written
    out = {"host": name, "how": "shell", "inventory_s": clock() - t0, "profiles": [], "summary_s": None, "left": []}
    want = reg.wanted(name, comp, only=only, device=configured_device(peer), threads=peer.get("threads"))
    out["skipped"] = want["skipped"]
    if want["summary"]:             # first: every estimate of this host rests on it
        t1 = clock()
        reg.put_device_summary(name, run(peer, "nocturne.engines.torch_tp.profile", ["summary", "--device", want["device"]], "SUMMARY_JSON ", 900.0),
                               source="enroll")
        out["summary_s"] = clock() - t1
        log(f"[enroll] {name}: device summary in {out['summary_s']:.1f} s")
    for item in cheapest_first(want["items"], reg.device_summary(name)):
        if budget_s and clock() - t0 > budget_s:
            out["left"].append({"shape_key": item["shape_key"], "mode": item["mode"]})
            continue
        t1 = time.time()
        try:
            prof = run(peer, "nocturne.engines.torch_tp.profile", ["bench", "--shape", json.dumps(item["shape"]), "--device", want["device"]]
                       + ([] if contend else ["--no-contend"]), "PROFILE_JSON ", 1800.0)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            out["profiles"].append({"shape_key": item["shape_key"], "mode": item["mode"], "ok": False, "why": str(e)[-300:], "s": time.time() - t1})
            log(f"[enroll] {name}: {item['shape_key']} ({item['mode']}) failed: {str(e)[-200:]}")
            continue
        reg.put_profile(name, item["shape_key"], item["mode"], prof, source="enroll")
        out["profiles"].append({"shape_key": item["shape_key"], "mode": item["mode"], "ok": True, "s": time.time() - t1})
        log(f"[enroll] {name}: {item['shape_key']} ({item['mode']}) in {time.time() - t1:.1f} s")
    if out["left"]:
        log(f"[enroll] {name}: {len(out['left'])} benchmarks left after {budget_s:.0f} s; they stay owed, an estimate serves them until then")
    out["s"] = clock() - t0
    return out


def enroll_agent(tr, reg: Registry, name: str, log=print, only=None, contend: bool = True, timeout_s: float = 3600.0,
                 budget_s: float | None = None, clock=time.time, batch_n: int = 4, peer: dict | None = None) -> dict:
    """The fixed test of an agent host: the order fixed_test, a few items at a time, the device summary with the first.
    The agent posts every result to the tracker, which writes this same registry. `reg` must be the tracker's file.
    With budget_s no order is given after that many seconds; what is left stays owed (`left`). peer: the host's entry
    of peers.yaml when it has one; its backend and thread count are what the benchmarks run with."""
    comp, t0 = compute_hash(), clock()
    device = configured_device(peer)
    want = reg.wanted(name, comp, only=only, device=device, threads=(peer or {}).get("threads"))
    out = {"host": name, "how": "agent", "inventory_s": 0.0, "profiles": [], "summary_s": None, "skipped": want["skipped"], "left": []}
    items, summary = cheapest_first(want["items"], reg.device_summary(name)), want["summary"]
    while items or summary:
        if budget_s and clock() - t0 > budget_s:
            out["left"] = [{"shape_key": i["shape_key"], "mode": i["mode"]} for i in items]
            log(f"[enroll] {name}: {len(items)} benchmarks left after {budget_s:.0f} s; they stay owed, an estimate serves them until then")
            break
        batch, items = items[:min(batch_n, BATCH)], items[min(batch_n, BATCH):]
        res = tr.run(name, "fixed_test", dict({"items": batch, "contend": contend, "summary": summary}, **({"device": device} if device else {})), timeout_s)
        out["profiles"] += res.get("items") or []
        if res.get("summary"):
            out["summary_s"] = res["summary"].get("s")
        summary = False
        for i in res.get("items") or []:
            log(f"[enroll] {name}: {i['shape_key']} ({i['mode']}) " + (f"in {i['s']:.1f} s" if i.get("ok") else f"failed: {str(i.get('why'))[:200]}"))
    out["s"] = time.time() - t0
    return out


def answers(peer: dict, timeout: float = ANSWER_S) -> bool:
    """Does a LAN host answer on its ssh port within `timeout`. This machine always does. No login."""
    from ..dashboard.peers import probe_one
    return bool(probe_one(str(peer.get("name")), peer, timeout=timeout)["ok"])


def link_pair(reg: Registry, a: str, b: str, peers: dict, port: int = LINK_PORT, mib: int = 2, log=print, pair=None, source: str = "enroll") -> dict:
    """The LAN link of one pair, both directions, into the registry. Returns {"a -> b": link, "b -> a": link}."""
    from ..engines.torch_tp import linkprofile
    res = (pair or linkprofile.measure_pair)(a, b, peers, port, mib, log)
    now, out = time.time(), {}
    for (x, y), v in linkprofile.directed(a, b, res).items():
        link = dict(v, port=port, mib=mib, time=now)
        reg.put_link(x, y, link, path="lan", source=source)
        out[f"{x} -> {y}"] = dict(link, path="lan")
    log(f"[enroll] link {a} - {b} on port {port}: round trip {res['rtt_median_ns'] / 1e6:.2f} ms, {res['out']['mb_per_s']:.1f} MB/s out, "
        f"{res['back']['mb_per_s']:.1f} MB/s back")
    return out


def lan_pairs(names: list, peers: dict) -> list:
    """The pairs of LAN hosts (not behind an agent) on different machines."""
    known = peers.get("peers") or {}
    lan = [n for n in names if n in known and not known[n].get("agent")]
    return [(a, b) for i, a in enumerate(lan) for b in lan[i + 1:] if known[a].get("host") != known[b].get("host")]


def enroll_links(reg: Registry, name: str, peers: dict, log=print, port: int = LINK_PORT, mib: int = 2, answers=answers, pair=None,
                 tracker=None, peers_path: str | None = None, paths: str = AGENT_PATHS) -> dict:
    """The links of one host against every registered host that answers within 3 s, one pair at a time."""
    t0, known, done, failed = time.time(), peers.get("peers") or {}, [], {}
    others = [h for h in sorted(reg.hosts()) if h != name]
    agent = bool((known.get(name) or {}).get("agent")) or name not in known
    for other in others:
        o_agent = bool((known.get(other) or {}).get("agent")) or other not in known
        try:
            if agent or o_agent:
                if tracker is None:
                    failed[other] = "an agent host: give --tracker HOST:PORT"
                    continue
                from ..net.netlinks import Prober
                from ..net.netrun import parse_steps
                res = Prober(tracker, peers_path, [name, other], log=log).run(parse_steps(paths), mib)
                if res["by_path"]:
                    done.append(other)
                else:
                    failed[other] = "; ".join(f"{k[2]}: {v}" for k, v in res["failed"].items()) or "no path gave a link"
                continue
            if (name, other) not in lan_pairs([name, other], peers) and (other, name) not in lan_pairs([other, name], peers):
                continue                        # the same machine under two names: no link to measure
            if not answers(dict(known[other], name=other)):
                failed[other] = f"no answer in {ANSWER_S:.0f} s"
                continue
            link_pair(reg, name, other, peers, port, mib, log, pair)
            done.append(other)
        except Exception as e:      # noqa: BLE001 - one pair that fails does not end the enrollment
            failed[other] = f"{type(e).__name__}: {str(e)[-200:]}"
            log(f"[enroll] link {name} - {other}: {failed[other]}")
    return {"host": name, "links": done, "failed": failed, "port": port, "s": time.time() - t0}


def refresh_links(reg: Registry, peers: dict, log=print, port: int = LINK_PORT, mib: int = 2, answers=answers, pair=None) -> dict:
    """Every pair of registered LAN hosts that answer, one pair at a time (the background refresher, every 30 minutes)."""
    t0, known = time.time(), peers.get("peers") or {}
    up = [h for h in sorted(reg.hosts()) if h in known and not known[h].get("agent") and answers(dict(known[h], name=h))]
    done, failed = [], {}
    for a, b in lan_pairs(up, peers):
        try:
            link_pair(reg, a, b, peers, port, mib, log, pair, source="refresh")
            done.append([a, b])
        except Exception as e:      # noqa: BLE001
            failed[f"{a} - {b}"] = f"{type(e).__name__}: {str(e)[-200:]}"
    return {"pairs": done, "failed": failed, "online": up, "s": time.time() - t0}


# ---- the old caches --------------------------------------------------------------------------------------------------
def _old_profiles(cache_root: str, root: Path) -> list:
    """[(host, profile, shape or None, model or None, source)] of the profile caches and the phase files of sessions 12 and 13."""
    out = []
    for f in sorted(Path(os.path.expanduser(cache_root)).glob("*/*.json")):
        try:
            out.append((f.parent.name, json.loads(f.read_text()), None, None, f"import:~/.nocturne/profile/{f.parent.name}/{f.name}"))
        except (OSError, ValueError):
            continue
    for pattern in OLD_FILES:
        for f in sorted(root.glob(pattern)):
            rel = f"import:{f.relative_to(root)}"
            if f.suffix == ".jsonl":
                for line in f.read_text().splitlines():
                    j = json.loads(line)
                    if isinstance(j.get("profile"), dict) and j.get("host"):
                        out.append((j["host"], j["profile"], None, None, rel))
                continue
            j = json.loads(f.read_text())
            for h, p in (j.get("hosts") or {}).items():
                out.append((h, p, j.get("shape"), j.get("model"), rel))
    return out


def import_cache(reg: Registry, cache_root: str = CACHE_ROOT, root: Path = ROOT, keep_stale: bool = False, log=print, now: float | None = None) -> dict:
    """Once: the profile caches under ~/.nocturne/profile and the phase files of sessions 12 and 13, each with its source.
    A profile that passes the stale rules is kept. One that does not is written as a row that no read returns, with the
    rule in its note; with keep_stale it is written as a readable row, and every read marks it stale."""
    from ..engines.torch_tp.profile import complete, shape_key
    comp, now = compute_hash(), now or time.time()
    old = _old_profiles(cache_root, root)
    for _, _, shape, model, _ in old:
        if shape:
            reg.put_shape(shape_key(shape), shape, models=[model] if model else [], source="import")
    names = catalog.cache_keys(reg.shapes())
    seen = {(host, h["key"], h["body"].get("time")) for host in {o[0] for o in old} for h in reg.history(host, 100000) if h["kind"] == "profile"}
    kept, stale, skipped = [], [], []
    for host, p, _, _, src in sorted(old, key=lambda o: float(o[1].get("time") or 0)):
        key, mode = names.get(p.get("shape_key"), (p.get("shape_key"), catalog.DEFAULT_MODE))
        if not key or not complete(p):
            skipped.append({"host": host, "source": src, "why": "not a complete profile"})
            continue
        if (host, f"{key}|{mode}", p.get("time")) in seen:
            skipped.append({"host": host, "source": src, "why": "already in the registry"})
            continue
        seen.add((host, f"{key}|{mode}", p.get("time")))
        why = freshness.record_stale(p, now, comp, reg.hosts().get(host))
        have = reg.machine_of(host)
        if have and p.get("host") and str(have).lower() != str(p["host"]).lower():       # never a readable row of another machine
            reg.put_profile(host, key, mode, p, source=src, valid=False, note=f"measured on the machine {p['host']}, the name is the machine {have}",
                            t=float(p.get("time") or now))
            skipped.append({"host": host, "source": src, "why": f"measured on the machine {p['host']}, the name is the machine {have}"})
            continue
        row = {"host": host, "shape_key": key, "mode": mode, "source": src, "stale": why}
        reg.put_profile(host, key, mode, p, source=src, valid=keep_stale or not why, note="; ".join(why) or None, t=float(p.get("time") or now))
        (stale if why else kept).append(row)
    links = 0
    for rel in OLD_LINKS:
        f = root / rel
        if not f.is_file():
            continue
        j = json.loads(f.read_text())
        t = f.stat().st_mtime
        for k, v in (j.get("links") or {}).items():
            a, b = (x.strip() for x in k.split("->"))
            have = reg.get_links([a, b], by_path=True).get(f"{a} -> {b}", {}).get("lan")
            if have is None and (keep_stale or not freshness.link_stale({"time": t}, now)):
                reg.put_link(a, b, dict(v, time=t), path="lan", source=f"import:{rel}", t=t)
                links += 1
    for r in stale:
        log(f"[import] {r['host']} {r['shape_key']} ({r['mode']}): stale, {'kept and marked' if keep_stale else 'not kept'}: {'; '.join(r['stale'])}")
    return {"kept": kept, "stale": stale, "skipped": skipped, "links": links, "keep_stale": keep_stale}
