"""The registry from the command line (docs/PLANNER.md section 13.7).
Usage: python -m nocturne.registry state [HOST] | enroll HOST [--links online|none] [--refresh-links] [--tracker HOST:PORT]
         [--paths lan,relay] | bench HOST [--shapes catalog|KEY,...] [--budget-s S] | import-cache [--keep-stale] | check [--out FILE]
         | mirror --tracker HOST:PORT [--upload HOST,...]
enroll is the join: the inventory, the free memory and the links, no benchmark. bench is the fixed test, on the operator's word.
mirror is for an operator on another machine than the tracker (ADR-011): the tracker's registry is the one source, this machine reads a copy.
state, import-cache, check and mirror run under any Python. enroll and bench need the engine Python of the coordinator host."""
import argparse
import json
import sys
import time

from . import compute_hash, freshness
from .store import DEFAULT_PATH, Registry


def state_rows(reg: Registry, hosts=None, now: float | None = None, compute_sha256: str | None = None) -> list:
    """One dict per host: the inventory in short, every profile, the device summary and every link with its state."""
    comp, now, out = compute_sha256 or compute_hash(), now or time.time(), []
    for h in sorted(hosts or reg.names()):
        st = reg.host_state(h, now, comp)
        if st is None:
            out.append({"host": h, "state": "missing", "profiles": [], "links": [], "owed": 0})
            continue
        want = reg.wanted(h, comp, now) if st["t"] is not None else {"items": [], "summary": True, "skipped": []}     # no inventory: the device is not known
        inv = st["inventory"]
        worst = "stale" if any(p["stale"] for p in st["profiles"]) or st["device_summary_stale"] else "fresh"
        if st["t"] is not None and not st["profiles"] and not st["device_summary"]:
            worst = "cold"              # joined: the inventory and the links, no benchmark record
        ram = (st.get("probe") or {}).get("ram") or {}
        out.append({"host": h, "state": worst, "device": inv.get("device"), "hardware": inv.get("hardware"), "torch": inv.get("torch"),
                    "os": inv.get("os"), "ram_gb": inv.get("ram_gb"), "gpu_gb": inv.get("gpu_gb"),
                    "memory": None if not st.get("probe") else {"total_bytes": ram.get("total_bytes"), "available_bytes": ram.get("available_bytes"),
                                                                "age_s": now - st["probe"]["_t"]},
                    "power": inv.get("power"), "inventory_age_s": None if st["t"] is None else now - st["t"], "owed": len(want["items"]), "owed_summary": want["summary"],
                    "skipped": want["skipped"],
                    "profiles": [{"key": p["key"], "state": freshness.state(p, p["stale"]), "stale": p["stale"], "source": p["source"],
                                  "age_s": now - (p["measured"] or p["t"])} for p in st["profiles"]],
                    "device_summary": None if not st["device_summary"] else {"state": freshness.state({}, st["device_summary_stale"]),
                                                                             "stale": st["device_summary_stale"], "age_s": now - st["device_summary_t"]},
                    "links": [{"key": k["key"], "state": freshness.state(k, k["stale"]), "stale": k["stale"], "age_s": now - (k["measured"] or k["t"]),
                               "rtt_ms": k["rtt_ms"], "mb_per_s": k["mb_per_s"], "source": k["source"]} for k in st["links"]]})
    return out


def badge(row: dict) -> dict:
    """The pill of one host: {"cls", "text", "why"}."""
    if row["state"] == "missing":
        return {"cls": "bad", "text": "No records", "why": "the host has not enrolled"}
    if row["state"] == "cold":
        return {"cls": "good", "text": "Joined", "why": "the inventory and the links, no benchmark: the planner measures a shape at the first request"}
    reasons = sorted({r for p in row["profiles"] for r in p["stale"]} | set((row.get("device_summary") or {}).get("stale") or []))
    ages = [p["age_s"] for p in row["profiles"] if p["age_s"] is not None]
    if row["state"] == "stale":
        return {"cls": "warn", "text": "Records stale", "why": "; ".join(reasons) or "the device summary is missing or stale"}
    owed = row.get("owed") or 0
    return {"cls": "good", "text": "Records fresh", "why": (f"newest {freshness.age_text(min(ages))}" if ages else "no profile yet")
            + (f"; {owed} benchmark{'s' if owed != 1 else ''} of the catalog not measured yet" if owed else "")}


def state_text(rows: list) -> list:
    out = []
    for r in rows:
        if r["state"] == "missing" and not r.get("device"):
            out.append(f"{r['host']}: not in the registry")
            continue
        mem = "".join(f", {k} {r[v]} GB" for k, v in (("RAM", "ram_gb"), ("GPU memory", "gpu_gb")) if r.get(v))
        cold = r["state"] == "cold"
        out.append(f"{r['host']}: {'joined, no benchmark' if cold else r['state']}; " + ("no inventory (not enrolled); " if r["inventory_age_s"] is None else
                   f"{r.get('os') or 'unknown OS'}, {r.get('device')} ({r.get('hardware') or 'no hardware id'}){mem}, torch {r.get('torch')}, "
                   f"power {r.get('power') or 'unknown'}; inventory {freshness.age_text(r['inventory_age_s'])}; ") +
                   ("the planner measures a shape at the first request" if cold else
                    f"{r['owed']} profile{'s' if r['owed'] != 1 else ''} owed" + (", device summary owed" if r["owed_summary"] else "")))
        m = r.get("memory")
        if m and m.get("available_bytes") is not None and m.get("total_bytes"):
            out.append(f"  memory at join: {m['available_bytes'] / 1e9:.1f} of {m['total_bytes'] / 1e9:.1f} GB free, {freshness.age_text(m['age_s'])}")
        for p in r["profiles"]:
            out.append(f"  profile {p['key']}: {p['state']}, {freshness.age_text(p['age_s'])}, from {p['source']}"
                       + (f" ({'; '.join(p['stale'])})" if p["stale"] else ""))
        d = r["device_summary"]
        if not cold:
            out.append("  device summary: " + ("missing" if d is None else f"{d['state']}, {freshness.age_text(d['age_s'])}"
                                                + (f" ({'; '.join(d['stale'])})" if d["stale"] else "")))
        for k in r["links"]:
            out.append(f"  link to {k['key'].replace('|', ' on ')}: {k['state']}, {freshness.age_text(k['age_s'])}, "
                       f"round trip {k['rtt_ms']:.2f} ms, {k['mb_per_s']:.1f} MB/s" if k["rtt_ms"] is not None and k["mb_per_s"] is not None
                       else f"  link to {k['key']}: {k['state']}")
        for s in () if cold else r.get("skipped") or []:
            out.append(f"  skipped {s['shape_key']} ({s['mode']}): {s['why']}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--registry", default=None, help=f"the registry file (default {DEFAULT_PATH}; with --tracker of another machine, the copy of "
                                                     "its registry, nocturne/registry/mirror.py)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("state")
    s.add_argument("host", nargs="?")
    s.add_argument("--json", action="store_true")
    i = sub.add_parser("import-cache")
    i.add_argument("--keep-stale", action="store_true", help="write a stale profile as a readable row; every read then marks it stale")
    i.add_argument("--cache-root", default=None)
    e = sub.add_parser("enroll", help="the join of a host: its inventory, the memory that is free now, its links. No benchmark")
    e.add_argument("host", nargs="?")
    e.add_argument("--links", choices=["online", "none"], default="online")
    e.add_argument("--refresh-links", action="store_true", help="no join: the links of every online pair, one pair at a time")
    e.add_argument("--paths", default=None, help="with --tracker: the path types to probe (default lan,relay; mapped and reverse ask a router)")
    b = sub.add_parser("bench", help="the fixed test of a host, on the operator's word: the device summary and the profiles of the catalog")
    b.add_argument("host")
    b.add_argument("--shapes", default="catalog", help="catalog, or shape keys comma separated")
    b.add_argument("--no-contend", action="store_true")
    b.add_argument("--budget-s", type=float, default=None, help="no benchmark starts after this many seconds (default 300); 0: the whole "
                   "catalog, however long it takes. What is left stays owed and an estimate serves it")
    for x in (e, b):
        x.add_argument("--tracker", default=None, help="HOST:PORT of the tracker, for a host behind an agent")
        x.add_argument("--peers", default="~/.nocturne/peers.yaml")
        x.add_argument("--new-machine", action="store_true", help="the name moves to this machine: its old records are no longer read")
    r = sub.add_parser("release", help="give a name away: the next inventory under it may be of another machine")
    r.add_argument("host")
    m = sub.add_parser("mirror", help="the copy of a tracker's registry on this machine (ADR-011): read what is new, and with --upload "
                                      "send the records of the operator's own hosts to the tracker")
    m.add_argument("--tracker", required=True, help="HOST:PORT of the tracker")
    m.add_argument("--upload", default=None, help="host names, comma separated: their profiles and device summary go from the local registry "
                                                  "to the tracker (the operator key, ADR-011; security deferred by ADR-009)")
    m.add_argument("--from", dest="local", default=DEFAULT_PATH, help="the local registry --upload reads")
    c = sub.add_parser("check", help="the leave one out check of the estimate, per host")
    c.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    log = lambda *x: print(*x, flush=True)      # noqa: E731
    far = None
    if getattr(a, "tracker", None):
        from ..net.client import parse
        far = parse(a.tracker)
    if a.cmd == "mirror":
        from . import mirror
        try:
            copy = mirror.Mirror(a.registry or mirror.copy_path(far), far, log=log)
        except RuntimeError as why:
            print(f"mirror: {why}")
            return 2
        got = copy.pull(force=True)
        if got.get("error"):
            print(f"mirror: the tracker did not answer ({got['error']}); the copy {copy.path} was read {copy.age_text()}")
            return 2
        print(f"mirror: {got['rows']} new rows in {got['s']:.1f} s; the copy {copy.path} holds {copy.count()} rows of {', '.join(Registry.names(copy)) or 'no host'}")
        if a.upload:
            res = mirror.upload(Registry(a.local), copy, [h for h in a.upload.split(",") if h], log)
            return 1 if res["not_sent"] else 0
        return 0
    from .mirror import open_registry
    reg = open_registry(a.registry, far, log)
    if a.cmd == "state":
        rows = state_rows(reg, [a.host] if a.host else None)
        print(json.dumps(rows, indent=1) if a.json else "\n".join(state_text(rows)) or "the registry is empty")
        return 0
    if a.cmd == "release":
        was = reg.machine_of(a.host)
        reg.release(a.host)
        print(f"release: the name {a.host} " + (f"was the machine {was}; its next inventory may be of another machine" if was else "had no machine"))
        return 0
    if a.cmd == "import-cache":
        from . import enroll
        res = enroll.import_cache(reg, a.cache_root or enroll.CACHE_ROOT, keep_stale=a.keep_stale, log=log)
        print(f"import-cache: {len(res['kept'])} fresh, {len(res['stale'])} stale ({'kept and marked' if a.keep_stale else 'not kept'}), "
              f"{len(res['skipped'])} skipped, {res['links']} links")
        return 0
    if a.cmd == "check":
        from .estimate import gate, leave_one_out
        from .catalog import DEFAULT_MODE
        shapes, out = reg.shapes(), {}
        for h in reg.names():
            rec = {k: (shapes[k], p) for (k, m), p in reg.host_profiles(h).items() if m == DEFAULT_MODE and k in shapes}
            rows = leave_one_out(rec, reg.device_summary(h))
            out[h] = {"rows": rows, "gate": gate(rows), "by_family": {f: gate(rows, family=f) for f in ("plain", "quant")}, "shapes": len(rec),
                      "summary": reg.device_summary(h) is not None}
            said = lambda g: (f"median absolute error of decode_ms {g['median_abs_error'] * 100:.1f} percent over {g['n']} estimate{'s' if g['n'] != 1 else ''}: "
                              + (f"meets the gate of {g['limit'] * 100:.0f} percent" if g["ok"] else f"fails the gate ({g['limit'] * 100:.0f} percent, "
                                 f"at least {g['min_n']} estimates)")) if g["n"] else "no estimate possible"
            print(f"{h}: {len(rec)} shapes, all: " + said(out[h]["gate"]))
            for f, words in (("plain", "unquantized shapes"), ("quant", "quantized shapes")):
                print(f"  {words}: " + said(out[h]["by_family"][f]) + ". An estimate of such a shape is marked "
                      + ("estimated" if out[h]["by_family"][f]["ok"] else "estimated, low confidence"))
            for r in rows:
                print(f"  {r['shape_key']}: decode {r['decode_ms']:.3f} ms, " + (f"estimated {r['est_decode_ms']:.3f} ({r['decode_error'] * 100:+.1f} percent); "
                      f"prefill {r['prefill_ms']:.4f}, estimated {r['est_prefill_ms']:.4f}" if "est_decode_ms" in r else f"no estimate: {r['error']}"))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)
        return 0
    from ..engines.torch_tp.launch import load_peers
    from . import enroll
    from .store import AliasConflict
    peers = load_peers(a.peers)
    if a.cmd == "enroll" and a.refresh_links:
        res = enroll.refresh_links(reg, peers, log)
        print(f"refresh-links: {len(res['pairs'])} pairs in {res['s']:.1f} s" + (f"; failed: {res['failed']}" if res["failed"] else ""))
        return 0
    if not a.host:
        ap.error("enroll needs a host name")
    known = peers.get("peers") or {}
    lan = a.host in known and not known[a.host].get("agent")
    tracker = None
    if a.tracker:
        from ..net.client import Tracker, parse
        tracker = parse(a.tracker)
    if not lan and tracker is None:
        print(f"{a.cmd}: {a.host} is not a LAN host of {a.peers}; for a host behind an agent give --tracker HOST:PORT")
        return 2
    try:
        if a.cmd == "enroll":
            res = enroll.join_shell(reg, a.host, known[a.host], log, new_machine=a.new_machine) if lan else enroll.join_agent(Tracker(*tracker), reg, a.host, log)
        else:
            only = None if a.shapes == "catalog" else {k for k in a.shapes.split(",") if k}
            budget = enroll.BUDGET_S if a.budget_s is None else (a.budget_s or None)
            res = enroll.enroll_shell(reg, a.host, known[a.host], log, only, not a.no_contend, budget_s=budget, new_machine=a.new_machine) if lan \
                else enroll.enroll_agent(Tracker(*tracker), reg, a.host, log, only, not a.no_contend, budget_s=budget, peer=known.get(a.host))
    except AliasConflict as why:
        print(f"{a.cmd}: {why}; or give --new-machine when the name moved to this machine")
        return 2
    if a.cmd == "enroll":
        lk = enroll.enroll_links(reg, a.host, peers, log, tracker=tracker, peers_path=a.peers, paths=a.paths or enroll.AGENT_PATHS) \
            if a.links == "online" else {"links": [], "failed": {}, "s": 0.0}
        m = res.get("memory") or {}
        free = (f"{m['available_bytes'] / 1e9:.1f} of {m['total_bytes'] / 1e9:.1f} GB RAM free" if m.get("available_bytes") is not None and m.get("total_bytes")
                else "free memory not read")
        print(f"enroll {a.host} ({res['how']}): inventory {res['inventory_s']:.1f} s; {free}; links to {', '.join(lk['links']) or 'no host'} {lk['s']:.1f} s; "
              f"total {res['s'] + lk['s']:.1f} s; no benchmark ran (python -m nocturne.registry bench {a.host} runs the fixed test)")
        for h, why in lk["failed"].items():
            print(f"  no link to {h}: {why}")
        return 0
    ok = [p for p in res["profiles"] if p.get("ok")]
    print(f"bench {a.host} ({res['how']}): inventory {res['inventory_s']:.1f} s; {len(ok)} profiles {sum(p.get('s') or 0 for p in ok):.1f} s"
          + (f", {len(res['profiles']) - len(ok)} failed" if len(ok) < len(res["profiles"]) else "")
          + f"; device summary {'%.1f s' % res['summary_s'] if res['summary_s'] is not None else 'not owed'}; total {res['s']:.1f} s"
          + (f"; {len(res['left'])} benchmarks left for a later bench (--budget-s 0 runs them all)" if res.get("left") else ""))
    for s_ in res["skipped"]:
        print(f"  skipped {s_['shape_key']} ({s_['mode']}): {s_['why']}")
    return 0 if len(ok) == len(res["profiles"]) else 1

if __name__ == "__main__":
    sys.exit(main())
