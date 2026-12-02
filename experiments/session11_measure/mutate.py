"""Mutation check (session 11): break the measurement code on purpose, one change at a time, and record which test fails first.
Usage: python experiments/session11_measure/mutate.py <out.json> [name substring ...]
Works on a copy of nocturne/, tests/ and scripts/ in a temporary folder, so the repository is never edited. Every pytest
selection must pass on the copy as it is, or the tool stops: a mutation counts as caught only by a test that passed before.
Each mutation edits one file of the copy, runs its selection, records the first failing test and writes the file back.
"torch": the engine's Python (~/dev/nocturne-torch). "venv": the repo's .venv, which has matplotlib for the figures."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PYS = {"torch": str(Path.home() / "dev/nocturne-torch/bin/python"), "venv": str(REPO / ".venv/bin/python")}
E = "nocturne/engines/torch_tp/"
RP = "tests/bench/test_session11_report.py"
ME = "tests/bench/test_session11_measure.py"
DB = "tests/dashboard/test_dashboard.py"

# name, file, old, new, python, pytest args
MUTATIONS = [
    # ---- partition priority
    ("partition priority: transfer wins over compute", E + "timeline.py",
     "    comp = intersect(union(comp_raw), win)\n    tr = subtract(intersect(union(tr_raw), win), comp)",
     "    tr = intersect(union(tr_raw), win)\n    comp = subtract(intersect(union(comp_raw), win), tr)", "venv", [RP]),
    ("partition priority: a wait is not cut by compute and transfer", E + "timeline.py",
     "    net = subtract(intersect(union(net_raw + unsplit_raw), win), busy)", "    net = intersect(union(net_raw + unsplit_raw), win)", "venv", [RP]),
    ("partition priority: waiting for a peer wins over data in flight", E + "timeline.py",
     "    net = subtract(intersect(union(net_raw + unsplit_raw), win), busy)\n    taken = union(busy + net)\n"
     "    peer = subtract(intersect(union(peer_raw), win), taken)",
     "    peer = subtract(intersect(union(peer_raw), win), busy)\n    net = subtract(intersect(union(net_raw + unsplit_raw), win), union(busy + peer))\n"
     "    taken = union(busy + net)", "venv", [RP]),
    ("partition: a device is one rank, not the union of its ranks", E + "timeline.py",
     """        d = dev.setdefault(f"{m['host']} {m['device']}", {"host": m["host"], "device": m["device"], "ranks": [], "events": []})
        d["ranks"].append(m["rank"])
        for e in rk["events"]:""",
     """        d = dev.setdefault(f"{m['host']} {m['device']} {m['rank']}", {"host": m["host"], "device": m["device"], "ranks": [], "events": []})
        d["ranks"].append(m["rank"])
        for e in rk["events"]:""", "venv", [RP]),
    ("partition: hidden communication ignores the frames in flight", E + "timeline.py",
     'out["hidden_comm"] = length(intersect(comp, union(tr_raw + [(_ns(a), _ns(b)) for a, b in own_flights])))',
     'out["hidden_comm"] = length(intersect(comp, union(tr_raw)))', "venv", [RP]),
    ("partition: a wait that cannot be split is called waiting for a peer", E + "timeline.py",
     '            if "s0" not in e:\n                unsplit_raw.append((a, b))', '            if "s0" not in e:\n                peer_raw.append((a, b))', "venv", [RP]),
    # ---- in flight split
    ("in flight split: the split point is the end of the send, not its start", E + "timeline.py",
     '            w["s0"] = x["t0"]', '            w["s0"] = x["t1"]', "venv", [RP]),
    ("in flight split: the two kinds of wait swapped", E + "timeline.py",
     "            peer_raw.append((a, cut))\n            net_raw.append((cut, b))", "            net_raw.append((a, cut))\n            peer_raw.append((cut, b))", "venv", [RP]),
    ("in flight split: the clock bound of the peer is left out", E + "timeline.py",
     'bd = (bounds.get(e["peer"]) or 0) + (bounds.get(e.get("rank")) or 0)', 'bd = (bounds.get(e.get("rank")) or 0)', "venv", [RP]),
    ("in flight split: the bound is the whole round trip", E + "timeline.py",
     'out[name] = 0 if rk["meta"]["gid"] == 0 else (max(rtts) / 2 if rtts else None)', 'out[name] = 0 if rk["meta"]["gid"] == 0 else (max(rtts) if rtts else None)',
     "venv", [RP]),
    ("in flight split: a link with a missing receive is still split", E + "timeline.py",
     '        if len(sends) != len(waits) or any(x["bytes"] != y["bytes"] for x, y in zip(sends, waits)):\n            bad.append(f"{a} -> {b}")',
     '        if False:\n            bad.append(f"{a} -> {b}")', "venv", [RP]),
    # ---- phase window
    ("phase window: warm-up requests are inside the inference window", E + "timeline.py",
     'done = [r for r in requests or [] if r.get("t1_mono_ns") and not r.get("warmup")]', 'done = [r for r in requests or [] if r.get("t1_mono_ns")]', "venv", [RP]),
    ("phase window: the window ends with the first request", E + "timeline.py",
     'return min(r["t0_mono_ns"] for r in done), max(r["t1_mono_ns"] for r in done)', 'return min(r["t0_mono_ns"] for r in done), min(r["t1_mono_ns"] for r in done)',
     "venv", [RP]),
    ("phase window: the prefill window holds the warm-up prefill", E + "timeline.py",
     "for r, v in iv.items() if v.get(ph) and r not in warm]), win)", "for r, v in iv.items() if v.get(ph)]), win)", "venv", [RP]),
    ("phase window: every step counts as prefill", E + "timeline.py",
     '            ph = "decode" if e["tokens"] == 1 else "prefill"\n            iv = out.setdefault', '            ph = "prefill"\n            iv = out.setdefault', "venv", [RP]),
    ("phase window: setup runs to the end of the inference", E + "timeline.py",
     'a, b = min(x["start_ns"] for x in spans), win[0] if win else min(first)', 'a, b = min(x["start_ns"] for x in spans), win[1] if win else min(first)', "venv", [RP]),
    ("phase window: the phase partition uses the whole window", E + "timeline.py",
     "            row[ph] = _state_row(device_states(d[\"events\"], ph_win[ph], bounds, own), ph_win[ph])",
     "            row[ph] = _state_row(device_states(d[\"events\"], win, bounds, own), win)", "venv", [RP]),
    ("phases: a span is not recorded", E + "recorder.py",
     "    rec.phase(name, t0, now_ns(), **info)", "    pass", "venv", [RP]),
    ("phases: the header loses the phases", E + "recorder.py",
     "dict(self.meta, events=len(self.ev), phases=self.phases)", "dict(self.meta, events=len(self.ev))", "venv", [RP]),
    ("phases: teardown is not recorded", E + "hybrid.py",
     '            self.rank.rec.phase("teardown", m_down, clock.now_ns())', "            pass", "torch", [ME, "-k", "setup_and_teardown"]),
    ("phases: a rank records no load span", E + "hybrid.py",
     '        with phase_span(rt.rec, "load") as ph:', '        with phase_span(None, "load") as ph:', "torch", [ME, "-k", "setup_and_teardown"]),
    # ---- warm-up exclusion
    ("warm-up exclusion: the summary counts warm-up decode steps", E + "timeline.py",
     'and total."""\n    dec = [r for r in rows if r["phase"] == "decode" and not r.get("warmup")]',
     'and total."""\n    dec = [r for r in rows if r["phase"] == "decode"]', "venv", [RP]),
    ("warm-up exclusion: the bytes of a run hold the warm-up bytes", E + "timeline.py",
     'if e["kind"] in SENDS and e["bytes"] and e["req"] not in skip:', 'if e["kind"] in SENDS and e["bytes"]:', "venv", [RP]),
    ("warm-up exclusion: build passes no warm-up set", E + "timeline.py",
     '"all_bytes": all_bytes(run, warmup_reqs(requests)),', '"all_bytes": all_bytes(run),', "torch", [ME, "-k", "warmup"]),
    ("warm-up exclusion: the requests are not marked", E + "coordinate.py",
     '        r["warmup"] = True', '        r["warmup"] = False', "torch", [ME, "-k", "warmup"]),
    ("warm-up exclusion: the overlap window holds the warm-up", E + "timeline.py",
     'for r in requests or [] if r.get("t1_mono_ns") and not r.get("warmup")])\n    if not win and run["ranks"]:',
     'for r in requests or [] if r.get("t1_mono_ns")])\n    if not win and run["ranks"]:', "torch", [ME, "-k", "warmup"]),
    ("warm-up exclusion: the links table counts warm-up frames", E + "card.py",
     'fr = [f for f in l["frames"] if f[3] not in warm]', 'fr = list(l["frames"])', "venv", [RP]),
    # ---- grouping guard
    ("grouping guard: the workload is not compared", E + "runconfig.py",
     '(cfg.get("model") or {}).get("key"), (cfg.get("workload") or {}).get("id"),', '(cfg.get("model") or {}).get("key"), None,', "venv", [RP]),
    ("grouping guard: the model is not compared", E + "runconfig.py",
     'return ((cfg.get("model") or {}).get("sha256") or (cfg.get("model") or {}).get("key"),', 'return (None,', "venv", [RP]),
    ("grouping guard: the split kind is not compared", E + "runconfig.py",
     '            cfg.get("split"), layout,', '            None, layout,', "venv", [RP]),
    ("grouping guard: hosts, devices and layers are not compared", E + "runconfig.py",
     '            cfg.get("split"), layout,', '            cfg.get("split"), None,', "venv", [RP]),
    ("grouping guard: the options are not compared", E + "runconfig.py",
     '(o.get("slots"), o.get("prefill_chunk"), o.get("tp_interleave"), o.get("async_send")),', '(),', "venv", [RP]),
    ("grouping guard: the cache state is not compared", E + "runconfig.py",
     '            cfg.get("cache"), (dt.get("activation")', '            None, (dt.get("activation")', "venv", [RP]),
    ("grouping guard: the report averages whatever it is given", E + "report.py",
     "        if diff:\n            raise ReportError", "        if False:\n            raise ReportError", "venv", [RP]),
    ("grouping guard: failed runs are averaged", E + "report.py",
     '        if data["outcome"] != "completed":', "        if False:", "venv", [RP]),
    ("grouping guard: interleaved stages are named a plain pipeline", E + "runconfig.py",
     'return "pp_interleaved" if len(runs) != len(set(runs)) else "pp"', 'return "pp"', "venv", [RP]),
    ("grouping guard: a cold cache is called warm", E + "runconfig.py",
     'cache = "cold" if full or not rec.get("shipping") else "cold asked, not all sent"', 'cache = "warm" if full or not rec.get("shipping") else "cold asked, not all sent"', "venv", [RP]),
    ("grouping guard: the dashboard puts all ticked runs in one config", E + "report.py",
     "groups.setdefault(runconfig.guard_key(runconfig.config_of(rec)), [])", "groups.setdefault(0, [])", "venv", [RP, DB]),
    # ---- the report
    ("report: ranges that touch count as a change (higher)", E + "report.py",
     '    if a["min"] > base["max"]:', '    if a["min"] >= base["max"]:', "venv", [RP]),
    ("report: ranges that touch count as a change (lower)", E + "report.py",
     '    if a["max"] < base["min"]:', '    if a["max"] <= base["min"]:', "venv", [RP]),
    ("report: one run on a side gives a verdict", E + "report.py",
     '    if a["n"] < 2 or base["n"] < 2:', "    if False:", "venv", [RP]),
    ("report: the representative run is the fastest one", E + "report.py",
     "return have[(len(have) - 1) // 2] if have else runs[0]", "return have[-1] if have else runs[0]", "venv", [RP]),
    ("report: the spread is the population standard deviation", E + "report.py",
     "statistics.stdev(values)", "statistics.pstdev(values)", "venv", [RP]),
    ("report: the page's full table rounds differently from the csv", E + "report.py",
     "full = card.table(list(COLS), [[esc(fmt(r[c])) for c in COLS] for r in rep[\"rows\"]])",
     "full = card.table(list(COLS), [[esc(f'{r[c]:.3g}' if isinstance(r[c], float) else fmt(r[c])) for c in COLS] for r in rep[\"rows\"]])", "venv", [RP]),
    ("report: the table of means shows the minimum as the mean", E + "report.py",
     """    return f"{s['mean']:,.{digits}f}{sd} <span""", """    return f"{s['min']:,.{digits}f}{sd} <span""", "venv", [RP]),
    ("report: the csv leaves out the comparison with the baseline", E + "report.py",
     "            w.writerow([fmt(r[c]) for c in COLS])", "            w.writerow([fmt(r[c]) if c != 'verdict' else '' for c in COLS])", "venv", [RP]),
    ("report: the time lines of two configs have their own scales", E + "report.py",
     'card.draw_device_rows(ax, d["draw"]["intervals"], card.device_labels(d), z["t0"], z["t0"] + width, d["draw"]["flights"])',
     'card.draw_device_rows(ax, d["draw"]["intervals"], card.device_labels(d), z["t0"], z["t1"], d["draw"]["flights"])', "venv", [RP]),
    # ---- the card
    ("card: a state gets another state's color", E + "card.py",
     'ax.broken_barh(segs, (ypos[n] - height / 2, height), facecolors=palette.STATE_COLOR[st],',
     'ax.broken_barh(segs, (ypos[n] - height / 2, height), facecolors=palette.STATE_COLOR["compute" if st == "idle" else st],', "venv", [RP]),
    ("card: time in flight is the sum of the frames, not their union", E + "card.py",
     't = timeline.length(timeline.union([(f[0], f[1]) for f in fr]))', 't = sum(f[1] - f[0] for f in fr)', "venv", [RP]),
    ("card: with --out it still writes into the run folder", E + "card.py",
     "    out = Path(out_dir) if out_dir else Path(run_dir)\n    out.mkdir", "    out = Path(run_dir)\n    out.mkdir", "venv", [RP]),
    # ---- the link probe
    ("probe: runs when nobody asked", E + "hybrid.py",
     "        if self.link_probe_mib is not None:        # before any weight or data frame; one link at a time",
     "        if True:        # before any weight or data frame; one link at a time", "torch", [ME, "-k", "link_probe"]),
    ("probe: the round that only waits is counted", E + "probe.py",
     "        if i:\n            rtts.append(now_ns() - t0)", "        if True:\n            rtts.append(now_ns() - t0)", "torch", [ME, "-k", "probe"]),
    ("probe: links between two other ranks are skipped", E + "probe.py",
     "            if gid > a.gid:\n                out.append", "            if gid > a.gid and a.gid == 0:\n                out.append", "torch", [ME, "-k", "link"]),
    ("probe: the control link hides the data link", E + "probe.py",
     "order = {CH_GROUP: 0, CH_PIPE: 0, CH_CTL: 1}", "order = {CH_GROUP: 1, CH_PIPE: 1, CH_CTL: 0}", "venv", [RP]),
    ("probe: a probe frame counts as a data frame", E + "transport.py",
     'KIND_PROBE: "probe"}', 'KIND_PROBE: "hidden"}', "torch", [ME, "-k", "probe"]),
    ("probe: a rank accepts any size", E + "probe.py",
     "                if not 0 < aux1 <= MAX_MIB:", "                if False:", "torch", [ME, "-k", "refuses"]),
    # ---- cold cache, workload
    ("cold cache: the whole cold cache root is removed", E + "operate.py",
     '        d = shell_path(f"{COLD_ROOT}/{self.tag}")', "        d = shell_path(COLD_ROOT)", "torch", [ME, "-k", "cold_cache"]),
    ("cold cache: the ranks keep the usual cache", E + "operate.py",
     '        self.rank_cache_dir = f"{COLD_ROOT}/{self.tag}" if cold_cache else cache_dir', "        self.rank_cache_dir = cache_dir", "torch", [ME, "-k", "cold_cache"]),
    ("cold cache: a warm run removes a folder too", E + "operate.py",
     "        if not self.cold_cache or not valid_tag(self.tag):", "        if not valid_tag(self.tag):", "torch", [ME, "-k", "cold_cache"]),
    ("cold cache: allowed without shipped weights", E + "hybrid_run.py",
     "    if a.cold_cache and (a.cache_dir or not a.ship_weights):", "    if a.cold_cache and a.cache_dir:", "torch", [ME, "-k", "flag_mixes"]),
    ("workload: two prompts may share an id", E + "runconfig.py",
     ' or q["id"] in seen:', ":", "venv", [RP]),
    ("workload: named by the hash of its name, not of its bytes", E + "runconfig.py",
     '"sha256": hashlib.sha256(raw).hexdigest(), "name": w.get("name"), "prompts": out,', '"sha256": hashlib.sha256(str(w.get("name")).encode()).hexdigest(), "name": w.get("name"), "prompts": out,',
     "venv", [RP]),
    # ---- fixes after the fresh review (2026-12-02)
    ("grouping guard: the dtypes are not in the key", E + "runconfig.py",
     'cfg.get("cache"), (dt.get("activation"), dt.get("reduce")))', 'cfg.get("cache"), None)', "venv", [RP]),
    ("grouping guard: the TP shares are not in the key", E + "runconfig.py",
     'tup(s.get("heads")), tup(s.get("mlp_rows")))', 'None, None)', "venv", [RP]),
    ("config: a stored block wins over the record", E + "runconfig.py",
     'if not rec.get("planned") and isinstance(rec.get("config"), dict)', 'if isinstance(rec.get("config"), dict)', "venv", [RP]),
    ("config: the flag alone makes a run cold", E + "runconfig.py",
     'cache = "cold" if full or not rec.get("shipping") else "cold asked, not all sent"', 'cache = "cold"', "venv", [RP]),
    ("phases: setup ends at the first request, warm-up left out", E + "timeline.py",
     'win[0] if win else min(first)', 'min(first) if first else win[0]', "venv", [RP]),
    ("phases: the info of a span replaces its rank and host", E + "timeline.py",
     '            spans.append({**ph["info"], "name": ph["name"], "rank": m["rank"], "host": m["host"], "start_ns": ph["t0"], "end_ns": ph["t1"],\n                          "ms": (ph["t1"] - ph["t0"]) / 1e6})',
     '            spans.append({"name": ph["name"], "rank": m["rank"], "host": m["host"], "start_ns": ph["t0"], "end_ns": ph["t1"],\n                          "ms": (ph["t1"] - ph["t0"]) / 1e6, **ph["info"]})',
     "venv", [RP]),
    ("phases: the ship span does not name its target", E + "hybrid.py",
     'rec.phase("ship", st["t0_mono_ns"], st["t1_mono_ns"], to=name,', 'rec.phase("ship", st["t0_mono_ns"], st["t1_mono_ns"], rank=name,', "torch", [ME, "-k", "ship_spans"]),
    ("report: engine code that differs between runs is not noted", E + "report.py",
     "    if len(code) > 1:", "    if len(code) > 99:", "venv", [RP]),
    ("report: a link that could not be matched is not noted", E + "report.py",
     '        if part.get("unmatched_links"):', '        if part.get("no_such_key"):', "venv", [RP]),
    ("workload: a file that is not an object gets past the check", E + "runconfig.py",
     'if not isinstance(w, dict) or w.get("schema") != WORKLOAD_SCHEMA:', 'if w.get("schema") != WORKLOAD_SCHEMA:', "venv", [RP]),
    # ---- dashboard
    ("dashboard: the comparison takes one run", "nocturne/dashboard/server.py",
     "not 2 <= len(set(ids)) <= MAX_COMPARE", "not 1 <= len(set(ids)) <= MAX_COMPARE", "venv", [DB]),
    ("dashboard: one run ticked twice counts as two", "nocturne/dashboard/server.py",
     "not 2 <= len(set(ids)) <= MAX_COMPARE", "not 2 <= len(ids) <= MAX_COMPARE", "venv", [DB]),
    ("dashboard: the comparison id is not checked", "nocturne/dashboard/server.py",
     "return f if COMPARE_ID.match(cid) and name in COMPARE_FILES and f.is_file() else None", "return f if name in COMPARE_FILES and f.is_file() else None", "venv", [DB]),
    ("dashboard: any file of the comparison folder is served", "nocturne/dashboard/server.py",
     "return f if COMPARE_ID.match(cid) and name in COMPARE_FILES and f.is_file() else None", "return f if COMPARE_ID.match(cid) and f.is_file() else None", "venv", [DB]),
    ("dashboard: the baseline is the newest run's config", "nocturne/dashboard/server.py",
     "        rows.sort()\n        groups", "        rows.sort(reverse=True)\n        groups", "venv", [DB]),
]


def first_failure(out: str) -> str | None:
    for line in out.splitlines():
        if line.startswith(("FAILED ", "ERROR ")):
            return line.split(" - ")[0].split(" ", 1)[1]
    return None


def make_copy(dst: Path) -> None:
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "results", "*.gguf")
    for name in ("nocturne", "tests", "scripts"):
        shutil.copytree(REPO / name, dst / name, ignore=skip)
    (dst / "experiments/session11_measure").mkdir(parents=True)
    shutil.copy(REPO / "experiments/session11_measure/workload_w1.json", dst / "experiments/session11_measure/workload_w1.json")
    shutil.copy(REPO / "pyproject.toml", dst / "pyproject.toml")


def run_pytest(work: Path, py: str, args):
    return subprocess.run([PYS[py], "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "-o", "faulthandler_timeout=300", *args],
                          cwd=work, capture_output=True, text=True, timeout=900)


def main() -> int:
    out_path, only = sys.argv[1], sys.argv[2:]
    res = []
    with tempfile.TemporaryDirectory(prefix="nocturne_mut_") as tmp:
        work = Path(tmp)
        make_copy(work)
        todo = [x for x in MUTATIONS if not only or any(o in x[0] for o in only)]
        for py, args in sorted({(x[4], tuple(x[5])) for x in todo}):
            r = run_pytest(work, py, args)
            res.append({"baseline": [py, *args], "passed": r.returncode == 0, "first_failing_test": first_failure(r.stdout)})
            print(res[-1], flush=True)
            if r.returncode != 0:
                Path(out_path).write_text(json.dumps(res, indent=1))
                print("stopped: a selection fails without any mutation\n" + r.stdout[-1500:])
                return 2
        for name, file, old, new, py, args in todo:
            p = work / file
            src = p.read_text()
            if src.count(old) != 1:
                res.append({"mutation": name, "file": file, "result": f"NOT APPLIED: the text occurs {src.count(old)} times"})
                print(res[-1], flush=True)
                continue
            p.write_text(src.replace(old, new))
            try:
                r = run_pytest(work, py, args)
                fail = first_failure(r.stdout)
                res.append({"mutation": name, "file": file, "python": py, "caught": r.returncode != 0, "first_failing_test": fail,
                            "tail": None if fail else r.stdout[-400:]})
            except subprocess.TimeoutExpired:
                res.append({"mutation": name, "file": file, "python": py, "caught": True, "first_failing_test": "timeout after 900 s (a test hung)"})
            finally:
                p.write_text(src)
            print(res[-1], flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    muts = [r for r in res if "mutation" in r]
    missed = [r["mutation"] for r in muts if not r.get("caught")]
    print(f"{len(muts)} mutations, {len(muts) - len(missed)} caught, missed: {missed}")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
