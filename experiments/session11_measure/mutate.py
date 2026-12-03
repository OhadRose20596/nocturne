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
IL = "tests/bench/test_idle_links.py"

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
     """        d = dev.setdefault(device_key(m["host"], m["device"]), {"host": m["host"], "device": m["device"], "ranks": [], "events": []})
        d["ranks"].append(m["rank"])
        for e in rk["events"]:""",
     """        d = dev.setdefault(device_key(m["host"], m["device"]) + m["rank"], {"host": m["host"], "device": m["device"], "ranks": [], "events": []})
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
     "        if diff:\n            why, src", "        if False:\n            why, src", "venv", [RP]),
    ("grouping guard: failed runs are averaged", E + "report.py",
     '        if data["outcome"] != "completed":', "        if False:", "venv", [RP]),
    ("grouping guard: interleaved stages are named a plain pipeline", E + "runconfig.py",
     'return "pp_interleaved" if len(runs) != len(set(runs)) else "pp"', 'return "pp"', "venv", [RP]),
    ("grouping guard: a cold cache is called warm", E + "runconfig.py",
     'cache = "cold" if full or not rec.get("shipping") else "cold asked, not all sent"', 'cache = "warm" if full or not rec.get("shipping") else "cold asked, not all sent"', "venv", [RP]),
    ("grouping guard: the dashboard puts all ticked runs in one config", E + "report.py",
     "groups.setdefault(runconfig.guard_key(cfg), [])", "groups.setdefault(0, [])", "venv", [RP, DB]),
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
     "    out = Path(out_dir)\n    out.mkdir", "    out = Path(run_dir)\n    out.mkdir", "venv", [RP]),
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
     "        d = shell_path(self.cold_dir)", "        d = shell_path(COLD_ROOT)", "torch", [ME, "-k", "cold_cache"]),
    ("cold cache: the ranks keep the usual cache", E + "operate.py",
     "        self.rank_cache_dir = self.cold_dir if cold_cache else cache_dir", "        self.rank_cache_dir = cache_dir", "torch", [ME, "-k", "cold_cache"]),
    ("cold cache: allowed without shipped weights", E + "hybrid_run.py",
     "    if a.cold_cache and (a.cache_dir or not a.ship_weights):", "    if a.cold_cache and a.cache_dir:", "torch", [ME, "-k", "flag_mixes"]),
    ("workload: two prompts may share an id", E + "runconfig.py",
     ' or q["id"] in seen:', ":", "venv", [RP]),
    ("workload: named by the hash of its name, not of its bytes", E + "runconfig.py",
     '"sha256": hashlib.sha256(raw).hexdigest(), "name": w.get("name"), "prompts": out,', '"sha256": hashlib.sha256(str(w.get("name")).encode()).hexdigest(), "name": w.get("name"), "prompts": out,',
     "venv", [RP]),
    # ---- fixes after the fresh review (2026-12-02)
    ("grouping guard: the dtypes are not in the key", E + "runconfig.py",
     'cfg.get("cache"), (dt.get("activation"), dt.get("reduce")),', 'cfg.get("cache"), None,', "venv", [RP]),
    ("grouping guard: the TP shares are not in the key", E + "runconfig.py",
     'tup(s.get("heads")),\n                    tup(s.get("mlp_rows")),', 'None,\n                    None,', "venv", [RP]),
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
     "        rows.sort()\n        left_out", "        rows.sort(reverse=True)\n        left_out", "venv", [DB]),
    # ---- fixes after the Codex review of part 1 (REVIEW_CODEX.md, 2026-12-02); the number is the finding
    ("codex 1: the workload id ignores the tokens asked", E + "runconfig.py",
     'q.get("prompt"), int(q["n"]), bool(q.get("ignore_eos"))] for q in prompts]', 'q.get("prompt"), 0, bool(q.get("ignore_eos"))] for q in prompts]', "venv", [RP]),
    ("codex 1: the workload id ignores the EOS policy", E + "runconfig.py",
     'q.get("prompt"), int(q["n"]), bool(q.get("ignore_eos"))] for q in prompts]', 'q.get("prompt"), int(q["n"]), False] for q in prompts]', "venv", [RP]),
    ("codex 1: the workload id ignores the order of the prompts", E + "runconfig.py",
     "    return hashlib.sha256(json.dumps(items, ensure_ascii=False", "    return hashlib.sha256(json.dumps(sorted(items, key=str), ensure_ascii=False", "venv", [RP]),
    ("codex 1: the job file of a run folder is not read", E + "runconfig.py",
     "    elif prompts:\n        out.update(id=workload_id(prompts)", "    elif False:\n        out.update(id=workload_id(prompts)", "venv", [RP, DB]),
    ("codex 1: the job file wins over the id the operator stored", E + "runconfig.py",
     '    if w.get("id"):\n        out.update(id=w["id"], source="record")\n    elif prompts:', '    if prompts:\n        out.update(id=workload_id(prompts), source="job file")\n    elif prompts:',
     "venv", [RP]),
    ("codex 2: the head rows and embedding rows are not in the key", E + "runconfig.py",
     'tup(s.get("head_rows")), tup(s.get("embed_rows")))', 'None, None)', "venv", [RP]),
    ("codex 11: the link probe and the warm-up are not in the key", E + "runconfig.py",
     '(cfg.get("probe_mib"), cfg.get("warmup") or 0))', 'None)', "venv", [RP]),
    ("codex 11: the size of the probe is not in the key", E + "runconfig.py",
     '(cfg.get("probe_mib"), cfg.get("warmup") or 0))', '(cfg.get("probe_mib") is not None, cfg.get("warmup") or 0))', "venv", [RP]),
    ("codex 17: cuda and cuda:0 are two devices", E + "runconfig.py",
     '    return "cuda:0" if device == "cuda" else device', "    return device", "venv", [RP]),
    ("codex 3: a folder named twice in one config counts twice", E + "report.py",
     "                    raise ReportError(f\"run folder {d} is in config {owner[key]} and in config {name}. A run belongs to one config.\")\n                continue",
     "                    raise ReportError(f\"run folder {d} is in config {owner[key]} and in config {name}. A run belongs to one config.\")", "venv", [RP]),
    ("codex 3: a folder may be in two configs", E + "report.py",
     "                if owner[key] != name:", "                if False:", "venv", [RP]),
    ("codex 3: a copied run folder counts as a repeat", E + "report.py",
     "        if same in seen:", "        if False:", "venv", [RP]),
    ("codex 3: folders are compared as written, not resolved", E + "report.py",
     "            key = str(Path(d).resolve())", "            key = str(d)", "venv", [RP]),
    ("codex 4: the handoff of a queued frame is recorded as its send", E + "hybrid.py",
     '                if rec:                 # the handoff is a copy; the frame\'s send is the thread\'s own span (tx_send)\n                    rec.lap("host_copy")',
     '                if rec:\n                    rec.lap("send", self.names.get(r), nb, CH_GROUP)', "torch", [ME, "-k", "helper_thread"]),
    ("codex 4: the span of a queued frame has no request", E + "hybrid.py",
     "        self.mark = (rec, rec.ctx(), peer, nbytes) if rec else None", "        self.mark = (rec, None, peer, nbytes) if rec else None", "torch", [ME, "-k", "helper_thread"]),
    ("codex 4: a queued frame leaves no span", E + "hybrid.py",
     "            if self.mark:\n                rec, ctx, peer, nbytes = self.mark", "            if False:\n                rec, ctx, peer, nbytes = self.mark", "torch", [ME, "-k", "helper_thread"]),
    ("codex 4: a frame thread marks the run as async send", E + "timeline.py",
     'ASYNC_MARK = "tx_wait"', 'ASYNC_MARK = "tx_send"', "venv", [RP]),
    ("codex 5: two invocations with one run id share the cold folder", E + "operate.py",
     'self.cold_dir = f"{COLD_ROOT}/{self.tag}.{os.urandom(4).hex()}" if cold_cache else None', 'self.cold_dir = f"{COLD_ROOT}/{self.tag}" if cold_cache else None',
     "torch", [ME, "-k", "cold_cache"]),
    ("codex 5: a folder outside the cold root may be removed", E + "operate.py",
     ' or self.cold_dir != f"{COLD_ROOT}/{name}":', ":", "torch", [ME, "-k", "cold_cache"]),
    ("codex 6: a wait ends when the scheduler takes the frame", E + "hybrid.py",
     '                    rec.lap_to("recv_wait", t_read, sp.name, nbytes, CH_CTL)', '                    rec.lap("recv_wait", sp.name, nbytes, CH_CTL)',
     "torch", [ME, "-k", "readers_stamp"]),
    ("codex 6: the reader stamps nothing", E + "hybrid.py",
     "                    self.q.put((sp, link.last_recv, frame, clock.now_ns() if self.stamp else 0))", "                    self.q.put((sp, link.last_recv, frame, 1 << 62))",
     "torch", [ME, "-k", "head_reader"]),
    ("codex 6: a frame read before the cursor is a wait from the cursor", E + "recorder.py",
     "        t0 = min(self.t, t1)\n", "        t0 = self.t\n", "torch", [ME, "-k", "lap_to"]),
    ("codex 6: the cursor moves back to the stamp", E + "recorder.py",
     "        self.t = max(self.t, t1)", "        self.t = t1", "torch", [ME, "-k", "lap_to"]),
    ("codex 7: the label says the peer computes", E + "palette.py",
     '"peer_wait": "wait, peer has not started to send"', '"peer_wait": "wait, peer still computing"', "venv", [RP]),
    ("codex 8: the share near the split is of the window", E + "timeline.py",
     '"near_split_share_of_wait": st["near_split"] / (ns["net_wait"] + ns["peer_wait"])', '"near_split_share_of_wait": st["near_split"] / total', "venv", [RP]),
    ("codex 9: warm-up frames are in the link statistics", E + "timeline.py",
     '        fr = [f for f in l["frames"] if f[3] not in warm]\n        links[k]', '        fr = l["frames"]\n        links[k]', "venv", [RP]),
    ("codex 10: the warm-up asks for no first logits (one at a time)", E + "coordinate.py",
     'rid=q["id"], first_logits=True) for q, i in zip(warm, ids)]', 'rid=q["id"]) for q, i in zip(warm, ids)]', "torch", [ME, "-k", "warmup_takes"]),
    ("codex 10: the warm-up asks for no first logits (scheduler)", E + "coordinate.py",
     '"rid": q["id"], "first_logits": True}\n', '"rid": q["id"]}\n', "torch", [ME, "-k", "warmup_takes"]),
    ("codex 10: a warm-up with fewer requests in flight is not named", E + "coordinate.py",
     '    if counted.get("max_in_flight", 0) > w.get("max_in_flight", 0):', "    if False:", "torch", [ME, "-k", "warmup_takes"]),
    ("codex 10: a warm-up is blamed for what the counted requests did not do either", E + "coordinate.py",
     '    if counted.get("max_in_flight", 0) > w.get("max_in_flight", 0):', '    if counted.get("max_in_flight", 0) >= w.get("max_in_flight", 0):', "torch", [ME, "-k", "warmup_takes"]),
    ("codex 10: a warm-up without a pair is not named", E + "coordinate.py",
     '    if counted.get("pair_steps") and not w.get("pair_steps"):', "    if False:", "torch", [ME, "-k", "warmup_takes"]),
    ("codex 10: a warm-up without a chunked prefill is not named", E + "coordinate.py",
     '    if counted_chunks > 1 and warmup.get("max_chunks", 1) <= 1:', "    if False:", "torch", [ME, "-k", "warmup_takes"]),
    ("review 2: the cold folder of another run may be removed", E + "operate.py",
     ' or not name.startswith(self.tag + ".")', "", "torch", [ME, "-k", "cold_cache"]),
    ("review 2: the head reader reads the clock without a recorder", E + "hybrid.py",
     "clock.now_ns() if self.stamp else 0))", "clock.now_ns()))", "torch", [ME, "-k", "head_reader"]),
    ("review 2: a rank that sends no probe result is not named", E + "probe.py",
     "                except TimeoutError as e:\n                    raise RuntimeError(f\"link probe: {a.name} sent no result", "                except KeyError as e:\n                    raise RuntimeError(f\"link probe: {a.name} sent no result", "torch", [ME, "-k", "no_probe_result"]),
    ("review 2: the scheduler asks the reader for no stamp", E + "hybrid.py",
     ", head_is_decode, stamp=bool(rec))", ", head_is_decode)", "torch", [ME, "-k", "readers_stamp"]),
    ("review 2: prefill per token is taken from request stamps without step spans", E + "report.py",
     '        if counted and data.get("has_timeline"):', "        if counted:", "venv", [RP]),
    ("review 2: the coordinator's own rank has no clock bound without timeline files", E + "card.py",
     "        out[name] = max(rtts) / 2 if rtts else (0 if ms else None)", "        out[name] = max(rtts) / 2 if rtts else None", "venv", [RP]),
    ("review 2: a run without an outcome is named None", E + "report.py",
     "({x['outcome'] or 'no outcome recorded'})", "({x['outcome']})", "venv", [RP]),
    ("codex 12: no decode step breaks the log line", E + "hybrid_run.py",
     "{'no decode step, so no' if b is None else format(b, '.0f')}", "{format(b, '.0f')}", "torch", [ME, "-k", "operator_lines"]),
    ("codex 13: the link bytes come from the matched frames", E + "card.py",
     "        nb = sum(s[1] for s in sent)", "        nb = sum(f[2] for f in fr)", "venv", [RP]),
    ("codex 13: the link frame count comes from the matched frames", E + "card.py",
     '"bytes": nb, "frames": len(sent),', '"bytes": nb, "frames": len(fr),', "venv", [RP]),
    ("codex 14: without timeline files the clock bound is dropped", E + "card.py",
     '        data["clocks"] = clock_table(rec, record_bounds(clocks))\n', "", "venv", [RP]),
    ("codex 14: without timeline files the inference window is dropped", E + "card.py",
     '        data["phases"] = ph if ph["inference"] else None\n', "", "venv", [RP]),
    ("codex 15: the reference prompts come from the built-in files", E + "hybrid_run.py",
     "    if meta is not None:\n        return {p[\"id\"]: meta[p[\"id\"]] for p in out}", "    if False:\n        return {p[\"id\"]: meta[p[\"id\"]] for p in out}",
     "torch", [ME, "-k", "operator_lines"]),
    ("codex 16: the probe leaves its time limit on the link", E + "probe.py",
     "            try:\n                l.sock.settimeout(t)\n            except OSError:\n                pass", "            pass", "torch", [ME, "-k", "silent_far"]),
    ("codex 16: a timeout of the probe is not named", E + "probe.py",
     "            return _active(link, mib)\n    except TimeoutError as e:", "            return _active(link, mib)\n    except KeyError as e:", "torch", [ME, "-k", "silent_far"]),
    ("codex 18: the time after the last token is not a phase", E + "timeline.py",
     '        out["post"] = {"start_ns": win[1], "end_ns": b, "ms": (b - win[1]) / 1e6}', "        pass", "venv", [RP]),
    ("codex 18: post ends at the last token", E + "timeline.py",
     '        b = max(td[0]["start_ns"] if td else max(after), win[1])', "        b = win[1]", "venv", [RP]),
    ("codex 18: a span after the last token is drawn as setup", E + "card.py",
     '("post" if late else "setup"))', '"setup")', "venv", [RP]),
    ("codex 19: the state chart counts every run", E + "report.py",
     '        n, of = states_n(c), len(c["runs"])', '        n = of = len(c["runs"])', "venv", [RP]),
    ("codex 20: the card command may be run with no place to write", E + "card.py",
     "    where = ap.add_mutually_exclusive_group(required=True)", "    where = ap.add_mutually_exclusive_group(required=False)", "venv", [RP]),
    ("codex 20: --in-place writes nowhere", E + "card.py",
     "    res = build(a.run_dir, a.run_dir if a.in_place else a.out)", "    res = build(a.run_dir, a.out or Path(a.run_dir) / 'x')", "venv", [RP]),
    ("codex 21: a failed run forms a config", E + "report.py",
     '        if rec.get("outcome") != "completed":\n            if left_out is not None:', '        if False:\n            if left_out is not None:', "venv", [RP, DB]),
    ("codex 21: the dashboard does not name the runs it left out", "nocturne/dashboard/server.py",
     "        groups = report.group_runs([d for _, _, d in rows], left_out)", "        groups = report.group_runs([d for _, _, d in rows])", "venv", [DB]),
    ("codex 21: only failed runs still build a page", "nocturne/dashboard/server.py",
     "        if not groups:\n            return 400", "        if False:\n            return 400", "venv", [DB]),
    ("recheck 1: the hash of the workload file is not used for an older record", E + "runconfig.py",
     '    elif w.get("sha256"):', "    elif False:", "venv", [RP]),
    ("recheck 1: older records with no established workload share one id", E + "runconfig.py",
     """id=f"not established:{rec.get('run_id')}:{rec.get('date')}", """, 'id="not established", ', "venv", [RP]),
    ("recheck 1: the refusal does not say that the workload of an older record is unknown", E + "report.py",
     "            if runconfig.WORKLOAD_UNKNOWN in src:", "            if False:", "venv", [RP]),
    ("recheck 2: the async mode of the record is not used", E + "timeline.py",
     "    return bool(async_send) or any(e[", "    return any(e[", "venv", [RP]),
    ("recheck 2: the card does not pass the async mode", E + "card.py",
     ', intervals=True, async_send=cfg["options"].get("async_send"))', ", intervals=True)", "venv", [RP]),
    ("recheck 2: the summary's partition does not get the async mode", E + "timeline.py",
     "partition(run, requests, clocks, flights, async_send=async_send)", "partition(run, requests, clocks, flights)", "venv", [RP]),
    ("recheck 2: the summary's overlap does not get the async mode", E + "timeline.py",
     "    over = overlap(run, requests, flights, async_send)", "    over = overlap(run, requests, flights)", "venv", [RP]),
    ("recheck 2: the timeline command does not read the mode from the record", E + "timeline.py",
     "a.req, a.from_step, a.steps, async_send=asyn)", "a.req, a.from_step, a.steps)", "venv", [RP]),
    ("recheck 3: the reference takes the scores of the first position", E + "hybrid_run.py",
     "            lg = o.logits[0, -1].float()", "            lg = o.logits[0, 0].float()", "torch", [ME, "-k", "transformers_reference"]),
    ("recheck 3: the reference drops the cache", E + "hybrid_run.py",
     "            past, x = o.past_key_values, torch.tensor([[got[-1]]], device=dev)", "            past, x = None, torch.tensor([[got[-1]]], device=dev)", "torch", [ME, "-k", "transformers_reference"]),
    ("recheck 5: the representative run is looked up by its id", E + "report.py",
     'if r["dir"] == c["representative_dir"])["data"]', 'if r["run_id"] == c["representative"])["data"]', "venv", [RP]),
    ("recheck 6: a config with no completed run stops the report", E + "report.py",
     "            left_out += [dict(x, config=name) for x in e.left_out]", "            raise", "venv", [RP]),
    ("recheck 6: a baseline with no completed run is dropped", E + "report.py",
     "            if name == baseline:\n                raise ReportError(f\"the baseline: {e}\") from e", "            if False:\n                raise ReportError(f\"the baseline: {e}\") from e", "venv", [RP]),
    ("recheck 6: the runs of a dropped config do not carry its name", E + "report.py",
     "[dict(x, config=name) for x in e.left_out]", "[dict(x) for x in e.left_out]", "venv", [RP]),
    ("review 3: the unknown workload of an older run is not said in the notes", E + "report.py",
     '    if any((r["config"].get("workload") or {}).get("source") == runconfig.WORKLOAD_UNKNOWN for r in runs):', "    if False:", "venv", [RP]),
    ("review 3: a dropped config is not named", E + "report.py",
     '    return (f"config {x[\'config\']}: " if x.get("config") else "") + ', "    return ", "venv", [RP]),
    ("review 3: a reused run id is not told apart in text", E + "report.py",
     "    twice = sum(r[\"run_id\"] == rep[\"run_id\"] for r in runs) > 1", "    twice = False", "venv", [RP]),
    ("review 3: the reference takes the last of equal scores", E + "hybrid_run.py",
     "got.append(int(torch.nonzero(lg == lg.max())[0, 0]))", "got.append(int(torch.nonzero(lg == lg.max())[-1, 0]))", "torch", [ME, "-k", "transformers_reference"]),
    ("1b item 2: compute per token is taken from the transfer time", E + "card.py",
     'comp = {d: r["window"]["ns"]["compute"] / 1e9 / tokens', 'comp = {d: r["window"]["ns"]["transfer"] / 1e9 / tokens', "venv", [RP]),
    ("1b item 2: device seconds per token count one device", E + "card.py",
     'dev_s = sum(r["window"]["window_ns"] for r in part["per_device"].values()) / 1e9 / tokens', 'dev_s = max(r["window"]["window_ns"] for r in part["per_device"].values()) / 1e9 / tokens', "venv", [RP]),
    ("1b item 2: the useful share is over one device", E + "card.py",
     '"useful_share": sum(comp.values()) / dev_s if dev_s else None', '"useful_share": sum(comp.values()) / (dev_s / len(comp)) if dev_s else None', "venv", [RP]),
    ("1b item 2: the record's token count is not used", E + "card.py",
     'tokens = (data.get("throughput") or {}).get("tokens") or sum(', 'tokens = sum(', "venv", [RP]),
    ("1b item 2: the efficiency is turned over", E + "report.py",
     'vals = [ref["mean"] / r["metrics"]["device_s_per_token"] for r in c["runs"]', 'vals = [r["metrics"]["device_s_per_token"] / ref["mean"] for r in c["runs"]', "venv", [RP]),
    ("1b item 2: the efficiency is given against any baseline", E + "report.py",
     'if base and base["config"].get("split") == "single" else None', "if base else None", "venv", [RP]),
    ("1b item 3: the limit leaves out 20 percent itself", E + "timeline.py",
     "    return s is None or s <= SPLIT_LIMIT", "    return s is None or s < SPLIT_LIMIT", "venv", [RP]),
    ("1b item 3: a config goes by the mean of its runs", E + "report.py",
     'return s is None or s["max"] <= timeline.SPLIT_LIMIT * 100', 'return s is None or s["mean"] <= timeline.SPLIT_LIMIT * 100', "venv", [RP]),
    ("1b item 3: the one wait segment leaves out the wait for a peer", E + "card.py",
     '("wait", sh["net_wait"] + sh["peer_wait"], palette.WAIT_COLOR', '("wait", sh["net_wait"], palette.WAIT_COLOR', "venv", [RP]),
    ("1b item 3: the bars keep a split that cannot be read", E + "card.py",
     '    if row.get("split_reliable", timeline.split_reliable(row)):\n        return [(st, sh[st]', '    if True:\n        return [(st, sh[st]', "venv", [RP]),
    ("1b item 3: every row of a device carries the split column", E + "report.py",
     '    if what not in (("net_wait", "peer_wait") if p[0] == "state" else ("communication", "idle")):', "    if False:", "venv", [RP]),
    ("1b item 3: the group range starts at the group, not at its part without the waits", E + "report.py",
     '    low = m("transfer") if g == "communication" else m("idle")', '    low = c["metrics"][key]["mean"]', "venv", [RP]),
    ("1b item 3: the totals call a wait that cannot be told apart a split", E + "card.py",
     '    if row.get("split_reliable", timeline.split_reliable(row)):\n        return first, f"wait: ', '    if True:\n        return first, f"wait: ', "venv", [RP]),
    ("1b item 4: the rank rows follow the order of the spans", E + "card.py",
     "    for rank in sorted(by_rank, key=lambda r: (order.index(r) if r in order else len(order), r)):", "    for rank in by_rank:", "venv", [RP]),
    ("1b dashboard: every wait split is called reliable", "nocturne/dashboard/runs.py",
     'and timeline.split_reliable({"near_split_share_of_wait": share})', "and True", "venv", [DB]),
    ("1b dashboard: a wait with no clock bound check keeps its split", "nocturne/dashboard/runs.py",
     "        ok = (share is not None or not wait) and", "        ok = True and", "venv", [DB]),
    ("1b dashboard: an older record's near split time is not used", "nocturne/dashboard/runs.py",
     '        if share is None and wait and w.get("near_split_ns") is not None:', "        if False:", "venv", [DB]),
    ("1b dashboard: the bound is that of the device's own rank alone", "nocturne/dashboard/runs.py",
     '"bound_ms": timeline.pair_bound_ns(part, name) / 1e6 if', '"bound_ms": max((part.get("bounds_ns") or {}).get(r) or 0 for r in row["ranks"]) / 1e6 if', "venv", [DB]),
    ("1b dashboard: the two waits stay beside the one wait", "nocturne/dashboard/runs.py",
     '        ms = {k: v / 1e6 for k, v in ns.items() if ok or k not in ("net_wait", "peer_wait")}', "        ms = {k: v / 1e6 for k, v in ns.items()}", "venv", [DB]),
    ("1b dashboard: the one wait is not given to the page", "nocturne/dashboard/runs.py",
     '"ms": ms if ok else dict(ms, wait=wait / 1e6),', '"ms": ms,', "venv", [DB]),
    ("1b dashboard: the page draws a state the server did not give as 0", "nocturne/dashboard/static/app.js",
     "st.key in d.ms ? d.ms[st.key] : null", "d.ms[st.key] || 0", "venv", [DB]),
    ("1b dashboard: the one wait has another name than in the card", "nocturne/dashboard/static/app.js",
     'label: "Wait (network or peer, not separable at this clock bound)"', 'label: "Wait"', "venv", [DB]),
    # ---- idle links (the fix after part 2)
    ("idle links: a link does not ask for keepalive", E + "transport.py",
     "        self.keepalive = keepalive(sock)\n", "        self.keepalive = None\n", "torch", [IL]),
    ("idle links: keepalive is set to off", E + "transport.py",
     "sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)", "sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 0)", "torch", [IL]),
    ("idle links: the first probe comes after the idle limit", E + "transport.py",
     "KEEPALIVE_IDLE_S, KEEPALIVE_INTVL_S, KEEPALIVE_CNT = 30, 10, 6", "KEEPALIVE_IDLE_S, KEEPALIVE_INTVL_S, KEEPALIVE_CNT = 600, 10, 6", "torch", [IL]),
    ("idle links: a dead peer is found after ten minutes", E + "transport.py",
     "KEEPALIVE_IDLE_S, KEEPALIVE_INTVL_S, KEEPALIVE_CNT = 30, 10, 6", "KEEPALIVE_IDLE_S, KEEPALIVE_INTVL_S, KEEPALIVE_CNT = 30, 10, 60", "torch", [IL]),
    ("idle links: the idle time is left at the system value", E + "transport.py",
     "        for _, opt, v in opts:\n", "        for _, opt, v in opts[1:]:\n", "torch", [IL]),
    ("idle links: a socket that refuses the option ends the run", E + "transport.py",
     "    except OSError:\n        return None\n\n\ndef _tune", "    except OSError:\n        raise\n\n\ndef _tune", "torch", [IL]),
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
