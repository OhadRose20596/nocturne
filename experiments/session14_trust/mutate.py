"""Mutation check (session 14, part 1): break the stale and identity rules, the path rule, the critical compute function and the page data on purpose, one change at a time.
Usage: .venv/bin/python experiments/session14_trust/mutate.py <out.json> [name substring ...]
Works on a copy of nocturne/ and tests/ in a temporary folder, so the repository is never edited. The tests must pass on
the copy as it is, or the tool stops: a mutation counts as caught only by a test that passed before. Pure tests only."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = str(REPO / ".venv/bin/python")
F = "nocturne/registry/freshness.py"
T = "nocturne/engines/torch_tp/timeline.py"
P = "nocturne/placement/paths.py"
S = "nocturne/registry/store.py"
E = "nocturne/registry/enroll.py"
M = "nocturne/registry/__main__.py"
V = "nocturne/dashboard/regview.py"
A = "nocturne/tracker/app.py"
RULES = ["tests/placement/test_registry_rules.py", "tests/tracker/test_registry.py"]
CRIT = ["tests/bench/test_session14_measure.py"]
PAGES = ["tests/bench/test_session14_pages.py"]
JOIN = ["tests/dashboard/test_dashboard.py", "tests/tracker/test_tracker.py", "-k", "background_does_next or join_is_cold or joins_runs_no_benchmark"]
FAILED_OLD = '            p = next((p for p in PATHS if p in v and not v[p].get("failed")), None)'
FAILED_NEW = '            p = next((p for p in PATHS if p in v), None)'
PHASE_OLD = '    return e["tokens"] == 1 and not e.get("prefill")'
PHASE_NEW = '    return e["tokens"] == 1'

# name, file, old, new, pytest args
MUTATIONS = [
    ("join: the join of a LAN host runs the device summary", E, '    out = {"host": name, "how": "shell", "inventory_s": clock() - t0, "memory": None, "probe_error": None}\n',
     '    out = {"host": name, "how": "shell", "inventory_s": clock() - t0, "memory": None, "probe_error": None}\n'
     '    run(peer, "nocturne.engines.torch_tp.profile", ["summary", "--device", "cpu"], "SUMMARY_JSON ", 900.0)\n', RULES),
    ("join: a memory probe that fails ends the join", E, "    except Exception as e:      # noqa: BLE001 - the memory is a note of the join, not a condition\n",
     "    except ZeroDivisionError as e:\n", RULES),
    ("join: the join of an agent host orders the fixed test", E, '        got = tr.run(name, "host_probe", {"light": True}, timeout_s=timeout_s, ttl_s=timeout_s)\n',
     '        got = tr.run(name, "fixed_test", {"items": [], "summary": True}, timeout_s=timeout_s, ttl_s=timeout_s)\n', RULES),
    ("join: an agent host that never announced is joined", E, "    if name not in reg.hosts():\n", "    if False:\n", RULES),
    ("join: a host with no benchmark record is called fresh", M, '            worst = "cold"              # joined: the inventory and the links, no benchmark record\n',
     '            worst = "fresh"\n', RULES),
    ("join: the enroll command takes a benchmark budget", M, '    b = sub.add_parser("bench", help=', '    e.add_argument("--budget-s", type=float, default=None)\n    b = sub.add_parser("bench", conflict_handler="resolve", help=', RULES),
    ("join: the background benchmarks a host with stale or owed records", V, '        new = r is None or r["state"] == "missing" or r.get("inventory_age_s") is None\n',
     '        new = r is None or r["state"] in ("stale", "missing", "cold") or r.get("owed") or r.get("owed_summary") or r.get("inventory_age_s") is None\n', JOIN),
    ("join: the announce asks an agent for the fixed test", A, "        want, want_summary = st.wanted(host) if st.bench_at_join else ([], False)\n",
     "        want, want_summary = st.wanted(host)\n", JOIN),
    ("order: a stored type the summary lacks has no stand-in", E, "                r = types.get(t) or types.get(stand_in(t, types))\n", "                r = types.get(t)\n", RULES),
    ("order: a stand-in may come from the other family", E, "    same = [m for m in types if (m in PLAIN) == (t in PLAIN)]\n", "    same = list(types)\n", RULES),
    ("order: the stand-in is the farthest in bits", E, "    return min(same, key=lambda m: (abs(bits(m) - bits(t)), m)) if same else None\n", "    return max(same, key=lambda m: (abs(bits(m) - bits(t)), m)) if same else None\n", RULES),
    ("stale: a record with no compute code hash is fresh", F, "        if not have:\n", "        if False:\n", RULES),
    ("stale: another compute code hash is fresh", F, "        elif have != compute_sha256:\n", "        elif False:\n", RULES),
    ("stale: a torch change is not seen", F, 'str(inv["torch"]) != str(rec["torch"]):', 'False:', RULES),
    ("stale: a change of the device kind is not seen", F, 'if kinds and rec.get("device") and _kind(rec["device"]) not in kinds:', 'if False:', RULES),
    ("stale: another device index is a device change", F, '    return str(device or "").split(":")[0]\n', '    return str(device or "")\n', RULES),
    ("stale: a change of the hardware id is not seen", F, 'str(inv["hardware"]) != str(rec["hardware"]):', 'False:', RULES),
    ("stale: a profile lives 300 days", F, "MAX_AGE_S = 30 * 86400", "MAX_AGE_S = 300 * 86400", RULES),
    ("stale: a profile with no time is fresh", F, "    if t is None or now - t > max_age_s:\n        out.append(",
     "    if t is not None and now - t > max_age_s:\n        out.append(", RULES),
    ("stale: a link lives 60 hours", F, "LINK_MAX_AGE_S = 6 * 3600", "LINK_MAX_AGE_S = 60 * 3600", RULES),
    ("stale: a link with no time is fresh", F, '] if t is None or now - t > max_age_s else []', '] if t is not None and now - t > max_age_s else []', RULES),
    ("stale: the time of the row wins over the time of the measurement", F,
     "    if own is None:\n        return row\n", "    if row is not None:\n        return row\n", RULES),
    ("stale: a record with a broken rule is called fresh", F, '("stale" if reasons else "fresh")', '("fresh" if reasons else "stale")', RULES),
    ("stale: the age is never said", F, '    if seconds is None:\n        return "age unknown"', '    if True:\n        return "age unknown"', RULES),
    ("critical: an all-reduce does not close a segment", T, '        elif e["kind"] == "allreduce_wait" and not waiting:\n            out.append(acc)',
     '        elif False:\n            out.append(acc)', CRIT),
    ("critical: every wait of one all-reduce closes a segment", T, '        elif e["kind"] == "allreduce_wait" and not waiting:\n            out.append(acc)',
     '        elif e["kind"] == "allreduce_wait":\n            out.append(acc)', CRIT),
    ("critical: a segment takes its fastest rank", T, "        rank = max(per_rank, key=lambda r: per_rank[r][j])", "        rank = min(per_rank, key=lambda r: per_rank[r][j])", CRIT),
    ("critical: a segment takes the sum of its ranks", T, "        held[rank] += per_rank[rank][j]", "        held[rank] += sum(v[j] for v in per_rank.values())", CRIT),
    ("critical: a group that cannot be matched takes its fastest rank", T, "        rank = max(per_rank, key=lambda r: sum(per_rank[r]))",
     "        rank = min(per_rank, key=lambda r: sum(per_rank[r]))", CRIT),
    ("critical: a group that cannot be matched is called matched", T, "        return sum(per_rank[rank]), {rank: sum(per_rank[rank])}, False",
     "        return sum(per_rank[rank]), {rank: sum(per_rank[rank])}, True", CRIT),
    ("critical: the stages of a pipeline are not added", T, "                total += c\n                row[\"per_stage\"][st]", "                total = max(total, c)\n                row[\"per_stage\"][st]", CRIT),
    ("critical: a warm-up request is on the path", T, '            if e["step"] >= 0 and e["req"] not in warm:\n                steps.setdefault(e["req"], {}).setdefault(m["rank"], {})',
     '            if e["step"] >= 0:\n                steps.setdefault(e["req"], {}).setdefault(m["rank"], {})', CRIT),
    ("critical: a span outside a step is on the path", T, '            if e["step"] >= 0 and e["req"] not in warm:\n                steps.setdefault(e["req"], {}).setdefault(m["rank"], {})',
     '            if e["req"] not in warm:\n                steps.setdefault(e["req"], {}).setdefault(m["rank"], {})', CRIT),
    ("critical: the run value is the plain sum over requests in flight", T, "    crit = total / flight\n", "    crit = total\n", CRIT),
    ("critical: a prefill step is counted as a decode step", T, '            row["decode_ns" if decode else "prefill_ns"] += total',
     '            row["prefill_ns" if decode else "decode_ns"] += total', CRIT),
    ("critical: per token divides by every step", T, '"critical_compute_s_per_token": s(dec / dec_steps) if dec_steps else None',
     '"critical_compute_s_per_token": s(dec / n_steps) if dec_steps else None', CRIT),
    ("critical: the share of the window is the share of the request time", T, '"share_of_window": crit / window if window else None',
     '"share_of_window": crit / req_time if window else None', CRIT),
    ("critical: a request longer than its own time is not reported", T, 'if r["time_ns"] and r["critical_ns"] > r["time_ns"]]', 'if False]', CRIT),
    ("critical: who held the path is the first rank", T, "    held = dict.fromkeys(per_rank, 0.0)\n    for j in range(len(next(iter(per_rank.values())))):\n        rank = max(per_rank, key=lambda r: per_rank[r][j])\n        held[rank] += per_rank[rank][j]",
     "    held = dict.fromkeys(per_rank, 0.0)\n    for j in range(len(next(iter(per_rank.values())))):\n        rank = max(per_rank, key=lambda r: per_rank[r][j])\n        held[next(iter(per_rank))] += per_rank[rank][j]", CRIT),
    ("frames: bytes that differ are not counted", T, '            if x["bytes"] != y["bytes"]:\n                l["differ"] += 1', '            if False:\n                l["differ"] += 1', CRIT),
    ("frames: a send with no receive is not counted", T, '        l["unpaired"] += len(tail_s) + len(tail_r)', '        l["unpaired"] += 0', CRIT),
    ("frames: a run with a difference is ok", T, 'ok=not tot["differ"] and not tot["tags_differ"] and not tot["unpaired"] and not no_bytes', 'ok=True', CRIT),
    # the rules of the review of part 1 (REVIEW_CODEX.md)
    ("identity: a record of another device kind is read", F, '        elif _kind(rec["device"]) != _kind(device):\n', '        elif False:\n', RULES),
    ("identity: a record of another shape is read", F, '        elif rec["shape_key"] not in shape_keys:\n', '        elif False:\n', RULES),
    ("identity: a record of another machine is read", F, '    elif str(rec["host"]).lower() != str(inv["hostname"]).lower():\n', '    elif False:\n', RULES),
    ("identity: a record of another thread count is read", F, '        elif int(rec["torch_threads"]) != int(threads):\n', '        elif False:\n', RULES),
    ("identity: a record that names no device passes in silence", F, '            unknown.append("the device")', '            pass', RULES),
    ("identity: a record that names no machine passes in silence", F, '        unknown.append("the machine")', '        pass', RULES),
    ("stale: a cpu record on a gpu host is a device change", F, 'kinds = [_kind(k) for k in inv.get("device_kinds") or ([inv["device"]] if inv.get("device") else [])]',
     'kinds = [_kind(k) for k in ([inv["device"]] if inv.get("device") else [])]', RULES),
    ("time: a clock far ahead keeps a record fresh", F, "MAX_AHEAD_S = 300.0", "MAX_AHEAD_S = 3e9", RULES),
    ("time: a time that is not a number keeps a record fresh", F, '        out.append("the time of the record is not a number")\n', '        pass\n', RULES),
    ("time: an own time after the row time is believed", F, "    return own if row is None else min(own, row)", "    return own", RULES),
    ("paths: two hosts in two homes are priced on the LAN", P, '        if s == "lan" and lan_ok is not None and not lan_ok(a, b):\n            return False\n', '', RULES),
    ("paths: a path whose probe just failed is read", P, '        return s not in ((skip or {}).get((a, b)) or (skip or {}).get((b, a)) or ())', '        return True', RULES),
    ("paths: the record of a failed probe is a link", P, '        if s not in steps or rec is None or rec.get("failed"):', '        if s not in steps or rec is None:', RULES),
    ("paths: a pair takes the best path of each direction", P, '        p = next((s for s in LADDER if usable(key, s) and usable(f"{b} -> {a}", s)), None)', '        p = None', RULES),
    ("registry: a name is given to a second machine", S, '        if have and machine and str(have).lower() != str(machine).lower():', '        if False:', RULES),
    ("registry: the record of a failed probe is returned as a link", S, FAILED_OLD, FAILED_NEW, RULES),
    ("critical: a request with no time of its own stays in the sum", T, "    counted = timed or reqs                 # the same requests in the sum and in the number in flight",
     "    counted = reqs", CRIT),
    ("critical: a request with no time of its own is not named", T, '    untimed = [r["req"] for r in reqs if not r["time_ns"]]', '    untimed = []', CRIT),
    ("critical: a rank with no span for a request is not named", T, '"missing_ranks": sorted(everyone - set(ranks)), "held"', '"missing_ranks": [], "held"', CRIT),
    ("critical: a value longer than the window is not flagged", T, "    over_window = window is not None and crit > window * (1 + 1e-9)", "    over_window = False", CRIT),
    ("critical: a trace with a finding is called complete", T, '"incomplete": incomplete, "complete": not incomplete,', '"incomplete": incomplete, "complete": True,', CRIT),
    ("phase: a prefill step of one token is a decode step", T, PHASE_OLD, PHASE_NEW, CRIT),
    ("frames: two ends that name another request are equal", T, '            tags = x["req"] != y["req"] or x.get("slot", 0) != y.get("slot", 0)', '            tags = False', CRIT),
    ("frames: a wait with no byte count is ok", T, ' and not tot["unpaired"] and not no_bytes, links=links)', ' and not tot["unpaired"], links=links)', CRIT),
    ("clock: a wait with no clock relation is split", T, '                if off and (rk["meta"]["rank"] in off or e["peer"] in off):', '                if False:', PAGES),
    ("clock: a frame with no clock relation has a timed flight", T, "            if a in off or b in off:                 # a time of one end says nothing at the other: no flight",
     "            if False:", PAGES),
    ("flight: an end that was not recorded is called the start of the read", T, 'x["bytes"], x["req"], k, y["bytes"], 1 if at is None else 0])', 'x["bytes"], x["req"], k, y["bytes"], 0])', PAGES),
    ("lanes: endpoints are rounded to a tenth of a microsecond", T, "    ms = lambda v: round((min(max(v, w0), w1) - w0) / 1e6, 6)", "    ms = lambda v: round((min(max(v, w0), w1) - w0) / 1e6, 4)", PAGES),
    ("load: a file that leads outside the run folder is read", T, "        return Path(root).resolve() in Path(f).resolve().parents", "        return True", PAGES),
    ("load: a request that is not a whole number is read", T, "        if e.get(k) is not None and type(e[k]) is not int:", "        if False:", PAGES),
    ("seconds: the share comes first", T, '    return fmt_s(seconds) + (f" ({share * 100:.1f}%)" if share is not None else "")',
     '    return (f"{share * 100:.1f}% " if share is not None else "") + fmt_s(seconds)', CRIT),
]


def pytest(root: Path, args: list) -> tuple:
    r = subprocess.run([PY, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *args], cwd=root, capture_output=True, text=True, timeout=900)
    failed = [l.split(" ")[1] for l in r.stdout.splitlines() if l.startswith("FAILED ")]
    return r.returncode, failed, r.stdout[-600:]


def main() -> int:
    out_path, pick = Path(sys.argv[1]), sys.argv[2:]
    muts = [m for m in MUTATIONS if not pick or any(p in m[0] for p in pick)]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for d in ("nocturne", "tests"):
            shutil.copytree(REPO / d, root / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "results", "live"))
        for args in (RULES, CRIT, PAGES, JOIN):
            rc, failed, tail = pytest(root, args)
            if rc != 0:
                print(f"the tests do not pass on the copy as it is ({' '.join(args)}):\n{tail}")
                return 2
        rows = []
        for name, rel, old, new, args in muts:
            path = root / rel
            src = path.read_text()
            if src.count(old) != 1:
                print(f"{name}: the text to change occurs {src.count(old)} times in {rel}")
                return 2
            path.write_text(src.replace(old, new))
            try:
                rc, failed, tail = pytest(root, args)
            finally:
                path.write_text(src)
            rows.append({"mutation": name, "file": rel, "caught": rc != 0, "first_failure": failed[0] if failed else None})
            print(f"{'caught' if rc != 0 else 'SURVIVED':8}  {name}" + (f"  <- {failed[0].split('::')[-1]}" if failed else ""), flush=True)
    out_path.write_text(json.dumps({"mutations": len(rows), "caught": sum(r["caught"] for r in rows), "rows": rows}, indent=1))
    print(f"{sum(r['caught'] for r in rows)} of {len(rows)} caught; written {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
