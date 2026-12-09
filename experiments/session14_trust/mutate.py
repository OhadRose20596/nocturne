"""Mutation check (session 14, part 1): break the stale rules and the critical compute function on purpose, one change at a time.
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
RULES = ["tests/placement/test_registry_rules.py", "tests/tracker/test_registry.py"]
CRIT = ["tests/bench/test_session14_measure.py"]

# name, file, old, new, pytest args
MUTATIONS = [
    ("stale: a record with no compute code hash is fresh", F, "        if not have:\n", "        if False:\n", RULES),
    ("stale: another compute code hash is fresh", F, "        elif have != compute_sha256:\n", "        elif False:\n", RULES),
    ("stale: a torch change is not seen", F, 'str(inv["torch"]) != str(rec["torch"]):', 'False:', RULES),
    ("stale: a change of the device kind is not seen", F, '_kind(inv["device"]) != _kind(rec["device"]):', 'False:', RULES),
    ("stale: another device index is a device change", F, '    return str(device or "").split(":")[0]\n', '    return str(device or "")\n', RULES),
    ("stale: a change of the hardware id is not seen", F, 'str(inv["hardware"]) != str(rec["hardware"]):', 'False:', RULES),
    ("stale: a profile lives 300 days", F, "MAX_AGE_S = 30 * 86400", "MAX_AGE_S = 300 * 86400", RULES),
    ("stale: a profile with no time is fresh", F, "    if t is None or now - t > max_age_s:\n        out.append(",
     "    if t is not None and now - t > max_age_s:\n        out.append(", RULES),
    ("stale: a link lives 60 hours", F, "LINK_MAX_AGE_S = 6 * 3600", "LINK_MAX_AGE_S = 60 * 3600", RULES),
    ("stale: a link with no time is fresh", F, '] if t is None or now - t > max_age_s else []', '] if t is not None and now - t > max_age_s else []', RULES),
    ("stale: the time of the row wins over the time of the measurement", F,
     't = rec.get("time") if isinstance(rec.get("time"), (int, float)) else rec.get("_t")', 't = rec.get("_t") if isinstance(rec.get("_t"), (int, float)) else rec.get("time")', RULES),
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
    ("critical: the stages of a pipeline are not added", T, "                total += c\n                per_stage[st]", "                total = max(total, c)\n                per_stage[st]", CRIT),
    ("critical: a warm-up request is on the path", T, '            if e["step"] >= 0 and e["req"] not in warm:\n                steps.setdefault(e["req"], {}).setdefault(m["rank"], {})',
     '            if e["step"] >= 0:\n                steps.setdefault(e["req"], {}).setdefault(m["rank"], {})', CRIT),
    ("critical: a span outside a step is on the path", T, '            if e["step"] >= 0 and e["req"] not in warm:\n                steps.setdefault(e["req"], {}).setdefault(m["rank"], {})',
     '            if e["req"] not in warm:\n                steps.setdefault(e["req"], {}).setdefault(m["rank"], {})', CRIT),
    ("critical: the run value is the plain sum over requests in flight", T, "    crit = total / flight\n", "    crit = total\n", CRIT),
    ("critical: a prefill step is counted as a decode step", T, '            row["decode_ns" if tokens == 1 else "prefill_ns"] += total',
     '            row["prefill_ns" if tokens == 1 else "decode_ns"] += total', CRIT),
    ("critical: per token divides by every step", T, '"critical_compute_s_per_token": s(dec / dec_steps) if dec_steps else None',
     '"critical_compute_s_per_token": s(dec / n_steps) if dec_steps else None', CRIT),
    ("critical: the share of the window is the share of the request time", T, '"share_of_window": crit / window if window else None',
     '"share_of_window": crit / req_time if window else None', CRIT),
    ("critical: a request longer than its own time is not reported", T, 'if r["time_ns"] and r["critical_ns"] > r["time_ns"]]', 'if False]', CRIT),
    ("critical: who held the path is the first rank", T, "    held = dict.fromkeys(per_rank, 0.0)\n    for j in range(len(next(iter(per_rank.values())))):\n        rank = max(per_rank, key=lambda r: per_rank[r][j])\n        held[rank] += per_rank[rank][j]",
     "    held = dict.fromkeys(per_rank, 0.0)\n    for j in range(len(next(iter(per_rank.values())))):\n        rank = max(per_rank, key=lambda r: per_rank[r][j])\n        held[next(iter(per_rank))] += per_rank[rank][j]", CRIT),
    ("frames: bytes that differ are not counted", T, '            if x["bytes"] != y["bytes"]:\n                l["differ"] += 1', '            if False:\n                l["differ"] += 1', CRIT),
    ("frames: a send with no receive is not counted", T, '        l["unpaired"] += abs(len(sends) - len(waits))', '        l["unpaired"] += 0', CRIT),
    ("frames: a run with a difference is ok", T, 'ok=not tot["differ"] and not tot["unpaired"]', 'ok=True', CRIT),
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
        for args in (RULES, CRIT):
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
