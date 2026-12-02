"""Session 11 part 2: the link probe of every run of a round against the round 1 run of the same config (02_EXPERIMENTS.md section 4).
Usage: .venv/bin/python experiments/session11_measure/probe_drift.py ROUND   (from the repository root; prints the links that differ by more than a factor of two)"""
import glob
import json
import sys
from pathlib import Path

R = Path("experiments/session11_measure/runs")


def probes(run: Path) -> dict:
    rec = json.loads((run / "record.json").read_text())
    out = {}
    for p in (rec.get("link_probe") or {}).get("links") or []:
        for way in ("out", "back"):
            if (p.get(way) or {}).get("mb_per_s"):
                out[f"{p['a_host']}:{p['a']} {way} {p['b_host']}:{p['b']} ({p['ch']})"] = p[way]["mb_per_s"]
    return out


def main(rnd: str) -> int:
    worst, flagged, n = 1.0, [], 0
    for d in sorted(glob.glob(str(R / f"*_r{rnd}"))):
        base = Path(d[: -len(rnd)] + "1")
        if not (Path(d) / "record.json").exists() or not (base / "record.json").exists() or Path(d).name.startswith(("A5", "TM", "PS", "L")):
            continue
        a, b = probes(base), probes(Path(d))
        for link in sorted(set(a) & set(b)):
            n += 1
            f = max(a[link] / b[link], b[link] / a[link])
            worst = max(worst, f)
            if f > 2:
                flagged.append(f"{Path(d).name} {link}: {a[link]:.1f} MB/s in round 1, {b[link]:.1f} in round {rnd}")
    print(f"round {rnd}: {n} link probes compared with round 1, largest factor {worst:.2f}, above 2: {len(flagged)}")
    for f in flagged:
        print(" ", f)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]) if len(sys.argv) == 2 else __doc__)
