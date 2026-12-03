"""Phase A of session 12 part 2: the median of the repeated profiles of every host, as a file for plan --auto --profiles.
Usage: phase_a_median.py <phase_a folder> <model key>   ; prints the spread per host and writes profiles_<model>_median.json"""
import glob
import json
import statistics as st
import sys
from pathlib import Path

FIELDS = ("step_ms", "head_ms", "embed_ms", "contention")


def main() -> int:
    folder, model = Path(sys.argv[1]), sys.argv[2]
    runs: dict = {}
    for f in sorted(glob.glob(str(folder / f"profile_{model}_*_r*.json"))):
        for h, p in json.loads(Path(f).read_text())["hosts"].items():
            runs.setdefault(h, []).append(p)
    out = {"source": f"session 12 part 2 phase A: median of {sorted({len(v) for v in runs.values()})} profiles per host ({folder.name}/profile_{model}_*)",
           "model": model, "hosts": {}, "spread_pct": {}}
    for h, ps in sorted(runs.items()):
        med = json.loads(json.dumps(ps[len(ps) // 2]))
        for f in FIELDS:
            med[f] = st.median(p[f] for p in ps)
        spread = 0.0
        for i, kind in enumerate(med["kinds"]):
            for f in ("decode_ms", "prefill_ms"):
                kind[f] = st.median(p["kinds"][i][f] for p in ps)
            dec = [p["kinds"][i]["decode_ms"] for p in ps]
            spread = max(spread, (max(dec) - min(dec)) / st.median(dec) * 100)
        med["median_of"] = len(ps)
        out["hosts"][h] = med
        out["spread_pct"][h] = round(spread, 1)
        print(h, "profiles", len(ps), "largest spread of decode per layer", round(spread, 1), "percent")
    (folder / f"profiles_{model}_median.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
