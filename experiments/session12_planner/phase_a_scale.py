"""Phase A of session 12 part 2: how much slower a rank computes in a real run than its host's profile says, per host.
Usage: phase_a_scale.py [--write]   ; reads the pipeline calibration runs (CAL_p3_off, CAL_p6_off) and phase_a/profiles_*_median.json
A factor per host: the median, over its pipeline ranks, of measured compute and host copy per decode step over the profile's
time for that rank (layers, the fixed time per step, the head and the embedding where the rank holds them).
--write: phase_a/profiles_qwen2.5-7b-bf16_calibrated.json, the median profile with every compute time of a host times its factor."""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "qwen2.5-7b-bf16"
RUNS = ("CAL_p3_off", "CAL_p6_off")


def main() -> int:
    med = json.loads((HERE / "phase_a" / f"profiles_{MODEL}_median.json").read_text())
    ratios: dict = {}
    rows = []
    for name in RUNS:
        r = json.loads((HERE / "runs" / name / "record.json").read_text())
        pr = r["timeline"]["per_rank_ms_per_step"]
        for p in r["planned"]:
            prof = med["hosts"][p["host"]]
            L = p["layers"][1] - p["layers"][0]
            want = L * prof["kinds"][0]["decode_ms"] + prof["step_ms"]
            want += prof["head_ms"] if p.get("head_rows") is not None else 0.0
            want += prof["embed_ms"] if p.get("embed_rows") is not None else 0.0
            got = pr[p["name"]]["compute"] + pr[p["name"]]["host_copy"]
            ratios.setdefault(p["host"], []).append(got / want)
            rows.append({"run": name, "rank": p["name"], "host": p["host"], "layers": L, "head": p.get("head_rows") is not None,
                         "profile_ms": want, "measured_ms": got, "ratio": got / want})
    factor = {h: statistics.median(v) for h, v in sorted(ratios.items())}
    for x in rows:
        print(f"{x['run']} {x['rank']} {x['host']} {x['layers']} layers{' + head' if x['head'] else ''}: profile {x['profile_ms']:.1f} ms, measured {x['measured_ms']:.1f} ms, ratio {x['ratio']:.2f}")
    print("factor per host:", {h: round(f, 3) for h, f in factor.items()}, "ranks per host:", {h: len(v) for h, v in ratios.items()})
    if "--write" in sys.argv:
        out = json.loads(json.dumps(med))
        out["source"] = (f"session 12 part 2 phase A: the median profile times a factor per host fitted on the pipeline calibration runs "
                         f"{', '.join(RUNS)} (phase_a_scale.py): {json.dumps({h: round(f, 3) for h, f in factor.items()})}")
        out["factor"] = factor
        out["rows"] = rows
        for h, p in out["hosts"].items():
            for f in ("step_ms", "head_ms", "embed_ms"):
                p[f] *= factor[h]
            for kind in p["kinds"]:
                kind["decode_ms"] *= factor[h]
                kind["prefill_ms"] *= factor[h]
        (HERE / "phase_a" / f"profiles_{MODEL}_calibrated.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
