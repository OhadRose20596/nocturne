"""Fit of the network constants of the cost model on the session 10 part 3 runs only (docs/PLANNER.md, "The fit").
Usage: python experiments/session12_planner/calibrate.py [--write]     (--write: nocturne/placement/fit.json and calibration.json)
Per run with the overlap options off: the measured compute of every rank (compute and host copy per decode step) and
the measured round trips go into the cost model; the constants alpha, delta_ms, hop_rtt and hop_fixed_ms are the least
squares solution for the relative error of the time per decode step. pair_step is the median, over the pair runs, of
the step time of a pair over the step time of the options-off run of the same placement. Session 11 is not read."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nocturne.placement.cost import Constants, HostProfile, Link, Shape, Stage, World, tau1_ms  # noqa: E402

RUNS = ROOT / "experiments" / "session10_cuda_pair" / "runs"
HIDDEN = {"1.5b": 1536, "7b": 3584}
WIFI_MB_S, LOOP_MB_S = 30.0, 1000.0         # not measured in session 10 (no link probe); a frame is 3 to 7 kB
NAMES = ("alpha", "delta_ms", "hop_rtt", "hop_fixed_ms")


def load(run_dir: Path) -> dict | None:
    try:
        r = json.loads((run_dir / "record.json").read_text())
    except (OSError, ValueError):
        return None
    t = r.get("timeline")
    if r.get("outcome") != "completed" or not isinstance(t, dict) or t.get("error") or not t.get("per_rank_ms_per_step"):
        return None
    return r


def rtt_ms(clock: dict, name: str) -> float:
    c = clock.get(name) or {}
    v = [m["rtt_median_ns"] for m in (c.get("start"), c.get("end")) if m and m.get("rtt_median_ns")]
    return statistics.mean(v) / 1e6 if v else 0.0


def world_of(r: dict) -> tuple:
    """(stages, World with unit constants, measured ms per decode step): every rank is a host of its own whose time
    per layer is its measured compute, so only the network terms are left to fit."""
    pr, planned, clock = r["timeline"]["per_rank_ms_per_step"], r["planned"], r.get("clock") or {}
    coord = planned[0]
    real = {p["name"]: p["host"] for p in planned}
    to_coord = {}
    for p in planned[1:]:
        to_coord.setdefault(p["host"], []).append(rtt_ms(clock, p["name"]))
    to_coord = {h: statistics.mean(v) for h, v in to_coord.items()}
    loop = to_coord.get(coord["host"], 0.2)

    def link(a: str, b: str) -> Link:
        ha, hb = real[a], real[b]
        if ha == hb:
            return Link(loop, LOOP_MB_S)
        other = [to_coord[h] for h in (ha, hb) if h != coord["host"]]
        return Link(max(other), WIFI_MB_S)

    profiles, by_stage = {}, {}
    for p in planned:
        by_stage.setdefault(p["stage"], []).append(p)
    stages = []
    for si in sorted(by_stage):
        ranks = by_stage[si]
        L = ranks[0]["layers"][1] - ranks[0]["layers"][0]
        n = len(ranks)
        for p in ranks:
            v = pr[p["name"]]
            profiles[p["name"]] = HostProfile(p["name"], (v["compute"] + v["host_copy"]) * n / L, 0.0)
        stages.append(Stage(tuple(p["name"] for p in ranks), tuple(ranks[0]["layers"]), tuple(1.0 / n for _ in ranks),
                            embed=si == 0, head=si == max(by_stage)))
    links = {(a, b): link(a, b) for a in real for b in real if a != b}
    hidden = next(v for k, v in HIDDEN.items() if k in str(r["model"]["key"]).lower())
    w = World(profiles, links, Shape(sum(s.n_layers for s in stages), hidden))
    return stages, w, pr[coord["name"]]["total_ms"]


def columns(stages: list, w: World) -> tuple:
    """The prediction is linear in the constants: (the part without them, one column per constant)."""
    def at(**kw):
        w.const = Constants(**{"alpha": 0.0, "delta_ms": 0.0, "hop_rtt": 0.0, "hop_fixed_ms": 0.0, **kw})
        return tau1_ms(stages, w)
    base = at()
    return base, [at(**{n: 1.0}) - base for n in NAMES]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows, steps = [], {}
    for d in sorted(RUNS.glob("OV*")):
        r = load(d)
        if not r:
            continue
        args = r["args"]
        first = r["planned"][0]["name"]
        steps[r["run_id"]] = (r["placement"]["sha256"], args, r["timeline"]["per_rank_ms_per_step"][first]["total_ms"])
        if (r.get("overlap") or {}).get("on") or args.get("async_send"):
            continue
        stages, w, measured = world_of(r)
        base, cols = columns(stages, w)
        hosts = sorted({p["host"] for p in r["planned"]})
        rows.append({"run": r["run_id"], "model": Path(str(r["model"]["key"])).name, "hosts": hosts,
                     "groups": [len(s.hosts) for s in stages], "measured_ms": measured, "base_ms": base, "cols": cols,
                     "wifi": len(hosts) > 1})
    A = np.array([[c / r["measured_ms"] for c in r["cols"]] for r in rows])
    y = np.array([(r["measured_ms"] - r["base_ms"]) / r["measured_ms"] for r in rows])
    # every run counts once, except that the runs over Wi-Fi (two) weigh as much as all the one host runs together
    n_wifi = sum(r["wifi"] for r in rows)
    wt = np.array([(len(rows) - n_wifi) / n_wifi if r["wifi"] else 1.0 for r in rows]) ** 0.5
    x, *_ = np.linalg.lstsq(A * wt[:, None], y * wt, rcond=None)
    x = np.maximum(x, 0.0)
    fit = dict(zip(NAMES, (float(v) for v in x)))
    for r in rows:
        r["predicted_ms"] = r["base_ms"] + float(np.dot(r["cols"], x))
        r["error_pct"] = (r["predicted_ms"] - r["measured_ms"]) / r["measured_ms"] * 100
    pairs = []
    for run, (sha, args, step) in steps.items():
        if args.get("tp_interleave") == 2 and args.get("slots") == 2 and not args.get("async_send") and not args.get("prefill_chunk"):
            off = [s for _, (sh, ar, s) in steps.items() if sh == sha and ar.get("slots") == 1 and not ar.get("async_send")
                   and not ar.get("prefill_chunk")]
            if off:
                pairs.append({"run": run, "pair_ms": step, "off_ms": statistics.mean(off), "ratio": step / statistics.mean(off)})
    fit["pair_step"] = statistics.median(p["ratio"] for p in pairs)
    err = [abs(r["error_pct"]) for r in rows]
    out = {"constants": fit, "source": "experiments/session10_cuda_pair/runs/OV* (session 10 part 3), overlap options off",
           "date": time.strftime("%Y-%m-%d"), "runs": len(rows), "runs_over_wifi": n_wifi, "pair_runs": len(pairs),
           "median_abs_error_pct": statistics.median(err), "max_abs_error_pct": max(err),
           "assumed": {"wifi_mb_per_s": WIFI_MB_S, "loopback_mb_per_s": LOOP_MB_S, "rtt": "median of the clock rounds, start and end of the run"}}
    print(json.dumps(out, indent=1))
    print("| run | model | hosts | groups | measured ms | predicted ms | error % |\n|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['run']} | {r['model']} | {', '.join(r['hosts'])} | {r['groups']} | {r['measured_ms']:.1f} | {r['predicted_ms']:.1f} | {r['error_pct']:+.1f} |")
    for p in pairs:
        print(f"pair {p['run']}: {p['pair_ms']:.1f} ms over {p['off_ms']:.1f} ms = {p['ratio']:.2f}")
    if a.write:
        (ROOT / "nocturne" / "placement" / "fit.json").write_text(json.dumps(out, indent=1) + "\n")
        (Path(__file__).parent / "calibration.json").write_text(json.dumps({**out, "rows": rows, "pairs": pairs}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
