"""Part 2 fit of the network constants: session 10 part 3 plus the phase A calibration runs of session 12 (runs/CAL_*).
Usage: python experiments/session12_planner/calibrate2.py [--write]   (--write: nocturne/placement/fit.json and calibration_part2.json)
The method is calibrate.py's. New: the CAL runs use the round trip and rate of their own link probe, pair_step comes
from one matched pair (the same placement, prompts and revision, with and without --tp-interleave 2) as the time of
a pair step over the time of a single step, which is twice the ratio of the times per token, and tp_fixed_ms
is the mean over three TP groups on different hosts. Session 11 and the phase B runs are not read."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrate as c  # noqa: E402
from nocturne.placement.cost import HostProfile, Link, Shape, Stage, World  # noqa: E402

CAL = HERE / "runs"
OFF = ("CAL_p3_off", "CAL_p6_off", "CAL_h2_off", "CAL_t3_off")


def world_cal(r: dict) -> tuple:
    """calibrate.world_of with the links of the run's own probe: the round trip and the rate of each direction."""
    pr, planned = r["timeline"]["per_rank_ms_per_step"], r["planned"]
    real = {p["name"]: p["host"] for p in planned}
    probe = {}
    for e in r["link_probe"]["links"]:
        probe[(e["a_host"], e["b_host"])] = Link(e["rtt_median_ns"] / 1e6, e["out"]["mb_per_s"])
        probe[(e["b_host"], e["a_host"])] = Link(e["rtt_median_ns"] / 1e6, e["back"]["mb_per_s"])
    rtts = [v.rtt_ms for v in probe.values()]

    def link(a: str, b: str) -> Link:
        ha, hb = real[a], real[b]
        if ha == hb:
            return Link(0.2, c.LOOP_MB_S)
        return probe.get((ha, hb)) or Link(statistics.median(rtts), statistics.median(v.mb_per_s for v in probe.values()))

    profiles, by_stage, stages = {}, {}, []
    for p in planned:
        by_stage.setdefault(p["stage"], []).append(p)
    for si in sorted(by_stage):
        ranks = by_stage[si]
        L, n = ranks[0]["layers"][1] - ranks[0]["layers"][0], len(ranks)
        for p in ranks:
            v = pr[p["name"]]
            profiles[p["name"]] = HostProfile(p["name"], (v["compute"] + v["host_copy"]) * n / L, 0.0)
        stages.append(Stage(tuple(p["name"] for p in ranks), tuple(ranks[0]["layers"]), tuple(1.0 / n for _ in ranks),
                            embed=si == 0, head=si == max(by_stage)))
    links = {(a, b): link(a, b) for a in real for b in real if a != b}
    w = World(profiles, links, Shape(sum(s.n_layers for s in stages), 3584))
    return stages, w, pr[planned[0]["name"]]["total_ms"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    rows, loaded = [], []
    for d in sorted(c.RUNS.glob("OV*")):
        r = c.load(d)
        if not r:
            continue
        loaded.append(r)
        if (r.get("overlap") or {}).get("on") or r["args"].get("async_send"):
            continue
        stages, w, measured = c.world_of(r)
        base, cols = c.columns(stages, w)
        hosts = sorted({p["host"] for p in r["planned"]})
        rows.append({"run": r["run_id"], "set": "session 10 part 3", "hosts": hosts, "groups": [len(s.hosts) for s in stages],
                     "measured_ms": measured, "base_ms": base, "cols": cols, "wifi": len(hosts) > 1})
    cal = {}
    for name in OFF:
        r = c.load(CAL / name)
        if not r:
            raise SystemExit(f"{name} has no usable record")
        cal[name] = r
        loaded.append(r)
        stages, w, measured = world_cal(r)
        base, cols = c.columns(stages, w)
        rows.append({"run": name, "set": "session 12 phase A", "hosts": sorted({p["host"] for p in r["planned"]}),
                     "groups": [len(s.hosts) for s in stages], "measured_ms": measured, "base_ms": base, "cols": cols, "wifi": True})
    A = np.array([[col / r["measured_ms"] for col in r["cols"]] for r in rows])
    y = np.array([(r["measured_ms"] - r["base_ms"]) / r["measured_ms"] for r in rows])
    n_wifi = sum(r["wifi"] for r in rows)       # the runs over Wi-Fi together weigh as much as the one host runs together
    wt = np.array([(len(rows) - n_wifi) / n_wifi if r["wifi"] else 1.0 for r in rows]) ** 0.5
    x, *_ = np.linalg.lstsq(A * wt[:, None], y * wt, rcond=None)
    x = np.maximum(x, 0.0)
    fit = dict(zip(c.NAMES, (float(v) for v in x)))
    for r in rows:
        r["predicted_ms"] = r["base_ms"] + float(np.dot(r["cols"], x))
        r["error_pct"] = (r["predicted_ms"] - r["measured_ms"]) / r["measured_ms"] * 100
    step = lambda n: (lambda r: r["timeline"]["per_rank_ms_per_step"][r["planned"][0]["name"]]["total_ms"])(c.load(CAL / n))  # noqa: E731
    pair = {"pair_ms": step("CAL_t3_pair"), "slots2_ms": step("CAL_t3_s2"), "off_ms": step("CAL_t3_off")}
    pair["ratio"] = 2 * pair["pair_ms"] / pair["off_ms"]        # total_ms is per token; a pair step makes two tokens
    fit["pair_step"] = pair["ratio"]
    tp = c.tp_fixed(loaded)
    used = [t for t in tp if t["used"]]
    fit["tp_fixed_ms"] = statistics.mean(t["ms_per_allreduce"] for t in used)
    err = [abs(r["error_pct"]) for r in rows]
    werr = [abs(r["error_pct"]) for r in rows if r["wifi"]]
    out = {"constants": fit, "source": "experiments/session10_cuda_pair/runs/OV* (session 10 part 3) and experiments/session12_planner/runs/CAL_* (session 12 phase A), options off",
           "date": time.strftime("%Y-%m-%d"), "runs": len(rows), "runs_over_wifi": n_wifi, "pair_runs": 1,
           "median_abs_error_pct": statistics.median(err), "max_abs_error_pct": max(err), "median_abs_error_pct_wifi": statistics.median(werr),
           "assumed": {"wifi_mb_per_s": c.WIFI_MB_S, "loopback_mb_per_s": c.LOOP_MB_S, "rtt": "session 10: median of the clock rounds; CAL runs: the link probe of the run, rate per direction"}}
    print(json.dumps(out, indent=1))
    print("| run | set | hosts | groups | measured ms | predicted ms | error % |\n|---|---|---|---|---|---|---|")
    for r in rows:
        if r["wifi"]:
            print(f"| {r['run']} | {r['set']} | {', '.join(r['hosts'])} | {r['groups']} | {r['measured_ms']:.1f} | {r['predicted_ms']:.1f} | {r['error_pct']:+.1f} |")
    print(f"pair: {pair['pair_ms']:.1f} ms with pairs, {pair['slots2_ms']:.1f} ms with two slots and no pairs, {pair['off_ms']:.1f} ms with one slot; pair_step {pair['ratio']:.2f}")
    for t in used:
        print(f"tp_fixed {t['run']} {t['rank']} on {t['host']}: compute {t['compute_ms']:.1f} ms, share {t['share']:.2f} of {t['layer_ms']:.2f} ms per layer, {t['ms_per_allreduce']:.2f} ms per all-reduce")
    if a.write:
        (c.ROOT / "nocturne" / "placement" / "fit.json").write_text(json.dumps(out, indent=1) + "\n")
        (HERE / "calibration_part2.json").write_text(json.dumps({**out, "rows": rows, "pair": pair, "tp_fixed": tp}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
