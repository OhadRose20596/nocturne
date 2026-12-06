"""Session 13 part 2, phase B: measured against predicted for every config, the gates G1 to G3, and the per host compute.
Usage: p2_report.py   (from the repository root; reads phase_b/configs.json and runs/<config>_r<n>; writes phase_b/RESULT.md and phase_b/result.json)"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "experiments" / "session13_igpu_cpu"
B = S / "phase_b"


def runs_of(cid: str) -> list:
    out = []
    for d in sorted((S / "runs").glob(f"{cid}_r[0-9]*")):
        p = d / "record.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        if r.get("outcome") != "completed":
            out.append({"id": d.name, "outcome": r.get("outcome"), "error": str(r.get("error"))[:200]})
            continue
        pr = r["timeline"]["per_rank_ms_per_step"]
        host = {}
        for x in pr.values():
            host[x["host"]] = host.get(x["host"], 0.0) + x["compute"] + x["host_copy"]
        hp = (r.get("host_probe") or {}).get("surface") or {}
        val = r.get("validity") or {}
        corr = {k.split("/")[-1]: [v.get("identical"), v.get("of"), bool(v.get("criterion_met"))] for k, v in (r.get("correctness") or {}).items()}
        sh = (r.get("shipping") or {})
        out.append({"id": d.name, "outcome": "completed", "tok_s": r["throughput"]["tokens_per_s"], "wall_s": r["throughput"]["wall_s"],
                    "step_ms": st.mean(x["total_ms"] for x in pr.values()), "host_ms": host,
                    "surface_mhz": [(hp.get("start") or {}).get("state", {}).get("mhz"), (hp.get("end") or {}).get("state", {}).get("mhz")],
                    "surface_power": (hp.get("start") or {}).get("state", {}).get("power"), "throttled": hp.get("throttled_during_run"),
                    "valid": val.get("valid"), "reasons": val.get("reasons"), "correctness": corr,
                    "criterion": all(c[2] for c in corr.values()) if corr else None,
                    "ship_s": sh.get("ship_s"), "shipped_bytes": sum(x.get("shipped_bytes", 0) for x in (sh.get("ranks") or {}).values()),
                    "links": [[l["a_host"], l["b_host"], round(l["rtt_median_ns"] / 1e6, 2), round(l["out"]["mb_per_s"], 1), round(l["back"]["mb_per_s"], 1)]
                              for l in (r.get("link_probe") or {}).get("links", [])]})
    return out


def clearly_faster(a: dict, b: dict) -> bool:
    """a is clearly faster than b: the ranges of their repeats do not overlap."""
    return a["min"] > b["max"]


def main() -> int:
    configs = json.loads((B / "configs.json").read_text())
    res = {}
    for c in configs:
        rs = runs_of(c["id"])
        ok = [r for r in rs if r["outcome"] == "completed" and r["valid"] is not False and not r["throttled"]]
        v = [r["tok_s"] for r in ok]
        d = {"config": c, "runs": rs, "n": len(v)}
        if v:
            d.update(mean=st.mean(v), min=min(v), max=max(v), step_ms=st.mean(r["step_ms"] for r in ok),
                     host_ms={h: st.mean(r["host_ms"][h] for r in ok) for h in ok[0]["host_ms"]})
            if c.get("predicted_tok_s"):
                d["err_pct"] = (c["predicted_tok_s"] - d["mean"]) / d["mean"] * 100
            if c.get("predicted_raw_profile_tok_s"):
                d["err_raw_pct"] = (c["predicted_raw_profile_tok_s"] - d["mean"]) / d["mean"] * 100
        res[c["id"]] = d
    L = ["| config | layout | K | layers on the Surface | predicted, gated | measured mean (min to max) | the runs | error % | predicted, profiles as measured | error % | ms per decode step |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cid, d in res.items():
        c = d["config"]
        if not d["n"]:
            L.append(f"| `{cid}` | {c['layout'].replace('|', '/')} | {c['k']} | {c['surface_layers']} | {c['predicted_tok_s']:.2f} | not run | | | | | |")
            continue
        raw = c.get("predicted_raw_profile_tok_s")
        L.append(f"| `{cid}` | {c['layout'].replace('|', '/')} | {c['k']} | {c['surface_layers']} | {c['predicted_tok_s']:.2f} | {d['mean']:.2f} ({d['min']:.2f} to {d['max']:.2f}) | "
                 + ", ".join(f"{r['tok_s']:.2f}" for r in d["runs"] if r["outcome"] == "completed") + f" | {d.get('err_pct', 0):+.0f} | "
                 + (f"{raw:.2f} | {d.get('err_raw_pct', 0):+.0f}" if raw else " | ") + f" | {d['step_ms']:.0f} |")
    L += ["", "Compute per decode step and host, measured (compute plus host copy, mean of the runs) over planned U_h, ms:", "",
          "| config | K | m5 | air | gtx | surface |", "|---|---|---|---|---|---|"]
    for cid, d in res.items():
        if not d["n"]:
            continue
        c = d["config"]
        cell = lambda h: f"{d['host_ms'][h]:.0f} / {c['predicted']['busy_ms'][h]:.0f}" if h in d["host_ms"] and h in c["predicted"]["busy_ms"] else ""  # noqa: E731
        L.append(f"| `{cid}` | {c['k']} | {cell('m5')} | {cell('air')} | {cell('gtx')} | {cell('surface')} |")
    gates = {}
    for name, ids, planner in (("G1 in D1, K = 1", ["D1_n1_k1", "D1_c_k1", "D1_n3_k1"], "D1_c_k1"), ("G1 in D2, K = 1", ["D2_s0_k1", "D2_s1_k1", "D2_s2_k1", "D2_s3_k1"], "D2_s0_k1")):
        have = [i for i in ids if res.get(i, {}).get("n")]
        if planner not in have or len(have) < 2:
            gates[name] = {"state": "not decided: runs are missing", "have": have}
            continue
        best = max(have, key=lambda i: res[i]["mean"])
        nb, npl = res[best]["config"]["surface_layers"], res[planner]["config"]["surface_layers"]
        not_slower = not clearly_faster(res[best], res[planner])
        gates[name] = {"sweep": {i: [res[i]["config"]["surface_layers"], round(res[i]["mean"], 2), round(res[i]["min"], 2), round(res[i]["max"], 2), res[i]["n"]] for i in have},
                       "measured_best": best, "layers_best": nb, "layers_planner": npl, "within_2_layers": abs(nb - npl) <= 2,
                       "planner_not_clearly_slower": not_slower, "holds": abs(nb - npl) <= 2 or not_slower, "strict_holds": best == planner or not_slower}
    errs = {cid: abs(d["err_pct"]) for cid, d in res.items() if "err_pct" in d}
    errs_raw = {cid: abs(d["err_raw_pct"]) for cid, d in res.items() if "err_raw_pct" in d}
    with_s = [cid for cid in errs if res[cid]["config"]["surface_layers"] > 0]
    without = [cid for cid in errs if res[cid]["config"]["surface_layers"] == 0]
    med = lambda ids, e: (round(st.median(e[i] for i in ids if i in e), 1) if any(i in e for i in ids) else None)  # noqa: E731
    gates["G2"] = {"configs": len(errs), "median_abs_error_pct": med(list(errs), errs), "with_surface": med(with_s, errs), "without_surface": med(without, errs),
                   "raw_profiles": {"all": med(list(errs_raw), errs_raw), "with_surface": med(with_s, errs_raw), "without_surface": med(without, errs_raw)},
                   "holds": bool(errs) and st.median(errs.values()) < 25}
    a, b = res.get("D2_c_k3", {}), res.get("D2_four_k3", {})
    if a.get("n") and b.get("n"):
        gates["G3"] = {"choice": [round(a["mean"], 2), round(a["min"], 2), round(a["max"], 2)], "four_hosts": [round(b["mean"], 2), round(b["min"], 2), round(b["max"], 2)],
                       "holds": not clearly_faster(b, a), "choice_clearly_faster": clearly_faster(a, b)}
    else:
        gates["G3"] = {"state": "not decided: runs are missing"}
    L += ["", "Gates:", ""] + [f"- {k}: `{json.dumps(v)}`" for k, v in gates.items()]
    bad = [(r["id"], r.get("outcome"), r.get("valid"), r.get("throttled"), r.get("criterion"), r.get("reasons")) for d in res.values() for r in d["runs"]
           if r["outcome"] != "completed" or r.get("valid") is False or r.get("throttled") or r.get("criterion") is False]
    L += ["", "Runs that are not completed, not valid, throttled, or miss the token criterion: " + (json.dumps(bad) if bad else "none") + "."]
    mhz = [r["surface_mhz"] for d in res.values() for r in d["runs"] if r["outcome"] == "completed" and r.get("surface_mhz", [None])[0]]
    if mhz:
        L += ["", f"CPU of the Surface over {len(mhz)} runs, MHz at the start: {min(m[0] for m in mhz):.0f} to {max(m[0] for m in mhz):.0f}; at the end: "
              f"{min(m[1] for m in mhz):.0f} to {max(m[1] for m in mhz):.0f} (nominal 1800)."]
    (B / "RESULT.md").write_text("\n".join(L) + "\n")
    (B / "result.json").write_text(json.dumps({"configs": res, "gates": gates}, indent=1, default=str) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
