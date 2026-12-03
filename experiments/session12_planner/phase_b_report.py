"""Session 12 part 2, phase B: measured against registered. Reads phase_b/configs.json and runs/<config>_r<n>/record.json.
Usage: phase_b_report.py [--write]   (prints the table and the gate; --write: phase_b/RESULT.md and phase_b/result.json)
B1: per case and K, no other layout that fits the case is faster than the choice with ranges that do not overlap.
B2: the median absolute error of the predicted workload rate over the configs that have a prediction is under 20 percent."""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = HERE / "phase_b"
# per case and K: the choice, and the other layouts that fit the budgets of the case (PREDICTIONS.md, "How I read it")
B1 = [("C1", 1, "C1_r1_k1", ["C1_r2_k1", "C1_r3_k1", "C1_p3_k1"]),
      ("C1", 3, "C1_r1_k3", ["C1_r2_k3", "C1_r3_k3"]),
      ("C2", 1, "C2_a_k1", ["C1_r1_k1", "C1_r2_k1", "C1_p3_k1"]),
      ("C2", 3, "C2_a_k3", ["C1_r1_k3", "C1_r2_k3"]),
      ("C3", 2, "C3_a_k2", [])]


def measured(cid: str) -> dict | None:
    vals, steps, comp = [], [], {}
    for d in sorted((HERE / "runs").glob(f"{cid}_r*")):
        p = d / "record.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        if r.get("outcome") != "completed":
            continue
        vals.append(r["throughput"]["tokens_per_s"])
        pr = (r.get("timeline") or {}).get("per_rank_ms_per_step") or {}
        if pr:
            steps.append(pr[r["planned"][0]["name"]]["total_ms"])
            per_host: dict = {}
            for q in r["planned"]:
                per_host[q["host"]] = per_host.get(q["host"], 0.0) + pr[q["name"]]["compute"] + pr[q["name"]]["host_copy"]
            for h, v in per_host.items():
                comp.setdefault(h, []).append(v)
    if not vals:
        return None
    return {"n": len(vals), "mean": statistics.mean(vals), "min": min(vals), "max": max(vals), "runs": vals,
            "step_ms": statistics.mean(steps) if steps else None, "compute_ms": {h: statistics.mean(v) for h, v in comp.items()}}


def main() -> int:
    cfgs = json.loads((B / "configs.json").read_text())
    tables = {}
    rows, m = [], {}
    for c in cfgs:
        got = measured(c["id"])
        m[c["id"]] = got
        row = {**c, "measured": got, "error_pct": None, "busy_ms": None}
        if got and c["predicted_tok_s"] is not None:
            row["error_pct"] = (c["predicted_tok_s"] - got["mean"]) / got["mean"] * 100
        case_dir = {"C1": f"C1_k{c['k']}", "C2": f"C2_k{c['k']}", "C3": "C3_k3", "C4": f"C4_k{c['k']}"}[c["case"]]
        if c["id"] == "C3_pp_k3":
            case_dir = "C2_k3"
        if case_dir not in tables and (B / case_dir / "plan_table.json").exists():
            tables[case_dir] = json.loads((B / case_dir / "plan_table.json").read_text())
        trow = next((r for r in tables.get(case_dir, {}).get("rows", []) if r["layout"] == c["layout"] and r["feasible"]), None)
        if trow:
            row["busy_ms"] = trow.get("busy_ms")
            row["tau1_ms"] = trow.get("tau1_ms")
        rows.append(row)
    f2 = lambda v: "" if v is None else (f"{v:.2f}" if v >= 1 else f"{v:.3f}")  # noqa: E731
    out = ["| config | layout | K | predicted tok/s | measured mean (min to max, n) | error % | compute ms per token, measured against planned U_h |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        g = r["measured"]
        meas = "not run" if not g else f"{f2(g['mean'])} ({f2(g['min'])} to {f2(g['max'])}, {g['n']})"
        err = "" if r["error_pct"] is None else f"{r['error_pct']:+.0f}"
        comp = ""
        if g and g["compute_ms"] and r["k"] == 1:
            busy = r["busy_ms"] or {}
            comp = ", ".join(f"{h} {v:.0f}" + (f" / {busy[h]:.0f}" if isinstance(busy, dict) and h in busy else "") for h, v in sorted(g["compute_ms"].items()))
        out.append(f"| {r['id']} | {r['layout'].replace(' | ', ' / ')} | {r['k']} | {f2(r['predicted_tok_s'])} | {meas} | {err} | {comp} |")
    errs = [abs(r["error_pct"]) for r in rows if r["error_pct"] is not None]
    gate = {"b2_configs": len(errs), "b2_median_abs_error_pct": statistics.median(errs) if errs else None, "b1": []}
    gate["b2"] = bool(errs) and gate["b2_median_abs_error_pct"] < 20
    for case, k, choice, others in B1:
        c = m.get(choice)
        faster = [o for o in others if c and m.get(o) and m[o]["min"] > c["max"]]
        not_run = [o for o in [choice] + others if not m.get(o)]
        gate["b1"].append({"case": case, "k": k, "choice": choice, "others": others, "clearly_faster": faster, "not_run": not_run,
                           "holds": bool(c) and not faster and not not_run})
    gate["b1_holds"] = all(x["holds"] for x in gate["b1"])
    text = "\n".join(out) + "\n\n" + "\n".join(
        f"- B1, {x['case']} at K = {x['k']}: {'holds' if x['holds'] else 'fails'}; the choice {x['choice']}"
        + (f", clearly faster: {', '.join(x['clearly_faster'])}" if x["clearly_faster"] else ", no other layout is clearly faster")
        + (f"; not run: {', '.join(x['not_run'])}" if x["not_run"] else "") for x in gate["b1"])
    text += f"\n- B2: median absolute error {gate['b2_median_abs_error_pct']:.1f} percent over {gate['b2_configs']} configs, limit 20: {'holds' if gate['b2'] else 'fails'}\n" if errs else "\n- B2: no config with a prediction has run\n"
    print(text)
    if "--write" in sys.argv:
        (B / "RESULT.md").write_text(text)
        (B / "result.json").write_text(json.dumps({"gate": gate, "rows": rows}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
