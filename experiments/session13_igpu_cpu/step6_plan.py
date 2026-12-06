"""Session 13, step 6: what the partition planner does with the Surface next to the M5, the Air and gtx, from measured profiles (no run).
Usage: python step6_plan.py --out records/step6_plan.json   (from the repository root, on the operator)
Profiles: the cached ones of m5, air, gtx (session 12, 7B bf16 shape) and the M1 median of the Surface. Links: session 12, plus M4 for the Surface."""
import argparse
import json
import os
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nocturne.engines.torch_tp import autoplan  # noqa: E402

S = ROOT / "experiments" / "session13_igpu_cpu"
SHAPE = "qwen2_h3584_i18944_q28_bf16_a9c308e98a3d.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--surface-budget", type=float, default=2.13)
    a = ap.parse_args()
    hosts = {h: json.load(open(os.path.expanduser(f"~/.nocturne/profile/{h}/{SHAPE}"))) for h in ("m5", "air", "gtx")}
    rows = [json.loads(x) for x in open(S / "records" / "m1_surface.jsonl")]
    mine = sorted((r["profile"] for r in rows if r["model"] == "Qwen2.5-7B-Instruct" and r["compute_dtype"] == "bfloat16"),
                  key=lambda p: p["kinds"][0]["decode_ms"])
    hosts["surface"] = mine[len(mine) // 2]
    pf = S / "records" / "step6_profiles.json"
    pf.write_text(json.dumps({"source": "m5, air, gtx: cached profiles of session 12; surface: the median repeat of M1, bfloat16", "hosts": hosts}, indent=1))
    links = json.load(open(ROOT / "experiments" / "session12_planner" / "links_s11.json"))["links"]
    m4 = json.load(open(S / "records" / "m4_link_surface.json"))["rows"]
    for x, y in (("m5", "surface"), ("surface", "m5")):
        v = [r["links"][f"{x} -> {y}"] for r in m4 if "links" in r]
        med = {"rtt_ms": st.median(q["rtt_ms"] for q in v), "mb_per_s": st.median(q["mb_per_s"] for q in v)}
        links[f"{x} -> {y}"] = med
        for other in ("air", "gtx"):        # not measured: taken as equal to the link between the Surface and the M5
            links[f"{other if x == 'm5' else x} -> {y if x == 'm5' else other}"] = med
    lf = S / "records" / "step6_links.json"
    lf.write_text(json.dumps({"source": "session 12 links; surface and m5 from M4 (median of 6); surface to air and gtx assumed equal to surface to m5",
                              "links": links}, indent=1))
    out = {}
    cases = {"A default budgets": dict(budgets={"surface": a.surface_budget}),
             "B default budgets, larger groups allowed": dict(budgets={"surface": a.surface_budget}, allow_extra_hosts=True),
             "C budgets of session 12 (m5 7.0, gtx 6.5, air 6.0)": dict(budgets={"m5": 7.0, "gtx": 6.5, "air": 6.0, "surface": a.surface_budget}),
             "D the same, larger groups allowed": dict(budgets={"m5": 7.0, "gtx": 6.5, "air": 6.0, "surface": a.surface_budget}, allow_extra_hosts=True)}
    for name, kw in cases.items():
        try:
            r = autoplan.auto_plan(["m5", "air", "gtx", "surface"], "qwen2.5-7b-bf16", k=1, profiles_file=str(pf), links_file=str(lf),
                                   log=lambda *x: None, **kw)
            rows_ = r["rows"]
            keep = ("rank", "chosen", "feasible", "hosts", "form", "layout", "tau1_ms", "objective", "memory_gb", "reason", "bottleneck")
            slim = lambda q: {k: q[k] for k in keep}  # noqa: E731
            chosen = next((q for q in rows_ if q["chosen"]), None)
            with_s = sorted((q for q in rows_ if "surface" in q["hosts"] and q["feasible"]), key=lambda q: -q["objective"])
            without = sorted((q for q in rows_ if "surface" not in q["hosts"] and q["feasible"]), key=lambda q: -q["objective"])
            sm = r["summary"]
            out[name] = {"n_min": sm["n_min"], "reason": sm["reason"], "budgets": sm["hosts"], "candidates": sm["candidates"], "feasible": sm["feasible"],
                         "chosen": slim(chosen) if chosen else None, "feasible_with_surface": len(with_s),
                         "best_with_surface": slim(with_s[0]) if with_s else None, "best_without_surface": slim(without[0]) if without else None}
            print(f"\n== {name}\n  budgets {sm['hosts']}; smallest group {sm['n_min']}; candidates {sm['candidates']}, feasible {sm['feasible']}")
            if chosen:
                print(f"  chosen: {chosen['form']} {chosen['layout']}: {chosen['objective']:.2f} tokens per second, {chosen['tau1_ms']:.0f} ms per token")
            print(f"  feasible layouts with the Surface: {len(with_s)}")
            if with_s:
                b = with_s[0]
                print(f"  best with the Surface: {b['form']} {b['layout']}: {b['objective']:.2f} tokens per second, {b['tau1_ms']:.0f} ms per token (rank {b['rank']})")
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": f"{type(e).__name__}: {e}"}
            print(f"\n== {name}\n  {out[name]['error'][:600]}")
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
