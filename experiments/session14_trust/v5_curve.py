# Session 14 part 2, V5: the measured rate per K beside the planner's R(K) and its simulated workload rate for the same fixed layout.
# Usage: PYTHONPATH=. ~/dev/nocturne-torch/bin/python experiments/session14_trust/v5_curve.py PLAN_TABLE.json RUN_PREFIX [OUT.json]
import glob, json, statistics, sys
from pathlib import Path
from nocturne.engines.torch_tp import autoplan
from nocturne.placement import cost, sim

T = Path("experiments/session14_trust")
plan = json.loads(Path(sys.argv[1]).read_text())
prefix = sys.argv[2]
row = next(r for r in plan["rows"] if r.get("chosen"))
st_y = row["placement"]["stages"]
n_layers = st_y[-1]["layers"][1]
stages = [cost.Stage((s["ranks"][0]["host"],), tuple(s["layers"]), embed=bool(s.get("embed")), head=bool(s.get("lm_head"))) for s in st_y]
hosts = plan["profile"]["hosts"]
w = cost.World({h: autoplan.host_profile(h, p, n_layers) for h, p in hosts.items()}, autoplan.links_of(plan["profile"]["links"]),
               cost.Shape(n_layers, 3584, first_logits_bytes=151936 * 2), cost.Constants(**plan["summary"]["constants"]["constants"]))
runs = {}
for d in sorted(glob.glob(str(T / "runs" / (prefix + "*")))):
    rp = Path(d) / "record.json"
    if not rp.exists():
        continue
    rec = json.loads(rp.read_text())
    if "requests" not in rec or "throughput" not in rec:
        continue
    k = int(rec["overlap"]["slots"]) if isinstance(rec.get("overlap"), dict) else int(rec["args"].get("slots", 1))
    reqs = [(q["prompt_n"], q["n_gen"]) for q in rec["requests"] if not q.get("warmup")]
    runs.setdefault(k, []).append({"run": Path(d).name, "tok_s": rec["throughput"]["tokens_per_s"], "wall_s": rec["throughput"]["wall_s"],
                                   "identical": (rec.get("correctness") or {}).get("identical"), "requests": reqs})
out = {"layout": row["layout"], "check_k3": {"table_workload": row["workload"]["tokens_per_s"], "table_rate": row["rate"]}, "k": {}}
any_reqs = next(iter(runs.values()))[0]["requests"]
for k in range(1, 7):
    r = cost.rate(stages, w, k)
    s = sim.simulate(stages, w, any_reqs, k)
    ms = [x["tok_s"] for x in runs.get(k, [])]
    out["k"][k] = {"R": round(r.tokens_per_s if hasattr(r, "tokens_per_s") else r.rate, 3), "limit": getattr(r, "limit", None),
                   "sim_workload": round(s["tokens_per_s"], 3), "measured": [round(v, 3) for v in ms],
                   "measured_median": round(statistics.median(ms), 3) if ms else None, "runs": [x["run"] for x in runs.get(k, [])],
                   "identical": [x["identical"] for x in runs.get(k, [])]}
    print(f"K {k}: R(K) {out['k'][k]['R']:.2f} ({out['k'][k]['limit']}), simulated workload {out['k'][k]['sim_workload']:.2f}, measured {out['k'][k]['measured']}")
print("check at K 3: the table says workload", round(row["workload"]["tokens_per_s"], 3), "and R", {a: round(b, 2) for a, b in row["rate"].items()})
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
