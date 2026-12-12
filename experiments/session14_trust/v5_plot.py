# Session 14 part 2, V5: the chart of tokens per second against K, from v5/curve.json (v5_curve.py) and the V2 runs at K 3.
# Usage: PYTHONPATH=. .venv/bin/python experiments/session14_trust/v5_plot.py OUT.png
import json, statistics, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nocturne.engines.torch_tp import palette

T = Path("experiments/session14_trust")
c = json.loads((T / "v5" / "curve.json").read_text())["k"]
P = palette.PAGE["light"]
ks = sorted(int(k) for k in c)
v2 = []
for d in sorted((T / "runs").glob("V2_auto_*")):
    rp = d / "record.json"
    rec = json.loads(rp.read_text()) if rp.exists() else {}
    if "throughput" in rec:
        v2.append(rec["throughput"]["tokens_per_s"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": P["axis"], "axes.labelcolor": P["text"], "text.color": P["text"],
                     "xtick.color": P["text2"], "ytick.color": P["text2"], "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
ax.grid(axis="y", color=P["grid"], linewidth=0.8); ax.set_axisbelow(True)
R = [c[str(k)]["R"] for k in ks]
S = [c[str(k)]["sim_workload"] for k in ks]
med = [statistics.median(c[str(k)]["measured"] + (v2 if k == 3 else [])) for k in ks]
ax.plot(ks, R, color=P["s2"], linewidth=2, label="planner, R(K)")
ax.plot(ks, S, color=P["s3"], linewidth=2, label="planner, simulated workload rate")
ax.plot(ks, med, color=P["s1"], linewidth=2, label="measured, median of the runs")
for k in ks:
    ys = c[str(k)]["measured"]
    ax.scatter([k] * len(ys), ys, s=34, color=P["s1"], edgecolor="white", linewidth=1.2, zorder=3, label="measured, one V5 run" if k == ks[0] else None)
ax.scatter([3] * len(v2), v2, s=34, facecolor="white", edgecolor=P["s1"], linewidth=1.4, zorder=3, label="measured, one V2 run (same layout, K 3)")
ax.annotate(f"{R[-1]:.1f}", (ks[-1], R[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=P["text"])
ax.annotate(f"{S[-1]:.1f}", (ks[-1], S[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=P["text"])
ax.annotate(f"{med[-1]:.1f}", (ks[-1], med[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=P["text"])
ax.set_xticks(ks); ax.set_xlim(0.7, 6.6); ax.set_ylim(0, 25)
ax.set_xlabel("K, requests in flight (K 6 ran with the budget of gtx at 6.6 GB in place of 6.5)")
ax.set_ylabel("tokens per second, workload W1 (320 tokens)")
ax.set_title("7B bf16, pipeline m5 0-10, air 10-18, gtx 18-28 over home Wi-Fi: rate against K", loc="left", fontsize=10)
ax.legend(loc="lower right", frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(sys.argv[1], facecolor="white")
print("written", sys.argv[1], "median per K", [round(m, 2) for m in med], "V2 runs at K 3", [round(v, 2) for v in v2])
