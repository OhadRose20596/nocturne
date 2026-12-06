"""Session 13 part 2, Q4: layers on the Surface against tokens per second, measured and predicted, the planner's choice marked.
Usage: .venv/bin/python experiments/session13_igpu_cpu/p2_sweep_chart.py   (the repo venv has matplotlib; from the repository root; reads phase_b/result.json, writes phase_b/sweep.png and phase_b/sweep.csv)"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nocturne.engines.torch_tp import palette  # noqa: E402

B = ROOT / "experiments" / "session13_igpu_cpu" / "phase_b"
MEASURED, GATED, RAW = palette.STATE_COLOR["compute"], palette.STATE_COLOR["transfer"], palette.PHASE_COLOR["setup"]
PANELS = (("D1: three hosts cannot hold the model\n(5.25 GB each), K = 1", ["D1_n1_k1", "D1_c_k1", "D1_n3_k1"], "D1_c_k1"),
          ("D2: three hosts hold the model\n(7.0, 6.5, 6.0 GB), K = 1", ["D2_s0_k1", "D2_s1_k1", "D2_s2_k1", "D2_s3_k1"], "D2_s0_k1"))


def main() -> int:
    res = json.loads((B / "result.json").read_text())["configs"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True, facecolor=palette.SURFACE)
    rows = []
    for ax, (title, ids, planner) in zip(axes, PANELS):
        have = [i for i in ids if res.get(i, {}).get("n")]
        xs = [res[i]["config"]["surface_layers"] for i in have]
        mean = [res[i]["mean"] for i in have]
        ax.plot(xs, [res[i]["config"]["predicted_raw_profile_tok_s"] for i in have], color=RAW, lw=2, marker="^", ms=7, mec=palette.SURFACE, mew=1.5,
                label="predicted, profiles as measured", zorder=2)
        ax.plot(xs, [res[i]["config"]["predicted_tok_s"] for i in have], color=GATED, lw=2, marker="s", ms=7, mec=palette.SURFACE, mew=1.5,
                label="predicted, with the calibration fit", zorder=3)
        ax.vlines(xs, [res[i]["min"] for i in have], [res[i]["max"] for i in have], color=MEASURED, lw=2, zorder=4)
        ax.plot(xs, mean, color=MEASURED, lw=2, marker="o", ms=9, mec=palette.SURFACE, mew=2, label="measured, mean and range of the repeats", zorder=5)
        for i, x, m in zip(have, xs, mean):
            ax.annotate(f"{m:.2f}", (x, m), textcoords="offset points", xytext=(9, 7), fontsize=9, color=palette.TEXT)
            rows.append([title.split(":")[0], i, x, res[i]["n"], round(m, 3), round(res[i]["min"], 3), round(res[i]["max"], 3),
                         round(res[i]["config"]["predicted_tok_s"], 3), round(res[i]["config"]["predicted_raw_profile_tok_s"], 3), i == planner])
        if planner in have:
            px = res[planner]["config"]["surface_layers"]
            ax.axvline(px, color=palette.GRID, lw=6, zorder=1)
            ax.annotate("the planner's choice", (px, 0.25), fontsize=9, color=palette.TEXT_2, ha="center")
        ax.set_title(title, fontsize=10, color=palette.TEXT, loc="left")
        ax.set_xlabel("layers of the 7B model on the Surface", fontsize=9, color=palette.TEXT_2)
        ax.set_xticks(sorted(set(xs)))
        ax.set_xlim(min(xs) - 0.5, max(xs) + 0.6)
        ax.grid(axis="y", color=palette.GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(palette.GRID)
        ax.tick_params(colors=palette.TEXT_2, labelsize=9, length=0)
    axes[0].set_ylabel("tokens per second, whole workload W1", fontsize=9, color=palette.TEXT_2)
    axes[0].set_ylim(bottom=0)
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=False, labelcolor=palette.TEXT)
    fig.suptitle("Each layer on the Surface costs rate; the calibration fit predicts the cost better than the profile alone",
                 fontsize=11, color=palette.TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(B / "sweep.png", dpi=160, facecolor=palette.SURFACE)
    with open(B / "sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "config", "layers_on_surface", "runs", "measured_mean_tok_s", "measured_min", "measured_max", "predicted_gated", "predicted_raw_profile", "planner_choice"])
        w.writerows(rows)
    print("wrote sweep.png and sweep.csv,", len(rows), "points")
    return 0


if __name__ == "__main__":
    sys.exit(main())
