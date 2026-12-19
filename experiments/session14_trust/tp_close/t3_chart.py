"""Part 6, S4 (T3 of 04_TP_PROOF.md): the decode step against the time of one exchange, from NVLink class to Wi-Fi.
Usage: .venv/bin/python experiments/session14_trust/tp_close/t3_chart.py   (from the repository root; reads s1/ and s4/table.json, writes s4/t3_chart.png and s4/t3_model.json)
The model, for two equal devices of the M5's class and the 7B model:
  one machine      W                                  measured (rung 0)
  PP2 at K 1       W + 2 x + c_pp                     W measured; two hops per token; c_pp assumed 2 ms
  TP2, our engine  N (x + s(x) p0 + f)                N = 57 measured; p0, s(x) measured in S1 (M5, 7B slice, block); f measured in rung 1
  TP2, no slowdown N (x + p0 + f)                     the same with s = 1
  TP2, data centre W / 2 + N x                        assumed: the work stays W, no host copy, no sync gap
x is the time of one exchange (both ends send one hidden state and read the other's)."""
import json, math, os, sys

sys.path.insert(0, os.getcwd())
from nocturne.engines.torch_tp import palette

S4 = "experiments/session14_trust/tp_close/s4"
N = 57
NVLINK_MS = 0.005            # 2 to 11 µs per small all-reduce (docs/LEARNING_RESOURCES.md: Li 2019, Shen 2026)
NAMED = [(0.005, "NVLink class"), (0.052, "loopback"), (0.2, "Thunderbolt"), (4.7, "Wi-Fi, 4.7 ms"), (18.0, "Wi-Fi, 18 ms")]


def s1_curve(path):
    """[(gap ms, factor)] of the M5 slice in block mode, and the back to back piece in ms."""
    j = json.load(open(path))
    rows = [s for s in j["series"] if s["mode"] == "block"]
    p0 = next(s["all"]["piece"]["median"] for s in rows if s["gap_ms"] == 0)
    return sorted((s["all"]["gap"]["median"], s["factor"]["piece"]) for s in rows), p0


PANELS = [("7B", "one machine (M5), part 2", "TP2 on one M5, loopback (rung 1)", "experiments/session14_trust/tp_close/s1/m5/t1_qwen2.5-7b-bf16_mps.json"),
          ("1.5B", "one machine (M5), today", "TP2 on one M5, loopback (part 1, B4)", "experiments/session14_trust/tp_close/s1/m5/t1_qwen2.5-1.5b-bf16_mps.json")]


def interp(curve, x):
    """The slowdown at a wait of x ms: 1 at no wait, then linear in log x between the measured gaps, flat after the last."""
    pts = [(g, f) for g, f in curve if g > 0]
    if x <= pts[0][0]:
        return 1.0 + (pts[0][1] - 1.0) * x / pts[0][0]
    for (g0, f0), (g1, f1) in zip(pts, pts[1:]):
        if x <= g1:
            return f0 + (f1 - f0) * (math.log(x) - math.log(g0)) / (math.log(g1) - math.log(g0))
    return pts[-1][1]


def crossing(fn, w, lo=1e-4, hi=50.0):
    """The largest x with fn(x) <= w, by bisection on log x; None when fn(lo) is already above w."""
    if fn(lo) > w:
        return None
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if fn(mid) <= w else (lo, mid)
    return lo


def panel(ax, table, name, one_label, loop_label, s1_path, legend):
    row = lambda label: next((o for o in table if o["label"] == label and o["model"] == name), None)
    w = row(one_label)["step_ms"]
    r1 = row(loop_label)
    curve, p0 = s1_curve(s1_path)
    # f: what an all-reduce costs around the piece. On loopback both ranks share one GPU, so the pieces of a pair take
    # 2 p0 together; what is left of the step per all-reduce is the fixed work and the loopback exchange.
    f = max(0.0, r1["step_ms"] / N - 2 * p0 - 0.052)
    c_pp = 2.0
    tp_ours = lambda x: N * (x + interp(curve, x) * p0 + f)
    tp_flat = lambda x: N * (x + p0 + f)
    tp_dc = lambda x: w / 2 + N * x
    pp2 = lambda x: w + 2 * x + c_pp
    xs = [10 ** (-2.5 + i * (4.0 / 400)) for i in range(401)]
    model = {"model": name, "W_ms": w, "N": N, "p0_ms": round(p0, 3), "f_ms": round(f, 3), "c_pp_ms": c_pp, "curve": curve,
             "crossing_ms": {"our engine": crossing(tp_ours, w), "our engine, no slowdown": crossing(tp_flat, w), "data centre engine": crossing(tp_dc, w)},
             "at": {nm: {"x_ms": x, "one machine": round(w, 1), "PP2 K 1": round(pp2(x), 1), "TP2 ours": round(tp_ours(x), 1), "TP2 no slowdown": round(tp_flat(x), 1),
                         "TP2 data centre": round(tp_dc(x), 1)} for x, nm in NAMED}}
    points = []
    for o in table:
        if o["model"] != name or o["exchange_ms"] is None:
            continue
        kind = "TP2" if o["label"].startswith(("TP2", "the same")) else "PP"
        awake = any(k in o["label"] for k in ("awake", "locked", "warmer"))
        points.append({"label": o["label"], "x_ms": o["exchange_ms"], "step_ms": o["step_ms"], "min": o["step_min"], "max": o["step_max"], "kind": kind, "awake": awake,
                       "model_ms": round((tp_flat if awake else tp_ours)(o["exchange_ms"]), 1) if kind == "TP2" else None})
    model["points"] = points
    oi = palette.OKABE_ITO
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.plot(xs, [w] * len(xs), color=oi["black"], lw=1.6, label="one machine (measured)")
    ax.plot(xs, [pp2(x) for x in xs], color=oi["bluish green"], lw=1.6, ls=(0, (5, 2)), label="PP2 at K 1 (model)")
    ax.plot(xs, [tp_ours(x) for x in xs], color=oi["vermillion"], lw=2.0, label="TP2, our engine with the slowdown of S1 (model)")
    ax.plot(xs, [tp_flat(x) for x in xs], color=oi["orange"], lw=1.6, ls=(0, (1, 1.5)), label="TP2, our engine, devices kept awake (model)")
    ax.plot(xs, [tp_dc(x) for x in xs], color=oi["blue"], lw=1.6, ls=(0, (6, 2, 1, 2)), label="TP2, data centre engine (assumed)")
    for key, color in (("our engine", oi["vermillion"]), ("our engine, no slowdown", oi["orange"]), ("data centre engine", oi["blue"])):
        cx = model["crossing_ms"][key]
        if cx:
            ax.plot([cx], [w], marker="o", ms=7, mfc="white", mec=color, mew=1.8, zorder=5)
            ax.annotate(f"{cx:.2f} ms", (cx, w), textcoords="offset points", xytext=(0, -16 if key == "our engine, no slowdown" else 9), ha="center", fontsize=7.5, color=color)
    kinds = {"pp": ("s", oi["bluish green"], oi["bluish green"], "PP run (measured)"), "tp": ("o", oi["vermillion"], oi["vermillion"], "TP2 run, two devices (measured)"),
             "one_gpu": ("o", "white", oi["vermillion"], "TP2 run, both ranks on one GPU (measured)"), "awake": ("D", oi["orange"], oi["orange"], "TP2 run, a device kept awake (measured)")}
    for k, (mk, face, edge, text) in kinds.items():
        pts = [p for p in points if ("pp" if p["kind"] == "PP" else "awake" if p["awake"] else "one_gpu" if "one M5" in p["label"] else "tp") == k]
        ax.plot([p["x_ms"] for p in pts], [p["step_ms"] for p in pts], marker=mk, ms=6.5, mfc=face, mec=palette.TEXT if face != "white" else edge,
                mew=0.7 if face != "white" else 1.6, ls="none", zorder=6, label=text)
    for x, nm in NAMED:
        ax.axvline(x, color=palette.GRID, lw=0.8, zorder=0)
        ax.text(x, 0.985, nm, transform=ax.get_xaxis_transform(), rotation=90, va="top", ha="right", fontsize=7, color=palette.TEXT_2)
    ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(w / 5, max([w * 25] + [1.5 * q["step_ms"] for q in points]))
    ax.set_ylabel("decode step, ms per token (log scale)")
    ax.set_title(f"{name} bf16, two equal devices of the M5's class. Open rings: where each TP2 line crosses one machine", loc="left", fontsize=9)
    ax.grid(True, which="major", color=palette.GRID, lw=0.6)
    if legend:
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=palette.GRID, framealpha=0.95, fontsize=7)
    return model


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": palette.GRID, "axes.labelcolor": palette.TEXT, "text.color": palette.TEXT,
                         "xtick.color": palette.TEXT_2, "ytick.color": palette.TEXT_2})
    table = json.load(open(S4 + "/table.json"))
    fig, axes = plt.subplots(2, 1, figsize=(9.0, 10.0), dpi=160)
    models = []
    for ax, (name, one_label, loop_label, s1_path), legend in zip(axes, PANELS, (True, False)):
        m = panel(ax, table, name, one_label, loop_label, s1_path, legend)
        models.append(m)
        print(f"== {name}: W {m['W_ms']} ms, p0 {m['p0_ms']} ms, f {m['f_ms']} ms")
        for k, v in m["crossing_ms"].items():
            print(f"   TP2 beats one machine below {v:.3f} ms per exchange: {k}" if v else f"   TP2 never beats one machine: {k}")
        for nm, v in m["at"].items():
            print("  ", nm, v)
        for p in m["points"]:
            print("   point", p["label"], "| x", p["x_ms"], "| measured", p["step_ms"], "| model", p["model_ms"])
    axes[-1].set_xlabel("time of one exchange of a hidden state between the two devices, ms (log scale)")
    fig.tight_layout()
    fig.savefig(S4 + "/t3_chart.png")
    json.dump(models, open(S4 + "/t3_model.json", "w"), indent=1)


main()
