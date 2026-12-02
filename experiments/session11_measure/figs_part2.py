"""Session 11 part 2, the two extra figures of 02_EXPERIMENTS.md section 5: E1 (shipping, cold against warm) and E6 (best PP against best TP).
Usage: .venv/bin/python experiments/session11_measure/figs_part2.py e1 COLD_GLOB WARM_GLOB OUT.png | e6 "TITLE=GLOB" "TITLE=GLOB" OUT.png   (from the repository root)"""
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nocturne.engines.torch_tp import card, palette, report  # noqa: E402

COLD, WARM = "#257de0", "#7b8794"


def _bars(ax, labels, cold, warm, unit, title, digits=2):
    """Two bars per label: the mean of the cold runs and of the warm runs, with the minimum to maximum as a line."""
    for i, lab in enumerate(labels):
        for j, (s, color) in enumerate(((cold[i], COLD), (warm[i], WARM))):
            if not s:
                continue
            x = i + (j - 0.5) * 0.36
            ax.bar(x, s["mean"], width=0.32, color=color)
            ax.plot([x, x], [s["min"], s["max"]], color=palette.TEXT, linewidth=1)
            ax.text(x, s["max"], f"{s['mean']:,.{digits}f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(unit)
    ax.set_title(title, loc="left", fontsize=9)
    ax.margins(y=0.18)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def fig_e1(cold_glob: str, warm_glob: str, out: str) -> None:
    plt = card._plt()
    from matplotlib.patches import Patch
    cold = report.load_config("cold", sorted(glob.glob(cold_glob)))
    warm = report.load_config("warm", sorted(glob.glob(warm_glob)))
    stages = [s for s in cold["config"]["stages"] if f"shipped_bytes.{s['rank']}" in cold["metrics"]]
    names = [f"{s['host']} ({s['rank']})" for s in stages]
    m = lambda c, k: c["metrics"].get(k)
    gb = lambda s: {k: (v / 1e9 if k in ("mean", "min", "max") else v) for k, v in s.items()} if s else None
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6), gridspec_kw={"width_ratios": [len(names), len(names), 1, 1]})
    _bars(axs[0], names, [gb(m(cold, f"shipped_bytes.{s['rank']}")) for s in stages], [gb(m(warm, f"shipped_bytes.{s['rank']}")) for s in stages],
          "GB sent to the rank", "weights sent, per rank")
    _bars(axs[1], names, [m(cold, f"ship_s.{s['rank']}") for s in stages], [m(warm, f"ship_s.{s['rank']}") for s in stages],
          "seconds", "time to send them, per rank", 1)
    _bars(axs[2], ["system"], [m(cold, "tokens_per_s")], [m(warm, "tokens_per_s")], "tokens per second", "inference: speed")
    _bars(axs[3], ["pooled"], [m(cold, "decode_ms_per_step")], [m(warm, "decode_ms_per_step")], "ms per decode step", "inference: one step", 1)
    d = next(r["data"] for r in cold["runs"] if r["data"])
    fig.suptitle(f"Weight shipping, cold cache against warm cache: {d['split_words']}, model {cold['config']['model']['key']}\n"
                 f"mean of {len(cold['runs'])} cold and {len(warm['runs'])} warm runs, line: minimum to maximum", x=0.01, ha="left", fontsize=10, fontweight="bold")
    fig.legend(handles=[Patch(color=COLD, label="cold cache: every slice is sent"), Patch(color=WARM, label="warm cache: the slices are already on the rank")],
               loc="lower center", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 0.9))
    fig.savefig(out, dpi=150)
    print(out)


def totals(c: dict, dev: str, thread_time: bool) -> str:
    """Compute, communication and idle of one device over the inference window, mean of the runs. Where the two waits
    cannot be told apart, communication and idle are ranges (report.group_range's rule). thread_time: the run sends in
    the background, so its compute spans are the time of the compute thread, not device time."""
    st = lambda s: c["metrics"][f"state.window.{dev}.{s}"]["mean"]
    comp = f"compute {st('compute'):.0f}%" + (" (thread time)" if thread_time else "")
    if report.split_reliable(c, "window", dev):
        return (f"{comp}   communication {c['metrics'][f'group.window.{dev}.communication']['mean']:.0f}%   "
                f"idle {c['metrics'][f'group.window.{dev}.idle']['mean']:.0f}%")
    wait = st("net_wait") + st("peer_wait")
    return (f"{comp}   communication {st('transfer'):.0f} to {st('transfer') + wait:.0f}%   idle {st('idle'):.0f} to {st('idle') + wait:.0f}%\n"
            f"(wait {wait:.0f}%: network or peer, not separable at this clock bound)")


def fig_e6(specs: list[str], out: str) -> None:
    plt = card._plt()
    cfgs = []
    for s in specs:
        title, _, g = s.partition("=")
        cfgs.append((title, report.load_config(title, sorted(glob.glob(g)))))
    reps = [(t, c, next(r for r in c["runs"] if r["dir"] == c["representative_dir"])["data"]) for t, c in cfgs]
    width = max(d["zoom"]["decode"]["t1"] - d["zoom"]["decode"]["t0"] for _, _, d in reps)
    heights = [len(d["draw"]["intervals"]) for _, _, d in reps]
    fig, axs = plt.subplots(len(reps), 1, figsize=(13, 1.6 + sum(0.75 * h + 1.1 for h in heights)), sharex=True,
                            gridspec_kw={"height_ratios": heights}, squeeze=False)
    for ax, (title, c, d) in zip(axs[:, 0], reps):
        z = d["zoom"]["decode"]
        card.draw_device_rows(ax, d["draw"]["intervals"], card.device_labels(d), z["t0"], z["t0"] + width, d["draw"]["flights"])
        names = list(d["draw"]["intervals"])
        thread = bool(d["config"]["options"].get("async_send"))
        for i, n in enumerate(names):
            ax.text(1.01, (len(names) - 1 - i + 0.6) / len(names), totals(c, n, thread), transform=ax.transAxes, va="center", fontsize=7.5)
        five = (z["t1"] - z["t0"]) / 1e6
        ax.plot([0, five], [1.0, 1.0], transform=ax.get_xaxis_transform(), color=palette.TEXT, linewidth=2.5, clip_on=False, solid_capstyle="butt")
        ax.text(five, 1.0, f"  {z['steps']} decode steps of one request: {five / 1000:.2f} s", transform=ax.get_xaxis_transform(), va="center", fontsize=7.5)
        tps, ms = c["metrics"]["tokens_per_s"], c["metrics"]["decode_ms_per_step"]
        ax.set_title(f"{title}:  {d['split_words']}  |  {d['options_words']}\n"
                     f"{tps['mean']:.2f} tokens per second ({tps['min']:.2f} to {tps['max']:.2f}, {tps['n']} runs)  |  rows: run {d['run_id']}",
                     loc="left", fontsize=9, pad=12)
    axs[-1, 0].set_xlabel("time (ms) from the start of a decode step in the middle of the longest request, coordinator clock\n"
                          "the same time scale in every panel; a row is empty after its run ended", fontsize=8)
    fig.text(0.01, 0.995, "Rows: what each device does, one run per panel. Black line: the time of 5 decode steps of one request. "
             "Right of a row: share of the whole inference window, mean of the runs.", fontsize=8.5, va="top", color=palette.TEXT_2)
    fig.legend(handles=card.state_handles(), loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 0.70, 0.975))
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "e1":
        fig_e1(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) >= 5 and sys.argv[1] == "e6":
        fig_e6(sys.argv[2:-1], sys.argv[-1])
    else:
        sys.exit(__doc__)
