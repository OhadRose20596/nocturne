"""Report across runs (session 11, M7): repeated runs of several configurations, mean and spread, one comparison page.
Usage: python -m nocturne.engines.torch_tp.report --config NAME=RUN_GLOB [--config ...] [--baseline NAME] --out DIR
A config is a name and the run folders its glob matches (repeat --config with the same name to add folders). A run
folder counts once: named twice in one config it is one run, named in two configs the tool refuses. The runs
of one config must be the same experiment: the same model, workload, split (kind, hosts, devices, layers, shares),
options, cache state, dtypes, link probe and warm-up (runconfig.guard_key). If they are not, the tool says in what they
differ and writes nothing.
Writes report.json, report.csv (one row per config and metric: n, mean, standard deviation, min, max, and the
comparison with the baseline), compare.html, compare_timeline.png, compare_states.png.
The change rule, fixed before any run: a difference between a config and the baseline counts only when their min to max
ranges do not overlap, and only with two or more runs on each side. Otherwise the page says "no clear change" or
"not enough runs". The rule says nothing about cause. docs/MEASUREMENT.md section 14. Needs matplotlib for the figures."""
import argparse
import csv
import glob
import json
import re
import statistics
import sys
from pathlib import Path

from . import card, palette, runconfig, timeline

RULE = ("A difference counts only when the min to max ranges of the two configs do not overlap, and only with two or more "
        "runs on each side. Otherwise: no clear change, or not enough runs.")
WINDOWS = ("window", "prefill", "decode")


class ReportError(ValueError):
    pass


# ---- one run -----------------------------------------------------------------------------------------------------------------
def run_metrics(data: dict) -> dict:
    """{metric: value} of one run from the card's data. A number the run did not record is absent."""
    m: dict[str, float] = {}

    def put(key, v):
        if v is not None:
            m[key] = float(v)

    tp = data.get("throughput") or {}
    put("tokens_per_s", tp.get("tokens_per_s"))
    steps = ms = 0.0
    for p in data.get("prompts") or []:
        n = max(p["tokens"] - 1, 0)
        if n and p.get("ms_per_step") is not None:
            steps, ms = steps + n, ms + n * p["ms_per_step"]
    put("decode_ms_per_step", ms / steps if steps else None)
    ph = data.get("phases")
    if ph:
        counted = [r for r in ph["requests"] if not r["warmup"] and r["prefill"] and r["prompt_n"]]
        if counted and data.get("has_timeline"):        # from the step spans only: without them the interval starts at the slot, not at the first step
            put("prefill_ms_per_prompt_token", sum(r["prefill"]["ms"] for r in counted) / sum(r["prompt_n"] for r in counted))
        for k in ("setup", "teardown", "inference", "post"):
            if ph.get(k):
                put(f"{k}_s", ph[k]["ms"] / 1000)
    put("warmup_s", (data.get("warmup") or {}).get("s"))
    part = data.get("partition")
    if part:
        for dev, row in part["per_device"].items():
            for w in WINDOWS:
                r = row[w]
                if not r["window_ns"]:
                    continue
                put(f"util.{w}.{dev}", r["utilization"] * 100)
                put(f"window_s.{w}.{dev}", r["window_ns"] / 1e9)
                for st in palette.STATE_ORDER:
                    put(f"state.{w}.{dev}.{st}", r["share"][st] * 100)
                    put(f"state_s.{w}.{dev}.{st}", r["ns"][st] / 1e9)                  # session 14: seconds beside every share
                for g in palette.GROUP_ORDER:
                    put(f"group.{w}.{dev}.{g}", r["groups_share"][g] * 100)
                    put(f"group_s.{w}.{dev}.{g}", r["groups_ns"][g] / 1e9)
            w = row["window"]
            if w["hidden_comm_ns"] is not None:
                put(f"hidden_comm_ms.{dev}", w["hidden_comm_ns"] / 1e6)
                put(f"hidden_comm_share.{dev}", w["hidden_comm_ns"] / w["window_ns"] * 100)
            put(f"near_split_share.{dev}", w["near_split_ns"] / w["window_ns"] * 100)
            for k in WINDOWS:               # per window: the rule that says whether the two waits can be told apart is per window
                if row[k]["window_ns"] and row[k].get("near_split_share_of_wait") is not None:
                    put(f"near_split_share_of_wait.{k}.{dev}", row[k]["near_split_share_of_wait"] * 100)
    work = data.get("work")
    if work:                                # what a token costs, beside how busy a device is
        for dev, v in work["compute_s_per_token"].items():
            put(f"compute_s_per_token.{dev}", v)
            put(f"split_bound_ms.{dev}", work["split_bound_ns"][dev] / 1e6)
        put("compute_s_per_token.sum", work["compute_s_per_token_sum"])
        put("device_s_per_token", work["device_s_per_token"])
        put("useful_share", work["useful_share"] * 100 if work["useful_share"] is not None else None)
    crit = data.get("critical")
    if crit:                                # compute on the critical path beside the sum of compute (docs/MEASUREMENT.md section 17)
        put("critical_compute_s", crit["critical_compute_s"])
        put("critical_share", crit["share_of_window"] * 100 if crit["share_of_window"] is not None else None)
        put("critical_compute_ms_per_token", crit["critical_compute_s_per_token"] * 1e3 if crit["critical_compute_s_per_token"] is not None else None)
        if part:
            put("compute_sum_s", sum(row["window"]["ns"]["compute"] for row in part["per_device"].values()) / 1e9)
    chk = data.get("frames_check")
    if chk:
        put("frames_checked", chk["checked"])
        put("frames_differ", chk["differ"] + chk["unpaired"])
    fr = data.get("frames") or {}
    put("bytes_per_decode_step", fr.get("bytes_per_step"))
    for l in data.get("links") or []:
        put(f"bytes_run.{l['link']}", l["bytes"])
        put(f"mb_per_s_in_flight.{l['link']}", l["mb_per_s_in_flight"])
    if data.get("links"):
        put("bytes_run.total", sum(l["bytes"] for l in data["links"]))
    ship = (data.get("shipping") or {}).get("ranks") or {}
    if ship:
        put("shipped_bytes", sum(int(v.get("shipped_bytes") or 0) for v in ship.values()))
        put("ship_s", (data.get("shipping") or {}).get("ship_s"))
        for name, v in ship.items():
            put(f"shipped_bytes.{name}", v.get("shipped_bytes"))
            put(f"ship_s.{name}", v.get("ship_s"))
    put("bring_up_s", data.get("load_s"))
    for r in data.get("ranks") or []:
        put(f"load_s.{r['name']}", r.get("load_s"))
    from .probe import directed
    pr = directed(data.get("link_probe"))
    for key, v in pr.items():
        put(f"probe_mb_per_s.{key}", v["mb_per_s"])
        put(f"probe_rtt_ms.{key}", v["rtt_min_ns"] / 1e6 if v.get("rtt_min_ns") is not None else None)
    rates = [v["mb_per_s"] for v in pr.values() if v["mb_per_s"]]
    put("probe_mb_per_s.min", min(rates) if rates else None)
    bounds = [r["bound_ms"] for r in data.get("clocks") or [] if r["bound_ms"] is not None]
    put("clock_bound_ms", max(bounds) if bounds else None)
    return m


UNITS = (("critical_compute_s", "s"), ("critical_share", "% of window"), ("critical_compute_ms_per_token", "ms"), ("compute_sum_s", "s"),
         ("state_s.", "s"), ("group_s.", "s"), ("window_s.", "s"), ("frames_", "frames"),
         ("compute_s_per_token", "s"), ("device_s_per_token", "s"), ("useful_share", "% of device time"), ("efficiency_vs_single", "ratio"),
         ("split_bound_ms", "ms"), ("tokens_per_s", "tokens/s"), ("decode_ms_per_step", "ms"), ("prefill_ms_per_prompt_token", "ms"), ("util.", "% of window"),
         ("state.", "% of window"), ("group.", "% of window"), ("hidden_comm_ms", "ms"), ("hidden_comm_share", "% of window"),
         ("near_split_share_of_wait", "% of the two waits"), ("near_split_share", "% of window"), ("bytes_per_decode_step", "bytes"), ("bytes_run", "bytes"), ("mb_per_s_in_flight", "MB/s"),
         ("shipped_bytes", "bytes"), ("ship_s", "s"), ("bring_up_s", "s"), ("load_s", "s"), ("setup_s", "s"), ("warmup_s", "s"), ("post_s", "s"), ("teardown_s", "s"),
         ("inference_s", "s"), ("probe_mb_per_s", "MB/s"), ("probe_rtt_ms", "ms"), ("clock_bound_ms", "ms"))


def unit_of(metric: str) -> str:
    return next((u for p, u in UNITS if metric.startswith(p)), "")


# ---- configs -----------------------------------------------------------------------------------------------------------------
def stats(values: list[float]) -> dict:
    n = len(values)
    return {"n": n, "mean": sum(values) / n, "sd": statistics.stdev(values) if n > 1 else None, "min": min(values), "max": max(values),
            "values": values}


def verdict(a: dict | None, base: dict | None) -> str:
    """The change rule for one metric: config `a` against the baseline."""
    if not a or not base:
        return "not recorded"
    if a["n"] < 2 or base["n"] < 2:
        return "not enough runs"
    if a["min"] > base["max"]:
        return "higher"
    if a["max"] < base["min"]:
        return "lower"
    return "no clear change"


def representative(runs: list[dict]) -> dict:
    """The run with the median tokens per second (the lower of the two middle ones); the first run when none has it."""
    have = sorted((r for r in runs if "tokens_per_s" in r["metrics"]), key=lambda r: (r["metrics"]["tokens_per_s"], r["run_id"]))
    return have[(len(have) - 1) // 2] if have else runs[0]


def run_notes(runs: list) -> list[str]:
    """What the reader of a config must know and the numbers do not say: runs that differ in something the guard lets
    differ (network label, engine code), and runs whose wait split or alignment is incomplete."""
    notes = []
    nets = sorted({str(r["config"].get("network")) for r in runs})
    if len(nets) > 1:
        notes.append(f"network labels differ between the runs: {', '.join(nets)}")
    code = sorted({(",".join(h[:8] for h in r["config"].get("engine_sha256") or []) or "engine hash not recorded") + " at git "
                   + str(r["config"].get("git"))[:7] for r in runs})
    if len(code) > 1:
        notes.append(f"engine code differs between the runs: {'; '.join(code)}")
    if any((r["config"].get("workload") or {}).get("source") == runconfig.WORKLOAD_UNKNOWN for r in runs):
        notes.append("the record does not say which prompts were executed (no workload id, job file or workload file hash): "
                     "this run is averaged with no other run")
    dirty = [r["run_id"] for r in runs if r["config"].get("git_dirty")]
    if dirty:
        notes.append(f"run from a tree with uncommitted changes: {', '.join(dirty)}")
    for r in runs:
        part = r["data"].get("partition") or {}
        if part.get("unmatched_links"):
            notes.append(f"{r['run_id']}: frames of {', '.join(part['unmatched_links'])} could not be matched, so its wait there is all counted as wait with data in flight")
        if r["data"].get("not_aligned"):
            notes.append(f"{r['run_id']}: no clock measurement for {', '.join(r['data']['not_aligned'])}, so its times there are not aligned and the time near the split point is not known")
    return notes


class NoCompletedRun(ReportError):
    """A config whose runs all failed. `left_out`: its runs ({"run_id", "outcome"})."""

    def __init__(self, text: str, left_out: list):
        super().__init__(text)
        self.left_out = left_out


def load_config(name: str, run_dirs: list) -> dict:
    """One config: its runs, checked to be the same experiment, with the statistics of every metric."""
    if not run_dirs:
        raise ReportError(f"config {name}: no run folder")
    runs, left_out, seen = [], [], {}
    for d in sorted(str(x) for x in run_dirs):
        if not (Path(d) / "record.json").exists():
            raise ReportError(f"config {name}: {d} has no record.json")
        data = card.collect(d)
        same = (data["run_id"], data["date"])       # a copy of a run folder is the same run: it must not count as a repeat
        if same in seen:
            raise ReportError(f"config {name}: {d} and {seen[same]} hold the same run ({data['run_id']}, {data['date']}). A run counts once.")
        seen[same] = d
        if data["outcome"] != "completed":
            left_out.append({"run_id": data["run_id"], "outcome": data["outcome"]})
            continue
        runs.append({"run_id": data["run_id"], "dir": d, "data": data, "metrics": run_metrics(data), "config": data["config"]})
    if not runs:
        raise NoCompletedRun(f"config {name}: no completed run among {[x['run_id'] for x in left_out]}", left_out)
    for r in runs[1:]:
        diff = runconfig.guard_diff(runs[0]["config"], r["config"])
        if diff:
            why, src = "", {(x["config"].get("workload") or {}).get("source") for x in (r, runs[0])}
            if runconfig.WORKLOAD_UNKNOWN in src:
                why = " The record of an older run does not say which prompts it executed, so such a run is averaged with no other."
            elif "workload file hash" in src and len(src) > 1:
                why = " One of them is named only by the hash of its workload file, which equals no id made from the prompts."
            raise ReportError(f"config {name}: {r['run_id']} and {runs[0]['run_id']} differ in {', '.join(diff)}. "
                              f"Runs of different experiments are not averaged; give them two config names.{why}")
    rep = representative(runs)
    keys = sorted({k for r in runs for k in r["metrics"]})
    metrics = {k: stats([r["metrics"][k] for r in runs if k in r["metrics"]]) for k in keys}
    notes = run_notes(runs)
    for r in runs:                      # only the representative run keeps what the figures need
        if r is not rep:
            r["data"] = None
    twice = sum(r["run_id"] == rep["run_id"] for r in runs) > 1          # two sessions may reuse a run id: then the folder says which
    return {"name": name, "runs": runs, "left_out": left_out, "representative": rep["run_id"] + (f" ({rep['dir']})" if twice else ""),
            "representative_dir": rep["dir"], "config": runs[0]["config"],
            "metrics": metrics, "notes": notes}


def left_words(x: dict) -> str:
    """A run that was left out, in words: its id and how it ended, and its config when the whole config was dropped."""
    return (f"config {x['config']}: " if x.get("config") else "") + f"{x['run_id']} ({x['outcome'] or 'no outcome recorded'})"


def group_runs(run_dirs: list, left_out: list | None = None) -> list[tuple[str, list]]:
    """Run folders grouped into configs by what they are (guard key), each named by what its run ids share. A run that
    did not complete has no numbers to compare: it joins no config and is added to `left_out` ({"run_id", "outcome"})."""
    groups: dict[tuple, list] = {}
    for d in run_dirs:
        rec, cfg = runconfig.load_run(d)
        if rec.get("outcome") != "completed":
            if left_out is not None:
                left_out.append({"run_id": rec.get("run_id") or Path(d).name, "outcome": rec.get("outcome")})
            continue
        groups.setdefault(runconfig.guard_key(cfg), []).append((rec.get("run_id") or Path(d).name, str(d)))
    out, used = [], set()
    for items in groups.values():
        ids = [re.sub(r"_r\d+$", "", i) for i, _ in items]
        name = ids[0] if len(set(ids)) == 1 else items[0][0]
        while name in used:
            name += "_b"
        used.add(name)
        out.append((name, [d for _, d in items]))
    return out


def split_reliable(c: dict, window: str, dev: str) -> bool:
    """Can the two waits of this device be told apart in this config? Only when every run of it says so
    (timeline.split_reliable): the largest share of wait time near the split point is at most the limit."""
    s = c["metrics"].get(f"near_split_share_of_wait.{window}.{dev}")
    return s is None or s["max"] <= timeline.SPLIT_LIMIT * 100


def split_cell(c: dict, metric: str) -> str:
    """The split_reliable column of a row: yes or no for a number that depends on the split of the two waits (the two
    wait states, the communication group and the idle group, per device and window), empty for every other row."""
    p = metric.split(".", 2)
    if len(p) != 3 or p[0] not in ("state", "group") or p[1] not in WINDOWS:
        return ""
    dev, _, what = p[2].rpartition(".")
    if what not in (("net_wait", "peer_wait") if p[0] == "state" else ("communication", "idle")):
        return ""
    return "yes" if split_reliable(c, p[1], dev) else "no"


def add_efficiency(configs: list[dict], baseline: str | None) -> None:
    """efficiency_vs_single, when the baseline is one machine with no split: the compute seconds per token of the single
    machine (mean of its runs) over the device seconds per token of each run of a config. 1 would mean that the group
    pays for a token what one machine computes for it."""
    base = next((c for c in configs if c["name"] == baseline), None)
    ref = base["metrics"].get("compute_s_per_token.sum") if base and base["config"].get("split") == "single" else None
    if not ref:
        return
    for c in configs:
        vals = [ref["mean"] / r["metrics"]["device_s_per_token"] for r in c["runs"] if r["metrics"].get("device_s_per_token")]
        if vals:
            c["metrics"]["efficiency_vs_single"] = stats(vals)


def compare(configs: list[dict], baseline: str | None) -> dict:
    by = {c["name"]: c for c in configs}
    if baseline and baseline not in by:
        raise ReportError(f"baseline {baseline} is not one of the configs {sorted(by)}")
    add_efficiency(configs, baseline)
    rows = []
    for c in configs:
        for k, s in c["metrics"].items():
            row = {"config": c["name"], "metric": k, "unit": unit_of(k), "n": s["n"], "mean": s["mean"], "sd": s["sd"], "min": s["min"], "max": s["max"],
                   "baseline": baseline or "", "baseline_mean": None, "delta": None, "delta_percent": None, "verdict": "",
                   "split_reliable": split_cell(c, k)}
            if baseline:
                b = by[baseline]["metrics"].get(k)
                row["verdict"] = "baseline" if c["name"] == baseline else verdict(s, b)
                if b and c["name"] != baseline:
                    row.update({"baseline_mean": b["mean"], "delta": s["mean"] - b["mean"],
                                "delta_percent": (s["mean"] / b["mean"] - 1) * 100 if b["mean"] else None})
            rows.append(row)
    return {"rule": RULE, "baseline": baseline, "rows": rows, "left_out": [],
            "configs": {c["name"]: {"runs": [r["run_id"] for r in c["runs"]], "left_out": c["left_out"], "representative": c["representative"],
                                    "config": c["config"], "notes": c["notes"],
                                    "metrics": {k: {x: v for x, v in s.items()} for k, s in c["metrics"].items()}} for c in configs}}


COLS = ("config", "metric", "unit", "n", "mean", "sd", "min", "max", "baseline", "baseline_mean", "delta", "delta_percent", "verdict", "split_reliable")


def fmt(v) -> str:
    """One text for a value, the same in report.csv and in the full table of compare.html."""
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def write_csv(rep: dict, path: Path) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rep["rows"]:
            w.writerow([fmt(r[c]) for c in COLS])


# ---- figures -------------------------------------------------------------------------------------------------------------------
def fig_timeline(configs: list[dict]):
    """One panel per config: the device rows of its representative run from the start of its decode zoom, every panel
    on the same time scale (the longest zoom among the configs)."""
    plt = card._plt()
    reps = [(c, next(r for r in c["runs"] if r["dir"] == c["representative_dir"])["data"]) for c in configs]
    reps = [(c, d) for c, d in reps if d and d.get("zoom", {}).get("decode")]
    if not reps:
        fig, ax = plt.subplots(figsize=(11, 1.5))
        ax.text(0.5, 0.5, f"time lines: {card.NR}", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig
    width = max(d["zoom"]["decode"]["t1"] - d["zoom"]["decode"]["t0"] for _, d in reps)
    heights = [max(len(d["draw"]["intervals"]), 1) for _, d in reps]
    fig, axs = plt.subplots(len(reps), 1, figsize=(11, 1.0 + sum(0.62 * h + 0.75 for h in heights)), sharex=True,
                            gridspec_kw={"height_ratios": heights}, squeeze=False)
    for ax, (c, d) in zip(axs[:, 0], reps):
        z = d["zoom"]["decode"]
        end = min(z["t0"] + width, d["partition"]["window"]["end_ns"])
        card.draw_device_rows(ax, d["draw"]["intervals"], card.device_labels(d), z["t0"], z["t0"] + width, d["draw"]["flights"])
        if end < z["t0"] + width:
            ax.axvspan((end - z["t0"]) / 1e6, width / 1e6, color=palette.SURFACE, zorder=3)
            ax.text((end - z["t0"]) / 1e6, len(d["draw"]["intervals"]) / 2 - 0.5, "  the run ended", fontsize=8, color=palette.TEXT_2, va="center", zorder=4)
        ax.set_title(f"{c['name']}:  {d['split_words']}\n{d['options_words']}  |  run {d['run_id']}", loc="left", fontsize=9)
    axs[-1, 0].set_xlabel("time (ms) from the start of a decode step in the middle of the longest request, coordinator clock; the same scale in every panel")
    fig.legend(handles=card.state_handles(), loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04 + 0.02 / len(reps), 1, 1))
    return fig


def states_n(c: dict, window: str = "window") -> int:
    """How many runs of the config gave device states (a run without timeline files gives none)."""
    return max((s["n"] for k, s in c["metrics"].items() if k.startswith(f"util.{window}.")), default=0)


def mean_states(c: dict, window: str = "window") -> dict:
    """{device: {window: {"share": mean share per state, "groups_share": ..., "window_ns": 1, "split_reliable", "bound_ms"}}}:
    the shape draw_state_bars takes. bound_ms: the largest clock bound of a wait of the device in any run."""
    out = {}
    devs = []
    for k in c["metrics"]:
        if k.startswith(f"util.{window}."):
            devs.append(k[len(f"util.{window}."):])
    for d in devs:
        share = {st: c["metrics"][f"state.{window}.{d}.{st}"]["mean"] / 100 for st in palette.STATE_ORDER}
        grp = {g: c["metrics"][f"group.{window}.{d}.{g}"]["mean"] / 100 for g in palette.GROUP_ORDER}
        bound = c["metrics"].get(f"split_bound_ms.{d}")
        sec = {st: c["metrics"].get(f"state_s.{window}.{d}.{st}") for st in palette.STATE_ORDER}
        out[d] = {window: {"share": share, "groups_share": grp, "window_ns": 1, "split_reliable": split_reliable(c, window, d),
                           "bound_ms": bound["max"] if bound else None}}
        if all(sec.values()):               # the mean seconds of the runs, so the label of a bar gives seconds first
            out[d][window]["ns"] = {st: v["mean"] * 1e9 for st, v in sec.items()}
    return out


def fig_states(configs: list[dict]):
    plt = card._plt()
    rows = [max(len(mean_states(c)), 1) for c in configs]
    fig, axs = plt.subplots(len(configs), 1, figsize=(11, 0.9 + sum(0.42 * h + 0.85 for h in rows)), sharex=True,
                            gridspec_kw={"height_ratios": rows}, squeeze=False)
    merged = False
    for ax, c in zip(axs[:, 0], configs):
        ms = mean_states(c)
        if ms:
            merged = card.draw_state_bars(ax, ms, "window") or merged
        else:
            ax.text(0, 0, f"device states: {card.NR}", va="center")
            ax.set_yticks([])
        ax.set_xlim(0, 100)
        n, of = states_n(c), len(c["runs"])
        ax.set_title(f"{c['name']}:  {runconfig.SPLIT_WORDS.get(c['config']['split'], c['config']['split'])}\n"
                     + (f"device states of {n} of the {of} run{'s' if of != 1 else ''} (the others recorded none)" if n != of
                        else f"mean of {n} run{'s' if n != 1 else ''}"), loc="left", fontsize=9)
    axs[-1, 0].set_xlabel("share of the inference window (%), mean over the runs; right: seconds of compute, transfer, wait and idle, the share in brackets",
                          loc="left")
    fig.legend(handles=card.state_handles(merged=palette.WAIT_LABEL if merged else None), loc="lower center", ncol=3 if merged else 5,
               frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.09 if merged else 0.05, 0.70, 1))
    return fig


# ---- page ----------------------------------------------------------------------------------------------------------------------
def spread(s: dict | None, digits: int = 2) -> str:
    if not s:
        return card.NR
    sd = f" ± {s['sd']:,.{digits}f}" if s["sd"] is not None else ""
    return f"{s['mean']:,.{digits}f}{sd} <span class='note'>({s['min']:,.{digits}f} to {s['max']:,.{digits}f}, n={s['n']})</span>"


def group_range(c: dict, key: str) -> str | None:
    """The cell of a communication or idle group whose wait split cannot be read in this config: a range, from none of
    the two waits to all of them. None for every other cell."""
    if split_cell(c, key) != "no" or not key.startswith("group."):
        return None
    _, w, rest = key.split(".", 2)
    dev, _, g = rest.rpartition(".")
    m = lambda st: (c["metrics"].get(f"state.{w}.{dev}.{st}") or {}).get("mean") or 0
    low = m("transfer") if g == "communication" else m("idle")
    return (f"{low:,.1f} to {low + m('net_wait') + m('peer_wait'):,.1f} <span class='note'>(the two waits are not separable at this "
            f"clock bound, n={c['metrics'][key]['n']})</span>")


def headline_keys(configs: list[dict]) -> list[tuple[str, str, int]]:
    """(metric, label, digits) of the table of means, in a fixed order; per device rows for every device of any config."""
    devs = []
    for c in configs:
        for k in c["metrics"]:
            if k.startswith("util.window.") and k[12:] not in devs:
                devs.append(k[12:])
    out = [("tokens_per_s", "system tokens per second", 2), ("decode_ms_per_step", "ms per decode step, pooled", 1),
           ("prefill_ms_per_prompt_token", "prefill ms per prompt token", 2),
           ("compute_s_per_token.sum", "compute seconds per token, all devices", 4),
           ("device_s_per_token", "device seconds per token (devices times window over tokens)", 4),
           ("useful_share", "useful share %: compute over device time (the mean of the compute shares)", 1),
           ("efficiency_vs_single", "efficiency against one machine: its compute s per token over this config's device s per token", 3)]
    out += [("critical_compute_s", "compute on the critical path s (docs/MEASUREMENT.md section 17)", 3),
            ("compute_sum_s", "compute summed over the devices s, inference window", 3),
            ("critical_share", "compute on the critical path, % of the inference window", 1),
            ("critical_compute_ms_per_token", "compute on the critical path, ms per decode token", 2)]
    out += [(f"compute_s_per_token.{d}", f"compute seconds per token, {d}", 4) for d in devs]
    for w, name in (("window", "inference window"), ("prefill", "prefill"), ("decode", "decode")):          # seconds first, then the share
        for d in devs:
            out += [(f"state_s.{w}.{d}.compute", f"compute s, {name}, {d}", 3), (f"util.{w}.{d}", f"compute utilization %, {name}, {d}", 1)]
    for st, name in (("transfer", "transfer"), ("net_wait", "wait with data in flight"), ("peer_wait", "wait, peer has not started to send"), ("idle", "idle")):
        for d in devs:
            out += [(f"state_s.window.{d}.{st}", f"{name} s, inference window, {d}", 3), (f"state.window.{d}.{st}", f"{name} %, inference window, {d}", 1)]
    for g in ("communication", "idle"):
        for d in devs:
            out += [(f"group_s.window.{d}.{g}", f"group {g} s, inference window, {d}", 3), (f"group.window.{d}.{g}", f"group {g} %, inference window, {d}", 1)]
    out += [("frames_checked", "frames checked at both ends", 0), ("frames_differ", "frames whose two ends do not agree", 0)]
    for d in devs:
        out += [(f"hidden_comm_ms.{d}", f"hidden communication ms, {d}", 1), (f"hidden_comm_share.{d}", f"hidden communication %, {d}", 1)]
    out += [("bytes_per_decode_step", "bytes per decode step", 0), ("bytes_run.total", "bytes per run, all links", 0),
            ("shipped_bytes", "shipped bytes", 0), ("ship_s", "ship time s", 2), ("bring_up_s", "bring up s (connect to ready)", 2),
            ("setup_s", "setup s (first span to first counted request)", 2), ("inference_s", "inference window s", 2),
            ("post_s", "after the last token s (results, end clock)", 2), ("teardown_s", "teardown s", 2),
            ("probe_mb_per_s.min", "link probe MB/s, slowest direction", 1), ("clock_bound_ms", "clock bound ms, worst rank", 3)]
    out += [(f"near_split_share_of_wait.window.{d}", f"wait time near the split point, % of the two waits, {d}", 1) for d in devs]
    return out


def page(rep: dict, configs: list[dict], figs: dict) -> str:
    esc, base = card.esc, rep["baseline"]
    names = [c["name"] for c in configs]
    crow = []
    for c in configs:
        cfg = c["config"]
        hosts = ", ".join(dict.fromkeys(s["host"] for s in cfg["stages"]))
        crow.append([esc(c["name"]) + (" <b>(baseline)</b>" if c["name"] == base else ""), esc(runconfig.SPLIT_WORDS.get(cfg["split"], cfg["split"])),
                     esc(hosts), esc(runconfig.options_words(cfg["options"])), esc(runconfig.workload_words(cfg.get("workload") or {})),
                     esc(cfg.get("cache") or card.NR), esc(cfg.get("network") or card.NR),
                     len(c["runs"]), esc(c["representative"]), esc("; ".join(c["notes"] + [f"left out: {left_words(x)}" for x in c["left_out"]]))])
    head = ["metric"] + [esc(n) for n in names] + ([f"against {esc(base)}"] if base else [])
    rows = []
    for key, label, digits in headline_keys(configs):
        if not any(key in c["metrics"] for c in configs):
            continue
        cells = [esc(label)] + [group_range(c, key) or spread(c["metrics"].get(key), digits) for c in configs]
        if base:
            b = next(c for c in configs if c["name"] == base)["metrics"].get(key)
            cells.append("; ".join(f"{esc(c['name'])}: {verdict(c['metrics'].get(key), b)}" for c in configs if c["name"] != base))
        rows.append(cells)
    full = card.table(list(COLS), [[esc(fmt(r[c])) for c in COLS] for r in rep["rows"]])
    body = ["<h1>Comparison of runs</h1>", f'<p class="sub">{len(configs)} configs, {sum(len(c["runs"]) for c in configs)} runs. '
            f'Every number is the mean over the runs of its config, with the standard deviation, the range and the number of runs.</p>',
            f'<p class="warn"><b>Change rule.</b> {esc(RULE)}</p>',
            "<h2>Configs</h2>", card.table(["config", "split", "hosts", "options", "workload", "slice cache", "network", "runs", "representative run", "notes"], crow),
            ('<p class="warn">Left out, not completed: ' + esc(", ".join(left_words(x) for x in rep["left_out"])) + ".</p>"
             if rep.get("left_out") else ""),
            "<h2>Time lines on one scale</h2>", card.img(figs["timeline"], "device rows of the representative run of every config on one time scale"),
            '<p class="note">The representative run of a config is the one with the median tokens per second. A thin arrow is one frame between two devices.</p>',
            "<h2>Where the time of each device went</h2>", card.img(figs["states"], "stacked bars of the five states per device and config"),
            f'<p class="note">When more than {timeline.SPLIT_LIMIT * 100:.0f} percent of the two waits of a device lies within one clock bound of '
            "the point that divides them, in any run of the config, the split is not read: the bar shows one wait segment, and communication and idle "
            "are ranges in the table. Compute and transfer do not depend on the split. The column split_reliable of report.csv says which rows this "
            "touches. A share says how busy a device is; the seconds per token below say what a token costs.</p>",
            "<h2>Means with spread</h2>", card.table(head, rows),
            "<h2>Every metric</h2>", '<p class="note">The same rows as report.csv.</p>', f'<details><summary>{len(rep["rows"])} rows</summary>{full}</details>']
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">' \
           f"<title>Run comparison</title><style>{card.CSS}</style></head><body><main>{''.join(body)}</main></body></html>"


# ---- entry -------------------------------------------------------------------------------------------------------------------
def merge_groups(groups: list[tuple[str, list]]) -> dict[str, list]:
    """{config name: its run folders}, every folder once. The same folder under one name twice (two globs that overlap,
    a name given twice) is one run; the same folder under two names is an error: a run belongs to one config."""
    merged: dict[str, list] = {}
    owner: dict[str, str] = {}
    for name, dirs in groups:
        merged.setdefault(name, [])
        for d in dirs:
            key = str(Path(d).resolve())
            if key in owner:
                if owner[key] != name:
                    raise ReportError(f"run folder {d} is in config {owner[key]} and in config {name}. A run belongs to one config.")
                continue
            owner[key] = name
            merged[name].append(d)
    return merged


def build(groups: list[tuple[str, list]], out_dir: str | Path, baseline: str | None = None, left_out: list | None = None) -> dict:
    """groups: [(config name, [run folder, ...])]. Writes the five files into out_dir and returns the report.
    `left_out`: runs the caller left out before grouping ({"run_id", "outcome"}), named on the page. A config whose
    runs all failed is dropped and its runs join that list; the baseline must have a completed run."""
    configs, left_out = [], list(left_out or [])
    for name, dirs in merge_groups(groups).items():
        try:
            configs.append(load_config(name, dirs))
        except NoCompletedRun as e:         # the other configs are still reported; this one is named with its runs
            if name == baseline:
                raise ReportError(f"the baseline: {e}") from e
            left_out += [dict(x, config=name) for x in e.left_out]
    if not configs:
        raise ReportError("no config has a completed run: " + ", ".join(left_words(x) for x in left_out))
    rep = compare(configs, baseline)
    rep["left_out"] = left_out
    figs = {"timeline": card.png_bytes(fig_timeline(configs)), "states": card.png_bytes(fig_states(configs))}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    write_csv(rep, out / "report.csv")
    (out / "compare_timeline.png").write_bytes(figs["timeline"])
    (out / "compare_states.png").write_bytes(figs["states"])
    (out / "compare.html").write_text(page(rep, configs, figs))
    rep["files"] = ["report.json", "report.csv", "compare.html", "compare_timeline.png", "compare_states.png"]
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", action="append", required=True, metavar="NAME=RUN_GLOB", help="a config name and a glob of run folders")
    ap.add_argument("--baseline", default=None, help="the config every other config is compared with")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    groups = []
    for item in a.config:
        name, sep, pattern = item.partition("=")
        if not sep or not name or not pattern:
            ap.error(f"--config {item}: write NAME=RUN_GLOB")
        dirs = sorted(d for d in glob.glob(pattern) if (Path(d) / "record.json").exists())
        if not dirs:
            ap.error(f"--config {item}: the glob matches no run folder")
        groups.append((name, dirs))
    try:
        rep = build(groups, a.out, a.baseline)
    except ReportError as e:
        print(f"refused: {e}")
        return 2
    for name, c in rep["configs"].items():
        t = c["metrics"].get("tokens_per_s")
        print(f"{name}: {len(c['runs'])} runs, tokens per second {t['mean']:.2f} ({t['min']:.2f} to {t['max']:.2f})" if t else f"{name}: {len(c['runs'])} runs")
    for name in dict.fromkeys(x["config"] for x in rep["left_out"] if x.get("config")):
        print(f"{name}: no completed run, left out ({', '.join(left_words(x) for x in rep['left_out'] if x.get('config') == name)})")
    print(f"wrote {', '.join(rep['files'])} into {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
