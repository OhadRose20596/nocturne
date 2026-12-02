"""Run card (session 11, M6): one page per run, the same layout for every run. docs/MEASUREMENT.md section 13.
Usage: python -m nocturne.engines.torch_tp.card <run_dir> [--out DIR]
Reads record.json and the raw timeline files of the run folder and writes run_card.html (self contained: the figures
are inside the file, nothing is fetched) and the figures as PNG files for slides: card_run.png, card_prefill.png,
card_decode.png, card_states.png. Without --out it writes into the run folder; a run folder of an earlier session is
evidence, so give --out for those. A run folder from before session 11 still renders; what it did not record says
"not recorded". collect() is the data of the card and needs no matplotlib; the figures do (it is in the repo's .venv,
and build_for_run falls back to that Python when this one has none).
Colors come from palette.py: a color means one thing on every device, in every figure."""
import argparse
import base64
import html
import io
import json
import subprocess
import sys
from pathlib import Path

from . import palette, runconfig, timeline

ROOT = Path(__file__).resolve().parents[3]
FILES = ("run_card.html", "card_run.png", "card_prefill.png", "card_decode.png", "card_states.png")
DECODE_STEPS = 5
MAX_FLIGHTS = 400
NR = "not recorded"


# ---- data ------------------------------------------------------------------------------------------------------------------
def link_table(flights: dict, warm: set, probe: dict | None, unmatched: list) -> list[dict]:
    """Per directed link, over the counted requests: bytes, frames, time with at least one frame in flight, MB/s over
    that time, and the probe's MB/s for the same direction."""
    from .probe import directed
    pr = directed(probe)
    rows = []
    for key, l in flights.items():
        fr = [f for f in l["frames"] if f[3] not in warm]
        nb = sum(f[2] for f in fr)
        t = timeline.length(timeline.union([(f[0], f[1]) for f in fr]))
        ok = key not in unmatched
        rows.append({"link": key, "from": l["from"], "to": l["to"], "bytes": nb, "frames": len(fr),
                     "in_flight_ms": t / 1e6 if ok else None, "in_flight_ms_mean": (sum(f[1] - f[0] for f in fr) / len(fr) / 1e6) if fr and ok else None,
                     "mb_per_s_in_flight": nb / 1e6 / (t / 1e9) if ok and t > 0 else None,
                     "probe_mb_per_s": (pr.get(key) or {}).get("mb_per_s"), "probe_rtt_min_ms": ((pr.get(key) or {}).get("rtt_min_ns") or 0) / 1e6 if key in pr else None,
                     "matched": ok})
    return rows


def clock_table(rec: dict, bounds: dict) -> list[dict]:
    rows = []
    for name, c in (rec.get("clock") or {}).items():
        st, en, dr, os_ = c.get("start") or {}, c.get("end") or {}, c.get("drift") or {}, c.get("os") or {}
        rows.append({"rank": name, "host": c.get("host"), "offset_start_ms": st.get("offset_mono_ns", 0) / 1e6 if st else None,
                     "offset_end_ms": en.get("offset_mono_ns", 0) / 1e6 if en else None, "drift_ppm": dr.get("ppm"),
                     "rtt_start_ms": st.get("rtt_ns", 0) / 1e6 if st else None, "rtt_end_ms": en.get("rtt_ns", 0) / 1e6 if en else None,
                     "bound_ms": bounds[name] / 1e6 if bounds.get(name) is not None else None,
                     "os_gap_ms": os_["gap_ns"] / 1e6 if os_.get("gap_ns") is not None else None,
                     "os_bound_ms": os_["os_bound_ns"] / 1e6 if os_.get("os_bound_ns") is not None else None,
                     "same_host": bool(os_.get("same_host"))})
    return rows


def zoom_prefill(ph: dict) -> dict | None:
    """The prefill of one counted request: the one with the longest prompt (the first of them)."""
    c = [r for r in ph["requests"] if not r["warmup"] and r["prefill"]]
    if not c:
        return None
    r = max(c, key=lambda r: (r["prompt_n"] or 0, -r["req"]))
    return {"t0": r["prefill"]["start_ns"], "t1": r["prefill"]["end_ns"], "req": r["req"], "rid": r["rid"], "prompt_n": r["prompt_n"]}


def zoom_decode(run: dict, requests: list | None, n: int = DECODE_STEPS) -> dict | None:
    """n decode steps in the middle of the counted request with the most decode steps, as the coordinator saw them."""
    warm = timeline.warmup_reqs(requests)
    steps: dict[int, dict[int, list]] = {}
    for e in run["ranks"][0]["events"]:
        if e["step"] >= 0 and e["tokens"] == 1 and e["req"] not in warm:
            iv = steps.setdefault(e["req"], {}).setdefault(e["step"], [e["t0"], e["t1"]])
            iv[0], iv[1] = min(iv[0], e["t0"]), max(iv[1], e["t1"])
    if not steps:
        return None
    req = max(steps, key=lambda r: (len(steps[r]), -r))
    order = sorted(steps[req])
    a = max(0, len(order) // 2 - n // 2)
    pick = order[a:a + n]
    rid = next((r.get("rid") for r in requests or [] if r["req"] == req), None)
    return {"t0": steps[req][pick[0]][0], "t1": steps[req][pick[-1]][1], "req": req, "rid": rid, "steps": len(pick),
            "starts": [steps[req][s][0] for s in pick], "of": len(order)}


def collect(run_dir: str | Path) -> dict:
    """Everything the card shows, as plain data. `draw` holds the interval lists for the figures (not for JSON)."""
    d = Path(run_dir)
    rec = json.loads((d / "record.json").read_text())
    clocks, requests = rec.get("clock"), rec.get("requests")
    cfg = runconfig.config_of(rec)
    data = {"run_id": rec.get("run_id"), "date": rec.get("date"), "outcome": rec.get("outcome"), "config": cfg,
            "split_words": runconfig.SPLIT_WORDS.get(cfg["split"], cfg["split"]), "options_words": runconfig.options_words(cfg["options"]),
            "link_probe": rec.get("link_probe"), "throughput": rec.get("throughput"), "frames": rec.get("frames"),
            "shipping": rec.get("shipping"), "load_s": rec.get("load_s"), "warmup": rec.get("warmup"), "cold_cache": rec.get("cold_cache"),
            "prompts": [{"id": p.get("id"), "kind": p.get("kind"), "prompt_n": p.get("prompt_n"), "tokens": len(p.get("tokens") or []),
                         "ms_per_step": p.get("ms_per_step")} for p in rec.get("prompts") or []],
            "ranks": [{"name": r.get("name"), "load_s": r.get("load_s")} for r in rec.get("ranks") or []],
            "stored_busy_share": {k: v.get("busy_share") for k, v in ((((rec.get("timeline") or {}) if isinstance(rec.get("timeline"), dict) else {})
                                                                      .get("overlap") or {}).get("per_device") or {}).items()},
            "has_timeline": False, "phases": None, "partition": None, "links": [], "clocks": clock_table(rec, {}), "zoom": {}, "draw": {}}
    run = timeline.load(d, clocks)
    if not run["ranks"]:
        return data
    flights = timeline.in_flight(run)
    part = timeline.partition(run, requests, clocks, flights, intervals=True)
    ph = timeline.phases(run, requests)
    warm = timeline.warmup_reqs(requests)
    dev_of = {rk["meta"]["rank"]: f"{rk['meta']['host']} {rk['meta']['device']}" for rk in run["ranks"]}
    draw = {"intervals": {}, "flights": [(dev_of[l["from"]], dev_of[l["to"]], f[0], f[1]) for l in flights.values()
                                         if l["from"] in dev_of and l["to"] in dev_of and dev_of[l["from"]] != dev_of[l["to"]] for f in l["frames"]]}
    if part:
        for name, row in part["per_device"].items():
            draw["intervals"][name] = row.pop("intervals")
    data.update({"has_timeline": True, "phases": ph, "partition": part, "draw": draw,
                 "links": link_table(flights, warm, rec.get("link_probe"), part["unmatched_links"] if part else []),
                 "clocks": clock_table(rec, part["bounds_ns"] if part else {}),
                 "zoom": {"prefill": zoom_prefill(ph), "decode": zoom_decode(run, requests)},
                 "not_aligned": [rk["meta"]["rank"] for rk in run["ranks"] if not rk["aligned"]]})
    return data


def title_of(data: dict) -> str:
    """The first line of every figure: the split in words, then the hosts in stage order."""
    hosts = []
    for s in data["config"]["stages"]:
        if s["host"] not in hosts:
            hosts.append(s["host"])
    return f"{data['split_words']}  |  hosts: {', '.join(hosts)}  |  {data['options_words']}"


# ---- figures (matplotlib) ---------------------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": palette.GRID, "axes.labelcolor": palette.TEXT, "text.color": palette.TEXT,
                         "xtick.color": palette.TEXT_2, "ytick.color": palette.TEXT, "axes.titlesize": 10, "axes.titleweight": "bold",
                         "hatch.linewidth": 0.6, "figure.facecolor": palette.SURFACE, "axes.facecolor": palette.SURFACE})
    return plt


def _clean(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=palette.GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def state_handles(states=palette.STATE_ORDER) -> list:
    from matplotlib.patches import Patch
    return [Patch(facecolor=palette.STATE_COLOR[s], hatch=palette.STATE_HATCH[s], edgecolor=palette.SURFACE, linewidth=0, label=palette.STATE_LABEL[s])
            for s in states]


def draw_device_rows(ax, intervals: dict, labels: dict, t0: float, t1: float, flights: list | None = None, unit: float = 1e6,
                     height: float = 0.62) -> None:
    """One row per device, the five states as bands between t0 and t1 (x in ms from t0). `flights`: frames between
    two devices, drawn as a thin line from the sender's row at the send start to the receiver's row at the arrival."""
    names = list(intervals)
    ypos = {n: len(names) - 1 - i for i, n in enumerate(names)}
    for n in names:
        for st in palette.STATE_ORDER:
            segs = [((max(a, t0) - t0) / unit, (min(b, t1) - max(a, t0)) / unit) for a, b in intervals[n].get(st, []) if b > t0 and a < t1]
            if segs:
                ax.broken_barh(segs, (ypos[n] - height / 2, height), facecolors=palette.STATE_COLOR[st], hatch=palette.STATE_HATCH[st],
                               edgecolor=palette.SURFACE, linewidth=0)
    shown = [f for f in flights or [] if f[3] > t0 and f[2] < t1 and f[0] in ypos and f[1] in ypos]
    if len(shown) <= MAX_FLIGHTS:
        for a, b, fa, fb in shown:
            up = ypos[b] > ypos[a]
            ya = ypos[a] + (height / 2 if up else -height / 2)
            yb = ypos[b] - (height / 2 if up else -height / 2)
            ax.annotate("", xy=((min(fb, t1) - t0) / unit, yb), xytext=((max(fa, t0) - t0) / unit, ya),
                        arrowprops={"arrowstyle": "-|>", "color": palette.FLIGHT, "linewidth": 0.6, "alpha": 0.55, "mutation_scale": 6})
    ax.set_yticks([ypos[n] for n in names])
    ax.set_yticklabels([labels.get(n, n) for n in names])
    ax.set_xlim(0, (t1 - t0) / unit)
    ax.set_ylim(-0.6, len(names) - 0.4)
    _clean(ax)


def device_labels(data: dict) -> dict:
    """Row label of a device: its name and the layers its ranks hold, in stage order."""
    out = {}
    for name, row in (data["partition"] or {}).get("per_device", {}).items():
        lay = [f"{s['layers'][0]}-{s['layers'][1] - 1}" for s in data["config"]["stages"] if s["rank"] in row["ranks"] and s.get("layers")]
        out[name] = f"{name}\n{len(row['ranks'])} rank{'s' if len(row['ranks']) > 1 else ''}" + (f", layers {', '.join(dict.fromkeys(lay))}" if lay else "")
    return out


def fig_zoom(data: dict, which: str):
    plt = _plt()
    z = (data.get("zoom") or {}).get(which)
    iv = data["draw"].get("intervals") or {}
    fig, ax = plt.subplots(figsize=(11, 1.1 + 0.75 * max(len(iv), 1)))
    if not z or not iv:
        ax.text(0.5, 0.5, f"{which}: {NR}", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig
    pad = (z["t1"] - z["t0"]) * 0.02
    t0, t1 = z["t0"] - pad, z["t1"] + pad
    draw_device_rows(ax, iv, device_labels(data), t0, t1, data["draw"].get("flights"))
    if which == "decode":
        for s in z["starts"]:
            ax.axvline((s - t0) / 1e6, color=palette.TEXT_2, linewidth=0.6, linestyle=":")
        what = f"{z['steps']} decode steps in the middle of request {z['rid']} (dotted: step starts at the coordinator)"
    else:
        what = f"prefill of request {z['rid']} ({z['prompt_n']} prompt tokens)"
    ax.set_xlabel("time (ms), coordinator clock")
    ax.set_title(f"{title_of(data)}\n{what}", loc="left")
    fig.legend(handles=state_handles(), loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def _lanes(spans: list) -> list:
    """Give overlapping spans of one row their own lanes. spans: (t0, t1, ...) sorted by t0. Returns the lane of each."""
    ends, out = [], []
    for s in spans:
        for i, e in enumerate(ends):
            if s[0] >= e:
                ends[i] = s[1]
                out.append(i)
                break
        else:
            ends.append(s[1])
            out.append(len(ends) - 1)
    return out


def fig_run(data: dict):
    """The whole run on one time axis: what every process did outside the steps, and every request's prefill and decode."""
    plt = _plt()
    ph = data["phases"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    if not ph or not ph.get("run"):
        ax.text(0.5, 0.5, f"phases: {NR}", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return fig
    t0, t1 = ph["run"]["start_ns"], ph["run"]["end_ns"]
    x = lambda t: (t - t0) / 1e9
    rows = []                       # (label, [(start, end, color, hatch, text)])
    by_rank: dict[str, list] = {}
    for s in ph["spans"]:
        kind = "teardown" if s["name"] == "teardown" else ("warmup" if s["name"] == "warmup" else "setup")
        text = f"ship to {s['to']}" if s["name"] == "ship" and s.get("to") else s["name"]
        by_rank.setdefault(f"{s['rank']} ({s['host']})", []).append((s["start_ns"], s["end_ns"], palette.PHASE_COLOR[kind], None, text))
    for label, spans in by_rank.items():
        rows.append((label, sorted(spans)))
    slots: dict[int, list] = {}
    for r in ph["requests"]:
        for k in ("prefill", "decode"):
            if r[k]:
                slots.setdefault(r["slot"], []).append((r[k]["start_ns"], r[k]["end_ns"], palette.PHASE_COLOR["warmup" if r["warmup"] else k], None, ""))
    for sl, spans in sorted(slots.items()):
        rows.append((f"requests, slot {sl}", sorted(spans)))
    y, ticks = 0.0, []
    for label, spans in rows:
        lanes = _lanes(spans)
        n = max(lanes) + 1 if lanes else 1
        h = 0.8 / n
        for (a, b, color, hatch, text), ln in zip(spans, lanes):
            ax.broken_barh([(x(a), max(x(b) - x(a), 0))], (y - 0.4 + ln * h, h * 0.92), facecolors=color, hatch=hatch, edgecolor=palette.SURFACE, linewidth=0.4)
            if text and (b - a) / (t1 - t0) > 0.06:
                ax.text(x(a) + (x(b) - x(a)) / 2, y - 0.4 + ln * h + h * 0.46, text, ha="center", va="center", fontsize=7, color="white", clip_on=True)
        ticks.append((y, label))
        y -= 1.0
    if ph.get("inference"):
        ax.axvspan(x(ph["inference"]["start_ns"]), x(ph["inference"]["end_ns"]), color=palette.GRID, alpha=0.5, linewidth=0, zorder=0)
        ax.text(x(ph["inference"]["start_ns"]), 0.55, " inference window", fontsize=8, color=palette.TEXT_2, va="bottom")
    ax.set_yticks([t for t, _ in ticks])
    ax.set_yticklabels([l for _, l in ticks])
    ax.set_ylim(y + 0.4, 0.95)
    ax.set_xlim(0, x(t1))
    ax.set_xlabel("time since the first recorded span (s), coordinator clock")
    note = "" if ph["recorded"] else f"   (setup and teardown: {NR})"
    ax.set_title(f"{title_of(data)}\nthe whole run{note}", loc="left")
    _clean(ax)
    from matplotlib.patches import Patch
    keys = [k for k in ("setup", "warmup", "prefill", "decode", "teardown") if ph["recorded"] or k in ("prefill", "decode")]
    fig.legend(handles=[Patch(facecolor=palette.PHASE_COLOR[k], label=palette.PHASE_LABEL[k]) for k in keys], loc="lower center", ncol=len(keys),
               frameon=False, fontsize=8)
    fig.set_size_inches(11, 1.6 + 0.5 * len(rows))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


def draw_state_bars(ax, per_device: dict, key: str, labels: dict | None = None, totals: bool = True) -> None:
    """One stacked bar per device: the five states as a share of the window `key` (window, prefill or decode)."""
    names = list(per_device)
    for i, n in enumerate(names):
        row, left, y = per_device[n][key], 0.0, len(names) - 1 - i
        for st in palette.STATE_ORDER:
            w = (row["share"][st] or 0) * 100
            if w > 0:
                ax.barh(y, w, left=left, height=0.56, color=palette.STATE_COLOR[st], hatch=palette.STATE_HATCH[st], edgecolor=palette.SURFACE, linewidth=1.2)
                if w >= 7:
                    ax.text(left + w / 2, y, f"{w:.0f}", ha="center", va="center", fontsize=7.5,
                            color="white" if st in ("compute", "transfer", "peer_wait") else palette.TEXT)
            left += w
        if totals and row["window_ns"]:
            g = row["groups_share"]
            ax.text(101.5, y, f"compute {g['compute'] * 100:.0f}%  comm. {g['communication'] * 100:.0f}%  idle {g['idle'] * 100:.0f}%",
                    va="center", fontsize=7.5, color=palette.TEXT)
    ax.set_yticks([len(names) - 1 - i for i in range(len(names))])
    ax.set_yticklabels([(labels or {}).get(n, n) for n in names])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(names) - 0.4)
    _clean(ax)


def fig_states(data: dict):
    plt = _plt()
    part = data["partition"]
    n = len(part["per_device"]) if part else 1
    height = 1.75 + 0.42 * n
    fig, axs = plt.subplots(1, 3, figsize=(11, height), sharey=True)
    if not part:
        for ax in axs:
            ax.axis("off")
        axs[0].text(0, 0.5, f"device states: {NR}", va="center")
        return fig
    titles = {"window": f"inference window ({part['window']['ms'] / 1000:.2f} s)", "prefill": f"prefill steps ({part['phase_window_ms']['prefill'] / 1000:.2f} s)",
              "decode": f"decode steps ({part['phase_window_ms']['decode'] / 1000:.2f} s)"}
    for ax, key in zip(axs, ("window", "prefill", "decode")):
        draw_state_bars(ax, part["per_device"], key, totals=False)
        ax.set_title(titles[key], loc="left", fontsize=9, fontweight="normal")
        ax.set_xlabel("share of the time (%)")
    fig.suptitle(f"{title_of(data)}\nwhere the time of each device went", x=0.01, y=1 - 0.08 / height, ha="left", va="top", fontsize=10,
                 fontweight="bold")
    fig.legend(handles=state_handles(), loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.075, right=0.985, wspace=0.09, top=1 - 0.78 / height, bottom=0.82 / height)
    return fig


def png_bytes(fig, dpi: int = 150) -> bytes:
    plt = _plt()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


# ---- page --------------------------------------------------------------------------------------------------------------------
CSS = """
:root { %s --text: #191919; --text2: #666666; --line: #e4e6ea; --surface: #ffffff; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--surface); color: var(--text); font: 14px/1.45 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 20px 16px 48px; }
h1 { font-size: 20px; margin: 0 0 2px; } h2 { font-size: 15px; margin: 28px 0 8px; padding-top: 12px; border-top: 1px solid var(--line); }
.sub { color: var(--text2); margin: 0 0 12px; } .warn { background: #fff4e5; border-left: 3px solid #f47230; padding: 6px 10px; margin: 8px 0; }
.kv { display: grid; grid-template-columns: max-content 1fr; gap: 2px 14px; margin: 8px 0; } .kv dt { color: var(--text2); } .kv dd { margin: 0; }
img { max-width: 100%%; height: auto; display: block; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-size: 12.5px; margin: 6px 0; font-variant-numeric: tabular-nums; }
th, td { padding: 3px 9px; text-align: right; border-bottom: 1px solid var(--line); white-space: nowrap; }
th { color: var(--text2); font-weight: 600; } td:first-child, th:first-child { text-align: left; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: baseline; }
.note { color: var(--text2); font-size: 12.5px; margin: 4px 0; }
""" % palette.css_vars()


def esc(x) -> str:
    return html.escape(str(x))


def num(v, digits: int = 1, unit: str = "") -> str:
    if v is None:
        return "-"
    return f"{v:,.{digits}f}{unit}"


def table(head: list, rows: list) -> str:
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def img(png: bytes, alt: str) -> str:
    return f'<img alt="{esc(alt)}" src="data:image/png;base64,{base64.b64encode(png).decode()}">'


def swatch(state: str) -> str:
    return f'<span class="sw" style="background: var(--state-{state.replace("_", "-")})"></span>{esc(palette.STATE_LABEL[state])}'


def header_html(data: dict) -> str:
    c = data["config"]
    stages = "; ".join(f"{s['rank']} on {s['host']} {s['device']}" + (f" layers {s['layers'][0]} to {s['layers'][1] - 1}" if s.get("layers") else "")
                       + (" (TP group of %d)" % s["group_size"] if (s.get("group_size") or 1) > 1 else "") for s in c["stages"])
    pr = c.get("link_probe")
    probe = (f"{pr['links']} links, {num(pr['mb_per_s_min'])} to {num(pr['mb_per_s_max'])} MB/s, round trip at most {num(pr['rtt_min_ns_max'] / 1e6, 2)} ms"
             if pr else NR)
    bounds = [(r["rank"], r["bound_ms"]) for r in data["clocks"] if r["bound_ms"] is not None and r["bound_ms"] > 0]
    bound = ", ".join(f"{n} {num(b, 3)} ms" for n, b in bounds) or ("one process" if len(c["stages"]) == 1 else NR)
    w = c["workload"]
    tp = data.get("throughput") or {}
    kv = [("model", f"{esc(c['model']['key'])} <span class='note'>sha256 {esc((c['model']['sha256'] or NR)[:16])}</span>"),
          ("split", f"<b>{esc(data['split_words'])}</b>"), ("ranks in stage order", esc(stages)),
          ("options", esc(data["options_words"])),
          ("workload", esc(w.get("name") or NR) + (f" <span class='note'>sha256 {esc(w['id'][:16])}</span>" if w.get("file") else "")
           + (f", {c['warmup']} warm-up request{'s' if c['warmup'] != 1 else ''}" if c.get("warmup") else "")),
          ("slice cache", esc(c.get("cache") or NR)), ("network (operator's label)", esc(c.get("network") or NR)), ("link probe", esc(probe)),
          ("clock bound per rank", esc(bound)),
          ("whole system", f"{num(tp.get('tokens_per_s'), 2)} tokens per second over {num(tp.get('wall_s'), 1)} s (all counted requests, prefill included)" if tp else NR),
          ("git", esc((c.get("git") or NR)[:12])), ("run", f"{esc(data['run_id'])}, {esc(data['date'])}, outcome {esc(data['outcome'])}")]
    return '<dl class="kv">' + "".join(f"<dt>{k}</dt><dd>{v}</dd>" for k, v in kv) + "</dl>"


def partition_html(data: dict) -> str:
    part = data["partition"]
    if not part:
        return f'<p class="note">Device states: {NR} (the run has no timeline files).</p>'
    out = []
    for key, name in (("window", "inference window"), ("prefill", "prefill steps"), ("decode", "decode steps")):
        rows = []
        for dev, row in part["per_device"].items():
            r = row[key]
            cells = [esc(dev)]
            for st in palette.STATE_ORDER:
                cells += [num(r["ns"][st] / 1e6), num((r["share"][st] or 0) * 100, 1, "%")]
            g = r["groups_share"]
            cells += [num(r["window_ns"] / 1e6), num((g["compute"] or 0) * 100, 1, "%"), num((g["communication"] or 0) * 100, 1, "%"),
                      num((g["idle"] or 0) * 100, 1, "%"), num(r["hidden_comm_ns"] / 1e6) if r["hidden_comm_ns"] is not None else "-",
                      num(r["near_split_ns"] / 1e6), "yes" if r["exact"] else "<b>NO</b>"]
            rows.append(cells)
        head = ["device"] + [x for st in palette.STATE_ORDER for x in (swatch(st) + " ms", "%")] + \
               ["window ms", "compute", "communication", "idle", "hidden comm. ms", "near the split ms", "parts add up"]
        out.append(f"<h3 style='font-size:13px;margin:14px 0 2px'>{name}</h3>" + table(head, rows))
    notes = ["Compute utilization is the compute share. Communication is transfer plus wait with data in flight. Idle is wait for a peer plus idle.",
             "Hidden comm.: compute time during which the device's own frames were being copied, sent or in flight.",
             "Near the split: wait time within one clock bound of the point that divides the two kinds of wait."]
    if part["unmatched_links"]:
        notes.append(f"<b>Links whose frames could not be matched: {esc(', '.join(part['unmatched_links']))}. Their wait time is counted as wait with data in flight.</b>")
    if part.get("async_send"):
        notes.append("This run sent in the background: compute is the time of the compute thread, not of the device (docs/MEASUREMENT.md section 3.1).")
    return "".join(out) + "".join(f'<p class="note">{n}</p>' for n in notes)


def links_html(data: dict) -> str:
    if not data["links"]:
        return f'<p class="note">Links: {NR}.</p>'
    rows = [[esc(l["link"]), f"{l['bytes']:,}", f"{l['frames']:,}", num(l["in_flight_ms"]), num(l["in_flight_ms_mean"], 3), num(l["mb_per_s_in_flight"], 2),
             num(l["probe_mb_per_s"], 1) if l["probe_mb_per_s"] is not None else NR, num(l["probe_rtt_min_ms"], 3) if l["probe_rtt_min_ms"] is not None else NR]
            for l in data["links"]]
    return table(["link", "bytes", "frames", "time in flight ms", "mean per frame ms", "MB/s while in flight", "probe MB/s", "probe round trip ms"], rows) + \
        '<p class="note">Counted requests only. A frame is in flight from the start of its send to the moment the receiver has read it. ' \
        'MB/s while in flight is far below the probe when frames are small: a small frame spends its time waiting to be read, not on the wire.</p>'


def clocks_html(data: dict) -> str:
    if not data["clocks"]:
        return f'<p class="note">Clocks: {NR}.</p>'
    rows = [[esc(r["rank"]), esc(r["host"]), num(r["offset_start_ms"], 3), num(r["offset_end_ms"], 3), num(r["drift_ppm"], 1), num(r["rtt_start_ms"], 3),
             num(r["rtt_end_ms"], 3), num(r["bound_ms"], 3), "same host" if r["same_host"] else num(r["os_gap_ms"], 2), num(r["os_bound_ms"], 1)]
            for r in data["clocks"]]
    return table(["rank", "host", "offset at start ms", "offset at end ms", "drift ppm", "round trip at start ms", "round trip at end ms",
                  "bound ms", "gap to the OS level ms", "OS level bound ms"], rows) + \
        '<p class="note">Offset: the rank\'s raw monotonic clock minus the coordinator\'s. Bound: half the larger round trip. ' \
        'Times before the first and after the last measurement are extrapolated with the same drift.</p>'


def phases_html(data: dict) -> str:
    ph = data["phases"]
    if not ph:
        return f'<p class="note">Phases: {NR}.</p>'
    t0 = ph["run"]["start_ns"] if ph.get("run") else 0
    rows = []
    for s in ph["spans"]:
        extra = ", ".join(f"{k} {v:,}" if isinstance(v, int) and not isinstance(v, bool) else f"{k} {v}" for k, v in s.items()
                          if k not in ("name", "rank", "host", "start_ns", "end_ns", "ms"))
        rows.append([esc(s["name"]), esc(f"{s['rank']} ({s['host']})"), num((s["start_ns"] - t0) / 1e6), num((s["end_ns"] - t0) / 1e6), num(s["ms"]), esc(extra)])
    for k in ("setup", "inference", "teardown"):
        if ph.get(k):
            rows.append([f"<b>{k}</b>", "run", num((ph[k]["start_ns"] - t0) / 1e6), num((ph[k]["end_ns"] - t0) / 1e6), num(ph[k]["ms"]), ""])
    spans = table(["phase", "process", "start ms", "end ms", "duration ms", ""], rows) if rows else ""
    if not ph["recorded"]:
        spans = f'<p class="note">Setup and teardown spans: {NR} (a run from before session 11).</p>' + spans
    rq = [[esc(r["rid"]), "warm-up" if r["warmup"] else "counted", r["slot"], r["prompt_n"] if r["prompt_n"] is not None else "-",
           r["n_gen"] if r["n_gen"] is not None else "-", num(r["prefill"]["ms"]) if r["prefill"] else "-", num(r["decode"]["ms"]) if r["decode"] else "-"]
          for r in ph["requests"]]
    return spans + (table(["request", "", "slot", "prompt tokens", "tokens out", "prefill ms", "decode ms"], rq) if rq else "")


def page(data: dict, figs: dict) -> str:
    warn = ""
    if data.get("not_aligned"):
        warn += f'<p class="warn">No clock measurement for {esc(", ".join(data["not_aligned"]))}: their times are not aligned.</p>'
    part = data["partition"]
    if part and not part["exact"]:
        warn += '<p class="warn">The parts of a partition do not add up to its window. Do not use these numbers.</p>'
    body = [f"<h1>Run card: {esc(data['run_id'])}</h1>", f'<p class="sub">{esc(title_of(data))}</p>', warn, header_html(data),
            "<h2>The whole run</h2>", img(figs["run"], "phases of the whole run on one time axis"), phases_html(data),
            "<h2>Prefill of one request</h2>", img(figs["prefill"], "device states during the prefill of one request"),
            "<h2>Five decode steps</h2>", img(figs["decode"], "device states during five decode steps"),
            '<p class="note">Every device row uses the same time scale. A thin arrow is one frame between two devices, from the start of its send to its arrival.</p>',
            "<h2>Where the time of each device went</h2>", img(figs["states"], "stacked bar of the five states per device"), partition_html(data),
            "<h2>Links</h2>", links_html(data), "<h2>Clocks</h2>", clocks_html(data)]
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">' \
           f"<title>Run card {esc(data['run_id'])}</title><style>{CSS}</style></head><body><main>{''.join(body)}</main></body></html>"


# ---- entry -------------------------------------------------------------------------------------------------------------------
def build(run_dir: str | Path, out_dir: str | Path | None = None) -> dict:
    """Write the card and its PNG files. Needs matplotlib (ImportError without it)."""
    data = collect(run_dir)
    out = Path(out_dir) if out_dir else Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    figs = {"run": png_bytes(fig_run(data)), "prefill": png_bytes(fig_zoom(data, "prefill")), "decode": png_bytes(fig_zoom(data, "decode")),
            "states": png_bytes(fig_states(data))}
    for k, b in figs.items():
        (out / f"card_{k}.png").write_bytes(b)
    (out / "run_card.html").write_text(page(data, figs))
    part = data["partition"]
    return {"files": list(FILES), "dir": str(out), "python": sys.executable, "exact": part["exact"] if part else None,
            "has_timeline": data["has_timeline"]}


def build_for_run(run_dir: str | Path) -> dict:
    """The card of a run just recorded. Never raises. When this Python has no matplotlib, the repo's .venv builds it."""
    try:
        return build(run_dir)
    except ImportError as e:
        alt = ROOT / ".venv" / "bin" / "python"
        if not alt.exists():
            return {"error": f"{e}; no {alt} to fall back to. Run the card module with a Python that has matplotlib"}
        try:
            r = subprocess.run([str(alt), "-m", "nocturne.engines.torch_tp.card", str(run_dir)], cwd=ROOT, capture_output=True, text=True, timeout=600)
        except (OSError, subprocess.SubprocessError) as e2:
            return {"error": f"{type(e2).__name__}: {e2}"}
        if r.returncode:
            return {"error": (r.stderr or r.stdout).strip()[-400:]}
        return {"files": list(FILES), "dir": str(run_dir), "python": str(alt)}
    except Exception as e:      # noqa: BLE001 - a broken card must not lose the run
        return {"error": f"{type(e).__name__}: {e}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="where to write (default: the run folder)")
    a = ap.parse_args(argv)
    if not (Path(a.run_dir) / "record.json").exists():
        print(f"no record.json in {a.run_dir}")
        return 1
    res = build(a.run_dir, a.out)
    print(f"wrote {', '.join(res['files'])} into {res['dir']}" + ("" if res["exact"] in (True, None) else "; THE PARTS DO NOT ADD UP"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
