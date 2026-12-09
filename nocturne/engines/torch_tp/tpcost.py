"""Where the time of one all-reduce goes (session 14, B5). Reads a recorded run. docs/MEASUREMENT.md section 21.
Usage: python -m nocturne.engines.torch_tp.tpcost RUN_DIR [--out DIR]
Per TP group, per rank and per phase (prefill, decode), the parts of one all-reduce as the rank's recorder saw them,
median and 90th percentile in ms:
  compute     the rank's thread works on its partial (since the end of the previous all-reduce)
  sync        the wait for the device before the partial leaves it (runs recorded since session 14; older runs
              have it inside compute)
  copy_out    the partial to the host
  send        the send calls, one per peer
  net_wait    blocked on a peer whose frame was already on its way
  peer_wait   blocked on a peer that had not started to send
  copy_back   the sum, and the sum back to the device
net_wait and peer_wait are split at the start of the peer's send on the coordinator clock; where the clocks cannot
carry that (timeline.split_reliable) the two are given as one part, `wait`. Prints a Markdown table. With --out it
also writes tpcost.json, tpcost.md and tpcost.html (the table and a stacked bar per rank). Nothing is written into the
run folder. Pure reading: no torch."""
import argparse
import html
import json
import statistics
import sys
from pathlib import Path

from . import palette, timeline
from .recorder import CH_SYNC

PARTS = ("compute", "sync", "copy_out", "send", "net_wait", "peer_wait", "copy_back")
LABEL = {"compute": "compute", "sync": "device sync", "copy_out": "copy to the host", "send": "send", "net_wait": "wait, data in flight",
         "peer_wait": "wait, peer has not started to send", "wait": "wait (network or peer)", "copy_back": "sum and copy back", "total": "one all-reduce"}


def all_reduces(events: list) -> list:
    """Pure. The all-reduces of one rank in one step, from its spans in time order (after timeline.mark_waits). Each is
    {part: ns}. An all-reduce starts after the copy back of the previous one and ends with its own copy back. Compute
    after the last all-reduce of the step belongs to none and is dropped. A wait with no mark of its sender's start
    (`s0`) goes to net_wait and the result says so (`unsplit`)."""
    out, cur, state = [], None, "pre"
    for e in sorted((e for e in events if e["kind"] in ("compute", "host_copy", "send", "allreduce_wait")), key=lambda e: e["t0"]):
        d, k = e["t1"] - e["t0"], e["kind"]
        if k == "compute":
            if state in ("wait", "back"):
                out.append(cur)
                cur, state = None, "pre"
            cur = cur or dict.fromkeys(PARTS, 0.0, ) | {"unsplit": 0.0}
            cur["sync" if e.get("ch") == CH_SYNC else "compute"] += d
        elif cur is None:
            continue                            # a copy or a send before any compute of the step: not part of an all-reduce
        elif k == "host_copy":
            if state in ("wait", "back"):
                cur["copy_back"] += d
                state = "back"
            else:
                cur["copy_out"] += d
        elif k == "send":
            cur["send"] += d
            state = "sent"
        else:
            if "s0" in e:
                cut = min(max(e["s0"], e["t0"]), e["t1"])
                cur["peer_wait"] += cut - e["t0"]
                cur["net_wait"] += e["t1"] - cut
            else:
                cur["net_wait"] += d
                cur["unsplit"] += d
            state = "wait"
    if cur is not None and state in ("wait", "back"):
        out.append(cur)
    return out


def quantile(xs: list, q: float) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    i = q * (len(xs) - 1)
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


def collect(run: dict, requests: list | None = None, clocks: dict | None = None) -> dict:
    """{"groups": {stage: {"ranks": {rank: {"host", "device", phase: {"n", "has_sync", "split", part: {"median_ms", "p90_ms", "mean_ms"}}}}}}}.
    A stage with one rank has no all-reduce and is left out. Warm-up requests are left out."""
    unmatched = timeline.mark_waits(run)
    warm = timeline.warmup_reqs(requests)
    part = timeline.partition(run, requests, clocks)
    groups: dict = {}
    names = [rk["meta"]["rank"] for rk in run["ranks"]]
    for rk in run["ranks"]:
        m = rk["meta"]
        stage = timeline.stage_of(m["rank"])
        if sum(1 for n in names if timeline.stage_of(n) == stage) < 2:
            continue
        steps: dict = {}
        for e in rk["events"]:
            if e["step"] >= 0 and e["req"] not in warm:
                steps.setdefault(e["step"], []).append(e)
        by_phase = {"prefill": [], "decode": []}
        for evs in steps.values():
            ph = "decode" if max(e["tokens"] for e in evs) == 1 else "prefill"
            by_phase[ph] += all_reduces(evs)
        dev = (part or {}).get("per_device", {}).get(timeline.device_key(m["host"], m["device"]))
        row = {"host": m["host"], "device": m["device"]}
        for ph, ars in by_phase.items():
            if not ars:
                row[ph] = None
                continue
            split = bool(dev) and timeline.split_reliable(dev[ph]) and not any(a["unsplit"] for a in ars)
            cells = {}
            for p in PARTS + ("wait", "total"):
                xs = [(a["net_wait"] + a["peer_wait"] if p == "wait" else sum(a[k] for k in PARTS) if p == "total" else a[p]) / 1e6 for a in ars]
                cells[p] = {"median_ms": statistics.median(xs), "p90_ms": quantile(xs, 0.9), "mean_ms": statistics.fmean(xs)}
            row[ph] = dict(cells, n=len(ars), has_sync=any(a["sync"] for a in ars), split=split)
        groups.setdefault(stage, {"ranks": {}})["ranks"][m["rank"]] = row
    return {"groups": groups, "unmatched_links": unmatched}


def shown_parts(cell: dict) -> list:
    """The parts a table or a bar shows for one rank and phase: no sync column for a run that has no sync mark, and
    one wait where the split cannot be read."""
    parts = [p for p in PARTS if (p != "sync" or cell["has_sync"])]
    if not cell["split"]:
        parts = [p for p in parts if p not in ("net_wait", "peer_wait")]
        parts.insert(parts.index("copy_back"), "wait")
    return parts


def table_md(data: dict, run_id: str = "") -> str:
    lines = []
    for stage, g in data["groups"].items():
        for ph in ("decode", "prefill"):
            rows = [(name, r) for name, r in g["ranks"].items() if r.get(ph)]
            if not rows:
                continue
            cols = [p for p in PARTS + ("wait",) if any(p in shown_parts(r[ph]) for _, r in rows)]
            cols = [p for p in ("compute", "sync", "copy_out", "send", "net_wait", "peer_wait", "wait", "copy_back") if p in cols]
            lines.append(f"{run_id + ', ' if run_id else ''}group {stage}, {ph} steps: ms per all-reduce, median (90th percentile)")
            lines.append("")
            lines.append("| rank | host | all-reduces | " + " | ".join(LABEL[p] for p in cols) + " | one all-reduce |")
            lines.append("|---|---|---|" + "---|" * (len(cols) + 1))
            for name, r in rows:
                c = r[ph]
                own = shown_parts(c)
                cells = [f"{c[p]['median_ms']:.3f} ({c[p]['p90_ms']:.3f})" if p in own else "" for p in cols]
                lines.append(f"| {name} | {r['host']} {r['device']} | {c['n']} | " + " | ".join(cells) + f" | {c['total']['median_ms']:.3f} ({c['total']['p90_ms']:.3f}) |")
            lines.append("")
    if not lines:
        return "No TP group in this run: no all-reduce to split.\n"
    notes = []
    if any(r.get(ph) and not r[ph]["has_sync"] for g in data["groups"].values() for r in g["ranks"].values() for ph in ("decode", "prefill")):
        notes.append("A rank with no device sync column was recorded before session 14: its sync is inside compute.")
    if any(r.get(ph) and not r[ph]["split"] for g in data["groups"].values() for r in g["ranks"].values() for ph in ("decode", "prefill")):
        notes.append("Where one wait column is filled, the two kinds of wait cannot be told apart at the clock bound of the run (docs/MEASUREMENT.md section 10).")
    notes.append("The median of the whole all-reduce is not the sum of the medians of its parts.")
    return "\n".join(lines + notes) + "\n"


def bars_svg(data: dict, ph: str = "decode") -> str:
    """One stacked bar per rank: the mean ms of every part of an all-reduce (means add up to the mean of the whole)."""
    rows = [(st, name, r) for st, g in data["groups"].items() for name, r in g["ranks"].items() if r.get(ph)]
    if not rows:
        return ""
    top = max(r[ph]["total"]["mean_ms"] for _, _, r in rows) or 1.0
    W, L, R, rh = 980, 210, 90, 26
    H = len(rows) * (rh + 12) + 30
    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Mean time of the parts of one all-reduce, {ph} steps">', palette.svg_patterns()]
    for i, (st, name, r) in enumerate(rows):
        y, x, c = i * (rh + 12) + 4, L, r[ph]
        out.append(f'<text x="0" y="{y + 12}" class="lab">{html.escape(name)}</text><text x="0" y="{y + 25}">{html.escape(r["host"])} {html.escape(r["device"])}</text>')
        for p in shown_parts(c):
            w = c[p]["mean_ms"] / top * (W - L - R)
            if w > 0.3:
                out.append(f'<rect x="{x:.1f}" y="{y}" width="{max(w - 1, 0.5):.1f}" height="{rh}" fill="{palette.TPCOST_FILL[p]}"><title>{LABEL[p]}: {c[p]["mean_ms"]:.3f} ms</title></rect>')
            x += w
        out.append(f'<text x="{x + 6:.1f}" y="{y + 17}" class="lab">{c["total"]["mean_ms"]:.3f} ms</text>')
    out.append(f'<text x="{L}" y="{H - 6}">mean ms per all-reduce, {ph} steps</text></svg>')
    return "".join(out)


def page(data: dict, run_id: str) -> str:
    md = table_md(data, run_id)
    tables, cur = [], []
    for line in md.splitlines():
        if line.startswith("|"):
            cur.append(line)
        else:
            if cur:
                head, rows = cur[0], cur[2:]
                cells = lambda l, t: "".join(f"<{t}>{html.escape(c.strip())}</{t}>" for c in l.strip("|").split("|"))
                tables.append("<table><tr>" + cells(head, "th") + "</tr>" + "".join("<tr>" + cells(r, "td") + "</tr>" for r in rows) + "</table>")
                cur = []
            if line.strip():
                tables.append(f"<p>{html.escape(line)}</p>")
    legend = "".join(f'<span><svg width="14" height="12"><rect width="14" height="12" fill="{palette.TPCOST_FILL[p]}"/></svg> {LABEL[p]}</span>'
                     for p in PARTS + ("wait",))
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>All-reduce cost: {html.escape(run_id)}</title><style>'
            f'body {{ font: 14px/1.45 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; margin: 24px; color: {palette.TEXT}; background: {palette.SURFACE}; }}'
            f'table {{ border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }} th, td {{ padding: 3px 10px; border-bottom: 1px solid {palette.GRID}; text-align: right; }}'
            f'th:first-child, td:first-child {{ text-align: left; }} svg text {{ font-size: 11px; fill: {palette.TEXT_2}; }} svg text.lab {{ font-size: 12px; fill: {palette.TEXT}; }}'
            f'.legend {{ display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 12px; margin: 8px 0; }} p {{ max-width: 90ch; }}</style></head><body>'
            f'<h1 style="font-size:18px">Where the time of one all-reduce goes: {html.escape(run_id)}</h1><svg width="0" height="0">{palette.svg_patterns()}</svg>'
            f'<div class="legend">{legend}</div>{bars_svg(data, "decode")}{bars_svg(data, "prefill")}{"".join(tables)}</body></html>')


def of_run(run_dir: str | Path) -> tuple:
    d = Path(run_dir)
    rec = json.loads((d / "record.json").read_text()) if (d / "record.json").exists() else {}
    run = timeline.load(d, rec.get("clock"))
    if not run["ranks"]:
        raise SystemExit(f"no timeline_*.jsonl.gz in {d}")
    return collect(run, rec.get("requests"), rec.get("clock")), rec.get("run_id") or d.name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="a folder for tpcost.json, tpcost.md and tpcost.html (never the run folder's own files)")
    a = ap.parse_args(argv)
    data, run_id = of_run(a.run_dir)
    md = table_md(data, run_id)
    print(md)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "tpcost.json").write_text(json.dumps(dict(data, run_id=run_id), indent=1))
        (out / "tpcost.md").write_text(md)
        (out / "tpcost.html").write_text(page(data, run_id))
        print(f"wrote {out}/tpcost.json, tpcost.md, tpcost.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
