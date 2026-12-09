"""Explorer export (session 14, C1): one page, no network, with the two lanes per device of one or more recorded runs.
Usage: python -m nocturne.engines.torch_tp.explorer RUN_DIR [RUN_DIR ...] --out FILE.html [--req N]
Per run: the whole inference window when it has at most EXPLORER_MAX spans, else one request (--req, or the request
with the longest decode), and the page says which. The page draws with lanes.js and the colors of palette.py, as
timeline.html and the dashboard run page do, and has the same table under the timeline. The run folders are read only.
docs/MEASUREMENT.md section 23."""
import argparse
import json
import sys
from pathlib import Path

from . import timeline

TEMPLATE = Path(__file__).with_name("explorer_page.html")
EXPLORER_MAX = 400000


def export(run_dir: str | Path, req: int | None = None, limit: int = EXPLORER_MAX) -> dict:
    """The page data of one run: a title, a line about it, the lanes, the table."""
    d = Path(run_dir)
    rec = json.loads((d / "record.json").read_text())
    clocks, requests = rec.get("clock"), rec.get("requests")
    run = timeline.load(d, clocks)
    if not run["ranks"]:
        raise ValueError(f"{d}: no timeline_*.jsonl.gz (the run was recorded without --timeline)")
    asyn = bool((rec.get("overlap") or {}).get("async_send") or (rec.get("args") or {}).get("async_send"))
    part = timeline.partition(run, requests, clocks, intervals=True, async_send=asyn)
    if not part:
        raise ValueError(f"{d}: the run has no inference window")
    tab = timeline.device_table(part, timeline.critical_compute(run, requests), timeline.frame_check(run))
    spans = sum(len(rk["events"]) for rk in run["ranks"])
    if req is None and spans <= limit:
        lanes, scope = timeline.lanes_data(run, part, requests), "the inference window of the run"
    else:
        iv, warm = timeline.request_intervals(run, requests), timeline.warmup_reqs(requests)
        if req is None:
            req = max((q for q in iv if q not in warm), key=lambda q: (iv[q]["decode"][1] - iv[q]["decode"][0]) if iv[q].get("decode") else 0)
        sc = timeline.lanes_scope(run, requests, req, 10 ** 12)
        if not sc:
            raise ValueError(f"{d}: no request {req}")
        lanes, scope = timeline.lanes_data(run, part, requests, sc[:2], sc[2]), f"request {req} ({spans:,} spans in the run, more than {limit:,})"
    cfg, tp = rec.get("config") or {}, rec.get("throughput") or {}
    about = [x for x in ((rec.get("model") or {}).get("key"), cfg.get("split"), (rec.get("placement") or {}).get("file"), rec.get("date"),
                         f"{tp['tokens_per_s']:.2f} tokens per second" if tp.get("tokens_per_s") else None, rec.get("outcome")) if x]
    return {"id": rec.get("run_id") or d.name, "about": " · ".join(about), "scope": scope, "lanes": lanes, "table": timeline.table_page(tab)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--req", type=int, help="show this request of every run")
    a = ap.parse_args(argv)
    runs = []
    for d in a.run_dirs:
        try:
            runs.append(export(d, a.req))
        except (OSError, ValueError) as e:
            print(f"left out: {e}")
    if not runs:
        return 1
    out = Path(a.out)
    out.write_text(timeline.fill_page(TEMPLATE.read_text(), {"runs": runs}))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB): " + ", ".join(f"{r['id']} ({r['lanes']['blocks']:,} blocks, {r['scope']})" for r in runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
