"""Session 13, M4: the planner's link probe (linkprofile.measure_pair) between two hosts, the listener on each side in turn.
Usage: python m4_link.py --a m5 --b surface --out records/m4_link_surface.json [--repeats 3] [--mib 8] [--port 50078]
Runs on the operator. The port must be one the firewall of both hosts lets in (50070 to 50079 on a joined host)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nocturne.engines.torch_tp import linkprofile  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--mib", type=int, default=8)
    ap.add_argument("--port", type=int, default=50078)
    a = ap.parse_args()
    peers = yaml.safe_load(open(os.path.expanduser("~/.nocturne/peers.yaml")))
    rows = []
    for rep in range(1, a.repeats + 1):
        for x, y in ((a.a, a.b), (a.b, a.a)):
            row = {"probe_on": x, "listener_on": y, "repeat": rep, "time": time.time(), "mib": a.mib, "port": a.port}
            try:
                res = linkprofile.measure_pair(x, y, peers, a.port, a.mib)
                row["raw"] = res
                row["links"] = {f"{p} -> {q}": v for (p, q), v in linkprofile.directed(x, y, res).items()}
                d = row["links"]
                print(f"r{rep} probe on {x}, listener on {y}: round trip {res['rtt_median_ns'] / 1e6:.2f} ms (min {res['rtt_min_ns'] / 1e6:.2f}), "
                      f"{x} -> {y} {d[f'{x} -> {y}']['mb_per_s']:.1f} MB/s, {y} -> {x} {d[f'{y} -> {x}']['mb_per_s']:.1f} MB/s", flush=True)
            except Exception as e:  # noqa: BLE001 - a failed probe is a result
                row["error"] = f"{type(e).__name__}: {e}"[:500]
                print(f"r{rep} probe on {x}, listener on {y}: {row['error']}", flush=True)
            rows.append(row)
            time.sleep(2)
    Path(a.out).write_text(json.dumps({"a": a.a, "b": a.b, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
