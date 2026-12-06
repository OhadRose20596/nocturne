"""Session 13, M1 and M2: the planner's compute benchmark (profile.bench) on one host, per model shape, compute dtype, residency and thread count.
Usage: python m1_profile.py --host surface --models <hf dir or gguf> ... --out records/m1_surface.jsonl [--repeats 3] [--threads 4,2,3] [--modes all|best]
Runs on the operator. One JSON line per benchmark: the profile, the mode, the layer bytes, and the light host probe taken right after it."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nocturne.engines.torch_tp import autoplan, hostprobe  # noqa: E402
from nocturne.engines.torch_tp import profile as prof  # noqa: E402

BYTES = {"bfloat16": 2, "float32": 4}


def layer_params(s):
    H, I, nh, nkv, hd = s["hidden"], s["intermediate"], s["n_heads"], s["n_kv_heads"], s["head_dim"]
    return nh * hd * H + 2 * nkv * hd * H + H * nh * hd + 3 * I * H


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", default="", help="comma list; empty: the default of the host")
    ap.add_argument("--modes", default="all", help="all, or a comma list such as bfloat16:chunked,float32:dense")
    ap.add_argument("--timeout", type=float, default=1800.0)
    a = ap.parse_args()
    peers = yaml.safe_load(open(os.path.expanduser("~/.nocturne/peers.yaml")))
    peer = dict(peers["peers"][a.host], name=a.host)
    py = peer["python"]
    threads = [int(t) for t in a.threads.split(",") if t] or [None]
    cells = []
    for model in a.models:
        d = autoplan.dims_of(model)
        shape = prof.shape_of(d)
        modes = autoplan.host_modes(d) if a.modes == "all" else [(m.split(":")[0], None if m.split(":")[1] == "chunked" else "dense") for m in a.modes.split(",")]
        for mode in modes:
            for t in threads:
                cells.append((model, shape, mode, t))
    with open(a.out, "a") as f:
        for rep in range(1, a.repeats + 1):
            for model, shape, mode, t in cells:
                ms = prof.mode_shape(shape, mode[0] if mode[0] != shape["dtype"] else None, mode[1], t)
                row = {"host": a.host, "model": os.path.basename(model.rstrip("/")), "compute_dtype": mode[0], "resident": mode[1] or "chunked",
                       "quantized": shape["kinds"][0]["qtypes"] is not None, "threads_asked": t, "repeat": rep, "start": time.time(),
                       "layer_params": layer_params(shape), "n_layers": shape["n_layers"]}
                try:
                    row["profile"] = prof.run_remote(peer, py, ms, "cpu", contend=True, timeout=a.timeout)
                except Exception as e:  # noqa: BLE001 - a cell that fails is a result
                    row["error"] = f"{type(e).__name__}: {e}"[:600]
                try:
                    row["after"] = hostprobe.run_remote(peer, py, ["--light"], timeout=90.0)
                except Exception as e:  # noqa: BLE001
                    row["after_error"] = f"{type(e).__name__}: {e}"[:300]
                row["s"] = round(time.time() - row["start"], 1)
                f.write(json.dumps(row) + "\n")
                f.flush()
                p = row.get("profile")
                print(f"{row['model']} {mode[0]} {row['resident']} threads {t} r{rep}: "
                      + (f"decode {p['kinds'][0]['decode_ms']:.2f} ms per layer, prefill {p['kinds'][0]['prefill_ms']:.2f} ms per token and layer, "
                         f"head {p['head_ms']:.1f} ms" if p else row["error"]) + f" ({row['s']} s)", flush=True)


if __name__ == "__main__":
    main()
