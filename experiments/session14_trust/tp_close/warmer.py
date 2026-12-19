"""Part 6, S3: a separate process that keeps a GPU awake with tiny kernels, so that no engine file changes.
Usage: PY warmer.py --device mps|cuda [--period-ms 0.3] [--spin] [--size 64] [--seconds 3600] [--out FILE]
One kernel is a matmul of size x size in float32, then a device sync. Between two kernels the process sleeps for the
period (or spins on the clock with --spin). It ends at SIGTERM, SIGINT or after --seconds, and writes what it cost:
kernels, wall seconds, CPU seconds of this process."""
import argparse, json, os, signal, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", required=True, choices=["mps", "cuda"])
    ap.add_argument("--period-ms", type=float, default=0.3)
    ap.add_argument("--spin", action="store_true")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=3600.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    sync = torch.mps.synchronize if a.device == "mps" else torch.cuda.synchronize
    x = torch.randn(a.size, a.size, device=a.device)
    stop = {"now": False}
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.update(now=True))
    period, n, t0, c0 = a.period_ms / 1e3, 0, time.perf_counter(), os.times()
    print("WARMER_READY", flush=True)
    while not stop["now"] and time.perf_counter() - t0 < a.seconds:
        (x @ x)
        sync()
        n += 1
        if period > 0:
            if a.spin:
                end = time.perf_counter() + period
                while time.perf_counter() < end:
                    pass
            else:
                time.sleep(period)
    wall, c1 = time.perf_counter() - t0, os.times()
    res = {"device": a.device, "period_ms": a.period_ms, "spin": a.spin, "size": a.size, "kernels": n, "wall_s": round(wall, 3),
           "kernels_per_s": round(n / wall, 1), "cpu_s": round(c1.user - c0.user + c1.system - c0.system, 3),
           "cpu_share_of_one_core": round((c1.user - c0.user + c1.system - c0.system) / wall, 3), "torch": torch.__version__}
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0


sys.exit(main())
