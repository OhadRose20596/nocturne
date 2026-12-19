"""Part 6, T1: does a wait between two pieces of a TP rank's compute slow the next piece, and is it the device or the host.
Usage: PY t1_gap.py --shape shapes/qwen2.5-7b-bf16.json --device cuda|mps --out DIR [--src ENGINE_SRC] [--pieces 500] [--share 0.5]

One layer of the shape as the first rank of a TP group at the share, built by the engine's own code (profile.build, as B6).
A layer has two pieces: attention up to its all-reduce, the MLP up to its all-reduce. The wait sits inside the all-reduce,
after the partial is on the host, where a rank waits for its peer. Per piece: issue (the host launches the kernels),
sync (until the device reports done), reduce (host copy, sum, back to the device), and the host thread's CPU time.
Modes of the wait: block (the thread sleeps), cpu_spin (the host polls, the device idles), gpu_warm (the device runs
tiny kernels, the host polls). On CUDA, nvidia-smi samples the clocks every 20 ms into the output folder."""
import argparse, json, os, platform, shutil, statistics, subprocess, sys, time

GAPS_MS = (0, 0.25, 0.5, 1, 2, 5, 10, 20)
MODES = ("block", "cpu_spin", "gpu_warm")
DROP = 20                                                      # pieces dropped at the start of a series (the change of regime)


class GapReduce:
    """The all-reduce of a rank with no peer (profile._LocalReduce) with the wait where the peer's partial would arrive."""

    def __init__(self, device, sync, torch, rows):
        self.device, self.sync, self.torch, self.rows, self.zero = device, sync, torch, rows, {}
        self.gap_s, self.mode, self.tiny = 0.0, "block", None
        self.t_start = self.c_start = None

    def begin(self):
        self.t_start, self.c_start = time.perf_counter(), time.thread_time()

    def wait(self):
        if self.gap_s <= 0:
            return
        end = time.perf_counter() + self.gap_s
        if self.mode == "block":
            time.sleep(self.gap_s)
        elif self.mode == "cpu_spin":
            while time.perf_counter() < end:
                pass
        else:
            a = self.tiny
            while time.perf_counter() < end:
                a = (a @ self.tiny).clamp_(-1, 1)
                self.sync(self.device)

    def all_reduce(self, x):
        t1, c1 = time.perf_counter(), time.thread_time()
        self.sync(self.device)
        t2 = time.perf_counter()
        xc = x.contiguous().cpu()
        key = (tuple(xc.shape), xc.dtype)
        if key not in self.zero:
            self.zero[key] = xc.new_zeros(xc.shape)
        t3 = time.perf_counter()
        self.wait()
        t4 = time.perf_counter()
        out = (xc + self.zero[key]).to(self.device)
        t5 = time.perf_counter()
        self.rows.append((t1 - self.t_start, t2 - t1, (t3 - t2) + (t5 - t4), t4 - t3, c1 - self.c_start))
        self.begin()
        return out


def pct(v, q):
    s = sorted(v)
    return s[min(len(s) - 1, int(q * len(s)))]


def stats(rows):
    """rows: (issue, sync, reduce, gap, cpu) in seconds per piece. Milliseconds: median and 90th percentile."""
    out = {}
    for name, col in (("issue", 0), ("sync", 1), ("reduce", 2), ("gap", 3), ("cpu_issue", 4)):
        v = [r[col] * 1e3 for r in rows]
        out[name] = {"median": statistics.median(v), "p90": pct(v, 0.9)}
    v = [(r[0] + r[1]) * 1e3 for r in rows]
    out["piece"] = {"median": statistics.median(v), "p90": pct(v, 0.9), "mean": statistics.fmean(v)}
    return out


def smi_start(path):
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    f = open(path, "w")
    return subprocess.Popen([exe, "--query-gpu=timestamp,clocks.sm,clocks.mem,pstate,power.draw,utilization.gpu", "--format=csv,noheader,nounits", "-lms", "20"],
                            stdout=f, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shape", required=True)
    ap.add_argument("--device", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default=None, help="the folder that holds the nocturne package (default: the repo this file is in)")
    ap.add_argument("--pieces", type=int, default=500)
    ap.add_argument("--share", type=float, default=0.5)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--gaps", default=",".join(str(g) for g in GAPS_MS))
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.expanduser(a.src) if a.src else os.path.abspath(os.path.join(here, "..", "..", "..")))
    import torch
    from nocturne.engines.torch_tp import profile
    from nocturne.engines.torch_tp.devices import synchronize
    shape = json.load(open(a.shape))
    kind = shape["kinds"][0]
    name = os.path.splitext(os.path.basename(a.shape))[0]
    os.makedirs(a.out, exist_ok=True)
    tag = f"{name}_{a.device.replace(':', '')}"
    smi = smi_start(os.path.join(a.out, f"t1_{tag}_smi.csv"))
    dt = getattr(torch, shape["dtype"])
    rows, series = [], []
    try:
        with torch.inference_mode():
            model = profile.build(shape, kind, a.device, profile.KV_LEN + profile.PREFILL_TOKENS + 8, a.share)
            h = profile._rand((1, shape["hidden"]), dt, a.device)
            comm = GapReduce(a.device, synchronize, torch, rows)
            comm.tiny = profile._rand((64, 64), torch.float32, a.device)
            layers = (a.pieces + DROP + 1) // 2

            def run(mode, gap_ms, n_layers):
                comm.mode, comm.gap_s = mode, gap_ms / 1e3
                rows.clear()
                synchronize(a.device)
                comm.begin()
                for _ in range(n_layers):
                    model.layers_forward(h, profile.KV_LEN, comm, 0)
                return list(rows)

            run("block", 0, 100)                               # warm up: the caches of the kernels, the allocator
            for mode in a.modes.split(","):
                for gap in [float(g) for g in a.gaps.split(",")]:
                    run("block", 0, 25)                        # every series starts from the same back to back state
                    w0 = time.time()
                    got = run(mode, gap, layers)[DROP:]
                    w1 = time.time()
                    s = {"mode": mode, "gap_ms": gap, "pieces": len(got), "wall_start": w0, "wall_end": w1,
                         "all": stats(got), "attn": stats(got[0::2] if DROP % 2 == 0 else got[1::2]), "mlp": stats(got[1::2] if DROP % 2 == 0 else got[0::2]),
                         "raw_us": [[round(x * 1e6) for x in r] for r in got]}
                    series.append(s)
                    p = s["all"]
                    print(f'{mode:9s} gap {gap:5.2f} ms: piece {p["piece"]["median"]:.3f} ms (p90 {p["piece"]["p90"]:.3f}), issue {p["issue"]["median"]:.3f}, sync {p["sync"]["median"]:.3f}, reduce {p["reduce"]["median"]:.3f}, waited {p["gap"]["median"]:.2f}', flush=True)
    finally:
        if smi:
            smi.terminate()
    base = {m: next(s for s in series if s["mode"] == m and s["gap_ms"] == 0) for m in {s["mode"] for s in series}}
    for s in series:
        b = base[s["mode"]]["all"]
        s["factor"] = {k: s["all"][k]["median"] / b[k]["median"] if b[k]["median"] else None for k in ("piece", "issue", "sync", "cpu_issue")}
    info = {"tool": "t1_gap", "shape_file": name, "device": a.device, "share": a.share, "slice": profile.share_slice(shape, kind, a.share), "pieces": a.pieces, "drop": DROP,
            "host": platform.node(), "os": platform.platform(), "torch": torch.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "nvidia_smi": bool(smi), "series": series}
    path = os.path.join(a.out, f"t1_{tag}.json")
    json.dump(info, open(path, "w"))
    short = {"host": info["host"], "device": a.device, "shape": name, "torch": info["torch"], "gpu": info["gpu"], "at": info["at"],
             "rows": [[s["mode"], s["gap_ms"], round(s["all"]["piece"]["median"], 4), round(s["all"]["piece"]["p90"], 4), round(s["all"]["issue"]["median"], 4), round(s["all"]["issue"]["p90"], 4),
                       round(s["all"]["sync"]["median"], 4), round(s["all"]["sync"]["p90"], 4), round(s["all"]["cpu_issue"]["median"], 4), round(s["all"]["reduce"]["median"], 4), round(s["all"]["gap"]["median"], 3)] for s in series]}
    json.dump(short, open(os.path.join(a.out, f"t1_{tag}_short.json"), "w"))
    print("wrote", path)


if __name__ == "__main__":
    main()
