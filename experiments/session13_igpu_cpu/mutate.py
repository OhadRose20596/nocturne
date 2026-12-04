"""Session 13 mutation check: break one line at a time in a copy of the repository and see which test fails first.
Usage: python mutate.py <worktree> <out.json> [name substring ...]   (the worktree is a git worktree at the commit under test, never the working tree)
The unmutated selection runs first and must pass. Each mutation edits one file, runs the selection, records the first failing test, restores the file."""
import json
import subprocess
import sys
from pathlib import Path

PY = str(Path.home() / "dev/nocturne-torch/bin/python")
E = "nocturne/engines/torch_tp/"
T = ["tests/bench/test_session13_devices.py"]
TIMEOUT = 120

# name, file, old, new
MUTATIONS = [
    ("sync: a cpu rank waits on a GPU queue (the cpu case removed)", E + "devices.py",
     '    if k == "cpu":\n        return\n    t = torch or _torch()\n    if k == "mps":', '    t = torch or _torch()\n    if k == "mps":'),
    ("sync: cuda waits for the current device, not the rank's own", E + "devices.py", "t.cuda.synchronize(device)", "t.cuda.synchronize()"),
    ("sync: xpu does not wait", E + "devices.py", "        t.xpu.synchronize(device)\n", "        pass\n"),
    ("sync: the engine trace stops using the helper", E + "hybrid.py", "    devices.synchronize(device, torch)\n", "    pass\n"),
    ("memory: a cpu rank reports no memory", E + "devices.py",
     'return {"current_allocated_bytes": rss(), "driver_allocated_bytes": None, "memory_source": "process RSS (psutil)"}',
     'return {"current_allocated_bytes": None, "driver_allocated_bytes": None, "memory_source": "process RSS (psutil)"}'),
    ("memory: xpu reads the reserved number as allocated", E + "devices.py",
     'return {"current_allocated_bytes": int(t.xpu.memory_allocated(device)),', 'return {"current_allocated_bytes": int(t.xpu.memory_reserved(device)),'),
    ("memory: a cpu rank keeps the mapped tensor (no copy)", E + "devices.py",
     '    if borrowed and out is t and kind(device) == "cpu":\n        out = t.clone()\n', ""),
    ("memory: safetensors weights of a cpu rank stay mapped", E + "loader.py",
     "out[out_name] = devices.place(t, device, borrowed=t is t0)", "out[out_name] = devices.place(t, device)"),
    ("memory: the GGUF reader is not counted on a cpu host", E + "plan.py",
     '+ s.planned.get("process_extra", 0)', ""),
    ("budget: the OS reserve is added, not taken off", "nocturne/placement/budget.py",
     "b = max(int(free_bytes * fraction) - int(reserve_gib * GIB), 0)", "b = max(int(free_bytes * fraction) + int(reserve_gib * GIB), 0)"),
    ("budget: the fraction is ignored", "nocturne/placement/budget.py",
     "b = max(int(free_bytes * fraction) - int(reserve_gib * GIB), 0)", "b = max(int(free_bytes) - int(reserve_gib * GIB), 0)"),
    ("budget: rounded up, not down", "nocturne/placement/budget.py", "gb = int(b / 1e7) / 100", "gb = (int(b / 1e7) + 1) / 100"),
    ("budget: the measured budget overrides the one of the placement", E + "operate.py", "hb.setdefault(h, gb)", "hb[h] = gb"),
    ("budget: the process of a cpu rank costs nothing", E + "plan.py",
     '"cpu": 200 << 20, "xpu": 200 << 20}', '"cpu": 0, "xpu": 200 << 20}'),
    ("dtype: the pick keeps the wire dtype when it is slower", E + "devices.py",
     "if wire in got and got[wire] <= got[best] * keep_within:", "if wire in got:"),
    ("dtype: the pick may choose float16", E + "devices.py", 'AUTO_DTYPES = ("bfloat16", "float32")', 'AUTO_DTYPES = ("bfloat16", "float32", "float16")'),
    ("dtype: the rank ignores its compute dtype", E + "hybrid.py",
     "self.dtype = TORCH_DT[devices.compute_dtype_of(spec.compute_dtype, dtype)]", "self.dtype = TORCH_DT[dtype]"),
    ("dtype: the hop leaves in the compute dtype, not the wire dtype", E + "hybrid.py",
     "hw = h.to(self.wire) if self.cast and self.down_order else h", "hw = h"),
    ("dtype: the planner counts a float32 rank as bf16", E + "plan.py", "cs = DTYPE_BYTES[cd] / BF16 if cd else 1.0", "cs = 1.0"),
    ("dtype: the flag is not part of the numerics of a run", E + "hybrid_run.py",
     '        out.append({"compute_dtype": dict(sorted(cd.items()))})\n', "        pass\n"),
    ("dtype: a mixed dtype group is allowed", E + "plan.py",
     "if len({mode_of(r, p)[0] for r in s.ranks}) > 1 and not p.allow_mixed_devices:", "if False:"),
    ("residency: the loader ignores dense", E + "loader.py", '        elif resident == "dense":\n', "        elif False:\n"),
    ("residency: the run flag does not reach the placement", E + "coordinate.py", '    if job.get("resident"):', '    if False and job.get("resident"):'),
    ("residency: the rank ignores its residency", E + "hybrid.py", 'self.resident = spec.resident or "chunked"', 'self.resident = "chunked"'),
    ("residency: the planner counts a dense rank as chunked", E + "plan.py",
     'held_dense = d.quant is None or res == "dense"', "held_dense = d.quant is None"),
    ("residency: the mode order puts dense before chunked", E + "devices.py",
     'return (res == "dense", DTYPE_BYTES[cd or wire], (cd or wire) != wire)', 'return (res != "dense", DTYPE_BYTES[cd or wire], (cd or wire) != wire)'),
    ("laptop: a run on battery stays valid", E + "hostprobe.py", '== "battery"]', '== "never"]'),
    ("laptop: --allow-battery does nothing", E + "hostprobe.py", "(forced if allow_battery else reasons).append(", "reasons.append("),
    ("threads: the rank ignores its thread count", E + "hybrid.py", "            torch.set_num_threads(spec.threads)\n", "            pass\n"),
    # round 3: the fixes that followed the review (REVIEW.md)
    ("review: the head logits leave in the compute dtype", E + "hybrid.py", "return lg.to(self.wire) if self.cast else lg", "return lg"),
    ("review: a low battery counts as AC", E + "hostprobe.py", "ON_BATTERY = (1, 4, 5)", "ON_BATTERY = (1,)"),
    ("review: an unknown power state is silent", E + "hostprobe.py", "        if blind and not on_battery:\n", "        if False:\n"),
    ("review: a broken part of the light probe takes the RAM with it", E + "hostprobe.py",
     '            notes.append(f"{name} could not be read: {type(e).__name__}: {str(e)[:120]}")\n            return None\n', "            raise\n"),
    ("review: the probe ignores its time budget", E + "hostprobe.py", "                    if spent > budget_s:\n", "                    if False:\n"),
    ("review: the search leaves out the GGUF reader", E + "autoplan.py",
     "extra = GGUF_READER_BYTES if d.quant is not None else 0", "extra = 0"),
    ("review: the faster mode wins over the smaller group", E + "autoplan.py",
     'key = (0 if res.chosen is not None else 1, getattr(res, "n_min", None) or 0, -score)', "key = (0 if res.chosen is not None else 1, 0, -score)"),
    ("review: the measured budget is applied to a host with a cuda rank", E + "hybrid_run.py",
     '    mixed = {s.host for s in op.slots if s.host in shared and s.device.split(":")[0] == "cuda"}\n', "    mixed = set()\n"),
    ("review: a failed probe drops the dtype the flag names", E + "hybrid_run.py",
     '                if a.compute_dtype and a.compute_dtype != "auto":          # a dtype the flag names needs no probe\n', "                if False:\n"),
    ("review: a failed probe leaves the host without the budget of its peer entry", E + "hybrid_run.py",
     "                if given is None and h not in mixed and gb:\n", "                if False:\n"),
    ("review: the residency flag is not part of the numerics", E + "hybrid_run.py",
     '        out.append({"resident": args["resident"]})\n', "        pass\n"),
    ("review: the record keeps the new arguments at their defaults", E + "hybrid_run.py",
     "and (k not in S13_ARGS or v != S13_ARGS[k])}\n\n\ndef host_preflight", "}\n\n\ndef host_preflight"),
    ("review: a cuda rank reads the memory of the current card", E + "devices.py", "t.cuda.memory_allocated(device)", "t.cuda.memory_allocated()"),
    ("review: a profile of the default mode writes the mode keys", E + "profile.py",
     'if shape.get("compute_dtype") or shape.get("resident") or shape.get("threads"):', "if True:"),
    ("mixed devices: a TP group of mps and cpu is allowed", E + "plan.py",
     'if len({r.device.split(":")[0] for r in s.ranks}) > 1 and not p.allow_mixed_devices:', "if False:"),
]


def run(repo, args):
    try:
        r = subprocess.run([PY, "-m", "pytest", "-x", "-q", "--no-header", "-p", "no:cacheprovider", *args], cwd=repo, capture_output=True,
                           text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:           # a broken engine may wait forever on a frame of the wrong size: that is a failure too
        return 124, f"HANG: no result after {TIMEOUT} s (the unmutated selection takes under 10 s)", ""
    failed = [l for l in r.stdout.splitlines() if l.startswith("FAILED") or l.startswith("ERROR")]
    return r.returncode, (failed[0] if failed else ""), r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""


def main():
    repo, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    assert (repo / ".git").is_file(), f"{repo} is not a git worktree: mutations never run in the working tree"
    want = sys.argv[3:]
    rc, first, last = run(repo, T)
    print(f"baseline: exit {rc}: {last}", flush=True)
    assert rc == 0, "the unmutated selection must pass"
    rows = [{"name": "baseline (no mutation)", "exit": rc, "last": last}]
    for name, f, old, new in MUTATIONS:
        if want and not any(w in name for w in want):
            continue
        p = repo / f
        src = p.read_text()
        assert src.count(old) == 1, f"{name}: the text to replace occurs {src.count(old)} times in {f}"
        p.write_text(src.replace(old, new))
        try:
            rc, first, last = run(repo, T)
        finally:
            p.write_text(src)
        rows.append({"name": name, "file": f, "caught": rc != 0, "first_failing": first, "last": last})
        print(f"{'CAUGHT ' if rc != 0 else 'MISSED '} {name}: {first or last}", flush=True)
        out.write_text(json.dumps(rows, indent=1))
    missed = [r["name"] for r in rows if r.get("caught") is False]
    print(f"{sum(1 for r in rows if r.get('caught'))} caught, {len(missed)} missed: {missed}")


if __name__ == "__main__":
    main()
