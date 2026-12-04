"""What a host without a discrete GPU is, measured on the host itself (session 13). docs/BACKENDS_TORCH.md, docs/MEASUREMENT.md.
Usage: python -m nocturne.engines.torch_tp.hostprobe [--light] [--device cpu] [--shape '<json>'] [--threads N]
--light: no torch. The OS, the RAM (total and free), the CPU (model, cores, ISA flags), the power state (AC or
battery, the power plan), the CPU frequency and the thermal state. It runs before a run and after it.
Without --light also: the torch build and the devices it sees, the threads, the memory bandwidth (a copy and a read
of 256 MiB), the time of one matrix product of the model's shape in float32, bfloat16 and float16 (one token, and
64 tokens), the dtype these times choose, and the resident memory of this process.
Prints one line: HOSTPROBE_JSON {...}. A number the host does not give is None, and `notes` says why."""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

MARK = "HOSTPROBE_JSON "
ISA_X86 = ("avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512_vnni", "avx_vnni", "avx512_bf16", "avx512_fp16", "amx_tile",
           "amx_bf16", "amx_int8")
ISA_ARM = ("FEAT_BF16", "FEAT_I8MM", "FEAT_SME", "FEAT_FP16")
BANDWIDTH_BYTES = 256 << 20
PREFILL_TOKENS = 64
DEFAULT_SHAPE = {"hidden": 3584, "intermediate": 18944}      # Qwen2.5 7B, when the caller names no model
POWERSHELL = "powershell.exe"


def _out(argv: list, timeout: float = 8.0) -> str:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return ""
    return r.stdout if r.returncode == 0 else ""


def _read(path: str) -> str:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return ""


def is_wsl(release: str | None = None) -> bool:
    return "microsoft" in (release if release is not None else platform.release()).lower()


# ---- parsers: pure, tested with text of each OS --------------------------------------------------------------------------
def isa_of(flags: str, known=ISA_X86) -> list:
    have = set(flags.split())
    return [f for f in known if f in have]


def meminfo(text: str) -> dict:
    """/proc/meminfo -> total and available bytes."""
    kb = {m.group(1): int(m.group(2)) for m in re.finditer(r"^(\w+):\s+(\d+) kB", text, re.M)}
    return {"total_bytes": kb["MemTotal"] * 1024 if "MemTotal" in kb else None,
            "available_bytes": kb["MemAvailable"] * 1024 if "MemAvailable" in kb else None}


def pmset_power(text: str) -> str:
    """The first line of `pmset -g batt`."""
    head = text.splitlines()[0] if text else ""
    return "ac" if "AC Power" in head else "battery" if "Battery Power" in head else "unknown"


def pmset_therm(text: str) -> dict:
    """`pmset -g therm`: CPU_Speed_Limit below 100 means the OS holds the CPU back."""
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", text)
    lim = int(m.group(1)) if m else None
    return {"cpu_speed_limit": lim, "throttled": (lim < 100) if lim is not None else None}      # no line: pmset recorded no limit, not known


def cpu_mhz(cpuinfo: str) -> dict:
    v = [float(x) for x in re.findall(r"^cpu MHz\s*:\s*([\d.]+)", cpuinfo, re.M)]
    return {"mean_mhz": sum(v) / len(v) if v else None, "max_mhz": max(v) if v else None}


def windows_state(text: str) -> dict:
    """The answer of WINDOWS_QUERY: `key=value` lines."""
    kv = dict(line.split("=", 1) for line in text.replace("\r", "").splitlines() if "=" in line)

    def num(k):
        try:
            return float(kv[k])
        except (KeyError, ValueError):
            return None

    status = num("battery_status")
    perf, nominal = num("perf_percent"), num("max_mhz")
    return {"power": "unknown" if "battery_status" not in kv else "ac" if status is None or status != 1 else "battery",
            "plan": kv.get("plan") or None, "perf_percent": perf, "max_mhz": nominal,
            "mhz": nominal * perf / 100 if perf is not None and nominal is not None else None}


# battery_status is empty on a machine without a battery, 1 while it discharges. perf_percent is the share of the
# nominal frequency the cores run at now (above 100 with turbo, below it when the OS or the firmware holds them back).
WINDOWS_QUERY = ("$b = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue | Select-Object -First 1; "
                 "'battery_status=' + $b.BatteryStatus; "
                 "'plan=' + ((powercfg /getactivescheme) -replace '^.*GUID:\\s*', ''); "
                 "'max_mhz=' + (Get-CimInstance Win32_Processor | Select-Object -First 1).MaxClockSpeed; "
                 "'perf_percent=' + [math]::Round((Get-Counter '\\Processor Information(_Total)\\% Processor Performance' "
                 "-ErrorAction SilentlyContinue).CounterSamples[0].CookedValue, 1)")


# ---- the light part: no torch --------------------------------------------------------------------------------------------
def ram() -> dict:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_bytes": int(vm.total), "available_bytes": int(vm.available), "source": "psutil.virtual_memory"}
    except ImportError:
        pass
    if os.path.exists("/proc/meminfo"):
        return dict(meminfo(_read("/proc/meminfo")), source="/proc/meminfo")
    return {"total_bytes": None, "available_bytes": None, "source": "psutil missing"}


def cpu() -> dict:
    if platform.system() == "Darwin":
        s = lambda k: _out(["sysctl", "-n", k]).strip()
        isa = [f for f in ISA_ARM if s(f"hw.optional.arm.{f}") == "1"]
        return {"model": s("machdep.cpu.brand_string"), "physical_cores": int(s("hw.physicalcpu") or 0) or None,
                "logical": int(s("hw.logicalcpu") or 0) or None, "performance_cores": int(s("hw.perflevel0.physicalcpu") or 0) or None,
                "isa": isa}
    info = _read("/proc/cpuinfo")
    m = re.search(r"^model name\s*:\s*(.+)$", info, re.M)
    f = re.search(r"^flags\s*:\s*(.+)$", info, re.M)
    cores = {tuple(x) for x in re.findall(r"^(\d+),(\d+)", _out(["lscpu", "-p=core,socket"]), re.M)}
    return {"model": m.group(1).strip() if m else None, "physical_cores": len(cores) or None, "logical": os.cpu_count(),
            "performance_cores": None, "isa": isa_of(f.group(1)) if f else []}


def power_and_frequency(notes: list) -> dict:
    """Power source, power plan or governor, CPU frequency and thermal state, each from what this OS offers without root."""
    out = {"power": "unknown", "plan": None, "mhz": None, "max_mhz": None, "perf_percent": None, "throttled": None,
           "throttle_count": None, "source": None}
    sysname = platform.system()
    if sysname == "Darwin":
        out.update(power=pmset_power(_out(["pmset", "-g", "batt"])), source="pmset")
        out.update(pmset_therm(_out(["pmset", "-g", "therm"])))
        notes.append("macOS on Apple silicon gives no CPU frequency without root: mhz is None. throttled is CPU_Speed_Limit < 100 "
                     "of pmset, and None when pmset has recorded no CPU power status")
        return out
    if is_wsl():
        w = windows_state(_out([POWERSHELL, "-NoProfile", "-Command", WINDOWS_QUERY], 20.0)) if shutil.which(POWERSHELL) else None
        if w and (w["power"] != "unknown" or w["perf_percent"] is not None):
            out.update(w, source="Windows, asked from WSL2 through powershell.exe")
            if w["perf_percent"] is not None:
                out["throttled"] = w["perf_percent"] < 100
                notes.append("WSL2: throttled means the Windows counter '% Processor Performance' is below 100 at this moment, "
                             "which is also true of an idle CPU on a power saving plan; compare the start and the end of the run")
            return out
        notes.append("WSL2 without Windows interop (powershell.exe): no power state, no frequency")
        return out
    for base in ("/sys/class/power_supply",):
        for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            if _read(f"{base}/{name}/type").strip() == "Mains":
                out["power"] = "ac" if _read(f"{base}/{name}/online").strip() == "1" else "battery"
    out["plan"] = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").strip() or None
    cur = [int(_read(p)) for p in _glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq") if _read(p).strip().isdigit()]
    mx = [int(_read(p)) for p in _glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq") if _read(p).strip().isdigit()]
    if cur:
        out.update(mhz=sum(cur) / len(cur) / 1000, max_mhz=max(mx) / 1000 if mx else None, source="cpufreq in /sys")
    else:
        f = cpu_mhz(_read("/proc/cpuinfo"))
        out.update(mhz=f["mean_mhz"], max_mhz=None, source="/proc/cpuinfo")
    if out["mhz"] and out["max_mhz"]:
        out["perf_percent"] = round(100 * out["mhz"] / out["max_mhz"], 1)
    counts = [int(_read(p)) for p in _glob("/sys/devices/system/cpu/cpu[0-9]*/thermal_throttle/core_throttle_count")
              if _read(p).strip().isdigit()]
    if counts:
        out["throttle_count"] = sum(counts)
        notes.append("Linux: throttle_count is the sum of core_throttle_count since boot; the run compares its start and its end")
    else:
        notes.append("no thermal_throttle counters on this kernel: throttled is not known")
    return out


def _glob(pattern: str) -> list:
    import glob
    return sorted(glob.glob(pattern))


def light() -> dict:
    notes: list = []
    return {"time": time.time(), "host": platform.node().split(".")[0], "os": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "wsl": is_wsl(), "ram": ram(), "cpu": cpu(), "state": power_and_frequency(notes),
            "notes": notes}


def throttled_during(start: dict | None, end: dict | None) -> bool | None:
    """Did the host throttle between two light probes: a throttle counter that grew (Linux), or a limit below 100 at
    either end (macOS, Windows). None when neither probe can tell."""
    a, b = (start or {}).get("state") or {}, (end or {}).get("state") or {}
    if a.get("throttle_count") is not None and b.get("throttle_count") is not None:
        return b["throttle_count"] > a["throttle_count"]
    seen = [s["throttled"] for s in (a, b) if s.get("throttled") is not None]
    return any(seen) if seen else None


def validity(probes: dict, allow_battery: bool = False) -> dict:
    """{"valid", "reasons"} of a run from the light probes of its hosts ({host: {"start": probe, "end": probe}}).
    A host on battery at either end makes the run invalid for measurement, unless the operator forced it."""
    reasons, forced = [], []
    for host, p in sorted(probes.items()):
        on_battery = [w for w in ("start", "end") if ((p.get(w) or {}).get("state") or {}).get("power") == "battery"]
        if on_battery:
            (forced if allow_battery else reasons).append(f"{host} ran on battery (seen at the {' and the '.join(on_battery)} of the run)")
    return {"valid": not reasons, "reasons": reasons, "forced": forced}


# ---- the torch part ------------------------------------------------------------------------------------------------------
def bandwidth(torch, nbytes: int = BANDWIDTH_BYTES, repeats: int = 5) -> dict:
    """Best of `repeats`: a copy of `nbytes` of float32 (reads and writes them) and a read (a sum)."""
    a = torch.ones(nbytes // 4, dtype=torch.float32)
    b = torch.empty_like(a)
    cp = rd = 0.0
    for _ in range(repeats):
        t = time.perf_counter(); b.copy_(a); cp = max(cp, nbytes / (time.perf_counter() - t))
        t = time.perf_counter(); a.sum(); rd = max(rd, nbytes / (time.perf_counter() - t))
    return {"copy_gb_per_s": cp / 1e9, "read_gb_per_s": rd / 1e9, "bytes": nbytes, "threads": torch.get_num_threads()}


def matmul_ms(torch, device: str, hidden: int, intermediate: int, dtypes, repeats: int = 7) -> dict:
    """Median ms of the largest product of a layer (the MLP up projection, [intermediate, hidden]) per dtype: for one
    token and for PREFILL_TOKENS tokens. A dtype the device cannot multiply is None with its error."""
    import statistics
    from . import devices
    from torch.nn import functional as F
    out = {"decode": {}, "prefill": {}, "errors": {}, "shape": [intermediate, hidden], "prefill_tokens": PREFILL_TOKENS}
    for name in dtypes:
        dt = getattr(torch, name)
        try:
            w = (torch.randn(intermediate, hidden) * 0.02).to(dt).to(device)
            for key, T in (("decode", 1), ("prefill", PREFILL_TOKENS)):
                x = torch.randn(T, hidden).to(dt).to(device)
                times = []
                for i in range(repeats + 2):
                    t = time.perf_counter()
                    F.linear(x, w)
                    devices.synchronize(device, torch)
                    if i >= 2:
                        times.append(time.perf_counter() - t)
                out[key][name] = statistics.median(times) * 1e3
            del w
        except Exception as e:              # noqa: BLE001 - a dtype without a kernel on this device is a result, not a failure
            out["decode"].setdefault(name, None)
            out["prefill"].setdefault(name, None)
            out["errors"][name] = f"{type(e).__name__}: {str(e)[:160]}"
    return out


def full(device: str = "cpu", shape: dict | None = None, threads: int | None = None) -> dict:
    import torch
    from . import devices
    out = light()
    if threads:
        torch.set_num_threads(threads)
    xpu = getattr(torch, "xpu", None) is not None and torch.xpu.is_available()
    out["torch"] = {"version": torch.__version__, "threads": torch.get_num_threads(), "cuda": bool(torch.cuda.is_available()),
                    "mps": bool(torch.backends.mps.is_available()), "xpu": bool(xpu), "xpu_name": None}
    if xpu:
        try:
            out["torch"]["xpu_name"] = torch.xpu.get_device_name(0)
        except Exception as e:              # noqa: BLE001
            out["notes"].append(f"torch.xpu.get_device_name failed: {type(e).__name__}: {e}")
    out["device"] = device
    out["idle_rss_bytes"] = devices.process_rss()
    out["bandwidth"] = bandwidth(torch)
    sh = dict(DEFAULT_SHAPE, **(shape or {}))
    out["matmul"] = matmul_ms(torch, device, int(sh["hidden"]), int(sh["intermediate"]), devices.COMPUTE_DTYPES)
    out["matmul"]["shape_source"] = "the model of the run" if shape else "default: Qwen2.5 7B"
    out["compute_dtype"] = devices.pick_compute_dtype(out["matmul"]["decode"])
    # the floor of one decode product: every byte of the matrix is read once
    bw = out["bandwidth"]["read_gb_per_s"] * 1e9
    out["matmul"]["bandwidth_bound_ms"] = {name: int(sh["hidden"]) * int(sh["intermediate"]) * devices.DTYPE_BYTES[name] / bw * 1e3
                                           for name in devices.COMPUTE_DTYPES}
    return out


def run_remote(peer: dict, python: str, args: list, run=None, timeout: float = 300.0) -> dict:
    """Run this module on a host (ssh when the peer has it) and read its one line."""
    import shlex
    from .operate import shell_path
    if run is None:
        from .hybrid_run import sh as run
    cmd = f"{shell_path(python)} -m nocturne.engines.torch_tp.hostprobe " + " ".join(shlex.quote(a) for a in args)
    r = run(peer, cmd, timeout)
    for line in reversed((r.stdout or "").splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    raise RuntimeError(f"the host probe on {peer.get('name') or peer.get('host')} gave no result: {((r.stderr or '') + (r.stdout or ''))[-300:]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--light", action="store_true", help="no torch: OS, RAM, CPU, power, frequency, thermal state")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shape", default=None, help='{"hidden": H, "intermediate": I} of the model (default: Qwen2.5 7B)')
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args(argv)
    res = light() if a.light else full(a.device, json.loads(a.shape) if a.shape else None, a.threads)
    print(MARK + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
