"""What a worker host reports about itself for an order of its agent (docs/INTERNET.md section 4). Run under the engine
Python on the host itself: python -m nocturne.net.hostside inventory | preflight [--timeline] [--cuda]. One JSON line."""
import argparse
import json
import os
import platform
import socket
import subprocess
import sys

MARK = "HOSTSIDE_JSON "


def inventory() -> dict:
    """The machine as the tracker lists it. No benchmark: the fixed test measures."""
    out = {"os": platform.system(), "os_release": platform.release(), "machine": platform.machine(), "python": platform.python_version(),
           "cpus": os.cpu_count(), "hostname": socket.gethostname().split(".")[0]}       # as profile.identity names the machine
    try:
        import psutil
        out["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except ImportError:
        pass
    if out["os"] == "Darwin":
        try:
            out["chip"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        from ..engines.torch_tp import hostprobe
        out["wsl"] = hostprobe.is_wsl()
    except Exception:      # noqa: BLE001
        pass
    try:
        import torch
        out["torch"], out["torch_threads"] = torch.__version__, torch.get_num_threads()
        kinds = ["cpu"]
        if torch.cuda.is_available():
            out["backend"], out["device"], out["gpu"] = "cuda", "cuda:0", torch.cuda.get_device_name(0)
            out["gpu_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
            kinds.insert(0, "cuda")
        if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
            if "device" not in out:
                out["backend"], out["device"] = "xpu", "xpu"
            kinds.insert(0, "xpu")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            if "device" not in out:
                out["backend"], out["device"] = "metal", "mps"
            kinds.insert(0, "mps")
        if "device" not in out:
            out["backend"], out["device"] = "cpu", "cpu"
        out["device_kinds"] = kinds          # every device kind torch can use here; `device` is the default of the fixed test
    except ImportError:
        out["torch"] = None
    if out.get("device"):
        from ..engines.torch_tp import devices
        out["hardware"] = devices.hardware_id(out["device"])       # what a profile is tied to (nocturne/registry/freshness.py)
    try:
        from ..engines.torch_tp import hostprobe
        out["power"] = hostprobe.power_and_frequency([]).get("power")
    except Exception:      # noqa: BLE001 - the power state is a note, not a condition
        pass
    try:
        from .. import registry
        from . import code_hashes
        out["code"] = dict(code_hashes(), compute=registry.compute_hash())
    except OSError:
        pass
    return out


def preflight(timeline: bool = False, cuda: bool = False) -> dict:
    """What hybrid_run.preflight reads from a host over ssh, read here on the host: sleep prevention (Mac), the engine
    hash, the clock state."""
    from ..engines.torch_tp import hybrid_run as hr
    osname = "Darwin" if platform.system() == "Darwin" else "Linux"
    info = hr.host_state({"name": platform.node()}, True, osname, cuda, log=lambda *a: None)
    info["engine_sha256"] = hr.engine_hash_local()
    r = subprocess.run([sys.executable, *hr.TIMESYNC.split()], capture_output=True, text=True, timeout=60)
    info["timesync"] = hr._json_line(r.stdout) or {"error": (r.stderr or r.stdout).strip()[-200:] or "no output"}
    if timeline:
        try:
            import psutil
            info["psutil"] = psutil.__version__
        except ImportError:
            info["psutil"] = None
    info["hostname"] = platform.node().split(".")[0]
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["inventory", "preflight"])
    ap.add_argument("--timeline", action="store_true")
    ap.add_argument("--cuda", action="store_true")
    a = ap.parse_args(argv)
    res = inventory() if a.cmd == "inventory" else preflight(a.timeline, a.cuda)
    print(MARK + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
