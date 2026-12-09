"""What depends on the device, in one place (session 13): the device kind, waiting for the device, its memory numbers,
the dtype a rank computes in and how it holds quantized weights. docs/BACKENDS_TORCH.md.
Kinds: mps (Metal), cuda, xpu (an Intel GPU through torch.xpu), cpu. A device string may carry an index ("cuda:1").
A cpu or xpu rank has no memory of its own: it shares the system RAM with the OS (SHARED_RAM).
Pure except synchronize, memory, place and hardware_id, which take the torch module of the caller (tests pass a stand-in)."""
KINDS = ("mps", "cuda", "xpu", "cpu")
BACKEND_DEVICE = {"metal": "mps", "mps": "mps", "cuda": "cuda", "xpu": "xpu", "cpu": "cpu"}
SHARED_RAM = ("cpu", "xpu")
COMPUTE_DTYPES = ("bfloat16", "float32", "float16")
DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}
AUTO_DTYPES = ("bfloat16", "float32")       # float16 is measured and never chosen by itself: its range ends at 65504
RESIDENT = ("chunked", "dense")
KEEP_WIRE_WITHIN = 1.10                     # the run's dtype stays unless another one is more than 10 percent faster


def kind(device: str) -> str:
    k = str(device).split(":")[0]
    if k not in KINDS:
        raise ValueError(f"device {device!r}: one of {', '.join(KINDS)} (with an optional index, as in cuda:1)")
    return k


def shared_ram(device: str) -> bool:
    return kind(device) in SHARED_RAM


def _torch():
    import torch
    return torch


def synchronize(device: str, torch=None) -> None:
    """Wait until the device has finished what was queued. On cpu every operation has returned already."""
    k = kind(device)
    if k == "cpu":
        return
    t = torch or _torch()
    if k == "mps":
        t.mps.synchronize()
    elif k == "cuda":
        t.cuda.synchronize(device)          # the rank's own device: without the argument torch waits for the current one (GPU 0)
    else:
        t.xpu.synchronize(device)


def hardware_id(device: str, torch=None, system=None, read=None) -> str | None:
    """The hardware behind a device string on this host: the GPU name on cuda and xpu, the chip of a Mac, the CPU model
    elsewhere. None when the OS does not say. A profile is tied to it (nocturne/registry/freshness.py)."""
    import platform
    import subprocess
    k = kind(device)
    try:
        if k in ("cuda", "xpu"):
            t = torch or _torch()
            return str(getattr(t, k).get_device_name(device)) or None
        if (system or platform.system()) == "Darwin":
            text = read("sysctl") if read else subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout
            return text.strip() or None
        text = read("cpuinfo") if read else open("/proc/cpuinfo").read()
        for line in text.splitlines():
            if line.lower().startswith("model name"):
                return line.partition(":")[2].strip() or None
    except Exception:      # noqa: BLE001 - an id that cannot be read is no id; the device kind is still compared
        return None
    return None


def process_rss() -> int | None:
    """Resident memory of this process in bytes (psutil), or None without psutil."""
    try:
        import psutil
    except ImportError:
        return None
    return int(psutil.Process().memory_info().rss)


def rss_parts(status: str) -> dict:
    """rss_anon_bytes (the process's own memory) and rss_file_bytes (pages of mapped files, the weight file among them,
    which the OS may drop) from the text of /proc/<pid>/status. {} when the lines are missing (macOS has no such file)."""
    out = {}
    for line in status.splitlines():
        k, _, v = line.partition(":")
        if k in ("RssAnon", "RssFile") and v.split():
            out["rss_anon_bytes" if k == "RssAnon" else "rss_file_bytes"] = int(v.split()[0]) * 1024
    return out


def memory(device: str, torch=None, rss=process_rss) -> dict:
    """current_allocated_bytes and driver_allocated_bytes of this process on its device. mps and cuda: the allocator
    of the device, the keys of every record so far. xpu: the allocator of torch.xpu. cpu: there is no device
    allocator, so the first number is the resident memory of the process and the second is None; `memory_source`
    says which."""
    k = kind(device)
    if k == "cpu":
        return {"current_allocated_bytes": rss(), "driver_allocated_bytes": None, "memory_source": "process RSS (psutil)"}
    t = torch or _torch()
    if k == "mps":
        return {"current_allocated_bytes": t.mps.current_allocated_memory(), "driver_allocated_bytes": t.mps.driver_allocated_memory()}
    if k == "cuda":
        return {"current_allocated_bytes": t.cuda.memory_allocated(device), "driver_allocated_bytes": t.cuda.memory_reserved(device)}
    return {"current_allocated_bytes": int(t.xpu.memory_allocated(device)), "driver_allocated_bytes": int(t.xpu.memory_reserved(device)),
            "memory_source": "torch.xpu allocator"}


def place(t, device: str, borrowed: bool = False):
    """The tensor on the device. On cpu `.to` returns the tensor itself, and a tensor read from a file is a view of a
    memory map: `borrowed` says so, and the rank then takes its own copy, so its weights are its own resident memory
    and not page cache the OS may drop under pressure."""
    out = t.to(device)
    if borrowed and out is t and kind(device) == "cpu":
        out = t.clone()
    return out


def check_mode(compute_dtype: str | None, resident: str | None, where: str = "") -> None:
    if compute_dtype is not None and compute_dtype not in COMPUTE_DTYPES:
        raise ValueError(f"{where}compute_dtype {compute_dtype!r}: one of {', '.join(COMPUTE_DTYPES)}")
    if resident is not None and resident not in RESIDENT:
        raise ValueError(f"{where}resident {resident!r}: one of {', '.join(RESIDENT)}")


def compute_dtype_of(own: str | None, run: str) -> str:
    """The dtype a rank computes in: its own when the placement names one, else the dtype of the run (the wire dtype)."""
    return own or run


def pick_compute_dtype(ms: dict, wire: str = "bfloat16", keep_within: float = KEEP_WIRE_WITHIN, allow=AUTO_DTYPES) -> dict:
    """Which dtype a host should compute in, from the time of one matmul of the model's shape per dtype (hostprobe).
    The wire dtype stays when it is within `keep_within` of the fastest allowed dtype: it costs half the memory of
    float32 and the rank then rounds exactly as every other rank. Only dtypes in `allow` with a measured time count."""
    got = {d: float(v) for d, v in ms.items() if d in allow and isinstance(v, (int, float)) and v == v and v > 0}
    if not got:
        return {"dtype": wire, "why": "no dtype was measured: the dtype of the run stays", "ratio": None}
    best = min(got, key=lambda d: (got[d], d != wire))
    if wire in got and got[wire] <= got[best] * keep_within:
        return {"dtype": wire, "why": f"{wire} is within {round((keep_within - 1) * 100)} percent of the fastest ({best})",
                "ratio": got[wire] / got[best]}
    ratio = got[wire] / got[best] if wire in got else None
    return {"dtype": best, "why": f"{best} is {ratio:.1f} times faster than {wire}" if ratio else f"{wire} was not measured, {best} was",
            "ratio": ratio}


MODE_SEP = "+"


def mode_token(device: str, compute_dtype: str | None = None, resident: str | None = None) -> str:
    """A device with its mode as one string ("cpu+float32+dense"), for code that knows a host only by its device
    (the search of nocturne/placement). A device without a mode is itself."""
    if not compute_dtype and resident in (None, "chunked"):
        return device
    return MODE_SEP.join([device, compute_dtype or "", resident or "chunked"])


def split_token(token: str) -> tuple:
    """(device, compute dtype or None, "dense" or None) of a mode token."""
    parts = str(token).split(MODE_SEP)
    if len(parts) == 1:
        return parts[0], None, None
    if len(parts) != 3:
        raise ValueError(f"mode token {token!r}: device, or device+dtype+resident")
    check_mode(parts[1] or None, parts[2] or None, f"mode token {token!r}: ")
    return parts[0], parts[1] or None, ("dense" if parts[2] == "dense" else None)


def mode_cost(mode: tuple, wire: str = "bfloat16") -> tuple:
    """Order of the modes by the memory they hold: chunked before dense, then the smaller dtype, the wire dtype first."""
    cd, res = mode
    return (res == "dense", DTYPE_BYTES[cd or wire], (cd or wire) != wire)


def rank_modes(ms: dict, wire: str = "bfloat16", keep_within: float = KEEP_WIRE_WITHIN) -> list:
    """The modes of a host in the order the planner tries them, from {(compute dtype, resident): ms per layer}.
    First the mode that holds the least memory among those within `keep_within` of the fastest, then the others by
    time. A mode without a positive time is left out."""
    got = {m: float(v) for m, v in ms.items() if isinstance(v, (int, float)) and v == v and v > 0}
    if not got:
        return []
    fastest = min(got.values())
    near = sorted((m for m in got if got[m] <= fastest * keep_within), key=lambda m: (mode_cost(m, wire), got[m]))
    rest = sorted((m for m in got if m not in near), key=lambda m: got[m])
    return near + rest
