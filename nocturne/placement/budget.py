"""Default memory budget of a machine from its peers.yaml entry. Pure. docs/DASHBOARD.md, "Automatic placement".
A Mac: the Metal working set minus what MPS held above the plan in the 32B runs. A CUDA card: 90 percent of it.
A cpu or xpu machine shares its RAM with the OS: half of the memory from the entry, and at the start of a run the
measured free RAM (shared_ram_budget, docs/BACKENDS_TORCH.md)."""
DEVICE = {"metal": "mps", "mps": "mps", "cuda": "cuda", "xpu": "xpu", "cpu": "cpu"}
GIB = 1 << 30
RAM_FRACTION = 0.8           # of the free RAM measured at preflight
OS_RESERVE_GIB = 2.0         # kept for the OS and whatever else runs on the machine
MPS_MARGIN_GB = 1.5          # MPS held 1.3 to 1.5 GB above the plan in the 32B runs (engine GGUF part 2)
CUDA_SHARE = 0.9             # 7.2 GB of an 8 GB card, as in the three machine placements


def device_of(peer: dict) -> str:
    return DEVICE.get(str(peer.get("backend")), "cpu")


def machine_budget(peer: dict) -> tuple[float, str]:
    """(GB a rank may plan on this machine, where the number comes from)."""
    mem = float(peer.get("mem_gb") or 0)
    if device_of(peer) == "mps":
        ws = float(peer.get("metal_working_set_gb") or 0.75 * mem)
        src = "Metal working set" if peer.get("metal_working_set_gb") else "75% of memory"
        return max(round(ws - MPS_MARGIN_GB, 1), 0.0), f"{ws:.1f} GB {src}, minus {MPS_MARGIN_GB} GB that MPS holds above the plan"
    if peer.get("backend") == "cuda":
        return round(CUDA_SHARE * mem, 1), f"{int(CUDA_SHARE * 100)}% of the {mem:.0f} GB card"
    if device_of(peer) == "xpu":
        return round(0.5 * mem, 1), "half of the memory (an XPU device shares the system RAM)"
    return round(0.5 * mem, 1), "half of the memory (CPU)"


def shared_ram_budget(free_bytes: float, fraction: float = RAM_FRACTION, reserve_gib: float = OS_RESERVE_GIB) -> dict:
    """What the rank processes of a cpu or xpu host may plan together: the free RAM measured at preflight times a
    fraction, minus a fixed reserve for the OS. Never below zero. `budget_gb` is rounded down to 10 MB, so the planner
    never reads more than was computed; `text` is the arithmetic, for the preflight output."""
    if not 0 < fraction <= 1 or reserve_gib < 0 or free_bytes < 0:
        raise ValueError(f"shared RAM budget: fraction in (0, 1], reserve and free RAM not negative; got {fraction}, {reserve_gib}, {free_bytes}")
    b = max(int(free_bytes * fraction) - int(reserve_gib * GIB), 0)
    gb = int(b / 1e7) / 100
    return {"free_bytes": int(free_bytes), "fraction": fraction, "reserve_gib": reserve_gib, "budget_bytes": b, "budget_gb": gb,
            "text": f"{free_bytes / 1e9:.2f} GB free x {fraction:g} - {reserve_gib:g} GiB OS reserve ({reserve_gib * GIB / 1e9:.2f} GB) = {gb:.2f} GB"}
