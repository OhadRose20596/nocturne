"""Default memory budget of a machine from its peers.yaml entry. Pure. docs/DASHBOARD.md, "Automatic placement".
A Mac: the Metal working set minus what MPS held above the plan in the 32B runs. A CUDA card: 90 percent of it."""
DEVICE = {"metal": "mps", "mps": "mps", "cuda": "cuda", "cpu": "cpu"}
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
    return round(0.5 * mem, 1), "half of the memory (CPU)"
