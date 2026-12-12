"""The shapes of the fixed test and what a host is asked for (docs/PLANNER.md section 13). Pure: no I/O, no torch.
A shape is profile.shape_of of a model. A mode is how a cpu or xpu host computes it (section 12): `default` is the
run's dtype with chunked weights. An item is one benchmark: a shape in one mode."""
from ..engines.torch_tp.profile import ROLES, mode_shape, shape_key

WIRE = "bfloat16"
SHARED_RAM = ("cpu", "xpu")
DEFAULT_MODE = "default"
BITS = {"F32": 32.0, "F16": 16.0, "BF16": 16.0, "Q8_0": 8.5, "Q4_0": 4.5, "Q5_0": 5.5, "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625}
DTYPE_BITS = {"bfloat16": 16.0, "float16": 16.0, "float32": 32.0}
BENCH_MARGIN_BYTES = 768 << 20          # the process, the KV cache of the benchmark, one expanded chunk of a quantized weight


def mode_key(mode: tuple, wire: str = WIRE) -> str:
    dtype, resident = mode[0] or wire, mode[1] or "chunked"
    return DEFAULT_MODE if (dtype, resident) == (wire, "chunked") else f"{dtype}+{resident}"


def parse_mode(key: str, wire: str = WIRE) -> tuple:
    """(compute dtype, "dense" or None) of a mode key."""
    if key in (DEFAULT_MODE, "", None):
        return wire, None
    dtype, _, resident = str(key).partition("+")
    return dtype, ("dense" if resident == "dense" else None)


def quantized(shape: dict) -> bool:
    return any(k.get("qtypes") for k in shape["kinds"])


def modes_for(shape: dict, device: str, wire: str = WIRE) -> list:
    """The modes a host of this device kind is profiled in, the default first (autoplan.host_modes)."""
    if str(device).split(":")[0] not in SHARED_RAM:
        return [(wire, None)]
    out = [(wire, None), ("float32", None)]
    if quantized(shape):
        out += [(wire, "dense"), ("float32", "dense")]
    return out


def role_params(shape: dict) -> dict:
    """Weights per role of one layer."""
    H, I = shape["hidden"], shape["intermediate"]
    q, kv = shape["n_heads"] * shape["head_dim"], shape["n_kv_heads"] * shape["head_dim"]
    return {"q": q * H, "k": kv * H, "v": kv * H, "o": H * q, "gate": I * H, "up": I * H, "down": H * I}


def kind_params(shape: dict, kind: dict) -> dict:
    """{stored type: weights} of one layer of this kind. An unquantized layer is BF16."""
    out: dict = {}
    qt = kind.get("qtypes") or {}
    for role, n in role_params(shape).items():
        t = str(qt.get(role) or "BF16").upper()
        out[t] = out.get(t, 0) + n
    return out


def layer_bytes(shape: dict, kind: dict) -> float:
    """Bytes one layer of this kind holds on the host, in the mode the shape names."""
    if shape.get("resident") == "dense" or not kind.get("qtypes"):
        return sum(role_params(shape).values()) * DTYPE_BITS[shape.get("dtype") or WIRE] / 8
    return sum(n * BITS.get(t, 16.0) / 8 for t, n in kind_params(shape, kind).items())


def bench_bytes(shape: dict) -> float:
    """What the benchmark of this shape holds at its peak: the largest layer, then the head or the embedding."""
    V, H = shape["vocab"], shape["hidden"]
    dense = shape.get("resident") == "dense"
    side = max(V * H * (DTYPE_BITS[shape.get("dtype") or WIRE] if dense or not shape.get(t) else BITS.get(str(shape[t]).upper(), 16.0)) / 8
               for t in ("head_qtype", "embed_qtype"))
    return max(layer_bytes(shape, k) for k in shape["kinds"]) + side + BENCH_MARGIN_BYTES


def items_for(shapes: dict, device: str, budget_gb: float | None = None, wire: str = WIRE, threads: int | None = None) -> tuple:
    """(items, skipped) for one host. shapes: {shape key: shape}. An item is {"shape_key", "mode", "shape"}: the shape
    key is the key of the default mode, the shape is the one of the mode. A shape whose benchmark does not fit the
    budget is skipped with the reason. threads: the thread count a cpu host is configured to run with; the benchmark
    then runs with it, as the run does."""
    items, skipped = [], []
    threads = threads if str(device).split(":")[0] == "cpu" else None
    for key in sorted(shapes):
        for mode in modes_for(shapes[key], device, wire):
            ms = mode_shape(shapes[key], mode[0] if mode[0] != wire else None, mode[1], threads)
            need = bench_bytes(ms)
            if budget_gb is not None and need > budget_gb * 1e9:
                skipped.append({"shape_key": key, "mode": mode_key(mode, wire),
                                "why": f"one layer and the head need {need / 1e9:.1f} GB, the budget of the host is {budget_gb:.1f} GB"})
                continue
            items.append({"shape_key": key, "mode": mode_key(mode, wire), "shape": ms})
    return items, skipped


def cache_keys(shapes: dict, wire: str = WIRE) -> dict:
    """{the key a profile carries (profile.shape_key of its mode shape): (shape key, mode key)} for every shape and mode."""
    out = {}
    for key, shape in shapes.items():
        for mode in modes_for(shape, "cpu", wire):
            out[shape_key(mode_shape(shape, mode[0] if mode[0] != wire else None, mode[1]))] = (key, mode_key(mode, wire))
    return out


__all__ = ["ROLES", "BITS", "mode_key", "parse_mode", "modes_for", "role_params", "kind_params", "layer_bytes", "bench_bytes", "items_for", "cache_keys"]
