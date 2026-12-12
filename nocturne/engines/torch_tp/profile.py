"""Compute profile of one host for one model shape (session 12, P2). docs/PLANNER.md, "The compute profile".
Usage: python -m nocturne.engines.torch_tp.profile bench --shape '<json>' --device mps [--repeats 20] [--no-contend]
The benchmark builds one decoder layer per layer kind of the shape from random weights (no model file, nothing is
shipped) with the engine's own layer code, device and dtype, and times: a decode step at a KV length of 256, a prefill
step of 64 tokens, the output head, the embedding, and two processes that compute on the device at once.
One layer and the same layer three times give the time per layer (the slope) and the fixed time of a step (the rest).
decode_ms is one layer for one token; prefill_ms is what every further token of a prefill step adds to a layer.
Prints one line: PROFILE_JSON {...}. The registry keeps it (docs/PLANNER.md section 13); with --fresh the operator caches
it (cached, below) under ~/.nocturne/profile/<host>/<shape key>.json as before session 14.
       python -m nocturne.engines.torch_tp.profile summary --device mps
The device summary: the rate per weight of every stored type on two reference layers, a large copy and a matmul.
It does not depend on a model shape; the planner estimates a shape it has never seen from it (nocturne/registry/estimate.py).
       python -m nocturne.engines.torch_tp.profile bench --shape '<json>' --device mps --share 1,0.5,0.33
One layer as one rank of a TP group holds it at each share (session 14, B6): the query heads and the MLP rows of the
share, and after each of the two partial sums what a rank does on its own device: wait for the device, the partial to
the host, the sum, the sum back. No peer and no network. The profile gains `shares`. docs/PLANNER.md section 14."""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time

MARK = "PROFILE_JSON "
KV_LEN, PREFILL_TOKENS, REPEATS, WARMUP = 256, 64, 20, 5
CONTEND_S = 3.0
MAX_AGE_S = 7 * 86400
ROLES = ("q", "k", "v", "o", "gate", "up", "down")
SUMMARY_MARK = "SUMMARY_JSON "
SUMMARY_TYPES = ("BF16", "Q4_K", "Q5_K", "Q6_K", "Q8_0")       # the stored types of the models in use; BF16 is an unquantized weight
SUMMARY_REFS = ({"hidden": 1024, "intermediate": 5632, "n_heads": 8, "n_kv_heads": 2},        # 20 and 124 million weights, the MLP
                {"hidden": 2560, "intermediate": 14080, "n_heads": 20, "n_kv_heads": 4})      # 5.5 times the hidden size as in Qwen2.5
SUMMARY_TYPE_S, SUMMARY_TOTAL_S = 45.0, 150.0                  # a type that is slow on this device is cut short and said so
COPY_BYTES = 256 << 20
MATMUL_N = 2048
MLP_GRANULE = 128                                              # plan.py: the MLP rows of a rank come in granules of this size
SUMMARY_SHARES = (1.0, 0.5, 0.33)                              # the shares of the device summary, on the larger reference layer
SHARE_REPEATS = 8


# ---- the shape: pure, no torch -----------------------------------------------------------------------------------------
def shape_of(dims, cfg=None) -> dict:
    """What decides the time of a layer: the sizes, the architecture switches and the stored type of every weight."""
    q = dims.quant
    kinds: list = []
    if q is None:
        kinds.append({"qtypes": None, "layers": list(range(dims.n_layers))})
    else:
        by: dict = {}
        for i in range(dims.n_layers):
            by.setdefault(tuple(getattr(q, r)[i] for r in ROLES), []).append(i)
        kinds = [{"qtypes": dict(zip(ROLES, k)), "layers": v} for k, v in sorted(by.items(), key=lambda kv: kv[1][0])]
    return {"hidden": dims.hidden, "intermediate": dims.intermediate, "n_layers": dims.n_layers, "n_heads": dims.n_heads,
            "n_kv_heads": dims.n_kv_heads, "head_dim": dims.head_dim, "vocab": dims.vocab, "tied": dims.tied,
            "qkv_bias": dims.qkv_bias, "qk_norm": dims.qk_norm, "arch": getattr(cfg, "arch_name", None) or ("qwen3" if dims.qk_norm else "qwen2" if dims.qkv_bias else "llama"),
            "dtype": "bfloat16", "kinds": kinds, "embed_qtype": q.embed if q else None, "head_qtype": q.head if q else None}


def mode_shape(shape: dict, compute_dtype: str | None = None, resident: str | None = None, threads: int | None = None) -> dict:
    """The shape for one compute mode of a host (session 13): the dtype the layer computes in, dense residency of a
    quantized weight, a thread count. Each is part of the shape only when it differs from the default, so the default
    mode keeps the shape, and the cache file, of before."""
    out = dict(shape)
    if compute_dtype:
        out["dtype"] = compute_dtype
    if resident == "dense":
        out["resident"] = "dense"
    if threads:
        out["threads"] = int(threads)
    return out


def shape_key(shape: dict) -> str:
    """A file name for the shape: readable sizes and a hash of everything that decides the time."""
    # one kind: the layer count does not change the time of a layer. Several kinds: which layers hold which kind is part of the key
    one = len(shape["kinds"]) == 1
    s = dict(shape, n_layers=None, kinds=[k["qtypes"] if one else [k["qtypes"], k["layers"]] for k in shape["kinds"]])
    h = hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:12]
    kind = "bf16" if shape["kinds"][0]["qtypes"] is None else shape["kinds"][0]["qtypes"]["gate"].lower()
    return f"{shape['arch']}_h{shape['hidden']}_i{shape['intermediate']}_q{shape['n_heads']}_{kind}_{h}"


def per_layer(profile: dict, field: str, n_layers: int) -> tuple:
    """One value per layer of the model from the per kind values of a profile. A profile of one kind serves a model
    of any layer count."""
    if len(profile["kinds"]) == 1:
        return tuple([profile["kinds"][0][field]] * n_layers)
    out = [None] * n_layers
    for k in profile["kinds"]:
        for i in k["layers"]:
            if i < n_layers:
                out[i] = k[field]
    if any(v is None for v in out):
        raise ValueError(f"the profile has no {field} for some layers of the model")
    return tuple(out)


def complete(profile: dict, shape: dict | None = None) -> bool:
    """Does the profile hold every number the planner reads: per kind the layers, the decode and the prefill time,
    and the head, embedding and step times. With a shape of several kinds: the kinds cover every layer once."""
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and 0 <= v < float("inf")

    kinds = profile.get("kinds")
    if not isinstance(kinds, list) or not kinds or not all(num(profile.get(f)) for f in ("head_ms", "embed_ms", "step_ms")):
        return False
    for k in kinds:
        if not isinstance(k, dict) or not num(k.get("decode_ms")) or k["decode_ms"] <= 0 or not num(k.get("prefill_ms")):
            return False
        if not isinstance(k.get("layers"), list) or not k["layers"]:
            return False
    if shape and len(shape["kinds"]) > 1:
        return sorted(i for k in kinds for i in k["layers"]) == list(range(shape["n_layers"]))
    return True


def stale(profile: dict | None, engine_sha256: str, torch_version: str | None, now: float | None = None, device: str | None = None,
          shape: dict | None = None) -> str | None:
    """Why a cached profile must be measured again, or None."""
    if not profile:
        return "no cached profile"
    if not complete(profile, shape):
        return "the cached profile is not complete"
    if device and profile.get("device") != device:
        return "the device changed"
    if (now or time.time()) - float(profile.get("time") or 0) > MAX_AGE_S:
        return "older than 7 days"
    if profile.get("engine_sha256") != engine_sha256:
        return "the engine files changed"
    if torch_version and profile.get("torch") != torch_version:
        return "torch changed"
    return None


def cache_path(host: str, shape: dict, root: str = "~/.nocturne/profile") -> str:
    return os.path.join(os.path.expanduser(root), host, shape_key(shape) + ".json")


# ---- the benchmark: torch ----------------------------------------------------------------------------------------------
def _rand(shape, dtype, device):
    import torch
    return (torch.randn(*shape, device=device) * 0.02).to(dtype)


def _weight(out_f: int, in_f: int, qtype: str | None, dtype, device, dense: bool = False):
    """A weight matrix as the engine holds it: a plain tensor (safetensors), or GGUF blocks of random bytes. Two bits of
    every byte are cleared, so a half float scale of a block is small and finite wherever it sits in the block.
    dense: the blocks are expanded once, as the loader does with resident = dense."""
    import torch
    from .quant import BLOCK, DENSE, QuantLinear
    if qtype is None:
        return _rand((out_f, in_f), dtype, device)
    if qtype in DENSE:
        w = QuantLinear(_rand((out_f, in_f), DENSE[qtype], device), qtype)
    else:
        bs, ts = BLOCK[qtype]
        w = QuantLinear(torch.randint(0, 256, (out_f, in_f // bs, ts), dtype=torch.uint8, device=device) & 0x9F, qtype)
    return w.weight(dtype) if dense else w


def share_slice(shape: dict, kind: dict, share: float) -> dict:
    """Pure. What the first rank of a TP group holds of one layer at this share: query heads [0, q1) and MLP rows
    [0, m1), cut where the engine planner may cut (plan.py): heads at a block boundary of o_proj, MLP rows in granules
    that are a multiple of the block of down_proj. Never less than one unit of each. weights_share is the part of the
    layer's weights the rank holds; the KV heads follow from the query heads, so it is a little over the share."""
    from .quant import BLOCK
    H, I, nh, nkv, hd = shape["hidden"], shape["intermediate"], shape["n_heads"], shape["n_kv_heads"], shape["head_dim"]
    qt = kind["qtypes"] or {}
    blk = lambda role: BLOCK[qt[role]][0] if qt.get(role) in BLOCK else 1
    gcd = lambda a, b: a if not b else gcd(b, a % b)
    hu = blk("o") // gcd(blk("o"), hd)
    gm = MLP_GRANULE * blk("down") // gcd(MLP_GRANULE, blk("down"))
    q1 = nh if share >= 1 else min(nh, max(hu, round(nh * share / hu) * hu))
    m1 = I if share >= 1 else min(I, max(gm, round(I * share / gm) * gm))
    g = nh // nkv
    kv1 = (q1 - 1) // g + 1
    full = 2 * nh * hd * H + 2 * nkv * hd * H + 3 * I * H
    held = 2 * q1 * hd * H + 2 * kv1 * hd * H + 3 * m1 * H
    return {"share": share, "heads": q1, "kv_heads": kv1, "mlp_rows": m1, "weights_share": held / full}


class _LocalReduce:
    """The all-reduce of a rank with no peer: wait for the device, the partial to the host, the sum with a peer's partial
    (zeros), the sum back to the device. What a rank of a TP group does on its own device twice per layer."""

    def __init__(self, device: str):
        self.device, self.zero = device, {}

    def all_reduce(self, x):
        from .devices import synchronize
        synchronize(self.device)
        xc = x.contiguous().cpu()
        key = (tuple(xc.shape), xc.dtype)
        if key not in self.zero:
            self.zero[key] = xc.new_zeros(xc.shape)
        return (xc + self.zero[key]).to(self.device)


def build(shape: dict, kind: dict, device: str, max_seq: int, share: float = 1.0):
    """A Qwen2TP of one layer of this kind, on the device, as a rank that holds every head and every MLP row; with a
    share under 1, as the first rank of a TP group that holds share_slice of it."""
    import torch
    from .config import ModelConfig
    from .model import Qwen2TP
    from .shard import SliceSpec
    H, I, nh, nkv, hd = shape["hidden"], shape["intermediate"], shape["n_heads"], shape["n_kv_heads"], shape["head_dim"]
    cut = share_slice(shape, kind, share)
    q1, kv1, m1 = cut["heads"], cut["kv_heads"], cut["mlp_rows"]
    dt = getattr(torch, shape["dtype"])
    cfg = ModelConfig(hidden_size=H, intermediate_size=I, num_hidden_layers=1, num_attention_heads=nh, num_key_value_heads=nkv,
                      vocab_size=shape["vocab"], rms_norm_eps=1e-6, rope_theta=1e6, tie_word_embeddings=shape["tied"],
                      max_position_embeddings=max_seq, eos_token_ids=(), arch_name=shape["arch"], head_dim=hd)
    qt = kind["qtypes"] or {}
    dn = shape.get("resident") == "dense"
    p = "model.layers.0."
    w = {p + "input_layernorm.weight": _rand((H,), dt, device) + 1, p + "post_attention_layernorm.weight": _rand((H,), dt, device) + 1,
         p + "self_attn.q_proj.weight": _weight(q1 * hd, H, qt.get("q"), dt, device, dn),
         p + "self_attn.k_proj.weight": _weight(kv1 * hd, H, qt.get("k"), dt, device, dn),
         p + "self_attn.v_proj.weight": _weight(kv1 * hd, H, qt.get("v"), dt, device, dn),
         p + "self_attn.o_proj.weight": _weight(H, q1 * hd, qt.get("o"), dt, device, dn),
         p + "mlp.gate_proj.weight": _weight(m1, H, qt.get("gate"), dt, device, dn),
         p + "mlp.up_proj.weight": _weight(m1, H, qt.get("up"), dt, device, dn),
         p + "mlp.down_proj.weight": _weight(H, m1, qt.get("down"), dt, device, dn)}
    if shape["qkv_bias"]:
        w.update({p + "self_attn.q_proj.bias": _rand((q1 * hd,), dt, device), p + "self_attn.k_proj.bias": _rand((kv1 * hd,), dt, device),
                  p + "self_attn.v_proj.bias": _rand((kv1 * hd,), dt, device)})
    if shape["qk_norm"]:
        w.update({p + "self_attn.q_norm.weight": _rand((hd,), dt, device) + 1, p + "self_attn.k_norm.weight": _rand((hd,), dt, device) + 1})
    return Qwen2TP(cfg, w, SliceSpec(nh, nkv, hd, I, 0, q1, 0, m1), device, max_seq, dt, layers=(0, 1))


def _step(model, h, pos0: int, device: str, comm=None) -> float:
    """One step as a pipeline rank does it: the layers, wait for the device, the hidden state to the host. Seconds.
    comm: the all-reduce of the step (a rank of a TP group); none for a pipeline rank."""
    from .devices import synchronize
    from .model import Comm
    t0 = time.perf_counter()
    out = model.layers_forward(h, pos0, comm or Comm(), 0)
    synchronize(device)
    out.contiguous().cpu()
    return time.perf_counter() - t0


def _median_ms(model, h, pos0: int, device: str, repeats: int, comm=None) -> float:
    for _ in range(WARMUP):
        _step(model, h, pos0, device, comm)
    return statistics.median(_step(model, h, pos0, device, comm) for _ in range(repeats)) * 1e3


def _slope(model, h, pos0: int, device: str, repeats: int, comm=None) -> tuple:
    """(ms per layer, fixed ms per step): the same layer once and three times."""
    one = model.layers
    t1 = _median_ms(model, h, pos0, device, repeats, comm)
    model.layers = one * 3
    t3 = _median_ms(model, h, pos0, device, repeats, comm)
    model.layers = one
    per = max(0.0, (t3 - t1) / 2)
    return per, max(0.0, t1 - per), t1, t3


def share_factors(rows: list) -> list:
    """Pure. rows: one per share with weights_share and decode_ms, the share 1 row among them. Adds to each row
    `factor`: its decode time over (its part of the weights times the decode time at share 1). 1.0: the time of a rank
    falls with its share, as the cost model assumes. Over 1.0: a rank at this share is slower than the model says."""
    full = next((r["decode_ms"] for r in rows if r["weights_share"] >= 1.0), None)
    return [dict(r, factor=(r["decode_ms"] / (r["weights_share"] * full)) if full else None) for r in rows]


def bench_shares(shape: dict, kind: dict, device: str, shares, repeats: int = SHARE_REPEATS, plain: bool = True) -> list:
    """One layer of this kind as a TP rank at each share: decode ms per layer with the rank's own all-reduce work
    (decode_ms) and, with plain, without it (compute_ms), and the share factor of both. Share 1 is always measured."""
    import torch
    dt, rows = getattr(torch, shape["dtype"]), []
    with torch.inference_mode():
        for share in sorted({1.0, *[float(x) for x in shares]}, reverse=True):
            model = build(shape, kind, device, KV_LEN + PREFILL_TOKENS + 8, share)
            h = _rand((1, shape["hidden"]), dt, device)
            tp, _, _, _ = _slope(model, h, KV_LEN, device, repeats, _LocalReduce(device))
            row = dict(share_slice(shape, kind, share), decode_ms=tp)
            if plain:
                row["compute_ms"] = _slope(model, h, KV_LEN, device, repeats)[0]
            rows.append(row)
            del model
    out = share_factors(rows)
    for r, c in zip(out, share_factors([dict(r, decode_ms=r["compute_ms"]) for r in rows]) if plain else ()):
        r["compute_factor"] = c["factor"]
    return out


def _loop_for(model, h, device: str, seconds: float) -> tuple:
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        _step(model, h, KV_LEN, device)
        n += 1
    return (time.perf_counter() - t0) / n * 1e3, n


def _contention(model, shape: dict, kind: dict, device: str, seconds: float) -> dict:
    """Two processes on the device at once: the mean step time of both while they overlap, over twice the time alone.
    1.0: the device shares its time without loss. Under 1.0: it has room for both. Over 1.0: sharing costs."""
    h = _rand((1, shape["hidden"]), getattr(__import__("torch"), shape["dtype"]), device)
    alone, _ = _loop_for(model, h, device, seconds)
    cmd = [sys.executable, "-m", "nocturne.engines.torch_tp.profile", "contend", "--shape", json.dumps(dict(shape, kinds=[kind])),
           "--device", device, "--seconds", str(seconds)]
    child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        line = child.stdout.readline()
        if not line.startswith("READY"):
            return {"contention": None, "error": (line + child.stderr.read())[-300:]}
        child.stdin.write("GO\n")
        child.stdin.flush()
        both, _ = _loop_for(model, h, device, seconds)
        res = json.loads(child.stdout.readline())
    finally:
        try:
            child.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            child.kill()
    return {"contention": (both + res["ms"]) / 2 / (2 * alone), "alone_ms": alone, "together_ms": [both, res["ms"]], "seconds": seconds}


def contend_child(shape: dict, device: str, seconds: float) -> None:
    import torch
    if shape.get("threads"):
        torch.set_num_threads(int(shape["threads"]))
    model = build(shape, shape["kinds"][0], device, KV_LEN + PREFILL_TOKENS + 8)
    h = _rand((1, shape["hidden"]), getattr(torch, shape["dtype"]), device)
    _median_ms(model, h, KV_LEN, device, 3)
    print("READY", flush=True)
    sys.stdin.readline()
    ms, n = _loop_for(model, h, device, seconds)
    print(json.dumps({"ms": ms, "steps": n}), flush=True)


def bench(shape: dict, device: str, repeats: int = REPEATS, contend: bool = True, contend_s: float = CONTEND_S, shares=None) -> dict:
    import torch
    from .devices import synchronize as sync
    from .quant import QuantLinear
    dt = getattr(torch, shape["dtype"])
    H = shape["hidden"]
    dn = shape.get("resident") == "dense"
    if shape.get("threads"):
        torch.set_num_threads(int(shape["threads"]))
    max_seq = KV_LEN + PREFILL_TOKENS + 8
    kinds, first, fixed = [], None, []
    with torch.inference_mode():
        for kind in shape["kinds"]:
            model = build(shape, kind, device, max_seq)
            dec, o, d1, d3 = _slope(model, _rand((1, H), dt, device), KV_LEN, device, repeats)
            pre, _, p1, p3 = _slope(model, _rand((PREFILL_TOKENS, H), dt, device), 0, device, repeats)
            fixed.append(o)
            kinds.append({"layers": kind["layers"], "qtypes": kind["qtypes"], "decode_ms": dec,
                          "prefill_ms": max(0.0, pre - dec) / (PREFILL_TOKENS - 1),
                          "raw_ms": {"decode_1": d1, "decode_3": d3, "prefill_1": p1, "prefill_3": p3}})
            if first is None:
                first = (model, kind)
            else:
                del model
        out = dict(identity(device), shape_key=shape_key(shape), kinds=kinds, step_ms=statistics.median(fixed),
                   kv_len=KV_LEN, prefill_tokens=PREFILL_TOKENS, repeats=repeats)
        if shape.get("compute_dtype") or shape.get("resident") or shape.get("threads"):       # a mode (session 13) names what it ran in
            out.update(compute_dtype=shape["dtype"], resident="dense" if dn else "chunked", torch_threads=torch.get_num_threads())
        out.update(_contention(first[0], shape, first[1], device, contend_s) if contend else {"contention": None})
        model = first[0]
        V = shape["vocab"]
        h = _rand((1, H), dt, device)
        model.norm = _rand((H,), dt, device) + 1
        model.lm_head = _weight(V, H, shape["head_qtype"], dt, device, dn)
        model.head_rows = (0, V)

        def head():
            t0 = time.perf_counter()
            model.head_argmax(h)
            return time.perf_counter() - t0

        for _ in range(2):
            head()
        out["head_ms"] = statistics.median(head() for _ in range(5)) * 1e3
        model.lm_head = None
        model.embed = _weight(V, H, shape["embed_qtype"], dt, device, dn)
        if not isinstance(model.embed, QuantLinear) and model.embed.dtype != dt:
            model.embed = model.embed.to(dt)
        model.embed_rows = (0, V)

        def embed():
            t0 = time.perf_counter()
            model.embed_tokens([17])
            sync(device)
            return time.perf_counter() - t0

        for _ in range(2):
            embed()
        out["embed_ms"] = statistics.median(embed() for _ in range(5)) * 1e3
    if shares:
        out["shares"] = [{"layers": kind["layers"], "rows": bench_shares(shape, kind, device, shares)} for kind in shape["kinds"]]
    return out


def identity(device: str) -> dict:
    """What a measurement is tied to: the host, the device and its hardware, torch and its thread count as the
    benchmark ran, the engine hash and the compute code hash (the files that set the time of a layer:
    nocturne/registry/freshness.py)."""
    import socket
    import torch
    from ...net import code_hashes
    from ...registry import compute_hash
    from .devices import hardware_id
    return {"host": socket.gethostname().split(".")[0], "device": device, "hardware": hardware_id(device), "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(), "engine_sha256": code_hashes()["engine"], "compute_sha256": compute_hash(), "time": time.time()}


def _ref_shape(ref: dict, qtype: str | None, dtype: str) -> tuple:
    kind = {"qtypes": dict.fromkeys(ROLES, qtype) if qtype else None, "layers": [0]}
    return dict(ref, n_layers=1, head_dim=128, vocab=1024, tied=False, qkv_bias=True, qk_norm=False, arch="qwen2", dtype=dtype,
                kinds=[kind], embed_qtype=None, head_qtype=None), kind


def _weights(ref: dict) -> int:
    H, I, q, kv = ref["hidden"], ref["intermediate"], ref["n_heads"] * 128, ref["n_kv_heads"] * 128
    return 2 * q * H + 2 * kv * H + 3 * I * H


def _line(points: list, field: str) -> tuple:
    """(ms per layer at zero weights, ns per weight) through the two reference layers; one point: through the origin."""
    (w0, a), (w1, b) = (points[0]["weights"], points[0][field]), (points[-1]["weights"], points[-1][field])
    if len(points) == 1 or b <= a:
        return 0.0, b / w1 * 1e6
    slope = (b - a) / (w1 - w0)
    return max(0.0, a - slope * w0), slope * 1e6


def summary(device: str, dtype: str = "bfloat16", repeats: int = 8, types=SUMMARY_TYPES, type_s: float = SUMMARY_TYPE_S,
            total_s: float = SUMMARY_TOTAL_S, shares=SUMMARY_SHARES) -> dict:
    """The device summary. Per stored type: the decode time of one layer on two reference layers, as a fixed time per
    layer and a time per weight; the same for what a further prefill token adds. Then a large copy on the device, a
    matmul rate, the fixed time of a step and one embedding lookup. A cpu or xpu host is also measured in float32.
    Last, per stored type, the share factor of a TP rank on the larger reference layer (bench_shares)."""
    import torch
    from .devices import shared_ram, synchronize
    t_start = time.time()
    out = dict(identity(device), dtype=dtype, types={}, skipped=[], repeats=repeats)
    fixed, embed_ms = [], None
    todo = [(t, dtype) for t in types] + ([("BF16", "float32")] if shared_ram(device) and dtype != "float32" else [])
    with torch.inference_mode():
        for qtype, dt_name in todo:
            name = qtype if dt_name == dtype else "FLOAT32"
            if time.time() - t_start > total_s:
                out["skipped"].append({"type": name, "why": f"the summary had run for {total_s:.0f} s"})
                continue
            dt, pts, t0 = getattr(torch, dt_name), [], time.time()
            for ref in SUMMARY_REFS:
                shape, kind = _ref_shape(ref, None if qtype == "BF16" else qtype, dt_name)
                model = build(shape, kind, device, KV_LEN + PREFILL_TOKENS + 8)
                n = REPEATS if qtype == "BF16" else repeats
                dec, o, _, _ = _slope(model, _rand((1, ref["hidden"]), dt, device), KV_LEN, device, n)
                pre, _, _, _ = _slope(model, _rand((PREFILL_TOKENS, ref["hidden"]), dt, device), 0, device, n)
                pts.append({"weights": _weights(ref), "decode_ms": dec, "prefill_ms": max(0.0, pre - dec) / (PREFILL_TOKENS - 1)})
                if qtype == "BF16" and dt_name == dtype:
                    fixed.append(o)
                    if embed_ms is None:
                        model.embed, model.embed_rows = _rand((shape["vocab"], ref["hidden"]), dt, device), (0, shape["vocab"])
                        ts = []
                        for _ in range(7):
                            t1 = time.perf_counter()
                            model.embed_tokens([17])
                            synchronize(device)
                            ts.append(time.perf_counter() - t1)
                        embed_ms = statistics.median(ts[2:]) * 1e3
                del model
                if time.time() - t0 > type_s:
                    break
            a, b = _line(pts, "decode_ms")
            pa, pb = _line(pts, "prefill_ms")
            out["types"][name] = {"layer_ms": a, "ns_per_weight": b, "prefill_layer_ms": pa, "prefill_ns_per_weight": pb, "points": pts,
                                  "s": time.time() - t0}
            if len(pts) < len(SUMMARY_REFS):
                out["skipped"].append({"type": name, "why": f"one reference layer only: the first took more than {type_s:.0f} s"})
        dt = getattr(torch, dtype)
        src = torch.zeros(COPY_BYTES, dtype=torch.uint8, device=device)
        ts = []
        for _ in range(6):
            t1 = time.perf_counter()
            dst = src.clone()
            synchronize(device)
            ts.append(time.perf_counter() - t1)
            del dst
        out["copy_gb_s"] = COPY_BYTES / 1e9 / statistics.median(ts[1:])
        del src
        x, y = _rand((MATMUL_N, MATMUL_N), dt, device), _rand((MATMUL_N, MATMUL_N), dt, device)
        ts = []
        for _ in range(8):
            t1 = time.perf_counter()
            (x @ y).sum().item()
            ts.append(time.perf_counter() - t1)
        out["matmul_gflops"] = 2 * MATMUL_N ** 3 / 1e9 / statistics.median(ts[2:])
    out.update(step_ms=statistics.median(fixed) if fixed else None, embed_ms=embed_ms)
    for name, rec in out["types"].items() if shares else ():
        if time.time() - t_start > total_s or len(rec["points"]) < len(SUMMARY_REFS):
            out["skipped"].append({"type": name, "why": "no share factor: the summary ran out of time, or the larger reference layer was not measured"})
            continue
        dt_name = "float32" if name == "FLOAT32" else dtype
        shape, kind = _ref_shape(SUMMARY_REFS[-1], None if name in ("BF16", "FLOAT32") else name, dt_name)
        t0 = time.time()
        rec["shares"] = bench_shares(shape, kind, device, shares, repeats, plain=False)
        rec["shares_s"] = time.time() - t0
    out["s"] = time.time() - t_start
    return out


# ---- the operator side: cache and remote runs ----------------------------------------------------------------------------
def run_remote(peer: dict, python: str, shape: dict, device: str, contend: bool = True, timeout: float = 600.0) -> dict:
    """Run the benchmark on a host (ssh when the peer has it) and read its one line."""
    import shlex
    from .hybrid_run import sh
    from .operate import shell_path
    cmd = (f"{shell_path(python)} -m nocturne.engines.torch_tp.profile bench --shape {shlex.quote(json.dumps(shape))} --device {shlex.quote(device)}"
           + ("" if contend else " --no-contend"))
    if not peer.get("ssh"):
        r = subprocess.run([python, "-m", "nocturne.engines.torch_tp.profile", "bench", "--shape", json.dumps(shape), "--device", device]
                           + ([] if contend else ["--no-contend"]), capture_output=True, text=True, timeout=timeout)
    else:
        r = sh(peer, cmd, timeout)
    for line in reversed(r.stdout.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    raise RuntimeError(f"the profile benchmark on {peer.get('name') or peer.get('host')} gave no result: {(r.stderr or r.stdout)[-300:]}")


def cached(host: str, peer: dict, python: str, shape: dict, device: str, engine_sha256: str, torch_version: str | None = None,
           reprofile: bool = False, root: str = "~/.nocturne/profile", run=run_remote, log=print) -> dict:
    """The profile of a host for a shape: the cached file when it is still good, else a new measurement, saved."""
    path = cache_path(host, shape, root)
    old, broken = None, False
    if os.path.exists(path) and not reprofile:
        try:
            with open(path) as f:
                old = json.load(f)
        except (OSError, ValueError):
            broken = True
    why = "--reprofile" if reprofile else "the cached file cannot be read" if broken else stale(old, engine_sha256, torch_version, device=device, shape=shape)
    if why is None:
        return dict(old, cache={"path": path, "used": True})
    log(f"[profile] {host}: measuring ({why})")
    new = run(dict(peer, name=host), python, shape, device)
    new["peer"] = host
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(new, f, indent=1)
    os.replace(tmp, path)               # a reader never sees half a file
    return dict(new, cache={"path": path, "used": False, "why": why})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("bench", "contend"):
        p = sub.add_parser(name)
        p.add_argument("--shape", required=True, help="the shape as JSON (profile.shape_of), or a file that holds it")
        p.add_argument("--device", required=True)
        p.add_argument("--seconds", type=float, default=CONTEND_S)
        p.add_argument("--repeats", type=int, default=REPEATS)
        p.add_argument("--no-contend", action="store_true", help="skip the two process measurement")
        p.add_argument("--share", default=None, help="bench only: shares of a TP rank to time one layer at, such as 1,0.5,0.33")
    p = sub.add_parser("summary")
    p.add_argument("--device", required=True)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--repeats", type=int, default=8)
    a = ap.parse_args(argv)
    if a.cmd == "summary":
        print(SUMMARY_MARK + json.dumps(summary(a.device, a.dtype, a.repeats)), flush=True)
        return 0
    shape = json.loads(open(a.shape).read() if os.path.exists(a.shape) else a.shape)
    if a.cmd == "contend":
        contend_child(shape, a.device, a.seconds)
        return 0
    shares = [float(x) for x in a.share.split(",") if x.strip()] if a.share else None
    print(MARK + json.dumps(bench(shape, a.device, a.repeats, not a.no_contend, a.seconds, shares)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
