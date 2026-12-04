"""Compute profile of one host for one model shape (session 12, P2). docs/PLANNER.md, "The compute profile".
Usage: python -m nocturne.engines.torch_tp.profile bench --shape '<json>' --device mps [--repeats 20] [--no-contend]
The benchmark builds one decoder layer per layer kind of the shape from random weights (no model file, nothing is
shipped) with the engine's own layer code, device and dtype, and times: a decode step at a KV length of 256, a prefill
step of 64 tokens, the output head, the embedding, and two processes that compute on the device at once.
One layer and the same layer three times give the time per layer (the slope) and the fixed time of a step (the rest).
decode_ms is one layer for one token; prefill_ms is what every further token of a prefill step adds to a layer.
Prints one line: PROFILE_JSON {...}. The operator caches it (cached, below) under ~/.nocturne/profile/<host>/<shape key>.json
and takes it again when it is older than 7 days, when the engine files or torch changed, or with --reprofile."""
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


def build(shape: dict, kind: dict, device: str, max_seq: int):
    """A Qwen2TP of one layer of this kind, on the device, as a rank that holds every head and every MLP row."""
    import torch
    from .config import ModelConfig
    from .model import Qwen2TP
    from .shard import SliceSpec
    H, I, nh, nkv, hd = shape["hidden"], shape["intermediate"], shape["n_heads"], shape["n_kv_heads"], shape["head_dim"]
    dt = getattr(torch, shape["dtype"])
    cfg = ModelConfig(hidden_size=H, intermediate_size=I, num_hidden_layers=1, num_attention_heads=nh, num_key_value_heads=nkv,
                      vocab_size=shape["vocab"], rms_norm_eps=1e-6, rope_theta=1e6, tie_word_embeddings=shape["tied"],
                      max_position_embeddings=max_seq, eos_token_ids=(), arch_name=shape["arch"], head_dim=hd)
    qt = kind["qtypes"] or {}
    dn = shape.get("resident") == "dense"
    p = "model.layers.0."
    w = {p + "input_layernorm.weight": _rand((H,), dt, device) + 1, p + "post_attention_layernorm.weight": _rand((H,), dt, device) + 1,
         p + "self_attn.q_proj.weight": _weight(nh * hd, H, qt.get("q"), dt, device, dn),
         p + "self_attn.k_proj.weight": _weight(nkv * hd, H, qt.get("k"), dt, device, dn),
         p + "self_attn.v_proj.weight": _weight(nkv * hd, H, qt.get("v"), dt, device, dn),
         p + "self_attn.o_proj.weight": _weight(H, nh * hd, qt.get("o"), dt, device, dn),
         p + "mlp.gate_proj.weight": _weight(I, H, qt.get("gate"), dt, device, dn),
         p + "mlp.up_proj.weight": _weight(I, H, qt.get("up"), dt, device, dn),
         p + "mlp.down_proj.weight": _weight(H, I, qt.get("down"), dt, device, dn)}
    if shape["qkv_bias"]:
        w.update({p + "self_attn.q_proj.bias": _rand((nh * hd,), dt, device), p + "self_attn.k_proj.bias": _rand((nkv * hd,), dt, device),
                  p + "self_attn.v_proj.bias": _rand((nkv * hd,), dt, device)})
    if shape["qk_norm"]:
        w.update({p + "self_attn.q_norm.weight": _rand((hd,), dt, device) + 1, p + "self_attn.k_norm.weight": _rand((hd,), dt, device) + 1})
    return Qwen2TP(cfg, w, SliceSpec(nh, nkv, hd, I, 0, nh, 0, I), device, max_seq, dt, layers=(0, 1))


def _step(model, h, pos0: int, device: str) -> float:
    """One step as a pipeline rank does it: the layers, wait for the device, the hidden state to the host. Seconds."""
    from .hybrid import sync
    from .model import Comm
    t0 = time.perf_counter()
    out = model.layers_forward(h, pos0, Comm(), 0)
    sync(device)
    out.contiguous().cpu()
    return time.perf_counter() - t0


def _median_ms(model, h, pos0: int, device: str, repeats: int) -> float:
    for _ in range(WARMUP):
        _step(model, h, pos0, device)
    return statistics.median(_step(model, h, pos0, device) for _ in range(repeats)) * 1e3


def _slope(model, h, pos0: int, device: str, repeats: int) -> tuple:
    """(ms per layer, fixed ms per step): the same layer once and three times."""
    one = model.layers
    t1 = _median_ms(model, h, pos0, device, repeats)
    model.layers = one * 3
    t3 = _median_ms(model, h, pos0, device, repeats)
    model.layers = one
    per = max(0.0, (t3 - t1) / 2)
    return per, max(0.0, t1 - per), t1, t3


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


def bench(shape: dict, device: str, repeats: int = REPEATS, contend: bool = True, contend_s: float = CONTEND_S) -> dict:
    import socket
    import torch
    from .hybrid import sync
    from .hybrid_run import engine_hash_local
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
        out = {"host": socket.gethostname().split(".")[0], "device": device, "torch": torch.__version__, "engine_sha256": engine_hash_local(),
               "time": time.time(), "shape_key": shape_key(shape), "kinds": kinds, "step_ms": statistics.median(fixed),
               "kv_len": KV_LEN, "prefill_tokens": PREFILL_TOKENS, "repeats": repeats}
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
    a = ap.parse_args(argv)
    shape = json.loads(open(a.shape).read() if os.path.exists(a.shape) else a.shape)
    if a.cmd == "contend":
        contend_child(shape, a.device, a.seconds)
        return 0
    print(MARK + json.dumps(bench(shape, a.device, a.repeats, not a.no_contend, a.seconds)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
