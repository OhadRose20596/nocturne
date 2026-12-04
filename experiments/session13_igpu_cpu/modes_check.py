"""Session 13 verify: what the compute dtype and the residency of a cpu rank do to the numbers, with the engine's own loader and model.
Usage: python modes_check.py ppl <model.gguf> --out FILE     perplexity per device, compute dtype and residency (criterion of engine_gguf)
       python modes_check.py hop <model> --cut 14 --out FILE   hidden state at the hop after layers 0..cut: cpu bf16, cpu fp32, mps bf16
ppl scores 4 chunks of 128 tokens of wikitext-2 test from character 200000, as experiments/engine_gguf/ppl_engine.py does.
hop runs the prompts of workload W1 through the first `cut` layers; a float32 state is rounded to bf16, as the rank sends it."""
import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments" / "engine_gguf"))
from nocturne.engines.torch_tp import devices  # noqa: E402
from nocturne.engines.torch_tp.config import load_config  # noqa: E402
from nocturne.engines.torch_tp.loader import LoadSpec, load_slices  # noqa: E402
from nocturne.engines.torch_tp.model import Comm, Qwen2TP, rms_norm  # noqa: E402
from nocturne.engines.torch_tp.quant import linear  # noqa: E402
from nocturne.engines.torch_tp.shard import SliceSpec  # noqa: E402

WIKI = Path(os.path.expanduser("~/models/data/wikitext-2-raw/wikitext-2-raw/wiki.test.raw"))
WORKLOAD = ROOT / "experiments" / "session11_measure" / "workload_w1.json"
DT = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float16": torch.float16}


def full_slice(cfg):
    return SliceSpec(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.intermediate_size, 0, cfg.num_attention_heads,
                     0, cfg.intermediate_size)


def build(model, cfg, device, dtype, resident, layers, head, max_seq):
    sl = full_slice(cfg)
    ls = LoadSpec(layers, sl, (0, cfg.vocab_size), (0, cfg.vocab_size) if head else None, head)
    t0 = time.perf_counter()
    w, nbytes = load_slices(model, cfg, ls, device, dtype=DT[dtype], resident=resident)
    m = Qwen2TP(cfg, w, sl, device, max_seq, dtype=DT[dtype], layers=layers)
    return m, nbytes, time.perf_counter() - t0


def ppl(a):
    from ppl_engine import token_ids
    model = os.path.expanduser(a.model)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(WIKI.read_text()[200000:200000 + 12000])
    ids = token_ids(model, f.name)
    os.unlink(f.name)
    cfg = load_config(model)
    chunk, chunks = 128, 4
    first = chunk // 2
    rows = []
    for dev in a.devices.split(","):
        for dt in a.dtypes.split(","):
            for res in a.resident.split(","):
                m, nbytes, load_s = build(model, cfg, dev, dt, res, (0, cfg.num_hidden_layers), True, chunk + 8)
                nll, count, t0 = 0.0, 0, time.perf_counter()
                with torch.inference_mode():
                    for k in range(chunks):
                        t = ids[k * chunk:(k + 1) * chunk]
                        h = m.layers_forward(m.embed_tokens(t[:-1]), 0, Comm())
                        lg = linear(rms_norm(h[first:], m.norm, cfg.rms_norm_eps), m.lm_head).float()
                        lp = F.log_softmax(lg, dim=-1)
                        nll += -lp.gather(1, torch.tensor(t[first + 1:], device=lp.device)[:, None]).sum().item()
                        count += len(t[first + 1:])
                devices.synchronize(dev, torch)
                row = {"device": dev, "compute_dtype": dt, "resident": res, "ppl": math.exp(nll / count), "scored_tokens": count,
                       "tensor_bytes": nbytes, "load_s": round(load_s, 2), "score_s": round(time.perf_counter() - t0, 2)}
                print(json.dumps(row), flush=True)
                rows.append(row)
                del m
    Path(a.out).write_text(json.dumps({"model": model, "torch": torch.__version__, "threads": torch.get_num_threads(), "rows": rows}, indent=1))


def hop(a):
    from nocturne.engines.torch_tp.engine import chat_ids
    from nocturne.engines.torch_tp.gguf_source import load_tokenizer
    model = os.path.expanduser(a.model)
    cfg = load_config(model)
    tok = load_tokenizer(model)
    prompts = json.loads(WORKLOAD.read_text())["prompts"]
    ids = {q["id"]: chat_ids(tok, [{"role": "user", "content": q["prompt"]}]) for q in prompts}
    modes = [("cpu", "bfloat16"), ("cpu", "float32"), ("mps", "bfloat16")] if torch.backends.mps.is_available() else [("cpu", "bfloat16"), ("cpu", "float32")]
    state = {}
    for dev, dt in modes:
        m, _, _ = build(model, cfg, dev, dt, "chunked", (0, a.cut), False, 512)
        with torch.inference_mode():
            # what leaves the rank: the state in the wire dtype (bf16), on the host
            state[dev, dt] = {k: m.layers_forward(m.embed_tokens(v), 0, Comm()).to(torch.bfloat16).float().cpu() for k, v in ids.items()}
            if dt == "float32":         # the float32 state before the rounding to the wire, for what the rounding alone costs
                state[dev, "float32 unrounded"] = {k: m.layers_forward(m.embed_tokens(v), 0, Comm()).float().cpu() for k, v in ids.items()}
        del m

    def diff(x, y):
        out = {"max_abs": 0.0, "max_abs_last_token": 0.0, "rel_max": 0.0, "rel_l2": 0.0, "prompts": {}}
        for k in ids:
            d = (state[x][k] - state[y][k]).abs()
            ref = state[y][k]
            row = {"max_abs": d.max().item(), "max_abs_last_token": d[-1].max().item(), "ref_max_abs": ref.abs().max().item(),
                   "rel_l2": (d.norm() / ref.norm()).item(), "rel_l2_last_token": (d[-1].norm() / ref[-1].norm()).item()}
            out["prompts"][k] = row
            out["max_abs"] = max(out["max_abs"], row["max_abs"])
            out["max_abs_last_token"] = max(out["max_abs_last_token"], row["max_abs_last_token"])
            out["rel_max"] = max(out["rel_max"], row["max_abs"] / row["ref_max_abs"])
            out["rel_l2"] = max(out["rel_l2"], row["rel_l2"])
        return out

    pairs = [(("cpu", "float32"), ("cpu", "bfloat16")), (("cpu", "float32 unrounded"), ("cpu", "float32"))]
    if ("mps", "bfloat16") in state:
        pairs += [(("cpu", "bfloat16"), ("mps", "bfloat16")), (("cpu", "float32"), ("mps", "bfloat16"))]
    res = {"model": model, "cut": a.cut, "prompts": len(ids), "torch": torch.__version__,
           "pairs": {f"{x[0]} {x[1]} against {y[0]} {y[1]}": diff(x, y) for x, y in pairs}}
    for name, d in res["pairs"].items():
        print(f"{name}: max abs {d['max_abs']:.4f} (last token {d['max_abs_last_token']:.4f}), relative to the largest value {d['rel_max']:.5f}, "
              f"relative L2 {d['rel_l2']:.5f}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ppl")
    p.add_argument("model")
    p.add_argument("--devices", default="cpu,mps")
    p.add_argument("--dtypes", default="bfloat16,float32")
    p.add_argument("--resident", default="chunked,dense")
    p.add_argument("--out", required=True)
    h = sub.add_parser("hop")
    h.add_argument("model")
    h.add_argument("--cut", type=int, default=14)
    h.add_argument("--out", required=True)
    a = ap.parse_args()
    {"ppl": ppl, "hop": hop}[a.cmd](a)


if __name__ == "__main__":
    main()
