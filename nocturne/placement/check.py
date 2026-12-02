"""Build the candidate placements for one model and check each with the engine planner. Runs under the engine python.
Usage: echo '{"model": "~/models/x.gguf", "peers": [{"name": "m5", "device": "mps", "budget_gb": 16.7}], "policy": {}}' |
         <engine python> -m nocturne.placement.check        (prints one line: PLACEMENT_JSON {...})
The manifest comes from the planner's own bytes for one rank. A candidate the planner rejects is built again with a
margin on every budget (3 percent, then 8), and is reported as not feasible with the planner's text if that fails too."""
import json
import os
import sys
from dataclasses import asdict, replace

from .auto import Candidate, Manifest, Peer, Policy, candidates

MARK = "PLACEMENT_JSON "
MARGINS = (0.0, 0.03, 0.08)


def manifest_of(model: str, dims, device: str, policy: Policy) -> Manifest:
    from ..engines.torch_tp.plan import placement_from_dict, plan
    one = {"model": model, "max_seq_len": policy.max_seq_len, "prefill_max": policy.prefill_max, "granule": policy.granule,
           "stages": [{"name": "s0", "layers": [0, dims.n_layers], "embed": True, "lm_head": True,
                       "ranks": [{"host": "requester", "device": device, "port": policy.port}]}]}
    p = plan(dims, placement_from_dict(one), check_budget=False)[0].planned
    return Manifest(model=model, n_layers=dims.n_layers, layer_bytes=p["layer_bytes"], kv_layer_bytes=p["kv"] / dims.n_layers,
                    vocab_bytes=p["vocab_bytes"] / (1 if dims.tied else 2), workspace_bytes=p["workspace"], tied=dims.tied)


def verify(c: Candidate, dims) -> dict:
    """The planner's answer for one candidate: its ranks with planned bytes, the frames and the bytes per decode step."""
    from ..engines.torch_tp.plan import PlanError, bytes_per_step, frames_per_step, placement_from_dict, plan
    try:
        specs = plan(dims, placement_from_dict(c.placement))
    except PlanError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "frames_per_step": frames_per_step(specs)["total"], "bytes_per_step": bytes_per_step(specs, dims.hidden),
            "ranks": [{"name": s.name, "host": s.host, "device": s.device, "layers": list(s.layers), "heads": [s.q0, s.q1],
                       "group_size": s.group_size, "planned_bytes": s.planned["total"], "weight_bytes": s.planned["weights"],
                       "budget_bytes": s.budget} for s in specs]}


def run(req: dict) -> dict:
    from ..engines.torch_tp.config import load_config
    from ..engines.torch_tp.gguf_source import weight_meta
    from ..engines.torch_tp.plan import Dims
    policy = Policy(**(req.get("policy") or {}))
    peers = [Peer(p["name"], p["device"], float(p["budget_gb"])) for p in req["peers"]]
    path = os.path.expanduser(req["model"])
    dims = Dims.of(load_config(path), weight_meta(path))
    m = manifest_of(req["model"], dims, peers[0].device, policy)
    out = {}
    for margin in MARGINS:
        for c in candidates(peers, m, replace(policy, margin=margin)):
            if c.mode in out and (out[c.mode]["feasible"] or not out[c.mode].get("planner_error")):
                continue                              # accepted already, or not feasible by the byte model itself
            row = {**asdict(c), "margin": margin}
            if c.feasible:
                v = verify(c, dims)
                if v["ok"]:
                    row.update(v)
                else:
                    row.update(feasible=False, reason="the planner rejects it: " + v["error"], planner_error=True)
            out[c.mode] = row
    return {"ok": True, "manifest": asdict(m), "dims": {"n_layers": dims.n_layers, "n_heads": dims.n_heads, "hidden": dims.hidden,
                                                         "vocab": dims.vocab, "quantized": dims.quant is not None},
            "candidates": [out[c] for c in ("single", "PP", "hybrid", "TP") if c in out]}


def main() -> int:
    try:
        res = run(json.loads(sys.stdin.read()))
    except Exception as e:      # noqa: BLE001 - a model the engine cannot read, a bad request: the caller shows the text
        res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    print(MARK + json.dumps(res), flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
