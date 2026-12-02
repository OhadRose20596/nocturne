"""Automatic placement for the page: the models on this machine, a memory budget per machine, the candidates from
nocturne.placement (built and checked by the engine planner in the engine python), and the choice among them.
The expected time of a split comes from the recorded runs: runs of this model on these machines when they exist,
else the typical cost of that split across machines in all recorded runs."""
import hashlib
import json
import re
import statistics
import subprocess
from pathlib import Path

import yaml

from ..placement.auto import NAMES, Candidate, choose
from ..placement.check import MARK
from .jobs import ROOT, JobError, operator_python
from .peers import PEERS_PATH, load_peers
from .runs import model_name

MODELS = Path.home() / "models"
DEVICE = {"metal": "mps", "mps": "mps", "cuda": "cuda", "cpu": "cpu"}
MPS_MARGIN_GB = 1.5          # MPS held 1.3 to 1.5 GB above the plan in the 32B runs (engine GGUF part 2)
CUDA_SHARE = 0.9             # 7.2 GB of an 8 GB card, as in the three machine placements
CONTEXTS = (512, 2048, 4096)
SPLITS = ("auto", "single", "PP", "hybrid", "TP")
_cache: dict[str, dict] = {}


def local_models(root: Path = MODELS) -> list[dict]:
    """Model files on this machine: GGUF files under ~/models and ~/models/gguf, safetensors directories under ~/models/hf."""
    out = []
    for f in sorted(list(root.glob("*.gguf")) + list((root / "gguf").glob("*.gguf")), key=lambda p: p.name.lower()):
        out.append({"path": "~/" + str(f.relative_to(Path.home())), "name": f.stem, "kind": "GGUF", "bytes": f.stat().st_size})
    for d in sorted((root / "hf").glob("*/config.json")):
        size = sum(f.stat().st_size for f in d.parent.glob("*.safetensors"))
        if size:
            out.append({"path": "~/" + str(d.parent.relative_to(Path.home())), "name": d.parent.name, "kind": "safetensors", "bytes": size})
    return out


def machine_budget(peer: dict) -> tuple[float, str]:
    """(GB a rank may plan on this machine, where the number comes from). The memory policy of the automatic placement."""
    mem = float(peer.get("mem_gb") or 0)
    if DEVICE.get(str(peer.get("backend")), "cpu") == "mps":
        ws = float(peer.get("metal_working_set_gb") or 0.75 * mem)
        src = "Metal working set" if peer.get("metal_working_set_gb") else "75% of memory"
        return max(round(ws - MPS_MARGIN_GB, 1), 0.0), f"{ws:.1f} GB {src}, minus {MPS_MARGIN_GB} GB that MPS holds above the plan"
    if peer.get("backend") == "cuda":
        return round(CUDA_SHARE * mem, 1), f"{int(CUDA_SHARE * 100)}% of the {mem:.0f} GB card"
    return round(0.5 * mem, 1), "half of the memory (CPU)"


def machines(peers_path: str = PEERS_PATH, latest: dict | None = None) -> list[dict]:
    """The peers as placement sees them. The operator comes first: it holds the model files, so it coordinates."""
    out = []
    for name, p in load_peers(peers_path)["peers"].items():
        gb, why = machine_budget(p)
        st = (latest or {}).get(name)
        out.append({"name": name, "device": DEVICE.get(str(p.get("backend")), "cpu"), "budget_gb": gb, "budget_note": why,
                    "operator": not p.get("ssh"), "reachable": bool(st and st["ok"]) or not p.get("ssh")})
    return sorted(out, key=lambda m: not m["operator"])


def history(runs: list[dict]) -> dict:
    """model -> {"ref": median ms of one rank on one machine, "cells": {(mode, hosts): [ms, ...]}} over completed runs."""
    out: dict = {}
    for r in runs:
        if r["outcome"] != "completed" or not r.get("ms_per_step"):
            continue
        h = out.setdefault(r["model"], {"one": [], "cells": {}})
        if r["mode"] == "single" and len(r["hosts"]) == 1:
            h["one"].append(r["ms_per_step"])
        else:
            h["cells"].setdefault((r["mode"], tuple(sorted(r["hosts"]))), []).append(r["ms_per_step"])
    for h in out.values():
        h["ref"] = statistics.median(h["one"]) if h["one"] else None
    return out


def typical_factors(hist: dict) -> dict:
    """mode -> (median over measured configurations of time per step against one rank, number of configurations).
    Only configurations on more than one machine, and only models that have a one rank run to compare with."""
    acc: dict = {}
    for h in hist.values():
        if not h["ref"]:
            continue
        for (mode, hosts), ms in h["cells"].items():
            if len(hosts) > 1:
                acc.setdefault(mode, []).append(statistics.median(ms) / h["ref"])
    return {mode: (statistics.median(v), len(v)) for mode, v in acc.items()}


def expected(model: str, mode: str, hosts: list, hist: dict, typical: dict) -> dict | None:
    """What a split is expected to cost on these machines, with the evidence it rests on."""
    h = hist.get(model) or {"ref": None, "cells": {}}
    ms = h["cells"].get((mode, tuple(sorted(hosts))))
    if ms and h["ref"]:
        return {"factor": statistics.median(ms) / h["ref"], "ms": statistics.median(ms), "measured": True,
                "basis": f"measured: {len(ms)} run{'s' if len(ms) > 1 else ''} of this model on these machines"}
    if mode in typical:
        f, n = typical[mode]
        return {"factor": f, "ms": f * h["ref"] if h["ref"] else (statistics.median(ms) if ms else None), "measured": False,
                "basis": f"typical for {NAMES[mode]} across machines: {n} measured configuration{'s' if n > 1 else ''} of other models or machines"}
    return None


def placement_text(placement: dict, mode: str, why: str) -> str:
    head = f"# Automatic placement (dashboard, v1): {NAMES[mode]}. {why}\n"
    return head + yaml.safe_dump(placement, sort_keys=False, default_flow_style=None, width=140)


def placement_name(model: str, mode: str, n_hosts: int, ctx: int) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]", "-", model_name(model))[:30].strip("-.")
    return f"auto_{stem}_{mode}_{n_hosts}m_c{ctx}"


def run_check(req: dict, python: str, timeout: float = 180.0) -> dict:
    """Ask the engine python for the candidates of one request (nocturne.placement.check)."""
    try:
        r = subprocess.run([python, "-m", "nocturne.placement.check"], input=json.dumps(req), capture_output=True, text=True,
                           timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"the planner gave no answer in {timeout:.0f} s"}
    for line in r.stdout.splitlines():
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    return {"ok": False, "error": (r.stderr or r.stdout or f"rc {r.returncode}").strip()[-400:]}


def decide(req: dict, runs: list[dict], peers_path: str = PEERS_PATH, latest: dict | None = None, check=run_check) -> dict:
    """The candidates for one model on the chosen machines, each with what the planner says and what it is expected to
    cost, and the one the policy takes. `req`: model (a path from local_models), machines [{name, budget_gb}], split,
    max_seq_len."""
    model = next((m for m in local_models() if m["path"] == req.get("model")), None)
    if not model:
        raise JobError("choose a model from the list of this machine")
    split, ctx = req.get("split") or "auto", int(req.get("max_seq_len") or 4096)
    if split not in SPLITS or ctx not in CONTEXTS:
        raise JobError("unknown split or context length")
    known = {m["name"]: m for m in machines(peers_path, latest)}
    op = next((m for m in known.values() if m["operator"]), None)
    if not op:
        raise JobError("peers.yaml has no operator entry (a peer with ssh: null); it holds the model and coordinates")
    asked = {str(m.get("name")): m for m in req.get("machines") or []}
    names = [op["name"]] + [n for n in asked if n in known and n != op["name"]]
    peers = []
    for n in names:
        gb = float(asked.get(n, {}).get("budget_gb") or known[n]["budget_gb"])
        if not 0.5 <= gb <= 512:
            raise JobError(f"budget of {n}: 0.5 to 512 GB")
        peers.append({"name": n, "device": known[n]["device"], "budget_gb": gb})
    creq = {"model": model["path"], "peers": peers, "policy": {"split": split, "max_seq_len": ctx}}
    st = Path(model["path"]).expanduser().stat()
    key = json.dumps([creq, st.st_size, st.st_mtime_ns], sort_keys=True)
    res = _cache.get(key) or check(creq, operator_python(load_peers(peers_path)))
    if not res.get("ok"):
        raise JobError("the engine cannot plan this model: " + str(res.get("error")))
    _cache.clear()
    _cache[key] = res

    name = model_name(model["path"])
    hist = history(runs)
    typical = typical_factors(hist)
    cands, exp = [], {}
    for c in res["candidates"]:
        e = expected(name, c["mode"], c["hosts"], hist, typical) if c["mode"] != "single" else {"factor": 1.0, "ms": (hist.get(name) or {}).get("ref"),
                                                                                                "measured": bool((hist.get(name) or {}).get("ref")), "basis": "the reference"}
        if e and c["feasible"]:
            exp[c["mode"]] = e["factor"]
        cands.append({**c, "expected": e})
    i, why = choose([Candidate(c["mode"], c["hosts"], c["feasible"], c["reason"]) for c in cands], split, exp)
    for c in cands:
        if not c["feasible"]:
            continue
        heads = {r["name"]: r["heads"] for r in c.get("ranks") or []}
        c["stages"] = [{"name": s["name"], "layers": s["layers"], "embed": bool(s.get("embed")), "lm_head": bool(s.get("lm_head")),
                        "ranks": [{"host": r["host"], "device": r["device"], "heads": heads.get(f"{s['name']}/{k}")} for k, r in enumerate(s["ranks"])]}
                       for s in c["placement"]["stages"]]
        text = placement_text(c["placement"], c["mode"], c["reason"])
        c.update(name=placement_name(model["path"], c["mode"], len(c["hosts"]), ctx), yaml=text,
                 sha256=hashlib.sha256(text.encode()).hexdigest(), model=name, coordinator=op["name"])
    return {"model": model, "peers": peers, "split": split, "max_seq_len": ctx, "manifest": res["manifest"], "candidates": cands,
            "chosen": i, "reason": why, "one_rank_ms": (hist.get(name) or {}).get("ref"),
            "typical": {m: {"factor": f, "configurations": n} for m, (f, n) in typical.items()}}
