"""The partition planner for our engine (session 12): profiles, the search, the engine planner's check, the table.
Usage: python -m nocturne.engines.torch_tp plan --auto --hosts m5,air,gtx --model <key or path> --k 3 [--out DIR]
         [--requester m5] [--budget m5=7.0,gtx=6.5] [--k-max 4] [--workload FILE] [--workload-tokens FILE]
         [--allow-extra-hosts] [--reprofile] [--profiles FILE] [--links FILE] [--max-seq-len 4096]
         [--fresh] [--no-checks] [--registry PATH]
       python -m nocturne.engines.torch_tp.autoplan catalog [--peers FILE] [--registry PATH]
The pure parts are nocturne/placement/cost.py, sim.py and search.py (docs/PLANNER.md). This file does the I/O around
them: the model numbers, the compute profile of every host and the link profile, the fitted constants
(nocturne/placement/fit.json), the engine planner as the memory check (plan.plan with kv_slots = K), and the files
plan_table.json, plan_table.csv, plan_table.md and the chosen placement.
Since session 14 the profiles and the links come from the registry (regplan.py, docs/PLANNER.md section 13), after a few
cheap checks at request time. --fresh measures both now, as before. --profiles and --links take a file and win over both.
catalog writes the shape of every model of peers.yaml that this machine holds into the registry: the fixed test of a host."""
import copy
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from ...placement import table
from ...placement.budget import device_of, machine_budget
from ...placement.cost import Constants, HostProfile, Link, Shape, World
from ...placement import paths as plan_paths
from ...placement.search import GB, Host, ModelBytes, Options, Result, search
from . import profile as prof
from . import runconfig
from .devices import SHARED_RAM, mode_cost, mode_token, rank_modes, shared_ram, split_token
from .autoargs import add_arguments  # noqa: F401 - the name callers know
from .plan import (GGUF_READER_BYTES, MAX_SLOTS, MPS_HEAP, PROCESS_OVERHEAD, Dims, PlanError, QuantInfo, bytes_per_step, frames_per_step, host_totals,
                   placement_from_dict, plan, workspace_bytes)

ROOT = Path(__file__).resolve().parents[3]
FIT = ROOT / "nocturne" / "placement" / "fit.json"
DEFAULT_WORKLOAD = ROOT / "experiments" / "session11_measure" / "workload_w1.json"
DIMS_MARK = "DIMS_JSON "
CHAT_TOKENS = 30            # tokens the chat template adds to a prompt, when no tokenizer is at hand
EVAL_TOKENS = 4             # tokens of a short answer that ends at EOS, when no tokenizer is at hand


# ---- the model ---------------------------------------------------------------------------------------------------------
def dims_of(model_path: str) -> Dims:
    from .config import load_config
    from .gguf_source import weight_meta
    path = os.path.expanduser(model_path)
    return Dims.of(load_config(path), weight_meta(path))


def dims_to_json(d: Dims) -> dict:
    return dataclasses.asdict(d)


def dims_from_json(j: dict) -> Dims:
    q = j.get("quant")
    quant = QuantInfo(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in q.items()}) if q else None
    return Dims(**{**j, "quant": quant})


def remote_dims(peer: dict, model_path: str, timeout: float = 120.0) -> Dims:
    """The model numbers from the host that holds the file (the requester, when it is not this machine)."""
    from .hybrid_run import sh
    from .operate import shell_path
    r = sh(peer, f"{shell_path(peer.get('python') or 'python3')} -m nocturne.engines.torch_tp.autoplan dims --model {shell_path(model_path)}", timeout)
    for line in r.stdout.splitlines():
        if line.startswith(DIMS_MARK):
            return dims_from_json(json.loads(line[len(DIMS_MARK):]))
    raise RuntimeError(f"{peer.get('name')} could not read {model_path}: {(r.stderr or r.stdout).strip()[-300:]}")


def expand_modes(y: dict) -> dict:
    """In place: a rank whose device is a mode token ("cpu+float32+dense", devices.mode_token) gets its device, its
    compute dtype and its residency as the placement spells them. The search knows a host only by its device string."""
    for st in y.get("stages") or []:
        for r in st.get("ranks") or []:
            dev, cd, res = split_token(r.get("device") or "mps")
            if cd or res:
                r["device"] = dev
                if cd:
                    r["compute_dtype"] = cd
                if res:
                    r["resident"] = res
    return y


def host_modes(d: Dims, wire: str = "bfloat16") -> list:
    """The modes a cpu or xpu host is profiled in: the run's dtype and float32, and for a quantized model each of
    them with dense weights too. The first is the default mode."""
    out = [(wire, None), ("float32", None)]
    if d.quant is not None:
        out += [(wire, "dense"), ("float32", "dense")]
    return out


def mode_name(mode: tuple) -> str:
    return f"{mode[0]}, {mode[1] or 'chunked'}"


def rank_bytes_of(d: Dims, opt: Options, pair: bool = False):
    """ModelBytes.rank_bytes for search(): the footprint of every rank of one stage exactly as plan.plan counts it
    (weights by share, the KV heads its query heads need, its workspace, the MPS heap only for a large tensor). The
    stage is planned inside a placement whose other layers sit on stand-in ranks without a budget."""
    cache: dict = {}

    def rank_bytes(l0, l1, embed, head, k, heads, devices):
        key = (l0, l1, embed, head, k, heads, devices)
        if key not in cache:
            ranks = [{"host": f"r{i}", "device": dev, "port": 1, "weight": hd} for i, (hd, dev) in enumerate(zip(heads, devices))]
            stages = []
            if l0 > 0:
                stages.append({"name": "before", "layers": [0, l0], "embed": True, "ranks": [{"host": "x0", "device": "cpu", "port": 1}]})
            stages.append(dict({"name": "t", "layers": [l0, l1], "ranks": ranks}, **({"embed": True} if embed else {}),
                               **({"lm_head": True} if head else {})))
            if l1 < d.n_layers:
                stages.append({"name": "after", "layers": [l1, d.n_layers], "lm_head": True, "ranks": [{"host": "x1", "device": "cpu", "port": 1}]})
            y = {"model": "m", "coordinator": {"host": stages[0]["ranks"][0]["host"]}, "reduce_dtype": opt.reduce_dtype,
                 "max_seq_len": opt.max_seq_len, "prefill_max": opt.prefill_max, "granule": opt.granule, "allow_mixed_devices": True,
                 "stages": stages}
            specs = plan(d, placement_from_dict(expand_modes(y)), check_budget=False, kv_slots=k, pair=pair and k >= 2)
            cache[key] = tuple(sp.planned["footprint"] for sp in specs if sp.stage_name == "t")
        return cache[key]

    return rank_bytes


def model_bytes(model: str, d: Dims, opt: Options, pair: bool = False) -> ModelBytes:
    """The bytes of the model as the engine planner counts them, per layer (a GGUF file may mix quant types), and
    the engine's own count of a stage (rank_bytes), which the search uses to place cuts and heads."""
    layer = []
    hu = 1
    for i in range(d.n_layers):
        u = d.units(i, i + 1)
        layer.append(d.n_heads * u.q_head + d.n_kv_heads * u.kv_head + d.intermediate * u.mlp_row + u.norms)
        hu = max(hu, u.o_block // math.gcd(u.o_block, d.head_dim))
    u = d.units(0, d.n_layers)
    ws = workspace_bytes(d, 1, d.n_heads, d.n_kv_heads, d.intermediate, 0, False, opt.prefill_max, opt.max_seq_len)
    ws_head = workspace_bytes(d, 1, d.n_heads, d.n_kv_heads, d.intermediate, d.vocab, True, opt.prefill_max, opt.max_seq_len)
    return ModelBytes(model=model, layer_bytes=tuple(layer), kv_layer_bytes=d.n_kv_heads * d.kv_cache_per_head(opt.max_seq_len),
                      embed_bytes=d.vocab * u.embed_row, head_bytes=d.vocab * u.head_row, workspace_bytes=ws,
                      head_extra_bytes=ws_head - ws + 2 * d.hidden, tied=d.tied, n_heads=d.n_heads, n_kv_heads=d.n_kv_heads,
                      head_unit=hu, process_bytes=process_bytes_of(d), mps_floor=MPS_HEAP, rank_bytes=rank_bytes_of(d, opt, pair))


def process_bytes_of(d: Dims, device: str | None = None):
    """What a rank process costs its host beyond its tensors, per device kind, as plan.host_totals counts it: the
    process, and for a cpu or xpu rank of a GGUF model what the reader keeps. With `device`: the number of that one."""
    extra = GGUF_READER_BYTES if d.quant is not None else 0
    table = {k: v + (extra if k in SHARED_RAM else 0) for k, v in PROCESS_OVERHEAD.items()}
    return table if device is None else table.get(device.split(":")[0], 0)


def verifier(d: Dims, pair: bool = False):
    """verify(stages, placement, k) for search(): the engine planner with K KV slots has the last word on memory.
    pair: the run will use --tp-interleave 2, so a rank of a TP group holds the work space of two requests."""
    def verify(stages, placement, k):
        try:
            p = placement_from_dict(expand_modes(copy.deepcopy(placement)))
            specs = plan(d, p, kv_slots=k, pair=pair and k >= 2)
        except PlanError as e:
            return {"ok": False, "error": str(e)}
        tot = host_totals(specs, p.host_budget_gb)
        return {"ok": True, "hosts": {h: {"total": t["total"], "budget": t["budget"]} for h, t in tot.items()},
                "frames_per_step": frames_per_step(specs)["total"], "bytes_per_step": bytes_per_step(specs, d.hidden)}
    return verify


# ---- constants, profiles, links ----------------------------------------------------------------------------------------
def load_constants(path: Path = FIT) -> tuple:
    """(Constants, where they come from). Without the fit file: the defaults of cost.py, said so."""
    if not Path(path).exists():
        return Constants(), {"source": "defaults of cost.py (no fit file)"}
    j = json.loads(Path(path).read_text())
    return Constants(**j["constants"]), {"source": j.get("source"), "date": j.get("date"), "file": str(Path(path).relative_to(ROOT))
                                         if Path(path).is_relative_to(ROOT) else str(path), "constants": j["constants"]}


def host_profile(name: str, p: dict, n_layers: int) -> HostProfile:
    """A profile.py result, or a hand entry {"decode_ms": per layer, "prefill_ms": per layer and token, ...}."""
    if "kinds" in p:
        dec, pre = prof.per_layer(p, "decode_ms", n_layers), prof.per_layer(p, "prefill_ms", n_layers)
    else:
        dec, pre = float(p["decode_ms"]), float(p.get("prefill_ms") or 0.0)
    return HostProfile(name, dec, pre, float(p.get("head_ms") or 0.0), float(p.get("embed_ms") or 0.0),
                       float(p.get("step_ms") or 0.0), float(p.get("contention") or 1.0))


def links_of(j: dict) -> dict:
    """{"a -> b": {"rtt_ms", "mb_per_s"}} -> {(a, b): Link}."""
    out = {}
    for key, v in j.items():
        a, b = (x.strip() for x in key.split("->"))
        out[(a, b)] = Link(float(v["rtt_ms"]), float(v["mb_per_s"]))
    return out


def torch_version(peer: dict) -> str | None:
    from .hybrid_run import sh
    from .operate import shell_path
    try:
        r = sh(peer, f"{shell_path(peer.get('python') or 'python3')} -c 'import torch; print(torch.__version__)'", 60)
    except subprocess.TimeoutExpired:
        return None
    return r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip() else None


def measure_profiles(hosts: list, peers: dict, shape: dict, devices: dict, reprofile: bool = False, log=print,
                     root: str = "~/.nocturne/profile", modes: dict | None = None) -> dict:
    """{host: profile} in the default mode. `modes` ({host: [(compute dtype, resident), ...]}, session 13): the host
    is profiled in each of them and the answer for it is {mode: profile}; the first mode is the default one."""
    from .hybrid_run import engine_hash_local
    eh = engine_hash_local()
    out = {}
    for h in hosts:
        peer = dict(peers["peers"][h], name=h)
        tv = torch_version(peer)
        if tv is None:
            raise RuntimeError(f"host {h} does not answer (ssh, or its engine python): no profile. Use --profiles FILE for hosts that are off")
        py = peer.get("python") or sys.executable
        threads = peer.get("threads") if devices[h].split(":")[0] == "cpu" else None
        if not (modes or {}).get(h):        # the thread count of a cpu peer is part of its profile in every mode, as in its runs
            out[h] = prof.cached(h, peer, py, prof.mode_shape(shape, None, None, threads), devices[h], eh, tv, reprofile, root, log=log)
            continue
        out[h] = {m: prof.cached(h, peer, py, prof.mode_shape(shape, m[0] if m[0] != shape["dtype"] else None, m[1], threads),
                                 devices[h], eh, tv, reprofile, root, log=log) for m in modes[h]}
    return out


def measured_budget(h: str, peer: dict, fraction: float | None, reserve_gib: float | None, log=print) -> tuple | None:
    """(GB, why) of a cpu or xpu host from its free RAM now (hostprobe, light), or None when the host does not answer."""
    from ...placement.budget import OS_RESERVE_GIB, RAM_FRACTION, shared_ram_budget
    from . import hostprobe
    try:
        p = hostprobe.run_remote(dict(peer, name=h), peer.get("python") or sys.executable, ["--light"], timeout=60.0)
        free = p["ram"]["available_bytes"]
        if free is None:
            return None
    except Exception as e:      # noqa: BLE001 - the entry's default budget stays
        log(f"[plan] {h}: the free RAM could not be measured ({type(e).__name__}: {e}); the budget of its peers.yaml entry stays")
        return None
    b = shared_ram_budget(free, fraction if fraction is not None else RAM_FRACTION, reserve_gib if reserve_gib is not None else OS_RESERVE_GIB)
    return b["budget_gb"], "measured now: " + b["text"]


# ---- the workload ------------------------------------------------------------------------------------------------------
def workload_tokens(prompts: list, tok=None) -> tuple:
    """([(prompt tokens, tokens to generate)], how they were found). A prompt that ignores EOS generates its n; a short
    answer ends at EOS after about the tokens of its expected text."""
    out = []
    for q in prompts:
        if tok is not None:
            from .engine import chat_ids
            n = len(chat_ids(tok, [{"role": "user", "content": q["prompt"]}]))
            g = int(q["n"]) if q.get("ignore_eos") else min(int(q["n"]), len(tok.encode(str(q.get("expected") or ""), add_special_tokens=False)) + 1)
        else:
            n = len(q["prompt"]) // 4 + CHAT_TOKENS
            g = int(q["n"]) if q.get("ignore_eos") else min(int(q["n"]), EVAL_TOKENS)
        out.append((max(1, n), max(1, g)))
    return out, ("counted with the tokenizer; a short answer ends at EOS after its expected text" if tok is not None
                 else f"estimated: 4 characters per token plus {CHAT_TOKENS}, a short answer of {EVAL_TOKENS} tokens")


def check_workload(wl: list, limits: list, prefill_max: int, max_seq_len: int) -> None:
    """The coordinator refuses a prompt longer than prefill_max, and a prompt plus its requested tokens beyond
    max_seq_len (hybrid.Coordinator). A plan for such a workload would start a run that fails. limits: the tokens
    each request asks for (the engine checks the request, not what the answer turned out to be)."""
    for i, ((n, _), cap) in enumerate(zip(wl, limits)):
        if n > prefill_max:
            raise ValueError(f"request {i + 1} of the workload has a prompt of {n} tokens; the placement is planned for prompts "
                             f"of {prefill_max} tokens at most (prefill_max)")
        if n + cap > max_seq_len:
            raise ValueError(f"request {i + 1} of the workload has {n} prompt tokens and asks for {cap}: more than the context "
                             f"of {max_seq_len} tokens (--max-seq-len)")


# ---- the plan ----------------------------------------------------------------------------------------------------------
def auto_plan(hosts: list, model: str, k: int = 1, peers: dict | None = None, peers_path: str = "~/.nocturne/peers.yaml",
              requester: str | None = None, budgets: dict | None = None, k_max: int = 4, allow_extra_hosts: bool = False,
              reprofile: bool = False, workload: str | None = None, workload_tokens_file: str | None = None,
              profiles_file: str | None = None, links_file: str | None = None, max_seq_len: int = 4096, prefill_max: int = 256,
              constants: Constants | None = None, dims: Dims | None = None, log=print, pair: bool = False, modes: bool = True,
              ram_fraction: float | None = None, os_reserve_gib: float | None = None, registry: str | None = None, fresh: bool = False,
              checks: bool = True, tracker: tuple | None = None, steps=None, check_io: dict | None = None) -> dict:
    """Profiles, search, check. pair: the run will use --tp-interleave 2 (memory check only; the rate is planned without pairs). Returns {"result": Result, "summary", "rows", "profile", "world", "mb", "dims"}."""
    from .launch import load_peers, model_dir_of
    peers = peers or load_peers(peers_path)
    known = peers.get("peers") or {}
    missing = [h for h in hosts if h not in known]
    if missing or len(set(hosts)) != len(hosts) or not hosts:
        raise ValueError(f"--hosts: unknown or repeated hosts {missing or hosts}; peers.yaml has {sorted(known)}")
    requester = requester or next((h for h in hosts if not known[h].get("ssh")), hosts[0])
    if requester not in hosts:
        raise ValueError(f"the requester {requester} must be one of the hosts {hosts}")
    if not 1 <= k <= MAX_SLOTS:
        raise ValueError(f"--k must be 1 to {MAX_SLOTS} (the engine's limit on --slots), got {k}")
    k_max = max(k_max, k)
    opt = Options(k=k, k_max=k_max, max_seq_len=max_seq_len, prefill_max=prefill_max, allow_extra_hosts=allow_extra_hosts)
    model_path = model_dir_of(model, peers, requester)
    if dims is None:
        rp = dict(known[requester], name=requester)
        dims = remote_dims(rp, model_path) if rp.get("ssh") else dims_of(model_path)
    mb = model_bytes(model, dims, opt, pair)
    devices = {h: device_of(known[h]) for h in hosts}
    notes = []
    reg, check, who, t_inputs = None, None, None, time.time()
    steps = list(steps or ["lan"])
    if not fresh and not (profiles_file and links_file):          # the registry: profile at join, decide at request (section 13)
        from ...registry import checks as check_rules
        from ...registry.mirror import open_registry
        from . import regplan
        reg = open_registry(registry, tracker, log)         # a tracker on another machine: its registry, through the copy (ADR-011)
        who = (check_io or {}).get("who") or (regplan.operator_who(tracker) if tracker is not None else None)
        if checks:
            check = regplan.request_checks(hosts, peers, reg, requester, steps, log, tracker=tracker, peers_path=peers_path,
                                           links=not links_file and len(hosts) > 1, **dict(check_io or {}, who=who))
            if not check["hosts"][requester]["reachable"]:
                raise RuntimeError(f"the requester {requester} does not answer: {check['hosts'][requester].get('error')}")
            hosts = [h for h in hosts if check["hosts"][h]["reachable"]]
            notes += check_rules.notes(check["hosts"], check["pairs"])
            if check.get("homes"):
                notes.append(f"Homes as the tracker sees them: {check['homes']}.")
    budget_note = {}
    host_list = []
    for h in hosts:
        gb, why = machine_budget(known[h])
        if budgets and h in budgets:
            gb, why = float(budgets[h]), "given on the command line"
        elif shared_ram(devices[h]) and check is not None and check["hosts"][h].get("free_bytes") is not None:
            from ...placement.budget import OS_RESERVE_GIB, RAM_FRACTION, shared_ram_budget
            b = shared_ram_budget(check["hosts"][h]["free_bytes"], ram_fraction if ram_fraction is not None else RAM_FRACTION,
                                  os_reserve_gib if os_reserve_gib is not None else OS_RESERVE_GIB)
            gb, why = b["budget_gb"], "measured now: " + b["text"]
        elif shared_ram(devices[h]) and not profiles_file and reg is None:         # --fresh, a cpu or xpu host: its free RAM now (session 13)
            gb, why = measured_budget(h, known[h], ram_fraction, os_reserve_gib, log) or (gb, why)
        budget_note[h] = why
        host_list.append(Host(h, devices[h], gb))
    shape = prof.shape_of(dims)
    sources: dict = {"hosts": {}, "links": {}}
    now = time.time()

    by_mode: dict = {}                  # host -> {mode: profile}, for the cpu and xpu hosts that were profiled in several modes
    if profiles_file:
        pj = json.loads(Path(profiles_file).read_text())
        raw_profiles = {h: pj["hosts"][h] for h in hosts}
        notes.append(f"Compute profiles from the file {profiles_file}: {pj.get('source', 'no source given')}.")
        from . import regplan           # the file wins over the registry and is held to the same identity rule
        invs = reg.hosts() if reg is not None else {}
        sources["hosts"] = {h: regplan.file_profile_source(raw_profiles[h], profiles_file, h, devices[h], shape, now, invs.get(h), known[h])
                            for h in hosts}
    elif reg is not None:

        def measure_now(h, again=False):        # a host with nothing in the registry: as --fresh, for this host alone. again: not from the cache
            if known[h].get("agent"):
                if tracker is None:
                    raise RuntimeError(f"host {h} is behind an agent and has no record for this shape: give --tracker HOST:PORT so its agent can be asked")
                from ...net.client import Tracker
                from ...registry import enroll
                enroll.enroll_agent(Tracker(*tracker), reg, h, log, only={prof.shape_key(shape)}, peer=known[h])
                regplan.read_again(reg)
                got = reg.host_profiles(h).get((prof.shape_key(shape), "default"))
                if got is None:
                    raise RuntimeError(f"the agent of {h} gave no profile the registry reads (one that contradicts itself is written not valid: "
                                       f"python -m nocturne.registry state)")
                return got
            return measure_profiles([h], peers, shape, devices, reprofile or again, log)[h]

        # --no-checks plans from the registry alone (hosts that are off, a backtest): a missing record ends the plan, nothing is measured
        raw_profiles, by_mode, sources["hosts"] = regplan.registry_profiles(reg, hosts, devices, shape, model, now, modes,
                                                                            measure_now if checks else None, log, peers=peers)
    else:
        want = {h: host_modes(dims, shape["dtype"]) for h in hosts if shared_ram(devices[h])} if modes else {}
        from . import regplan
        raw_profiles, refused = regplan.valid_measured(       # what was measured now, or read from the cache, is held to the rule of the stored records
            measure_profiles(hosts, peers, shape, devices, reprofile, log, modes=want), want,
            lambda h: measure_profiles([h], peers, shape, devices, True, log, modes={h: want[h]} if h in want else None)[h], log)
        by_mode = {h: raw_profiles[h] for h in want}
        raw_profiles = {h: (p[want[h][0]] if h in want else p) for h, p in raw_profiles.items()}
        sources["hosts"] = {h: regplan.measured_source(raw_profiles[h], now) for h in hosts}      # a cache hit is said as one, with its age
        for h, lines in refused.items():
            sources["hosts"][h]["not_used"] = lines
            notes.append(f"{h}: " + "; ".join(lines) + ".")
        _keep_fresh(registry, raw_profiles, by_mode, shape, model, log)
    if links_file:
        lj = json.loads(Path(links_file).read_text())
        raw_links = {"links": lj["links"], "file": links_file, "source": lj.get("source")}
        notes.append(f"Link profile from the file {links_file}: {lj.get('source', 'no source given')}.")
        from . import regplan
        sources["links"] = regplan.file_link_sources(lj["links"], links_file, steps, now)
    elif len(hosts) > 1 and reg is not None:
        got, sources["links"] = regplan.registry_links(reg, hosts, peers, steps, time.time(), check, who, (check_io or {}).get("own_lan"))
        raw_links = {"links": got, "source": f"registry {reg.path}", "steps": steps}
    elif len(hosts) > 1:
        from . import linkprofile
        raw_links = linkprofile.measure(hosts, peers, log=log)
        sources["links"] = {k: {"source": "fresh", "age_s": 0.0, "stale": [], "path": "lan"} for k in raw_links["links"]}
        _keep_fresh(registry, {}, {}, shape, model, log, links=raw_links["links"])
    else:
        raw_links = {"links": {}}
    inputs_s = time.time() - t_inputs
    const, fit = (constants, {"source": "given by the caller"}) if constants else load_constants()
    w = World({h: host_profile(h, raw_profiles[h], dims.n_layers) for h in hosts}, links_of(raw_links["links"]),
              Shape(dims.n_layers, dims.hidden, first_logits_bytes=dims.vocab * 2), const)      # a run asks the head for the first logits, bf16

    wl, wl_info = None, None
    wpath = Path(workload) if workload else (DEFAULT_WORKLOAD if DEFAULT_WORKLOAD.exists() else None)
    if workload_tokens_file:
        tj = json.loads(Path(workload_tokens_file).read_text())
        wl = [(int(n), int(g)) for n, g in tj["requests"]]
        wl_info = {"file": workload_tokens_file, "tokens": tj.get("source", "given as token counts"),
                   "lengths_sha256": runconfig.lengths_sha256(wl)}
        check_workload(wl, [g for _, g in wl], prefill_max, max_seq_len)
    elif wpath:
        loaded = runconfig.load_workload(wpath)
        tok = None
        if not known[requester].get("ssh"):
            try:
                from .gguf_source import load_tokenizer
                tok = load_tokenizer(os.path.expanduser(model_path))
            except Exception as e:      # noqa: BLE001 - no tokenizer on this machine: estimate, and say so
                log(f"[plan] no tokenizer for {model} here ({type(e).__name__}); token counts of the workload are estimated")
        wl, how = workload_tokens(loaded["prompts"], tok)
        if tok is not None:             # estimated counts are too rough to refuse a workload on
            check_workload(wl, [int(q["n"]) for q in loaded["prompts"]], prefill_max, max_seq_len)
        wl_info = {"file": str(wpath.resolve().relative_to(ROOT)) if wpath.resolve().is_relative_to(ROOT) else str(wpath),
                   "sha256": loaded["sha256"], "name": loaded["name"], "tokens": how}
    if wl_info:
        wl_info.update(requests=len(wl), prompt_tokens=sum(n for n, _ in wl), generated_tokens=sum(g for _, g in wl))

    t0 = time.time()
    mode_note = None
    if by_mode:
        res, w, raw_profiles, mode_note = search_modes(by_mode, host_list, devices, raw_profiles, links_of(raw_links["links"]), const, dims,
                                                       shape["dtype"], lambda hl, mbx, wx: search(hl, requester, mbx, wx, opt, wl, verifier(dims, pair)), mb)
        for c in res.candidates:
            if c.placement:
                expand_modes(c.placement)
        notes.append("Compute mode of the cpu and xpu hosts (session 13): " + "; ".join(
            f"{h} computes in {mode_name(v['chosen'])} ({v['why']})" for h, v in mode_note.items()) + ".")
        if reg is not None:             # the source of a host is the record of the mode that won, not of the default mode
            from ...registry import catalog as reg_catalog
            from . import regplan
            for h, v in mode_note.items():
                sources["hosts"][h] = regplan.chosen_mode_source(sources["hosts"][h], reg_catalog.mode_key(v["chosen"], shape["dtype"]))
    else:
        res = search(host_list, requester, mb, w, opt, wl, verifier(dims, pair))
    rows = table.rows(res, dims.n_heads)
    summary = {"model": model, "requester": requester, "n_min": res.n_min, "k_asked": res.k_asked, "k": res.k, "k_max": k_max,
               "objective": res.objective, "reason": res.reason, "allow_extra_hosts": allow_extra_hosts,
               "hosts": {h.name: h.budget_gb for h in host_list}, "budget_notes": budget_note, "notes": notes,
               "workload": wl_info, "constants": fit, "search_s": time.time() - t0,
               "candidates": len(rows), "feasible": sum(r["feasible"] for r in rows)}
    from . import regplan
    summary.update(sources=sources, source_lines=regplan.source_lines(sources))      # also for a plan from two files: what each entry is
    if reg is not None or fresh:
        summary.update(inputs_s=inputs_s,
                       registry={"path": reg.path if reg is not None else None, "fresh": bool(fresh), "steps": steps,
                                 "checks": None if check is None else {"s": check["s"], "check_s": check["check_s"], "hosts": check["hosts"],
                                                                       "pairs": check["pairs"]}})
    net_links = plan_paths.with_path(raw_links.get("links"))
    if net_links:                   # a link profile per path type (nocturne.net.netlinks): the plan says which path every pair takes
        summary["paths"] = plan_paths.pair_table(res.chosen.stages, requester, net_links) if res.chosen else []
        summary["ship"] = plan_paths.ship_plan(res.chosen.stages, mb.layer_bytes, mb.embed_bytes, mb.head_bytes, mb.tied, requester,
                                               net_links) if res.chosen else []
        summary["path_lines"] = plan_paths.text(summary["paths"], summary["ship"])
    if mode_note:
        summary["modes"] = {h: {"chosen": list(v["chosen"]), "why": v["why"], "ms_per_layer": v["ms_per_layer"]} for h, v in mode_note.items()}
    profile = {"hosts": {h: _profile_record(raw_profiles[h]) for h in hosts}, "links": raw_links.get("links"),
               "link_probe": {k_: v for k_, v in raw_links.items() if k_ not in ("links", "probes")}, "shape_key": prof.shape_key(shape)}
    profile["sources"] = sources
    return {"result": res, "summary": summary, "rows": rows, "profile": profile, "world": w, "mb": mb, "dims": dims}


def search_modes(by_mode: dict, host_list: list, devices: dict, raw_profiles: dict, links: dict, const, dims: Dims, wire: str,
                 run, mb: ModelBytes) -> tuple:
    """The search with a compute mode for every cpu and xpu host. Two tries at most: every such host in the first mode
    of devices.rank_modes (the least memory among the modes within 10 percent of its fastest), and every such host in
    the mode that holds the least memory. The try that needs fewer hosts wins, then the higher objective; a try without a
    feasible layout loses. `run(host_list, model bytes, world)` is the search. Returns (result, world, the profiles
    of the modes used, {host: {"chosen", "why", "ms_per_layer"}})."""
    ms = {h: {m: sum(prof.per_layer(p, "decode_ms", dims.n_layers)) / dims.n_layers for m, p in pm.items()} for h, pm in by_mode.items()}
    first = {h: rank_modes(ms[h], wire)[0] for h in by_mode}
    low = {h: min(by_mode[h], key=lambda m: mode_cost(m, wire)) for h in by_mode}
    tries = [first] + ([low] if low != first else [])
    best = None
    for pick in tries:
        tok = {h: mode_token(devices[h], m[0] if m[0] != wire else None, m[1]) for h, m in pick.items()}
        hl = [Host(h.name, tok.get(h.name, h.device), h.budget_gb) for h in host_list]
        profs = {h: (by_mode[h][pick[h]] if h in pick else p) for h, p in raw_profiles.items()}
        mbx = dataclasses.replace(mb, process_bytes={**mb.process_bytes, **{t: process_bytes_of(dims, devices[h]) for h, t in tok.items()}})
        wx = World({h: host_profile(h, profs[h], dims.n_layers) for h in profs}, links, Shape(dims.n_layers, dims.hidden, first_logits_bytes=dims.vocab * 2), const)
        res = run(hl, mbx, wx)
        score = res.chosen.objective if res.chosen is not None and res.chosen.objective is not None else -1.0
        # the rule of the planner first: a try that needs fewer hosts wins before any rate is compared
        key = (0 if res.chosen is not None else 1, getattr(res, "n_min", None) or 0, -score)
        if best is None or key < best[0]:
            best = (key, res, wx, profs, pick)
    _, res, wx, profs, pick = best
    why = {h: ("the least memory among the modes within 10 percent of its fastest" if pick is first else
               "the mode that holds the least memory: the faster mode gave no better layout") for h in pick}
    note = {h: {"chosen": pick[h], "why": why[h], "ms_per_layer": {mode_name(m): round(v, 4) for m, v in ms[h].items()}} for h in pick}
    return res, wx, profs, note


def _keep_fresh(registry: str | None, profiles: dict, by_mode: dict, shape: dict, model: str, log, links: dict | None = None) -> None:
    """--fresh writes what it measured to the registry, so the next plan has it. A registry that cannot be written is said, not fatal."""
    try:
        from ...registry import catalog
        from ...registry.store import DEFAULT_PATH, Registry
        reg, key = Registry(registry or DEFAULT_PATH), prof.shape_key(shape)
        if profiles:
            reg.put_shape(key, shape, models=[model], source="request")
        for h, p in profiles.items():
            for m, pm in (by_mode.get(h) or {(shape["dtype"], None): p}).items():
                reg.put_profile(h, key, catalog.mode_key(m, shape["dtype"]), {k: v for k, v in pm.items() if k != "cache"}, source="fresh")
        for k, v in (links or {}).items():
            a, b = (x.strip() for x in k.split("->"))
            reg.put_link(a, b, dict(v, time=time.time()), path="lan", source="fresh")
    except Exception as e:      # noqa: BLE001
        log(f"[plan] the registry was not written ({type(e).__name__}: {e}); the plan stands")


def _profile_record(p: dict) -> dict:
    """What a record keeps of a host profile: the numbers and where they come from, not the raw timing."""
    out = {k: p[k] for k in ("decode_ms", "prefill_ms", "head_ms", "embed_ms", "step_ms", "contention", "device", "torch",
                             "engine_sha256", "time", "host", "cache", "source", "compute_dtype", "resident", "torch_threads",
                             "compute_sha256", "hardware", "estimate") if k in p}
    if "kinds" in p:
        out["kinds"] = [{"layers": [k["layers"][0], k["layers"][-1] + 1], "n": len(k["layers"]), "decode_ms": k["decode_ms"],
                         "prefill_ms": k["prefill_ms"]} for k in p["kinds"]]
    return out


def prediction_of(plan_out: dict) -> dict | None:
    """The `prediction` block of a run record: what the planner expects of the layout it chose."""
    res: Result = plan_out["result"]
    if res.chosen is None:
        return None
    r = next(x for x in plan_out["rows"] if x["chosen"])
    s = plan_out["summary"]
    return {"layout": r["layout"], "form": r["form"], "hosts": r["hosts"], "k": r["k"], "k_asked": s["k_asked"], "n_min": s["n_min"],
            "tau1_ms": r["tau1_ms"], "ttft_ms": r["ttft_ms"], "busy_ms": r["busy_ms"], "rate": r["rate"], "limit": r["limit"],
            "recommended_k": r["recommended_k"], "workload": r["workload"], "bytes_per_token": r["bytes_per_token"],
            "bottleneck": r["bottleneck"], "memory_gb": r["memory_gb"], "objective": s["objective"], "reason": s["reason"],
            "allow_extra_hosts": s["allow_extra_hosts"], "constants": s["constants"], "workload_basis": s["workload"],
            "candidates": s["candidates"], "feasible": s["feasible"]}


def placement_text(plan_out: dict) -> str:
    res: Result = plan_out["result"]
    s = plan_out["summary"]
    head = (f"# Planner (session 12): {res.chosen.form} over {', '.join(dict.fromkeys(res.chosen.hosts))}, K = {res.k}.\n"
            f"# {s['reason']}.\n")
    return head + yaml.safe_dump(res.chosen.placement, sort_keys=False, default_flow_style=None, width=140)


def write(plan_out: dict, out_dir: str | Path, stem: str = "plan_table") -> dict:
    """plan_table.json, .csv, .md and placement_auto.yaml (when something was chosen) in out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    s, rows = plan_out["summary"], plan_out["rows"]
    (out / f"{stem}.json").write_text(json.dumps({"summary": s, "profile": plan_out["profile"], "rows": rows}, indent=1, default=str) + "\n")
    (out / f"{stem}.csv").write_text(table.csv_text(rows, s["k_max"]))
    (out / f"{stem}.md").write_text(table.md_text(rows, s["k_max"], s))
    files = {"json": str(out / f"{stem}.json"), "csv": str(out / f"{stem}.csv"), "md": str(out / f"{stem}.md")}
    if plan_out["result"].chosen is not None:
        text = placement_text(plan_out)
        (out / "placement_auto.yaml").write_text(text)
        files.update(placement=str(out / "placement_auto.yaml"), placement_sha256=hashlib.sha256(text.encode()).hexdigest())
    else:                               # the placement of an earlier plan in this folder is not the answer to this one
        (out / "placement_auto.yaml").unlink(missing_ok=True)
    return files


def parse_budgets(text: str | None) -> dict:
    out = {}
    for part in (text or "").split(","):
        if part.strip():
            h, _, v = part.partition("=")
            out[h.strip()] = float(v)
    return out


def plan_peers(a, hosts: list, tracker: tuple | None, name: str = "peers_plan.yaml") -> tuple:
    """(the peers file to plan with, the hosts behind an agent, is the file a private copy to remove). A host known only
    to the tracker gets an entry from what its agent announced; with --no-checks and no tracker, from the registry."""
    from ...net.netrun import load_peers, merged_peers, net_peers_file, private_file
    if tracker:
        path, behind = net_peers_file(a.peers, hosts, tracker, name=name)
        return path, behind, True
    known = (load_peers(a.peers).get("peers") or {})
    if all(h in known and not known[h].get("agent") for h in hosts):
        return a.peers, [], False
    if not getattr(a, "no_checks", False):
        raise ValueError("hosts behind an agent are reached through the tracker: give --tracker HOST:PORT (or --no-checks to plan from the registry alone)")
    import yaml
    from ...registry.store import DEFAULT_PATH, Registry
    rows = Registry(getattr(a, "registry", None) or DEFAULT_PATH).hosts()
    merged = merged_peers(load_peers(a.peers), set(hosts), {h: {"state": "online", "inventory": rows[h], "addrs": {}} for h in hosts if h in rows})
    return private_file(name, yaml.safe_dump(merged, sort_keys=False)), sorted(h for h in hosts if merged["peers"][h].get("agent")), True


def from_args(a, workload: str | None = None, log=print, tracker: tuple | None = None, steps=None) -> dict:
    if not a.hosts or not a.model:
        raise ValueError("--auto needs --hosts and --model")
    return auto_plan([h.strip() for h in a.hosts.split(",") if h.strip()], a.model, a.k, peers_path=a.peers, requester=a.requester,
                     budgets=parse_budgets(a.budget), k_max=a.k_max, allow_extra_hosts=a.allow_extra_hosts, reprofile=a.reprofile,
                     workload=workload, workload_tokens_file=a.workload_tokens, profiles_file=a.profiles, links_file=a.links,
                     max_seq_len=a.max_seq_len, log=log, pair=getattr(a, "tp_interleave", 1) == 2, modes=not getattr(a, "no_modes", False),
                     ram_fraction=getattr(a, "ram_fraction", None), os_reserve_gib=getattr(a, "os_reserve_gib", None),
                     registry=getattr(a, "registry", None), fresh=bool(getattr(a, "fresh", False)), checks=not getattr(a, "no_checks", False),
                     tracker=tracker, steps=steps)


def plan_main(a) -> int:
    """`plan --auto`."""
    private = None
    try:
        tracker, steps = None, None
        if getattr(a, "tracker", None):
            from ...net.client import parse as parse_tracker
            from ...net.netrun import parse_steps
            tracker, steps = parse_tracker(a.tracker), parse_steps(a.paths)
        elif getattr(a, "paths", None):
            raise ValueError("--paths belongs to net mode: give --tracker HOST:PORT")
        a.peers, behind, made = plan_peers(a, [h.strip() for h in (a.hosts or "").split(",") if h.strip()], tracker)
        private = a.peers if made else None
        if behind and a.fresh and not (a.profiles and a.links):
            raise ValueError(f"--fresh measures over ssh, and {', '.join(behind)} are behind an agent: leave --fresh out, or give --profiles and --links")
        out = from_args(a, a.workload, tracker=tracker, steps=steps)
    except (ValueError, RuntimeError, OSError, KeyError) as e:
        print(f"plan --auto: {type(e).__name__}: {e}")
        return 2
    finally:
        if private:                 # the merged peer list is private: it does not stay
            Path(private).unlink(missing_ok=True)
    files = write(out, a.out or ".")
    print(table.md_text(out["rows"], out["summary"]["k_max"], out["summary"]))
    print("written: " + ", ".join(files[k] for k in ("json", "csv", "md", "placement") if k in files))
    return 0 if out["result"].chosen is not None else 3


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dims")
    d.add_argument("--model", required=True)
    c = sub.add_parser("catalog")
    c.add_argument("--peers", default="~/.nocturne/peers.yaml")
    c.add_argument("--registry", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "catalog":
        return catalog_main(a.peers, a.registry)
    print(DIMS_MARK + json.dumps(dims_to_json(dims_of(a.model))), flush=True)
    return 0


def catalog_main(peers_path: str, registry: str | None = None, log=print) -> int:
    """The shape of every model of peers.yaml that the torch engine can read on this machine, into the registry."""
    from ...registry.store import DEFAULT_PATH, Registry
    from .launch import load_peers, model_dir_of
    peers, reg, n = load_peers(peers_path), Registry(registry or DEFAULT_PATH), 0
    for model in sorted(peers.get("models") or {}):
        try:
            path = os.path.expanduser(model_dir_of(model, peers))
            if not os.path.exists(path):
                log(f"catalog: {model}: not on this machine ({path})")
                continue
            shape = prof.shape_of(dims_of(path))
        except Exception as e:      # noqa: BLE001 - a model the torch engine does not read is not part of its catalog
            log(f"catalog: {model}: left out ({type(e).__name__}: {str(e)[:120]})")
            continue
        reg.put_shape(prof.shape_key(shape), shape, models=[model], source="catalog")
        log(f"catalog: {model}: {prof.shape_key(shape)}, {len(shape['kinds'])} kind{'s' if len(shape['kinds']) != 1 else ''} of layer")
        n += 1
    log(f"catalog: {n} models, {len(reg.shapes())} shapes in {reg.path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
