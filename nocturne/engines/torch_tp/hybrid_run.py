"""Run driver: one recorded run of a placement (session 6; since session 10 this process is only the operator).
Usage: python -m nocturne.engines.torch_tp.hybrid_run --placement experiments/session6_hybrid/placements/P1_loopback.yaml
         --run-id P1_loopback_qwen2.5-7b-bf16_r1 [--reduce-dtype bfloat16] [--reference R0_qwen2.5-7b-bf16_mps_r1 ...]
         [--save-reference] [--transformers] [--force] [--mps-fraction-cap] [--session-dir DIR] [--timeline]
       python -m nocturne.engines.torch_tp.hybrid_run --auto --hosts m5,air,gtx --model qwen2.5-7b-bf16 --k 3 --run-id ...   (docs/PLANNER.md)
The operator starts the rank processes and the coordinator process on their hosts (operate.py); the coordinator is the
host named in the placement and may be another machine, on macOS or Linux. It plans there, with its model file.
Writes <session-dir>/runs/<run_id>/record.json (default session dir experiments/session6_hybrid) and the logs next to it.
--timeline adds timeline_<rank>.jsonl.gz, samples_<host>.jsonl, trace.json.gz, breakdown.csv, timeline.html (docs/MEASUREMENT.md).
R0 runs (--save-reference) also write reference.json; first_logits.npz (first step logits, fp32) is always written.
Session 11, all off by default (docs/MEASUREMENT.md sections 9 to 13): --workload FILE (the prompt set as one file, in
place of --subset, --tokens, --long, --fixed), --warmup N (short requests before the counted ones), --link-probe
[--link-probe-mib 8], --cold-cache (every rank gets an empty slice cache of its own, removed after the run),
--network LABEL (the operator's name for the network; the probe measures it). Every record gets a `config` block, and
a --timeline run a `phases` block, the device state partition and run_card.html (card.py).
Session 12, off by default: --auto plans the placement before the run (autoplan.py), writes it and the candidate table
into the run folder, runs with --slots K of the plan, and records `prediction`, `profile` and `planner`."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SESSION6 = ROOT / "experiments" / "session6_hybrid"
OUT = SESSION6
RUNS = OUT / "runs"
HASHES = OUT / "model_hashes.json"
ENGINE = Path(__file__).resolve().parent
PROMPTS = ROOT / "nocturne" / "bench" / "prompts"
SHIP_DEFAULT = True
# the planner's options (autoplan.add_arguments): left out of the record of a run that did not plan, which stays as it was
PLANNER_ARGS = ("auto", "hosts", "model", "k", "k_max", "requester", "budget", "allow_extra_hosts", "reprofile", "workload_tokens",
                "profiles", "links", "max_seq_len", "no_modes", "fresh", "no_checks", "registry")


def sh(peer: dict, cmd: str, timeout: float = 120) -> subprocess.CompletedProcess:
    if peer.get("ssh"):
        return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", peer["ssh"], cmd],
                              capture_output=True, text=True, timeout=timeout)
    return subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout)


def engine_hash_local() -> str:
    h = hashlib.sha256()
    for f in sorted(ENGINE.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


ENGINE_HASH_REMOTE = ("import hashlib, pathlib, nocturne.engines.torch_tp as m; d = pathlib.Path(m.__file__).parent; "
                      "h = hashlib.sha256(); [h.update(f.name.encode() + f.read_bytes()) for f in sorted(d.glob('*.py'))]; "
                      "print(h.hexdigest())")


def peer_os(peer: dict, run=None) -> str:
    """"Darwin" or "Linux": the `os` of the peers.yaml entry (macos, darwin, linux, wsl2, ubuntu), else `uname -s`."""
    run = run or sh
    v = str(peer.get("os") or "").lower()
    if v:
        return "Darwin" if v in ("macos", "darwin", "mac") else "Linux"
    r = run(peer, "uname -s", 20)
    return "Darwin" if r.stdout.strip() == "Darwin" else "Linux"


from .operate import shell_path  # noqa: E402


def _model_files(mdir: str) -> tuple[str, str]:
    """(quoted directory, file list): the weight files of a safetensors directory (a glob, left unquoted), or the one
    .gguf file as a quoted literal name."""
    import shlex
    if mdir.endswith(".gguf"):
        d, _, f = mdir.rpartition("/")
        return shell_path(d or "."), "-- " + shlex.quote(f)
    return shell_path(mdir), "*.json *.safetensors"


def stat_cmd(osname: str, mdir: str) -> str:
    fmt = "stat -f '%N %z %m'" if osname == "Darwin" else "stat -c '%n %s %Y'"
    d, files = _model_files(mdir)
    return f"cd {d} && {fmt} {files}"


def hash_cmd(osname: str, mdir: str) -> str:
    tool = "shasum -a 256" if osname == "Darwin" else "sha256sum"
    d, files = _model_files(mdir)
    return f"cd {d} && {tool} {files}"


def model_hashes(peer: dict, host: str, mdir: str, run=None, osname: str | None = None) -> dict:
    """sha256 of every file of the model directory on one host, cached by (size, mtime)."""
    run = run or sh
    osname = osname or peer_os(peer, run)
    cache = json.loads(HASHES.read_text()) if HASHES.exists() else {}
    r = run(peer, stat_cmd(osname, mdir), 120)
    stat = r.stdout.strip()
    key = f"{host}:{mdir}"
    if stat and cache.get(key, {}).get("stat") == stat:
        return cache[key]["sha256"]
    r = run(peer, hash_cmd(osname, mdir), 1800)
    if r.returncode:
        raise RuntimeError(f"hashing {mdir} on {host} failed: {r.stderr[-300:]}")
    sums = {l.split(None, 1)[1].lstrip("*"): l.split(None, 1)[0] for l in r.stdout.splitlines() if l.strip()}
    cache[key] = {"stat": stat, "sha256": sums}
    HASHES.parent.mkdir(parents=True, exist_ok=True)
    HASHES.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return sums


NVIDIA_SMI = "nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader"


def host_state(peer: dict, local: bool, osname: str, has_cuda: bool, run=None, log=print) -> dict:
    """Sleep, AWDL, VPN and GPU state of one host. Mac only items are "n/a" on Linux."""
    from ...bench.probes import net
    run = run or sh
    info = {"os": osname}
    if osname == "Darwin":
        r = run(peer, "pgrep -x caffeinate", 120)
        if r.returncode:
            log(f"[run] caffeinate not running on {peer.get('name')}; starting it")
            if local:
                subprocess.Popen(["caffeinate", "-dimsu"], start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                run(peer, "nohup caffeinate -dimsu >/dev/null 2>&1 &", 120)
            time.sleep(1)
            r = run(peer, "pgrep -x caffeinate", 120)
        info["caffeinate"] = "on" if r.returncode == 0 else "off"
        if local:
            info["awdl"], info["vpn_state"] = net.awdl_state(), net.vpn_state()
        else:
            r = run(peer, "ifconfig awdl0 | head -1", 120)
            info["awdl"] = "up" if "<UP" in r.stdout or ",UP," in r.stdout else ("down" if r.stdout else "unknown")
            r = run(peer, "scutil --nc list", 120)
            info["vpn_state"] = "connected" if "(Connected)" in r.stdout else ("disconnected" if r.returncode == 0 else "unknown")
    else:
        info["caffeinate"] = info["awdl"] = info["vpn_state"] = "n/a"
    if has_cuda:
        r = run(peer, NVIDIA_SMI, 60)
        info["nvidia_smi"] = r.stdout.strip() if r.returncode == 0 else f"unavailable: {r.stderr.strip()[-200:]}"
    return info


TIMESYNC = "-m nocturne.bench.probes.timesync --json --samples 4"
# session 13: named in a record only when they are set, so the record of a run without them is the record of before
S13_ARGS = {"resident": None, "compute_dtype": None, "ram_fraction": None, "os_reserve_gib": None, "allow_battery": False,
            "host_probe": False}
# session 14, net mode (docs/INTERNET.md): the same rule
S14_ARGS = {"tracker": None, "paths": None, "ship_only": False, "relay_cap_gib": None, "fresh": False, "no_checks": False, "registry": None}
OPTIONAL_ARGS = {**S13_ARGS, **S14_ARGS}


def model_shape(op, auto, log) -> dict | None:
    """hidden and intermediate size of the run's model, for the matrix product of the host probe. None: its default."""
    try:
        if auto:
            d = auto["dims"]
        else:
            from . import autoplan
            peer = op.peer(op.coord)
            d = autoplan.remote_dims(peer, op.model_dir) if peer.get("ssh") else autoplan.dims_of(op.model_dir)
        return {"hidden": d.hidden, "intermediate": d.intermediate}
    except Exception as e:      # noqa: BLE001 - the probe then uses its default shape and says so
        log(f"[run] host probe: the model shape could not be read ({type(e).__name__}: {e}); the probe uses its default shape")
        return None


def record_args(a) -> dict:
    """The arguments of a run as its record holds them: the planner's only with --auto, the ones of sessions 13 and 14
    only when they differ from their default. A run that uses neither has the args of before."""
    return {k: v for k, v in vars(a).items() if (getattr(a, "auto", False) or k not in PLANNER_ARGS) and (k not in OPTIONAL_ARGS or v != OPTIONAL_ARGS[k])}


def _probe(op, h: str, args: list, run=None, timeout: float = 300.0) -> dict:
    """hostprobe on a host: by an order to its worker agent in net mode, else over its shell."""
    from . import hostprobe
    if h in getattr(op, "agent_hosts", ()):
        return op.agent_host_probe(h, args)
    return hostprobe.run_remote(op.peer(h), op.python(h), args, run, timeout)


def host_preflight(op, a, log, run=None, shape: dict | None = None) -> dict:
    """Session 13, before the plan. Every host with a cpu or xpu rank is probed on the host itself (hostprobe.py): its
    free RAM gives the host budget of the placement (free x fraction - OS reserve) when the placement names none, and
    the time of one matrix product per dtype is recorded. --compute-dtype gives the cpu and xpu ranks that name none
    a compute dtype: a dtype, or auto for what the probe chose. With --host-probe every other host gets the light
    probe (power, frequency). A probe that fails is logged and fails nothing. Returns {"hosts": {host: {"start": probe}},
    "budget": {host: arithmetic}, "compute_dtype": {host: choice}}."""
    from ...placement.budget import OS_RESERVE_GIB, RAM_FRACTION, machine_budget, shared_ram_budget
    from . import hostprobe
    shared = op.shared_ram_hosts()
    # a host that also has a cuda rank: the card has its own memory, and one host budget would count it against the RAM
    mixed = {s.host for s in op.slots if s.host in shared and s.device.split(":")[0] == "cuda"}
    hosts = sorted(set(shared) | ({s.host for s in op.slots} if a.host_probe else set()))
    out = {"hosts": {}, "budget": {}, "compute_dtype": {}}
    if not hosts:
        return out
    fraction = a.ram_fraction if a.ram_fraction is not None else RAM_FRACTION
    reserve = a.os_reserve_gib if a.os_reserve_gib is not None else OS_RESERVE_GIB
    budgets, dtypes = {}, {}
    for h in hosts:
        args = ["--light"]
        if h in shared:
            threads = next((r.get("threads") for st in op.yaml.get("stages") or [] for r in st.get("ranks") or []
                            if r.get("host") == h and r.get("threads")), None)
            args = ["--device", shared[h]] + (["--shape", json.dumps(shape)] if shape else []) + (["--threads", str(threads)] if threads else [])
        try:
            p = _probe(op, h, args, run)
        except Exception as e:      # noqa: BLE001
            out["hosts"][h] = {"start": None, "error": f"{type(e).__name__}: {e}"}
            log(f"[run] host probe of {h} failed ({type(e).__name__}: {e}): no measured RAM budget and no power state for it")
            if h in shared:
                if a.compute_dtype and a.compute_dtype != "auto":          # a dtype the flag names needs no probe
                    dtypes[h] = a.compute_dtype
                    out["compute_dtype"][h] = {"asked": a.compute_dtype, "dtype": a.compute_dtype, "why": "given"}
                elif a.compute_dtype:
                    log(f"[run] {h}: --compute-dtype auto needs the probe; its cpu and xpu ranks compute in the dtype of the run")
                gb, src = machine_budget(op.peer(h)) if op.peer(h).get("mem_gb") else (None, "")
                given = (op.yaml.get("host_budget_gb") or {}).get(h)
                if given is None and h not in mixed and gb:
                    budgets[h] = gb
                    out["budget"][h] = {"applied": True, "budget_gb": gb, "fallback": True, "text": f"{gb:g} GB: {src} (peers.yaml; the probe failed)"}
                    log(f"[run] shared RAM budget of {h}: {gb:g} GB, {src}, from peers.yaml because the probe failed")
                elif given is None and h not in mixed:
                    log(f"[run] {h} has no measured budget and no mem_gb in peers.yaml: the sum of its ranks is NOT checked against its RAM")
            continue
        out["hosts"][h] = {"start": p}
        st = p.get("state") or {}
        log(f"[run] {h}: power {st.get('power')}, plan {st.get('plan') or 'n/a'}, CPU {('%.0f MHz' % st['mhz']) if st.get('mhz') else 'frequency n/a'}"
            + (f", {st['perf_percent']:.0f}% of nominal" if st.get("perf_percent") is not None else ""))
        if h not in shared:
            continue
        free = (p.get("ram") or {}).get("available_bytes")
        if free is not None:
            b = shared_ram_budget(free, fraction, reserve)
            given = (op.yaml.get("host_budget_gb") or {}).get(h)
            b["applied"] = given is None and h not in mixed
            if given is None and h in mixed:
                log(f"[run] shared RAM budget of {h}: {b['text']}; NOT applied: the host also has a cuda rank, whose memory is not RAM. "
                    f"Give host_budget_gb or a budget_gb per rank in the placement")
            elif given is None:
                budgets[h] = b["budget_gb"]
                log(f"[run] shared RAM budget of {h}: {b['text']} (host_budget_gb of this run)")
            else:
                b["placement_gb"] = float(given)
                log(f"[run] shared RAM budget of {h}: {b['text']}; the placement gives {float(given):g} GB and keeps it"
                    + ("" if float(given) <= b["budget_gb"] else ": MORE than the measured budget"))
            out["budget"][h] = b
        mm = p.get("matmul") or {}
        pick = p.get("compute_dtype") or {}
        if mm.get("decode"):
            ms = ", ".join(f"{k} {v:.2f} ms" if v is not None else f"{k} n/a" for k, v in mm["decode"].items())
            log(f"[run] {h}: one product {mm['shape'][0]} x {mm['shape'][1]} on {shared[h]}, one token: {ms}; the probe would compute in "
                f"{pick.get('dtype')} ({pick.get('why')})")
        if a.compute_dtype:
            dtypes[h] = pick.get("dtype") if a.compute_dtype == "auto" else a.compute_dtype
            out["compute_dtype"][h] = {"asked": a.compute_dtype, "dtype": dtypes[h], "why": pick.get("why") if a.compute_dtype == "auto" else "given"}
    op.apply(budgets, {h: d for h, d in dtypes.items() if d})
    return out


def host_postflight(op, pre: dict, a, log, run=None) -> dict:
    """The light probe again after the run, on every host probed before it; then whether the run counts as a
    measurement (hostprobe.validity: no host on battery, unless --allow-battery)."""
    from . import hostprobe
    for h, v in pre["hosts"].items():
        try:
            v["end"] = _probe(op, h, ["--light"], run, 60.0)
        except Exception as e:      # noqa: BLE001
            v["end"] = None
            v["end_error"] = f"{type(e).__name__}: {e}"
        v["throttled_during_run"] = hostprobe.throttled_during(v.get("start"), v.get("end"))
    val = hostprobe.validity(pre["hosts"], a.allow_battery)
    for r in val["reasons"]:
        log(f"[run] NOT VALID as a measurement: {r} (--allow-battery accepts it)")
    for r in val["forced"]:
        log(f"[run] note: {r}; accepted with --allow-battery")
    for r in val["unknown"]:
        log(f"[run] note: {r}; the run counts as valid and that is not proven")
    return val


def _json_line(text: str) -> dict | None:
    for line in reversed(text.splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


def model_hosts(op, ship: bool) -> list[str]:
    """Hosts that must hold the model file: only the coordinator host when the weights are shipped, else every host."""
    return [op.coord] if ship else sorted({s.host for s in op.slots})


def preflight(op, log, run=None, ship: bool = False, timeline: bool = False) -> dict:
    """ssh, sleep prevention (Mac), the same engine files and the clock state on every host of the placement; the model
    files on every host that needs them (all the same); what the coordinator host needs to tokenize."""
    run = run or sh
    out = {"hosts": {}, "coordinator": op.coord, "ship_weights": ship}
    local_hash = engine_hash_local()
    sums = {}
    for host in sorted({s.host for s in op.slots}):
        peer = op.peer(host)
        if host in getattr(op, "agent_hosts", ()):       # net mode: the host answers through its worker agent, by one fixed order
            out["hosts"][host] = op.agent_preflight(host, local_hash, timeline, any(s.host == host and s.device.split(":")[0] == "cuda" for s in op.slots))
            continue
        if peer.get("ssh"):
            r = run(peer, "true", 20)
            if r.returncode:
                raise RuntimeError(f"ssh to {host} failed: {r.stderr.strip()[-200:]}")
        osname = peer_os(peer, run)
        has_cuda = any(s.host == host and s.device.split(":")[0] == "cuda" for s in op.slots)
        info = host_state(peer, not peer.get("ssh"), osname, has_cuda, run, log)
        py = shell_path(op.python(host))
        r = run(peer, f"{py} -c \"{ENGINE_HASH_REMOTE}\"")
        remote = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
        if remote != local_hash:
            raise RuntimeError(f"engine files on {host} differ from the operator's ({remote[:12] or r.stderr.strip()[-120:]} vs "
                               f"{local_hash[:12]}); git pull on {host} (same SHA) or copy them")
        info["engine_sha256"] = local_hash
        r = run(peer, f"{py} {TIMESYNC}", 60)
        info["timesync"] = _json_line(r.stdout) or {"error": (r.stderr or r.stdout).strip()[-200:] or "no output"}
        if timeline:
            r = run(peer, f"{py} -c 'import psutil; print(psutil.__version__)'", 30)
            info["psutil"] = r.stdout.strip() if r.returncode == 0 else None
        if host == op.coord:
            r = run(peer, f"{py} -c 'import transformers; print(transformers.__version__)'", 60)
            if r.returncode:
                raise RuntimeError(f"the coordinator host {host} cannot import transformers (it tokenizes the prompts): {r.stderr.strip()[-200:]}")
            info["transformers"] = r.stdout.strip()
        if host in model_hosts(op, ship):
            from .launch import model_dir_of
            sums[host] = model_hashes(peer, host, model_dir_of(op.placement.model, op.peers, host), run, osname)
            info["model_sha256"] = sums[host]
        out["hosts"][host] = info
    if len({json.dumps(v, sort_keys=True) for v in sums.values()}) > 1:
        raise RuntimeError(f"model files differ between hosts: {sums}")
    return out


def clock_report(clocks: dict, pre: dict, coord: str) -> dict:
    """Adds to every rank's clock entry what the OS time sync predicts for it and the gap to the engine's measurement."""
    from . import clock
    sntp = {h: (v.get("timesync") or {}).get("sntp", {}).get("offset_s") for h, v in pre.get("hosts", {}).items()}
    bound = {h: (v.get("timesync") or {}).get("sntp", {}).get("bound_s") for h, v in pre.get("hosts", {}).items()}
    for name, c in clocks.items():
        m = c.get("end") or c.get("start")
        if not m:
            continue
        h = c.get("host")
        if h == coord:
            c["os"] = {"os_predicted_ns": 0, "gap_ns": m["offset_wall_ns"], "disagree": abs(m["offset_wall_ns"]) > clock.DISAGREE_NS,
                       "same_host": True}
        else:
            c["os"] = clock.compare_with_os(m["offset_wall_ns"], sntp.get(coord), sntp.get(h))
            c["os"]["os_bound_ns"] = round(((bound.get(coord) or 0) + (bound.get(h) or 0)) * 1e9) if c["os"]["gap_ns"] is not None else None
    return clocks


def load_prompts(subset: int, tokens: int, n_long: int, fixed: int) -> list[dict]:
    """The job's prompt list: `subset` eval prompts with `tokens` greedy tokens, `n_long` long prompts with `fixed` tokens."""
    rows = [json.loads(l) for l in (PROMPTS / "eval_set.jsonl").read_text().splitlines() if l.strip()][:subset]
    longs = [json.loads(l) for l in (PROMPTS / "eval_long.jsonl").read_text().splitlines() if l.strip()]
    longs = [r for r in longs if "id" in r][:n_long]
    out = [{"id": r["id"], "kind": "eval", "prompt": r["prompt"], "n": tokens, "ignore_eos": False, "cap": int(r.get("max_tokens") or tokens),
            "category": r["category"], "expected": r["expected"]} for r in rows]
    return out + [{"id": r["id"], "kind": "long", "prompt": r["prompt"], "n": fixed, "ignore_eos": True} for r in longs]


def find_run(run_id: str) -> Path:
    """The run folder of an earlier run: this session's runs first, then session 6. A run id with a slash is a path to
    a run folder, absolute or from the repository root (a reference recorded by another session)."""
    if "/" in run_id:
        for cand in (Path(os.path.expanduser(run_id)), ROOT / run_id):
            if cand.is_dir():
                return cand
        raise FileNotFoundError(f"no run folder at {run_id}")
    for base in (RUNS, SESSION6 / "runs"):
        if (base / run_id).exists():
            return base / run_id
    raise FileNotFoundError(f"no run folder {run_id} in {RUNS} or {SESSION6 / 'runs'}")


def load_reference(run_id: str) -> tuple[dict, dict]:
    """Prompts and first step logits of a reference run. A run saved with --save-reference has reference.json; any other
    completed run folder serves as well, from its record.json (the options-off run of a placement, for a run with options)."""
    d = find_run(run_id)
    if (d / "reference.json").exists():
        ref = json.loads((d / "reference.json").read_text())
        if ref.get("numerics") is None and (d / "record.json").exists():     # a reference saved before the field existed
            ref["numerics"] = numerics_of(json.loads((d / "record.json").read_text()))
    else:
        rec = json.loads((d / "record.json").read_text())
        if rec.get("outcome") != "completed":
            raise ValueError(f"reference run {run_id} did not complete (outcome {rec.get('outcome')})")
        ref = {"run_id": rec["run_id"], "prompts": {p["id"]: p for p in rec["prompts"]}, "numerics": numerics_of(rec)}
    if not isinstance(ref.get("prompts"), dict) or not ref["prompts"]:
        raise ValueError(f"reference run {run_id} holds no prompts")
    lg = dict(np.load(d / "first_logits.npz"))
    return ref, lg


def numerics_of(rec: dict) -> list | None:
    """What decides the numbers of a run: the content hash of the placement file (not its path), the dtype, the reduce
    dtype, the prefill chunk. Two runs that agree on all of it differ in scheduling only (slots, pairs, where the sends
    run), and must give the same tokens. A compute dtype or a residency given by a flag (session 13) is not in the
    placement file, so it is added, and only then: the numerics of every run without the flags are what they were."""
    pl, args = rec.get("placement") or {}, rec.get("args") or {}
    if not pl.get("sha256"):
        return None
    out = [pl["sha256"], args.get("dtype"), rec.get("reduce_dtype") or args.get("reduce_dtype"), int(args.get("prefill_chunk") or 0)]
    cd = {h: (c or {}).get("dtype") for h, c in (rec.get("compute_dtype") or {}).items()}
    if cd:
        out.append({"compute_dtype": dict(sorted(cd.items()))})
    if args.get("resident"):                # one product against a product per chunk: equal in every run so far, not proven for every kernel
        out.append({"resident": args["resident"]})
    return out


def scheduling_only(rec: dict, ref: dict) -> bool:
    """Is `ref` a run with the numerics of this run? Then the comparison asks for every token."""
    mine = numerics_of(rec)
    return mine is not None and ref.get("numerics") == mine


def first_div(a: list[int], b: list[int]) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main(argv=None) -> int:
    """Every way out of a run in net mode, also an exception or an interrupt, removes its port mappings, closes its job
    at the tracker and saves the record: the guard is set before the first of them is asked for."""
    guard: dict = {}
    exc = None
    try:
        return _main(argv, guard)
    except BaseException as e:      # noqa: BLE001 - also KeyboardInterrupt and SystemExit: they are raised again below
        exc = e
        raise
    finally:
        if guard.get("end") is not None:
            guard["end"](exc)


def _main(argv, guard: dict) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--placement", default=None)
    ap.add_argument("--auto", action="store_true", help="plan the placement here (docs/PLANNER.md): needs --hosts and --model in place of "
                    "--placement; the run uses --slots K of the plan and records `prediction` and `profile`")
    ap.add_argument("--session-dir", default=str(SESSION6), help="where runs/ and model_hashes.json live; references are also "
                    "searched in experiments/session6_hybrid")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--peers", default="~/.nocturne/peers.yaml")
    ap.add_argument("--subset", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=32, help="greedy tokens per prompt for the identity check (EOS stops)")
    ap.add_argument("--long", type=int, default=1, help="eval_long prompts with --fixed tokens each")
    ap.add_argument("--fixed", type=int, default=256)
    ap.add_argument("--reduce-dtype", choices=["float32", "bfloat16"])
    ap.add_argument("--reference", nargs="*", default=None, help="R0 run ids to compare with (default: by model and device)")
    ap.add_argument("--save-reference", action="store_true")
    ap.add_argument("--transformers", action="store_true", help="R0: compare with a greedy loop over a transformers model after the run (on this machine)")
    ap.add_argument("--transformers-dir", default=None, help="safetensors directory for --transformers (default: the placement's model; "
                    "needed when the placement reads a GGUF file)")
    ap.add_argument("--tokenizer-dir", default=None, help="tokenizer directory for the prompts, on the coordinator host (default: the "
                    "placement's model; the tokenizer of a GGUF file is built by transformers from its metadata)")
    ap.add_argument("--force", action="store_true", help="skip the planner's budget check (ranks still enforce budgets)")
    ap.add_argument("--mps-fraction-cap", action="store_true", help="also set torch's MPS memory fraction to the budget")
    ap.add_argument("--timeline", action="store_true", help="record compute, waits and bytes per rank and write the timeline files")
    ap.add_argument("--ship-weights", action=argparse.BooleanOptionalAction, default=SHIP_DEFAULT,
                    help="the coordinator sends every rank its slices; only the coordinator host holds the model")
    ap.add_argument("--cache-dir", default=None, help="slice cache of the ranks (default ~/.nocturne/cache on each host)")
    ap.add_argument("--verify-cache", action="store_true", help="every rank hashes its cached slices again before it trusts them "
                    "(one sequential read of the cached bytes) and asks again for any that differ")
    ap.add_argument("--stall-timeout", type=float, default=300.0, help="end the run when the coordinator process gives no sign of life "
                    "(output or its 20 s heartbeat) for this many seconds; 0 waits for ever. A liveness check, not a time limit")
    ap.add_argument("--slots", type=int, default=1, help="requests in flight (1: one at a time, as before). Each slot has its own KV cache")
    ap.add_argument("--prefill-chunk", type=int, default=0, help="tokens per prefill chunk (0: the whole prompt at once, as before)")
    ap.add_argument("--tp-interleave", type=int, default=1, choices=[1, 2], help="2: two requests share a TP group in lockstep (needs --slots 2 or more)")
    ap.add_argument("--async-send", action="store_true", help="copy to the host and send off the compute thread")
    ap.add_argument("--workload", default=None, help="a workload file (JSON): the prompts with their token counts and the warm-up prompt. "
                    "Replaces --subset, --tokens, --long and --fixed; its sha256 goes into the record")
    ap.add_argument("--warmup", type=int, default=0, help="short requests before the counted ones; recorded, marked, in no summary")
    ap.add_argument("--link-probe", action="store_true", help="measure round trip and MB/s of every link before shipping")
    ap.add_argument("--link-probe-mib", type=int, default=8, help="MiB of the bulk part of the link probe, each direction")
    ap.add_argument("--cold-cache", action="store_true", help="every rank starts with an empty slice cache of its own "
                    "(~/.nocturne/cache_cold/<run id>.<8 hex digits of this invocation>), removed after the run")
    ap.add_argument("--network", default=None, help="the operator's label for the network of this run (wifi, wired, loopback)")
    ap.add_argument("--dtype", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--resident", choices=["chunked", "dense"], default=None, help="how every rank that names none holds quantized "
                    "weights: chunked (as before: blocks, expanded at every use) or dense (expanded once at load, more memory)")
    ap.add_argument("--compute-dtype", choices=["auto", "bfloat16", "float32", "float16"], default=None, help="the dtype cpu and xpu "
                    "ranks that name none compute in; auto takes what the host probe measured. The wire dtype does not change")
    ap.add_argument("--ram-fraction", type=float, default=None, help="share of the free RAM a cpu or xpu host may plan (default 0.8)")
    ap.add_argument("--os-reserve-gib", type=float, default=None, help="RAM kept for the OS on a cpu or xpu host (default 2 GiB)")
    ap.add_argument("--allow-battery", action="store_true", help="a probed host on battery does not make the run invalid")
    ap.add_argument("--host-probe", action="store_true", help="probe power and CPU frequency on every host, not only cpu and xpu hosts")
    ap.add_argument("--tracker", default=None, help="net mode (docs/INTERNET.md): HOST:PORT of the tracker on this machine. Hosts with a "
                    "worker agent are reached through it and every link walks the connectivity ladder. Security is deferred by ADR-009")
    ap.add_argument("--paths", default=None, help="with --tracker: the ladder steps that are on, e.g. relay or lan,relay "
                    "(default lan,mapped,reverse,relay)")
    ap.add_argument("--ship-only", action="store_true", help="ship and verify the slices of the placement, then stop: no load, no prompt")
    ap.add_argument("--relay-cap-gib", type=float, default=None, help="with --tracker: bytes this run may send through the relay (default: the tracker's)")
    from .autoplan import add_arguments
    add_arguments(ap)
    a = ap.parse_args(argv)
    if bool(a.auto) == bool(a.placement):
        ap.error("give --placement FILE, or --auto with --hosts and --model (not both)")
    if a.auto and (not a.hosts or not a.model):
        ap.error("--auto needs --hosts and --model")
    from .plan import PlanError, check_overlap
    from . import runconfig
    try:
        check_overlap(a.k if a.auto else a.slots, a.prefill_chunk, a.tp_interleave)       # --auto: the planner sets --slots from --k
    except PlanError as e:
        ap.error(str(e))
    if a.warmup < 0 or not 0 <= a.link_probe_mib <= 1024:
        ap.error("--warmup must be 0 or more, --link-probe-mib 0 to 1024")
    if (a.ram_fraction is not None and not 0 < a.ram_fraction <= 1) or (a.os_reserve_gib is not None and a.os_reserve_gib < 0):
        ap.error("--ram-fraction must be above 0 and at most 1, --os-reserve-gib 0 or more")
    if (a.paths or a.relay_cap_gib) and not a.tracker:
        ap.error("--paths and --relay-cap-gib belong to net mode: give --tracker HOST:PORT")
    if a.ship_only and not a.ship_weights:
        ap.error("--ship-only ships weights: leave out --no-ship-weights")
    net_steps = None
    if a.tracker:
        from ...net.client import parse as parse_tracker
        from ...net.netrun import parse_steps
        try:
            a.tracker = "%s:%d" % parse_tracker(a.tracker)
            net_steps = parse_steps(a.paths)
        except ValueError as e:
            ap.error(str(e))
    if a.cold_cache and (a.cache_dir or not a.ship_weights):
        ap.error("--cold-cache makes its own cache folder and needs shipped weights: leave out --cache-dir and --no-ship-weights")
    workload = None
    if a.workload:
        try:
            workload = runconfig.load_workload(a.workload)
        except (OSError, ValueError) as e:
            ap.error(f"--workload: {e}")
    global OUT, RUNS, HASHES
    OUT = Path(a.session_dir).resolve()
    RUNS, HASHES = OUT / "runs", OUT / "model_hashes.json"
    for r in a.reference or []:             # a reference that cannot be read costs a moment here, not a run
        try:
            load_reference(r)
        except Exception as e:              # noqa: BLE001 - whatever is wrong with a reference, say it before the run
            ap.error(f"--reference {r}: {type(e).__name__}: {e}")

    from ...bench.check.graders import grade
    from .operate import Operator, valid_tag
    from .plan import PlanError

    if not valid_tag(a.run_id):      # before any folder or log is created: the id names folders here and on every host
        print(f"run id {a.run_id!r}: letters, digits, dot, underscore and dash only")
        return 2
    run_dir = RUNS / a.run_id
    if (run_dir / "record.json").exists():
        print(f"{run_dir} exists; run ids are never reused (raw run folders are evidence)")
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)
    logf = (run_dir / "coordinator.log").open("a")

    def log(*x):
        line = " ".join(str(v) for v in x)
        print(line, flush=True)
        logf.write(f"{time.strftime('%H:%M:%S')} {line}\n")
        logf.flush()

    auto = None
    if a.auto:                      # plan first: the placement file of this run is the planner's choice
        from . import autoplan
        try:
            if a.tracker and a.hosts:       # hosts known only to the tracker get a peers entry from what their agent announced
                from ...net.netrun import net_peers_file
                a.peers, behind = net_peers_file(a.peers, [h.strip() for h in a.hosts.split(",") if h.strip()], parse_tracker(a.tracker),
                                                 name=f"peers_plan_{a.run_id}.yaml")
                if behind and a.fresh and not (a.profiles and a.links):     # the registry serves them; --fresh measures over ssh
                    raise ValueError(f"--fresh measures over ssh, and {', '.join(behind)} are behind an agent: leave --fresh out "
                                     f"(the registry, docs/PLANNER.md section 13), or give --profiles and --links")
            net = {"tracker": parse_tracker(a.tracker), "steps": net_steps} if a.tracker else {}     # a LAN run calls the planner as before
            auto = autoplan.from_args(a, a.workload, log, **net)
            files = autoplan.write(auto, run_dir)
        except Exception as e:      # noqa: BLE001 - a host that is off, a model that cannot be read: say it, start nothing
            auto, err = None, f"{type(e).__name__}: {e}"
        else:
            err = None if auto["result"].chosen is not None else "the planner found no placement: " + auto["summary"]["reason"]
        if not err:                 # the planner may have lowered K
            try:
                check_overlap(auto["result"].k, a.prefill_chunk, a.tp_interleave)
            except PlanError as e:
                err = f"K = {auto['result'].k} after planning: {e}"
        if err:
            log(f"[run] --auto: {err}")
            (run_dir / "record.json").write_text(json.dumps({"schema": "session6_hybrid/1", "run_id": a.run_id, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                             "args": record_args(a),
                                                             "outcome": "plan_rejected", "error": err,
                                                             "planner": {"auto": True, "summary": auto["summary"] if auto else None}}, indent=1, default=str))
            return 3
        a.placement, a.slots = files["placement"], auto["result"].k
        log(f"[run] --auto: {auto['summary']['reason']}; --slots {a.slots}")
        for line in auto["summary"].get("path_lines") or []:
            log(f"[plan] {line}")
    pl_path = Path(a.placement)
    rec = {"schema": "session6_hybrid/1", "run_id": a.run_id, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "placement": {"file": str(pl_path.resolve().relative_to(ROOT)) if pl_path.resolve().is_relative_to(ROOT) else str(pl_path),
                         "sha256": hashlib.sha256(pl_path.read_bytes()).hexdigest(), "yaml": pl_path.read_text()},
           "git": {"sha": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                   "dirty": bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "nocturne/engines"],
                                                capture_output=True, text=True).stdout.strip())},
           "args": record_args(a),
           "outcome": None}

    def save():
        (run_dir / "record.json").write_text(json.dumps(rec, indent=1, default=str))

    if auto:
        rec["prediction"] = autoplan.prediction_of(auto)
        rec["profile"] = auto["profile"]
        rec["planner"] = {"auto": True, "allow_extra_hosts": bool(a.allow_extra_hosts), "k_asked": a.k, "k": auto["result"].k,
                          "n_min": auto["result"].n_min, "requester": auto["result"].requester,
                          "files": ["plan_table.json", "plan_table.csv", "plan_table.md", "placement_auto.yaml"]}

    if workload:
        wp = Path(a.workload).resolve()
        rec["workload"] = {"file": str(wp.relative_to(ROOT)) if wp.is_relative_to(ROOT) else str(wp), "sha256": workload["sha256"],
                           "name": workload["name"], "prompts": len(workload["prompts"]), "replaces": "--subset --tokens --long --fixed"}
    try:
        if a.tracker:               # net mode: hosts behind an agent, links through the ladder
            from ...net.netrun import NetOperator
            op = NetOperator(str(pl_path), a.peers, run_dir, parse_tracker(a.tracker), net_steps, tag=a.run_id, log=log,
                             ship_weights=a.ship_weights, cache_dir=a.cache_dir, cold_cache=a.cold_cache,
                             cap_bytes=int(a.relay_cap_gib * (1 << 30)) if a.relay_cap_gib else None)
        else:
            op = Operator(str(pl_path), a.peers, run_dir, tag=a.run_id, log=log, ship_weights=a.ship_weights, cache_dir=a.cache_dir,
                          cold_cache=a.cold_cache)
    except PlanError as e:
        rec["outcome"], rec["error"] = "plan_rejected", str(e)
        log(f"[run] the placement is rejected: {e}")
        save()
        return 3
    except Exception as e:      # noqa: BLE001 - a bad tag, a peers entry without bind or backend, a missing file
        rec["outcome"], rec["error"] = "setup_failed", f"{type(e).__name__}: {e}"
        log(f"[run] setup failed: {rec['error']}")
        save()
        return 4
    finally:
        if a.tracker and a.auto:    # the merged peer list of the plan was a private file: read or not, it does not stay
            Path(a.peers).unlink(missing_ok=True)
    import socket
    rec["model"] = {"key": op.placement.model, "dir": op.model_dir}
    rec["coordinator"] = {"host": op.coord, "hostname": op.peer(op.coord).get("host"), "operator_hostname": socket.gethostname().split(".")[0],
                          "remote": bool(op.peer(op.coord).get("ssh")), "run_dir": op.host_dir(op.coord)}
    net_done = []

    def net_end(crec=None) -> None:
        """Net mode: close the job at the tracker and write record.json `network`. Called on every way out, and run once."""
        if not a.tracker or net_done:
            return
        net_done.append(True)
        try:
            rec["network"] = op.finish((crec or {}).get("paths"), rec.get("planned"), rec.get("link_counters"), (crec or {}).get("clock"),
                                       (crec or {}).get("requests"))
            from ...net.netrun import paths_text
            for line in paths_text(rec["network"]):
                log(f"[net] {line}")
        except Exception as e:      # noqa: BLE001 - the record of the run matters more than the record of its paths
            rec["network"] = {"error": f"{type(e).__name__}: {e}"}
            log(f"[net] closing the job failed: {rec['network']['error']}")

    def last_way_out(exc) -> None:
        """A way out that did not pass net_end: an exception outside the guarded blocks, or an interrupt."""
        if not a.tracker or net_done:
            return
        if exc is not None:
            if rec.get("outcome") in (None, "completed"):
                rec["outcome"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "error"
                rec["error"] = f"the operator ended before the run did: {type(exc).__name__}: {exc}"
            log(f"[run] {type(exc).__name__}: {exc}; ending the run: ranks stopped, port mappings removed, job closed")
            try:
                op.stop()
            except Exception as e:      # noqa: BLE001
                log(f"[run] stop: {e}")
        net_end()
        try:
            save()
        except Exception as e:      # noqa: BLE001
            log(f"[run] the record was not saved: {e}")

    guard["end"] = last_way_out     # set before the first resource of net mode is asked for
    hostpre = host_preflight(op, a, log, shape=model_shape(op, auto, log) if op.shared_ram_hosts() else None)
    if hostpre["hosts"]:
        rec["host_probe"] = hostpre["hosts"]
        if hostpre["budget"]:
            rec["shared_ram_budget"] = hostpre["budget"]
        if hostpre["compute_dtype"]:
            rec["compute_dtype"] = hostpre["compute_dtype"]
    extra = {}                  # named only when asked for: without the new flags the job file is the job file of before
    if a.resident:
        extra["resident"] = a.resident
    if a.warmup:
        extra["warmup"] = runconfig.warmup_requests(a.warmup, workload["warmup"] if workload else None)
    if a.link_probe:
        extra.update({"link_probe": True, "link_probe_mib": a.link_probe_mib})
    if a.ship_only:
        extra["ship_only"] = True
    if a.tracker:
        try:
            op.open_job()
            extra["net"] = op.job_net()
        except Exception as e:      # noqa: BLE001 - the tracker is off, a host left, the job id is taken
            rec["outcome"], rec["error"] = "setup_failed", f"{type(e).__name__}: {e}"
            log(f"[run] net mode setup failed: {rec['error']}")
            net_end()
            save()
            return 4
    job = op.job(workload["prompts"] if workload else load_prompts(a.subset, a.tokens, a.long, a.fixed), force=a.force,
                 mps_fraction_cap=a.mps_fraction_cap,
                 reduce_dtype=a.reduce_dtype, timeline=a.timeline, tokenizer_dir=a.tokenizer_dir, dtype=a.dtype,
                 verify_cache=a.verify_cache or a.ship_only, slots=a.slots, prefill_chunk=a.prefill_chunk, tp_interleave=a.tp_interleave,
                 async_send=a.async_send, **extra)
    meta = {q["id"]: q for q in job["prompts"]}
    # what the run is asked to do, whatever named it (a file, the arguments, a prompt list of the dashboard)
    rec["workload"] = dict(rec.get("workload") or {}, id=runconfig.workload_id(job["prompts"]), prompts=len(job["prompts"]),
                           tokens_asked=sum(int(q["n"]) for q in job["prompts"]))
    if a.warmup and a.warmup < a.slots:
        log(f"[run] note: {a.warmup} warm-up request(s) for {a.slots} slots: the warm-up will not have {a.slots} requests in flight")
    try:
        op.push_job(job)
        pl = op.plan()
    except Exception as e:      # noqa: BLE001
        pl = {"ok": False, "fatal": True, "error": f"{type(e).__name__}: {e}"}
    if not pl["ok"]:
        rec["outcome"], rec["error"] = ("preflight_failed" if pl.get("fatal") else "plan_rejected"), pl["error"]
        log(f"[run] {'the coordinator host could not plan' if pl.get('fatal') else 'planner rejected the placement'}: {pl['error']}")
        rec["commands"] = op.commands()
        net_end()
        save()
        return 4 if pl.get("fatal") else 3
    rec["reduce_dtype"] = pl["reduce_dtype"]
    rec["planned"] = pl["specs"]
    rec["planner_host"] = pl.get("planner_host")
    rec["planned_hosts"] = pl.get("hosts")
    for h, t in sorted((pl.get("hosts") or {}).items()):
        if t.get("unchecked"):
            log(f"[run] note: host {h} holds {t['processes']} rank processes ({t['total'] / 1e9:.3f} GB planned together) and the placement "
                f"gives no host_budget_gb for it: the sum is not checked")
    pred = pl["frames_predicted"]
    rec["frames"] = {"predicted": pred}
    try:
        rec["preflight"] = preflight(op, log, ship=a.ship_weights, timeline=a.timeline)
        rec["model"]["sha256"] = rec["preflight"]["hosts"][op.coord]["model_sha256"]
    except Exception as e:      # noqa: BLE001
        rec["outcome"], rec["error"] = "preflight_failed", str(e)
        log(f"[run] preflight failed: {e}")
        rec["commands"] = op.commands()
        net_end()
        save()
        return 4
    save()
    crec = {}
    if a.cold_cache:            # the folder is new and this invocation's own: nothing is removed before the run
        rec["cold_cache"] = {"dir": op.cold_dir}
        save()
    try:
        op.start_ranks()
        rc = op.run_coordinator(a.stall_timeout)
        if op.stalled:               # saved now, before collection and cleanup can fail
            rec["outcome"], rec["error"] = "coordinator_stalled", op.stalled
            save()
        late = op.wait_ranks(5.0 if op.stalled else 60.0)
        if late:
            log(f"[run] ranks still running a minute after the coordinator ended: {late}")
        got = op.collect()
        rec["collected"] = got
        cpath = run_dir / "coordinator_record.json"
        if op.stalled:
            crec = {"outcome": "coordinator_stalled", "error": op.stalled}
        elif cpath.exists():
            crec = json.loads(cpath.read_text())
        else:
            crec = {"outcome": "error", "error": f"the coordinator process on {op.coord} ended with rc {rc} and left no record"}
    except Exception as e:      # noqa: BLE001
        crec = {"outcome": "error", "error": f"{type(e).__name__}: {e}"}
        log(traceback.format_exc())
    finally:
        try:
            op.stop()
        except Exception as e:      # noqa: BLE001
            log(f"[run] stop: {e}")
        if a.cold_cache:
            rec["cold_cache"]["hosts"] = op.remove_cold_cache()
            kept = [h for h, v in rec["cold_cache"]["hosts"].items() if not v.get("removed")]
            log(f"[run] cold cache {rec['cold_cache']['dir']} removed on {sorted(rec['cold_cache']['hosts'])}"
                + (f"; NOT removed on {kept}" if kept else ""))
        rec["commands"] = op.commands()
    for k in ("load_s", "link_counters", "ranks", "requests", "shipping", "torch_coordinator", "error", "overlap", "throughput",
              "link_probe", "warmup"):
        if k in crec:
            rec[k] = crec[k]
    rec["frames"].update({k: v for k, v in (crec.get("frames") or {}).items() if k != "predicted"})
    rec["outcome"] = crec.get("outcome") or "error"
    net_end(crec)
    if hostpre["hosts"]:
        rec["validity"] = host_postflight(op, hostpre, a, log)
    if rec.get("shipping"):       # two hashes of the model: the coordinator's own, and the operator's shell command on that host
        rec["shipping"]["agrees_with_preflight"] = rec["shipping"].get("model_files") == rec["preflight"]["hosts"][op.coord].get("model_sha256")
        by_name = {r["name"]: r for r in rec.get("ranks") or []}
        for name, sh in rec["shipping"].get("ranks", {}).items():      # shipped bytes are stored bytes; the loader narrows 1-D float tensors
            r = by_name.get(name)
            if r and "manifest_bytes" in sh:
                sh.update({"loaded_tensor_bytes": r["loaded_tensor_bytes"], "planned_weight_bytes": r["planned"]["weights"],
                           "stored_minus_loaded_bytes": sh["manifest_bytes"] - r["loaded_tensor_bytes"]})
    if crec.get("clock"):
        rec["clock"] = clock_report(crec["clock"], rec["preflight"], op.coord)
    out = crec.get("prompts") or []
    for item in out:
        q = meta[item["id"]]
        if item["kind"] == "eval":
            item.update({"category": q["category"], "cap": q["cap"], "score": grade(q["category"], item["text"], q["expected"])})
    rec["prompts"] = out
    rec["config"] = runconfig.config_of(rec, job)
    save()
    if rec["outcome"] == "shipped":           # --ship-only: every rank holds its slices; nothing was loaded or run
        for name, st in sorted((rec.get("shipping") or {}).get("ranks", {}).items()):
            log(f"[ship] {name}: {st.get('shipped_bytes', 0) / 1e9:.3f} GB sent in {st.get('ship_s', 0):.1f} s, "
                f"{st.get('cache_bytes', 0) / 1e9:.3f} GB were in its cache, {st.get('hash_checks', 0)} slices verified by hash")
        log("[run] ship only: done")
        return 0
    if rec["outcome"] != "completed":
        log(f"[run] outcome {rec['outcome']}: {rec.get('error')}")
        return 1

    if a.timeline:
        from . import timeline
        try:
            rec["timeline"] = timeline.build(run_dir, rec.get("clock"), rec.get("requests"),
                                             {"run_id": a.run_id, "model": op.placement.model, "placement": rec["placement"]["file"],
                                              "date": rec["date"]}, async_send=a.async_send)
            if rec["timeline"]:
                rec["phases"] = rec["timeline"].pop("phases", None)
                part = rec["timeline"].get("partition")
                if part:
                    log("[run] compute in the inference window: " + ", ".join(
                        f"{d} {timeline.s_share(v['window']['ns']['compute'] / 1e9, v['window']['utilization'])}" for d, v in part["per_device"].items())
                        + ("" if part["exact"] else "; THE PARTS DO NOT ADD UP"))
                tab = rec["timeline"].get("table") or {}
                if tab.get("critical"):
                    log("[run] " + timeline.critical_words(tab["critical"], tab["totals"]["seconds"]["compute"]))
                if tab.get("frames"):
                    log("[run] " + timeline.frames_words(tab["frames"]) + ("" if tab["frames"]["ok"] else " THE TWO ENDS DO NOT AGREE"))
            if rec["timeline"]:
                log(timeline_line(rec["timeline"], rec["frames"]))
        except Exception as e:      # noqa: BLE001 - a broken chart must not lose the run
            rec["timeline"] = {"error": f"{type(e).__name__}: {e}"}
            log(traceback.format_exc())
        try:                        # the registry keeps what the run measured per host (docs/PLANNER.md section 13.2)
            from ...registry.mirror import observation_path
            from . import regplan
            wrote = regplan.write_observation(rec, observation_path(a.registry, a.tracker))
            if wrote:
                rec["observation"] = wrote
                log("[run] observation to the registry: " + ", ".join(f"{h} {v:.2f} ms per layer" for h, v in wrote["hosts"].items()))
        except Exception as e:      # noqa: BLE001 - the registry never fails a run
            log(f"[run] the observation was not written: {type(e).__name__}: {e}")
    logits = dict(np.load(run_dir / "first_logits.npz"))
    if a.save_reference:
        (run_dir / "reference.json").write_text(json.dumps({"run_id": a.run_id, "model": op.placement.model,
                                                            "device": op.slots[0].device, "prompts": {p["id"]: p for p in out},
                                                            "numerics": numerics_of(rec)}, indent=1))
    if a.transformers:
        rec["transformers"] = transformers_check(op, out, a, log, meta)
    refs = a.reference
    if refs is None:
        devs = sorted({s.device.split(":")[0] for s in op.slots})
        refs = [latest_reference(op.placement.model, d) for d in devs]
        refs = [r for r in refs if r and r != a.run_id]
    loaded = {r: load_reference(r) for r in refs}
    rec["correctness"] = {r: compare(out, logits, ref, lg, exact=scheduling_only(rec, ref)) for r, (ref, lg) in loaded.items()}
    for r, c in rec["correctness"].items():
        ld = "not compared" if c["logit_maxdiff"] is None else f"{c['logit_maxdiff']:.4g}"
        log(f"[run] vs {r}: identical {c['identical']}/{c['of']}, accuracy {c['accuracy']} (reference {c['ref_accuracy']}), "
            f"max first step logit diff {ld}, long prompt first divergence {c['long_first_div']}, "
            f"criterion ({c['rule']}) {'met' if c['criterion_met'] else 'NOT met'}"
            + (f"; not in the reference: {c['not_in_reference']}" if c["not_in_reference"] else ""))
    log(f"[run] frames per decode step: measured {rec['frames']['measured_per_step']}, predicted {pred['total']}; "
        f"prefill frames: measured {rec['frames'].get('prefill_measured')}, predicted {rec['frames'].get('prefill_predicted')}")
    if (rec.get("overlap") or {}).get("on"):
        o, t = rec["overlap"], rec.get("throughput") or {}
        log(f"[run] overlap: slots {o['slots']}, prefill chunk {o['prefill_chunk']}, tp interleave {o['tp_interleave']}, async send {o['async_send']}; "
            f"{t.get('tokens')} tokens in {t.get('wall_s', 0):.1f} s")
    save()
    if a.timeline and isinstance(rec.get("timeline"), dict) and not rec["timeline"].get("error"):
        from . import card
        rec["card"] = card.build_for_run(run_dir)          # reads the record just saved; never fails the run
        log(f"[run] run card: {rec['card'].get('error') or ', '.join(rec['card'].get('files') or [])}")
        save()
    return 0


def latest_reference(model: str, device: str) -> str | None:
    c = []
    for base in dict.fromkeys([RUNS, SESSION6 / "runs"]):
        c = sorted(base.glob(f"R0_{model}_{device}_r*/reference.json"), key=lambda p: p.stat().st_mtime)
        if c:
            break
    return c[-1].parent.name if c else None


def compare(out: list[dict], logits: dict, ref: dict, ref_logits: dict, exact: bool = False) -> dict:
    """`exact`: the reference is a run with the same numerics (numerics_of), so the two differ in scheduling only. Then
    every token of every prompt must match, the long prompts included, and the reference must hold every prompt. Otherwise the rule of the placements holds:
    seven of eight evaluation prompts and the same accuracy."""
    rp = ref["prompts"]
    missing = [p["id"] for p in out if p["id"] not in rp]       # a reference recorded with fewer prompts: compare what it has
    ev_ids = {p["id"] for p in out if p["kind"] == "eval"}
    out = [p for p in out if p["id"] in rp]
    ev = [p for p in out if p["kind"] == "eval"]
    same = [p["tokens"] == rp[p["id"]]["tokens"] for p in ev]
    divs = {p["id"]: first_div(p["tokens"], rp[p["id"]]["tokens"]) for p in out}
    scores = [p["score"] for p in ev if p["score"] is not None]
    rscores = [rp[p["id"]]["score"] for p in ev if rp[p["id"]].get("score") is not None]
    ld = {k: float(np.abs(v - ref_logits[k]).max()) for k, v in logits.items() if k in ref_logits}
    acc = sum(scores) / len(scores) if scores else None
    racc = sum(rscores) / len(rscores) if rscores else None
    longs = [p for p in out if p["kind"] == "long"]
    complete = bool(ev) and not any(i in ev_ids for i in missing)
    if exact:
        met = complete and not missing and all(same) and all(p["tokens"] == rp[p["id"]]["tokens"] for p in longs)
    else:
        met = complete and sum(same) >= min(7, len(ev)) and acc == racc
    return {"rule": "every token" if exact else "seven of eight",
            "reference": ref["run_id"], "identical": sum(same), "of": len(ev), "first_div": divs, "accuracy": acc,
            "ref_accuracy": racc, "logit_maxdiff": max(ld.values()) if ld else None, "logit_maxdiff_per_prompt": ld,
            "long_first_div": {p["id"]: divs[p["id"]] for p in longs},
            # None when the reference holds no long prompt of this run: nothing was compared, which is not "identical"
            "long_identical": all(p["tokens"] == rp[p["id"]]["tokens"] for p in longs) if longs else None,
            "long_compared": len(longs), "not_in_reference": missing,
            "criterion_met": met}


def timeline_line(tl: dict, frames: dict) -> str:
    """The log line of the timeline summary. A run with no decode step (every output is one token) has no bytes per step."""
    b = tl.get("decode_bytes_per_step")
    return (f"[run] timeline: {'no decode step, so no' if b is None else format(b, '.0f')} bytes per decode step by the recorder, "
            f"{frames.get('bytes_per_step')} by the link counters")


def executed_prompts(out: list[dict], meta: dict | None = None) -> dict:
    """{prompt id: {"prompt" | "ids", "kind", "ignore_eos"}} for the prompts of a finished run: what the job gave the
    engine (`meta`, the job's prompts by id, whatever named them: --subset, a workload file, a prompt list). Without
    `meta`, the built-in prompt files, where a long prompt ignores EOS."""
    if meta is not None:
        return {p["id"]: meta[p["id"]] for p in out}
    rows = {json.loads(l)["id"]: json.loads(l) for l in (PROMPTS / "eval_set.jsonl").read_text().splitlines() if l.strip()}
    longs = {r["id"]: r for r in (json.loads(l) for l in (PROMPTS / "eval_long.jsonl").read_text().splitlines() if l.strip()) if "id" in r}
    return {p["id"]: dict(rows.get(p["id"]) or longs[p["id"]], kind=p["kind"], ignore_eos=p["kind"] == "long") for p in out}


def greedy_reference(model, ids: list[int], n: int, dev) -> list[int]:
    """n greedy tokens of a Transformers model: the highest of its own scores at every step (of equal scores the lowest
    token id, as in the engine), with nothing taken out of them and no stop. So an EOS token that wins is kept and decoding goes on, as the engine does with ignore_eos; a run
    that stopped at EOS has n up to that token. `generate` with min_new_tokens removes EOS from the scores."""
    import torch
    x, past, got = torch.tensor([ids], device=dev), None, []
    with torch.inference_mode():
        for _ in range(n):
            o = model(input_ids=x, past_key_values=past, use_cache=True)
            lg = o.logits[0, -1].float()
            got.append(int(torch.nonzero(lg == lg.max())[0, 0]))       # the engine's rule: of equal scores the lowest id
            past, x = o.past_key_values, torch.tensor([[got[-1]]], device=dev)
    return got


def transformers_check(L, out: list[dict], a, log, meta: dict | None = None) -> dict:
    """One rank reference against a transformers model on the same device, greedy, the prompts the run executed
    (`meta`: the job's prompts by id; without it, the built-in prompt files), same token counts."""
    import torch
    from transformers import AutoModelForCausalLM
    from .engine import chat_ids
    dev = L.slots[0].device
    tdir = os.path.expanduser(a.transformers_dir if a.transformers_dir else L.model_dir)
    from .gguf_source import load_tokenizer
    tok = load_tokenizer(os.path.expanduser(a.tokenizer_dir) if a.tokenizer_dir else tdir)
    model = AutoModelForCausalLM.from_pretrained(tdir, torch_dtype=torch.bfloat16).to(dev).eval()
    meta = executed_prompts(out, meta)
    rows = {k for k, q in meta.items() if q.get("kind", "eval") == "eval"}
    res = {}
    for p in out:
        r = meta[p["id"]]
        ids = [int(x) for x in r["ids"]] if "ids" in r else chat_ids(tok, [{"role": "user", "content": r["prompt"]}])
        ref = greedy_reference(model, ids, len(p["tokens"]), dev)
        res[p["id"]] = {"identical": ref == p["tokens"], "first_div": first_div(ref, p["tokens"])}
        log(f"[run] transformers {p['id']}: {'identical' if ref == p['tokens'] else 'differs at ' + str(res[p['id']]['first_div'])}")
    del model
    return {"identical": sum(v["identical"] for k, v in res.items() if k in rows), "of": sum(1 for k in res if k in rows), "per_prompt": res}


if __name__ == "__main__":
    sys.exit(main())
