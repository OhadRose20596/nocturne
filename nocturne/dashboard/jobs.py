"""Runs from the dashboard: the placements on disk, the runs in flight, a time estimate from past runs, start and stop.
A run is started through nocturne.dashboard.launch_run, which calls the operator (hybrid_run) unchanged."""
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import threading
from pathlib import Path

import yaml

from ..net.shipview import ship_progress
from .peers import PEERS_PATH, load_peers
from .runs import model_name
from .store import HOME, Store

ROOT = Path(__file__).resolve().parents[2]
SESSION = "dashboard"
SESSION_DIR = ROOT / "experiments" / SESSION
JOBS = HOME / "jobs"
NAME_OK = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
RUN_LINE = re.compile(r"\[run\] (\S+): (\d+) tokens")
FIRST = re.compile(r"\[hybrid\] request (?!warmup_)\S+")          # the first request that counts
DONE_LINE = re.compile(r"\[hybrid\] done (\S+) n_gen=(\d+)")       # a request ended; with several in flight the [run] lines come only after all of them
LOG_TIME = re.compile(r"^(\d\d):(\d\d):(\d\d) ")
machines = threading.Lock()         # held by a plan from start to end and by the start of a run: one of them at a time
MODULES = ("nocturne.engines.torch_tp.hybrid_run", "nocturne.dashboard.launch_run")
OPERATOR = re.compile(r"\S*[Pp]ython[\d.]*(\s+-[A-Za-z]+)*\s+-m\s+(" + "|".join(re.escape(m) for m in MODULES) + r")(\s|$)")
MAX_PROMPTS, MAX_TOKENS, MAX_PROMPT_CHARS = 32, 4096, 20000


class JobError(Exception):
    pass


def read_placement(path: Path) -> dict | None:
    try:
        text = path.read_text()
        y = yaml.safe_load(text)
        stages = [{"name": st.get("name"), "layers": st.get("layers"), "embed": bool(st.get("embed")),
                   "lm_head": bool(st.get("lm_head")),
                   "ranks": [{"host": r.get("host"), "device": r.get("device"), "port": r.get("port")} for r in st["ranks"]]}
                  for st in y["stages"]]
    except (OSError, yaml.YAMLError, KeyError, TypeError, AttributeError):
        return None
    sizes = [len(st["ranks"]) for st in stages]
    mode = ("single" if sum(sizes) == 1 else "PP" if all(n == 1 for n in sizes) else "TP" if len(sizes) == 1 else "hybrid")
    hosts = []
    for st in stages:
        for r in st["ranks"]:
            if r["host"] not in hosts:
                hosts.append(r["host"])
    first = text.lstrip().splitlines()[0] if text.strip() else ""
    rel = path.resolve().relative_to(ROOT) if path.resolve().is_relative_to(ROOT) else path
    return {"file": str(rel), "name": path.stem, "session": path.parent.parent.name, "model": model_name(y.get("model")),
            "model_key": y.get("model"), "coordinator": (y.get("coordinator") or {}).get("host") or stages[0]["ranks"][0]["host"],
            "hosts": hosts, "mode": mode, "stages": stages, "note": first.lstrip("# ").strip() if first.startswith("#") else "",
            "yaml": text, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "mtime": path.stat().st_mtime}


def placements() -> list[dict]:
    rows = [p for p in (read_placement(f) for f in (ROOT / "experiments").glob("*/placements/*.yaml")) if p]
    return sorted(rows, key=lambda p: p["mtime"], reverse=True)


def save_placement(name: str, text: str, peers_path: str = PEERS_PATH, known: set | None = None) -> dict:
    if not NAME_OK.fullmatch(name or ""):
        raise JobError("the name takes letters, digits, dot, underscore and dash only")
    try:
        y = yaml.safe_load(text)
        hosts = {r["host"] for st in y["stages"] for r in st["ranks"]}
        assert y["model"]
    except Exception as e:      # noqa: BLE001
        raise JobError(f"not a placement (it needs `model` and `stages` with `ranks`): {type(e).__name__}: {e}") from e
    unknown = sorted(hosts - (known if known is not None else set(load_peers(peers_path)["peers"])))
    if unknown:
        raise JobError(f"hosts not in peers.yaml{' and not at the tracker' if known is not None else ''}: {', '.join(unknown)}")
    d = SESSION_DIR / "placements"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.yaml"
    path.write_text(text if text.endswith("\n") else text + "\n")
    return read_placement(path)


def _seconds(etime: str) -> float:
    days, _, rest = etime.rpartition("-")
    parts = [int(x) for x in rest.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    return (int(days) if days else 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]


def _arg(cmd: str, flag: str, default=None):
    m = re.search(rf"{re.escape(flag)}[ =](\S+)", cmd)
    return m.group(1) if m else default


def is_operator(cmd: str) -> bool:
    """True for a python process that runs the operator module, not for a shell whose command line only quotes it."""
    return OPERATOR.match(cmd) is not None


def active_runs() -> list[dict]:
    """Operator processes alive on this machine, started here or from a terminal."""
    try:
        r = subprocess.run(["ps", "-axww", "-o", "pid=,etime=,command="], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return []
    out = []
    for line in r.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3 or not is_operator(parts[2]):
            continue
        cmd = parts[2]
        out.append({"pid": int(parts[0]), "elapsed_s": _seconds(parts[1]), "run_id": _arg(cmd, "--run-id"), "cmd": cmd,
                    "session_dir": _arg(cmd, "--session-dir", "experiments/session6_hybrid"), "placement": _arg(cmd, "--placement"),
                    "subset": int(_arg(cmd, "--subset", 8)), "long": int(_arg(cmd, "--long", 1)),
                    "prompts_file": _arg(cmd, "--prompts-file")})
    return out


def proc_cwd(pid: int) -> Path | None:
    """The working folder of a process of this machine (lsof). None when it cannot be read."""
    try:
        r = subprocess.run(["lsof", "-a", "-p", str(int(pid)), "-d", "cwd", "-Fn"], capture_output=True, text=True, timeout=5)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    name = next((line[1:] for line in r.stdout.splitlines() if line.startswith("n/")), None)
    return Path(name) if name else None


PHASES = tuple((re.compile(rx), name) for rx, name in (
    (r"\[run\] (run card|compute in the inference window|Compute on the critical|Frames checked|timeline|observation|vs |frames per)"
     r"|\[net\] (\d+ run files|every link was|router of|[cd][\d.]+\s)", "writing the record"),
    (r"\[hybrid\] (request|done) |\[run\] \S+: \d+ tokens|\[run\] warm-up", "generating"),
    (r"\[hybrid\] all \d+ ranks ready", "ranks ready"),
    (r"\[net\] all \d+ link ends are on their final path", "links on their final path"),
    (r"\[hybrid\] \S+ loaded", "loading the model"),
    (r"\[ship\] (need|progress)", "shipping weights"),
    (r"\[probe\]|\[net\] link ", "connecting the hosts"),
    (r"\[ship\] manifests", "hashing the weights"),
    (r"\[map\]|\[net\] (port mapping|listening)", "opening ports"),
    (r"\[plan\]|\[run\] --auto|\[registry\]", "planning")))


def phase_of(lines: list) -> str:
    """Where a run is, from its log: the phase of the newest line that names one. Pure."""
    for line in reversed(lines):
        for rx, name in PHASES:
            if rx.search(line):
                return name
    return "starting"


def _clock(line: str) -> int | None:
    m = LOG_TIME.match(line)
    return None if not m else int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def finished(lines: list) -> list:
    """[(request id, its tokens, the clock of its line or None)] of the counted requests that ended, each once, in the
    order they ended: the line the engine writes when a request ends, else the summary line of the operator. With
    several requests in flight the summary lines come only after all of them, so the first is the one to count.
    A warm-up request is left out. Pure."""
    seen: dict = {}
    for line in lines:
        m = DONE_LINE.search(line) or RUN_LINE.search(line)
        if m and m.group(1) not in seen and not m.group(1).startswith("warmup_"):
            seen[m.group(1)] = (int(m.group(2)), _clock(line))
    return [(rid, n, t) for rid, (n, t) in seen.items()]


def rate_of(lines: list) -> float | None:
    """Tokens per second so far, from the log of a run in flight: the counted tokens over the time from the first
    counted request to the newest finished one. None before a prompt of the set has ended. Pure."""
    t0 = next((t for t in (_clock(line) for line in lines if FIRST.search(line)) if t is not None), None)
    done = [(n, t) for _, n, t in finished(lines) if t is not None]
    if t0 is None or not done:
        return None
    span = (done[-1][1] - t0) % 86400   # a run that passes midnight
    tokens = sum(n for n, _ in done)
    return round(tokens / span, 3) if span > 0 and tokens else None


def live(store: Store | None = None, cwd_of=proc_cwd) -> list[dict]:
    """Every run in flight with its progress, read from the coordinator log the operator writes. The log is looked for
    in the folder the operator process runs in: a run started from another checkout is followed too."""
    out = []
    for a in active_runs():
        root = cwd_of(a["pid"]) if cwd_of else None
        run_dir = ((root if root and (root / a["session_dir"]).is_dir() else ROOT) / a["session_dir"] / "runs" / str(a["run_id"]))
        job = store.job(a["run_id"]) if store and a["run_id"] else None
        total = a["subset"] + a["long"]
        try:
            if a["prompts_file"]:
                total = len(json.loads(Path(a["prompts_file"]).read_text()))
            elif (run_dir / "job.json").exists():
                total = len(json.loads((run_dir / "job.json").read_text()).get("prompts") or []) or total
        except (OSError, ValueError):
            pass
        lines = []
        for f in (run_dir / "coordinator.log", Path(job["log"]) if job else None):
            if f and f.exists():
                lines = f.read_text(errors="replace").splitlines()
                if lines:
                    break
        done = finished(lines)
        out.append({**a, "session": Path(a["session_dir"]).name, "prompts_total": total, "prompts_done": len(done),
                    "tokens_done": sum(n for _, n, _ in done), "log": lines[-40:], "from_dashboard": bool(job),
                    "ship": ship_progress(lines), "phase": phase_of(lines), "tokens_per_s": rate_of(lines), "net": "--tracker" in a.get("cmd", ""),
                    "estimate": (job or {}).get("params", {}).get("estimate")})
    return out


def _median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def estimate(pl: dict, spec: dict, runs: list[dict]) -> dict:
    """Seconds a run of this placement and prompt list is expected to take, from completed runs. Pure.
    The basis is the closest history that exists: the same placement file, else the same model, mode and machines.
    The time to ship weights is left out (a warm slice cache ships nothing); the longest one seen is returned apart."""
    done = [r for r in runs if r["outcome"] == "completed" and r.get("ms_per_step")]
    tiers = [("the same placement file", lambda r: r.get("placement_sha") == pl["sha256"]),
             ("the same model, mode and machines", lambda r: r["model"] == pl["model"] and r["mode"] == pl["mode"]
              and sorted(r["hosts"]) == sorted(pl["hosts"]))]
    basis, hist = None, []
    for label, match in tiers:
        hist = [r for r in done if match(r)][:8]
        if hist:
            basis = label
            break
    custom = spec.get("mode") == "custom"
    if custom:
        n_prompts = len(spec.get("prompts") or [])
        tokens = n_prompts * int(spec.get("max_tokens") or 0)
    else:
        n_prompts = int(spec.get("subset") or 0) + int(spec.get("long") or 0)
        per_eval = [p["tokens"] for r in hist for p in r.get("prompts") or [] if p.get("kind") == "eval"]
        avg_eval = (sum(per_eval) / len(per_eval)) if per_eval else float(spec.get("tokens") or 0)
        tokens = int(spec.get("subset") or 0) * avg_eval + int(spec.get("long") or 0) * int(spec.get("fixed") or 0)
    steps = max(tokens - n_prompts, 0)
    if not hist:
        return {"seconds": None, "basis": None, "runs": 0, "steps": steps, "prompts": n_prompts, "upper_bound": custom}
    ms = [r["ms_per_step"] for r in hist]
    ship = [float(r.get("ship_s") or 0.0) for r in hist]
    over = _median([max(r["wall_s"] - r["gen_s"] - float(r.get("ship_s") or 0.0), 0.0) for r in hist
                    if r.get("wall_s") and r.get("gen_s") and r["wall_s"] > r["gen_s"]])
    if over is None:
        over = _median([r.get("load_s") for r in hist]) or 0.0
    first = _median([r.get("first_token_s") for r in hist]) or statistics.median(ms) / 1000.0

    def total(ms_step):
        return over + n_prompts * first + steps * ms_step / 1000.0

    return {"seconds": total(statistics.median(ms)), "low": total(min(ms)), "high": total(max(ms)), "basis": basis,
            "runs": len(hist), "run_ids": [r["id"] for r in hist], "steps": steps, "prompts": n_prompts, "upper_bound": custom,
            "parts": {"setup_s": over, "first_token_s": first, "ms_per_step": statistics.median(ms), "ship_s_max": max(ship)}}


def operator_python(peers: dict) -> str:
    for p in peers.get("peers", {}).values():
        if not p.get("ssh") and not p.get("agent") and p.get("python"):
            return os.path.expanduser(str(p["python"]))
    return sys.executable


def build(params: dict, peers_path: str = PEERS_PATH, now: float | None = None, view=None, registry: str | None = None) -> dict:
    """Validate a launch request and turn it into the command, the run id and the prompt list. Starts nothing.
    `placement`: a placement file. `plan`: a plan of the partition planner (planner.py); the run then plans by itself
    (hybrid_run --auto) from the same request and link numbers, and records its prediction.
    view (tracker mode): the hosts may be the tracker's, the registry is the tracker's, and a run with a host behind an
    agent is a net mode run (hybrid_run --tracker)."""
    plan = None
    if params.get("plan"):
        from . import planner
        plan = planner.read(str(params["plan"]))
        pl = plan["placement"]
        if not pl:
            raise JobError("the planner chose no placement; nothing to run")
        why = planner.moved(plan, view) if view is not None else None
        if why:
            raise JobError(why)
    else:
        pl = {p["file"]: p for p in placements()}.get(params.get("placement"))
        if not pl:
            raise JobError("unknown placement")
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now))
    run_id = params.get("run_id") or f"D_{pl['name']}_{stamp}"
    if not NAME_OK.fullmatch(run_id) or run_id in (".", ".."):
        raise JobError("the run id takes letters, digits, dot, underscore and dash only, at most 80")
    if (SESSION_DIR / "runs" / run_id).exists():
        raise JobError(f"run id {run_id} exists; run ids are never reused")
    peers = load_peers(peers_path)
    known = view.peers()["peers"] if view is not None else peers["peers"]
    # a run from a plan plans again over every candidate of the request, so each of them must resolve, not the winner alone
    hosts = list(dict.fromkeys(list(plan["request"]["hosts"]) + list(pl["hosts"]))) if plan else list(pl["hosts"])
    missing = [h for h in hosts if h not in known]
    if missing:
        raise JobError(f"hosts not in peers.yaml{' and not at the tracker' if view is not None else ''}: {', '.join(missing)}")
    behind = [h for h in hosts if known[h].get("agent")]
    if behind and view is None:
        raise JobError(f"{', '.join(behind)}: behind an agent. Start the dashboard with --tracker HOST:PORT to run with such a host")
    from . import planner
    source = ["--auto"] + planner.plan_args(plan["request"], plan["links"]) if plan else ["--placement", pl["file"]]
    argv = [operator_python(peers), "-m", "nocturne.dashboard.launch_run"] + source + [
        "--session-dir", f"experiments/{SESSION}", "--run-id", run_id, "--peers", peers_path] + planner.via_tracker(hosts, view, registry)
    if params.get("timeline", True):
        argv.append("--timeline")
    if not params.get("ship_weights", True):
        argv.append("--no-ship-weights")
    prompts = None
    if params.get("mode") == "custom":
        texts = [str(t).strip() for t in params.get("prompts") or [] if str(t).strip()]
        n = int(params.get("max_tokens") or 0)
        if not texts or len(texts) > MAX_PROMPTS:
            raise JobError(f"give 1 to {MAX_PROMPTS} prompts")
        if not 1 <= n <= MAX_TOKENS:
            raise JobError(f"tokens per prompt: 1 to {MAX_TOKENS}")
        if any(len(t) > MAX_PROMPT_CHARS for t in texts):
            raise JobError(f"a prompt is longer than {MAX_PROMPT_CHARS} characters")
        prompts = [{"id": f"user_{i + 1:02d}", "kind": "user", "prompt": t, "n": n, "ignore_eos": False} for i, t in enumerate(texts)]
        argv += ["--prompts-file", str(JOBS / f"{run_id}.prompts.json")]
    else:
        vals = {k: int(params.get(k, d)) for k, d in (("subset", 8), ("tokens", 32), ("long", 1), ("fixed", 256))}
        if not (0 <= vals["subset"] <= 64 and 0 <= vals["long"] <= 10 and 1 <= vals["tokens"] <= MAX_TOKENS
                and 1 <= vals["fixed"] <= MAX_TOKENS) or vals["subset"] + vals["long"] == 0:
            raise JobError("the prompt counts or token counts are out of range")
        for k, v in vals.items():
            argv += [f"--{k}", str(v)]
    return {"argv": argv, "run_id": run_id, "placement": pl, "prompts": prompts, "net": bool(behind)}


def launch(params: dict, store: Store, runs: list[dict], peers_path: str = PEERS_PATH, view=None, registry: str | None = None) -> dict:
    if not machines.acquire(blocking=False):
        raise JobError("a plan is being made: it probes the links and may time the machines this run would use. Start the run when the plan is there")
    try:
        return _launch(params, store, runs, peers_path, view, registry)
    finally:
        machines.release()


def _launch(params: dict, store: Store, runs: list[dict], peers_path: str, view=None, registry: str | None = None) -> dict:
    busy = active_runs()
    if busy:
        raise JobError(f"run {busy[0]['run_id']} is in flight (pid {busy[0]['pid']}); one run at a time, the ranks share ports")
    b = build(params, peers_path, **dict({"view": view} if view is not None else {}, **({"registry": registry} if registry else {})))
    if not Path(b["argv"][0]).exists():
        raise JobError(f"the engine python {b['argv'][0]} does not exist (peers.yaml, `python` of the operator peer)")
    JOBS.mkdir(parents=True, exist_ok=True)
    if b["prompts"] is not None:
        (JOBS / f"{b['run_id']}.prompts.json").write_text(json.dumps(b["prompts"], indent=1, ensure_ascii=False))
    log = JOBS / f"{b['run_id']}.log"
    with log.open("w") as f:
        proc = subprocess.Popen(b["argv"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True)
    est = estimate(b["placement"], params, runs)
    store.add_job(b["run_id"], SESSION, b["placement"]["file"], proc.pid,
                  {**{k: params.get(k) for k in ("mode", "subset", "tokens", "long", "fixed", "max_tokens", "timeline", "ship_weights")},
                   "prompts": len(b["prompts"] or []), "estimate": est}, str(log))
    return {"run_id": b["run_id"], "session": SESSION, "pid": proc.pid, "estimate": est, "net": b["net"]}


def stop(run_id: str) -> dict:
    """Interrupt the operator of a run. It stops its ranks and its coordinator on the way out."""
    for a in active_runs():
        if a["run_id"] == run_id:
            os.kill(a["pid"], signal.SIGINT)
            return {"run_id": run_id, "pid": a["pid"], "signal": "SIGINT"}
    raise JobError(f"run {run_id} is not in flight")
