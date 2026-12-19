"""The partition planner for the page (docs/PLANNER.md): one call of `plan --auto` in the engine python, its table, and
the request a run needs to plan the same way. The page asks on a button, not on every change: every call probes the
links between the machines, and the first call on a machine runs a compute benchmark of about a minute."""
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

from . import jobs
from .autoplace import CONTEXTS, local_models, machines
from .jobs import ROOT, JobError, operator_python
from .peers import PEERS_PATH, load_peers
from .runs import model_name

K_MAX = 4
KEEP = 30                       # plan folders kept under the jobs folder; older ones are removed
PLAN_ID = re.compile(r"^[0-9a-f]{12}$")
MODE = {"single": "single", "PP": "PP", "interleaved": "PP", "TP": "TP", "hybrid": "hybrid"}


def plans_dir() -> Path:
    return jobs.JOBS / "plans"


def request(req: dict, peers_path: str = PEERS_PATH, latest: dict | None = None, data: dict | None = None) -> dict:
    """Validate what the page sent. The operator machine has the prompt: it is the requester and always one of the hosts."""
    model = next((m for m in local_models() if m["path"] == req.get("model")), None)
    if not model:
        raise JobError("choose a model from the list of this machine")
    try:
        ctx, k = int(req.get("max_seq_len") or 4096), int(1 if req.get("k") is None else req["k"])
    except (TypeError, ValueError) as e:
        raise JobError("the context length and K are whole numbers") from e
    if ctx not in CONTEXTS or not 1 <= k <= K_MAX:
        raise JobError(f"context length: one of {list(CONTEXTS)}; requests in flight (K): 1 to {K_MAX}")
    known = {m["name"]: m for m in machines(peers_path, latest, data)}
    op = next((m for m in known.values() if m["operator"]), None)
    if not op:
        raise JobError("peers.yaml has no operator entry (a peer with ssh: null and no agent: true); it holds the model and the prompt")
    asked = {str(m.get("name")): m for m in req.get("machines") or [] if isinstance(m, dict)}
    hosts = [op["name"]] + [n for n in asked if n in known and n != op["name"]]
    budgets = {}
    for n in hosts:
        try:
            gb = float(asked.get(n, {}).get("budget_gb") or known[n]["budget_gb"])
        except (TypeError, ValueError) as e:
            raise JobError(f"budget of {n}: a number of GB") from e
        if not 0.5 <= gb <= 512:
            raise JobError(f"budget of {n}: 0.5 to 512 GB")
        budgets[n] = gb
    return {"model": model["path"], "hosts": hosts, "requester": op["name"], "budgets": budgets, "k": k, "max_seq_len": ctx,
            "allow_extra_hosts": bool(req.get("allow_extra_hosts"))}


def plan_args(v: dict, links: str | None = None) -> list:
    """The planner options of `plan --auto` and of `hybrid_run --auto` for one validated request."""
    out = ["--hosts", ",".join(v["hosts"]), "--model", v["model"], "--k", str(v["k"]), "--requester", v["requester"],
           "--budget", ",".join(f"{h}={gb}" for h, gb in v["budgets"].items()), "--max-seq-len", str(v["max_seq_len"])]
    if v["allow_extra_hosts"]:
        out.append("--allow-extra-hosts")
    if links:
        out += ["--links", links]
    return out


def run_plan(argv: list, timeout: float = 900.0) -> tuple:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, cwd=ROOT, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return 124, f"the planner gave no answer in {timeout:.0f} s"
    return r.returncode, (r.stdout + r.stderr).strip()


def stages_of(placement: dict) -> list:
    return [{"name": s["name"], "layers": s["layers"], "embed": bool(s.get("embed")), "lm_head": bool(s.get("lm_head")),
             "ranks": [{"host": r["host"], "device": r["device"], "heads": None} for r in s["ranks"]]} for s in placement["stages"]]


def prune(keep: int = KEEP) -> None:
    d = plans_dir()
    old = sorted((p for p in d.iterdir() if p.is_dir() and PLAN_ID.fullmatch(p.name)), key=lambda p: p.stat().st_mtime) if d.is_dir() else []
    for p in old[:-keep] if keep else old:
        shutil.rmtree(p, ignore_errors=True)


def read(plan_id: str) -> dict:
    """A plan this dashboard made: its request, its table and its chosen placement. JobError when it is gone."""
    d = plans_dir() / plan_id
    if not PLAN_ID.fullmatch(plan_id or "") or not (d / "plan_table.json").exists() or not (d / "request.json").exists():
        raise JobError("this plan is gone; press Plan again")
    v, j = json.loads((d / "request.json").read_text()), json.loads((d / "plan_table.json").read_text())
    rows = j["rows"]
    i = next((n for n, r in enumerate(rows) if r["chosen"]), None)
    for r in rows:
        r["stages"] = stages_of(r["placement"]) if r.get("placement") else None
    placement = None
    if i is not None and (d / "placement_auto.yaml").exists():
        text = (d / "placement_auto.yaml").read_text()
        c = rows[i]
        stem = re.sub(r"[^A-Za-z0-9._-]", "-", model_name(v["model"]))[:30].strip("-.")
        placement = {"file": str(d / "placement_auto.yaml"), "yaml": text, "sha256": hashlib.sha256(text.encode()).hexdigest(),
                     "name": f"auto_{stem}_{c['form']}_{c['n_hosts']}m_k{c['k']}", "model": model_name(v["model"]),
                     "mode": MODE.get(c["form"], c["form"]), "hosts": c["hosts"]}
    from .regview import plan_badge
    from .runs import no_writer_address
    j = dict(j, summary=no_writer_address(j["summary"]), profile=no_writer_address(j["profile"]))      # the page never gets the address the tracker saw a writer at
    try:
        homes = json.loads((d / "homes.json").read_text())["groups"]
    except (OSError, ValueError, KeyError, TypeError):
        homes = None                    # a plan with no tracker, or from before the homes were kept
    return {"plan": plan_id, "dir": str(d), "request": v, "summary": j["summary"], "profile": j["profile"], "rows": rows, "chosen": i, "homes": homes,
            "badge": plan_badge(j["summary"]), "source_lines": j["summary"].get("source_lines") or [],
            "placement": placement, "links": str(d / "links.json")}


def via_tracker(hosts: list, view, registry: str | None = None) -> list:
    """What a plan or a run of these hosts adds in tracker mode: the registry is the tracker's (the page's copy of
    it), and the tracker itself when a host is behind an agent. JobError when such a host needs an order the page may not give.
    With no tracker: the registry file the page was started with (--registry), so the page, the plan and the run read one file."""
    if view is None:
        return ["--registry", registry] if registry else []
    known = view.peers()["peers"]
    behind = [h for h in hosts if (known.get(h) or {}).get("agent")]
    if behind and not view.can_order():
        raise JobError(f"{', '.join(behind)}: behind an agent, and this page is read only: {view.status()['why_read_only']}")
    return ["--registry", view.registry] + (["--tracker", view.text] if behind else [])


def home_groups(hosts: list, view) -> list | None:
    """Which of these hosts share a network now, as the tracker sees them: a sorted list of groups of host names, a host
    of no known home alone. No address. None when the view cannot say."""
    homes = getattr(view, "homes", None)
    if homes is None:
        return None
    of = homes(view.peers())
    by: dict = {}
    for h in hosts:
        by.setdefault(of.get(h) if of.get(h) is not None else ("alone", h), []).append(h)
    return sorted(sorted(g) for g in by.values())


def moved(plan: dict, view) -> str | None:
    """Why a saved plan cannot start a run: its hosts are not grouped in networks as they were when it was made, so the
    link numbers it keeps were measured on another path (a LAN that is no longer there, or one that is new). None: as it was."""
    was = plan.get("homes")
    now = home_groups(list(plan["request"]["hosts"]), view) if was is not None else None
    if was is None or now is None or [list(g) for g in was] == now:
        return None
    text = lambda gs: "; ".join(" and ".join(g) + (" together" if len(g) > 1 else " alone") for g in gs)        # noqa: E731
    return f"the hosts of this plan changed networks since it was made (then: {text(was)}; now: {text(now)}), and its link numbers are of the paths of then. Press Plan again"


def registry_note(sent: dict, got: dict) -> str:
    """What the plan says about the tracker's registry: what went to the tracker, what it did not take, and which hosts
    the copy does not hold whole. Pure."""
    note = "the tracker's registry" + "".join(f"; {h}: {x['profiles']} profiles sent to the tracker" for h, x in sent["hosts"].items() if x["profiles"])
    left = got.get("not_sent") or sent.get("not_sent") or []
    if left:
        note += f"; {len(left)} record(s) of this machine were not taken by the tracker and are sent again at the next read ({left[0]['what']}: {left[0]['why']})"
    if got.get("cut"):
        note += f"; the copy does not hold the whole history of {', '.join(got['cut'])} (the tracker gave only its newest rows)"
    if got.get("reset"):
        note += "; the tracker holds another registry than before, and the copy was read again from it"
    return note


def decide(req: dict, peers_path: str = PEERS_PATH, latest: dict | None = None, run=run_plan, view=None, registry: str | None = None) -> dict:
    """Ask the partition planner for one model on the ticked machines. Returns the table, the choice and a plan id; a
    run started with that id plans again from the same request, the cached compute profiles and the same link numbers.
    view (tracker mode): the copy of the tracker's registry is refreshed first, the records of the operator's own hosts
    go to the tracker, and the plan reads that one registry."""
    v = request(req, peers_path, latest, view.peers() if view is not None else None)
    extra = via_tracker(v["hosts"], view, registry)
    if not jobs.machines.acquire(blocking=False):       # the same lock as the start of a run: neither starts while the other holds it
        raise JobError("another plan is being made, or a run is starting; the link probe uses one port")
    try:
        note = None
        busy = jobs.active_runs()
        if busy:
            raise JobError(f"run {busy[0]['run_id']} is in flight; a plan probes the links and may time the machines that run is measuring. Plan when it has ended")
        if view is not None:
            sent = view.upload_own(hosts=v["hosts"])            # the records of the hosts of this plan, not of every ssh host of peers.yaml
            got = view.refresh()
            if got.get("error"):
                raise JobError(f"the tracker's registry could not be read ({got['error']}); the plan would rest on the copy of {view.reg.age_text()}. Plan when the tracker answers")
            note = registry_note(sent, got)
        out = _decide(v, peers_path, run, extra)
        if note and isinstance(out, dict):
            out["registry_note"] = note
        groups = home_groups(v["hosts"], view) if view is not None and isinstance(out, dict) and out.get("dir") else None
        if groups is not None:          # kept with the plan: a run from it starts only while the hosts are grouped the same way
            (Path(out["dir"]) / "homes.json").write_text(json.dumps({"groups": groups}) + "\n")
            out["homes"] = groups
        return out
    finally:
        jobs.machines.release()


def _decide(v: dict, peers_path: str, run, extra=()) -> dict:
    plan_id = hashlib.sha256((json.dumps(v, sort_keys=True) + str(time.time_ns())).encode()).hexdigest()[:12]
    d = plans_dir() / plan_id
    d.mkdir(parents=True, exist_ok=True)
    argv = [operator_python(load_peers(peers_path)), "-m", "nocturne.engines.torch_tp", "plan", "--auto", "--peers", peers_path,
            "--out", str(d)] + plan_args(v) + list(extra)
    rc, text = run(argv)
    if not (d / "plan_table.json").exists():
        shutil.rmtree(d, ignore_errors=True)
        raise JobError("the planner did not finish: " + (text[-500:] or f"rc {rc}"))
    j = json.loads((d / "plan_table.json").read_text())
    (d / "request.json").write_text(json.dumps(v, indent=1) + "\n")
    (d / "links.json").write_text(json.dumps({"links": j["profile"].get("links") or {},
                                              "source": f"the link probe of plan {plan_id} of the dashboard"}, indent=1) + "\n")
    prune()
    return read(plan_id)
