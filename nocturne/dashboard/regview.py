"""The registry for the page (docs/PLANNER.md section 13, docs/DASHBOARD.md): the state of every worker's records, a
join or a benchmark started from the page, and two background jobs. A host that is online and has no inventory is
joined, one host at a time: its inventory, the memory that is free, its links, no benchmark. Every 30 minutes the links
of the online pairs are probed again. Neither starts while a run is active or another job runs. A benchmark (the fixed
test) starts only on its button. The jobs are `python -m nocturne.registry enroll` and `bench` in the engine Python: the
link probe opens port 50078 on a host's own address for one connection, without authentication (ADR-009)."""
import os
import subprocess
import threading
import time
from pathlib import Path

from ..registry import freshness
from ..registry.__main__ import badge, state_rows
from ..registry.store import DEFAULT_PATH, Registry
from . import jobs
from .peers import PEERS_PATH, load_peers
from .runs import no_writer_address
from .store import HOME

ROOT = Path(__file__).resolve().parents[2]
LOG = HOME / "enroll.log"
RETRY_S = 6 * 3600.0            # a host whose enroll was tried is not tried again before this
LINKS_EVERY_S = 30 * 60.0


def state(peers_path: str = PEERS_PATH, path: str | None = None, now: float | None = None, view=None) -> dict:
    """{"exists", "path", "hosts": {name: row with its badge}} for the peers of peers.yaml. view (tracker mode): the
    registry is the tracker's, read through the page's copy of it, and the names are peers.yaml and the tracker's hosts."""
    if view is not None:
        rows = state_rows(view.reg, sorted(view.peers()["peers"]), now)
        return {"exists": True, "path": view.registry, "source": "the tracker's registry", "pulled": getattr(view.reg, "age_text", lambda: None)(),
                "error": getattr(view.reg, "last_error", None), "hosts": {r["host"]: dict(r, badge=badge(r)) for r in no_writer_address(rows)}}
    path = os.path.expanduser(path or DEFAULT_PATH)
    names = sorted(load_peers(peers_path)["peers"])
    if not os.path.exists(path):
        return {"exists": False, "path": path, "hosts": {}}
    rows = no_writer_address(state_rows(Registry(path), names, now))
    return {"exists": True, "path": path, "hosts": {r["host"]: dict(r, badge=badge(r)) for r in rows}}


def plan_badge(summary: dict) -> dict | None:
    """The badge of a plan on the New run page, from the sources the planner recorded. None for a plan from files."""
    src = (summary or {}).get("sources") or {}
    hosts = src.get("hosts") or {}
    if not hosts:
        return None
    est = [h for h, s in hosts.items() if s["source"] == "estimated"]
    low = [h for h in est if "low confidence" in str(hosts[h].get("confidence"))]
    stale = [h for h, s in hosts.items() if s.get("stale")] + [k for k, s in (src.get("links") or {}).items() if s.get("stale")]
    ages = [s["age_s"] for s in hosts.values() if s["source"] == "registry" and s.get("age_s") is not None]
    if est:
        return {"cls": "bad" if low else "warn", "text": "estimated, low confidence" if low else "estimated",
                "why": f"no profile of this model shape on {', '.join(est)}; the benchmark of a host measures it (Workers page)"}
    if all(s["source"] == "registry" for s in hosts.values()):
        return {"cls": "warn" if stale else "good", "text": "from registry, " + (freshness.age_text(max(ages)) if ages else "age unknown"),
                "why": ("stale: " + ", ".join(sorted(set(stale)))) if stale else "the oldest profile the plan read"}
    kinds = sorted({s["source"] for s in hosts.values()})
    return {"cls": "good", "text": "measured now" if kinds == ["fresh"] else "from " + " and ".join(kinds), "why": ""}


def next_job(online: list, states: dict, tried: dict, links_at: float, now: float, run_active: bool, busy: bool) -> tuple | None:
    """What the background does next: ("enroll", host), ("links", None) or None. Pure. An enroll is the cold join of a
    host the registry holds no inventory of. Stale or owed benchmark records start nothing: a benchmark is the operator's.
    online: the hosts that answer now. states: {host: row of state_rows}. tried: {host: when its join was last started}."""
    if run_active or busy:
        return None
    for h in sorted(online):
        r = states.get(h)
        new = r is None or r["state"] == "missing" or r.get("inventory_age_s") is None
        if new and now - tried.get(h, 0.0) > RETRY_S:
            return "enroll", h
    if len(online) >= 2 and now - links_at > LINKS_EVERY_S:
        return "links", None
    return None


class Enroller:
    """One join or benchmark at a time, as a child process of the dashboard, with its log."""

    def __init__(self, peers_path: str = PEERS_PATH, registry: str | None = None, background: bool = True, popen=subprocess.Popen,
                 active_runs=jobs.active_runs, log_path: Path | None = None, view=None):
        self.view = view                # tracker mode: a join or a benchmark goes through the tracker, into its registry
        registry, background = (view.registry, False) if view is not None else (registry, background)      # nothing starts by itself in tracker mode
        self.peers_path, self.registry, self.background, self.log = peers_path, registry, background, Path(log_path or LOG)
        self.popen, self.active_runs = popen, active_runs
        self.proc, self.what, self.since, self.last = None, None, None, None
        self.tried, self.links_at = {}, time.time()         # the first link refresh comes 30 minutes after the page starts
        self.lock = threading.Lock()

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _reap(self) -> None:
        if self.proc is not None and self.proc.poll() is not None:
            self.last = dict(self.what, rc=self.proc.returncode, s=time.time() - self.since, ended=time.time())
            self.proc = None

    def start(self, host: str | None = None, links: bool = False, why: str = "asked on the page", bench: bool = False, budget_s: float = 0.0) -> dict:
        """Join one host (no benchmark), or with bench run its fixed test (the whole catalog unless budget_s), or refresh
        the links. JobError when it must not start now."""
        with self.lock:
            self._reap()
            if self.running():
                raise jobs.JobError(f"an enroll is running ({self.what['text']}); one at a time")
            busy = self.active_runs()
            if busy:
                raise jobs.JobError(f"run {busy[0]['run_id']} is in flight; an enroll times the machines that run is measuring. Enroll when it has ended")
            peers = load_peers(self.peers_path)
            known = self.view.peers()["peers"] if self.view is not None else peers["peers"]
            if not links and host not in known:
                raise jobs.JobError("no such peer")
            via = []
            if self.view is not None and not links:
                if known[host].get("agent") and not self.view.can_order():
                    raise jobs.JobError(f"{host} is behind an agent, and this page is read only: " + str(self.view.status()["why_read_only"]))
                if known[host].get("agent") or self.view.can_order():      # an ssh host too: its links to the agent hosts go through the tracker
                    via = ["--tracker", self.view.text]
            argv = [jobs.operator_python(peers), "-u", "-m", "nocturne.registry"] + (["--registry", self.registry] if self.registry else []) \
                + (["bench", "--peers", self.peers_path, host, "--budget-s", str(budget_s)] + via if bench and not links else
                   ["enroll", "--peers", self.peers_path] + (["--refresh-links"] if links else [host] + via))
            self.log.parent.mkdir(parents=True, exist_ok=True)
            with self.log.open("w") as f:
                self.proc = self.popen(argv, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            self.what = {"host": host, "links": links, "bench": bool(bench and not links), "why": why,
                         "text": "the links of the online pairs" if links else f"the benchmark of host {host}" if bench else f"host {host}"}
            self.since = time.time()
            if links:
                self.links_at = self.since
            else:
                self.tried[host] = self.since
            return self.status()

    def stop(self) -> dict:
        with self.lock:
            if self.running():
                self.proc.terminate()
            return self.status()

    def status(self) -> dict:
        self._reap()
        tail = self.log.read_text(errors="replace").splitlines()[-8:] if self.log.exists() and (self.running() or self.last) else []
        return {"running": self.running(), "what": self.what if self.running() else None, "since": self.since if self.running() else None,
                "last": self.last, "log": tail, "background": self.background}

    def tick(self, probes: list, now: float | None = None) -> tuple | None:
        """After a round of reachability probes: start the next background job, if one is due. Never raises."""
        if not self.background:
            return None
        try:
            st = state(self.peers_path, self.registry, now)
            if not st["exists"]:            # a machine that never enrolled a host has no background enroll
                return None
            online = [p["peer"] for p in probes if p.get("ok")]
            job = next_job(online, st["hosts"], self.tried, self.links_at, now or time.time(), bool(self.active_runs()), self.running())
            if job:
                self.start(job[1], links=job[0] == "links", why="background: " + ("a host with no inventory" if job[0] == "enroll" else "every 30 minutes"))
            return job
        except Exception as e:      # noqa: BLE001 - the background never breaks the probe loop
            print(f"[dashboard] background enroll: {type(e).__name__}: {e}", flush=True)
            return None
