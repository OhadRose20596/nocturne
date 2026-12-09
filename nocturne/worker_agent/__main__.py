"""Start the worker agent of this host: it announces to the tracker and runs its orders. Outbound connections only.
Usage: python -m nocturne.worker_agent --tracker HOST:PORT [--name NAME] [--engine-python PATH] [--no-map]   |   --cleanup"""
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from ..net.client import Tracker, TrackerError, parse
from ..net.portmap import PortMapper
from .agent import ROOT, Agent, read_config


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tracker", default=None, help="HOST:PORT of the tracker")
    ap.add_argument("--name", default=None, help="the name this host is listed under (default: its hostname)")
    ap.add_argument("--engine-python", default=None, help="the Python that has torch (default: the one that runs the agent)")
    ap.add_argument("--root", default=str(ROOT), help="where the agent keeps its files (default ~/.nocturne)")
    ap.add_argument("--no-map", action="store_true", help="never ask this host's router for a port mapping (a run then reaches it by "
                    "reverse dial or through the relay)")
    ap.add_argument("--cleanup", action="store_true", help="remove the port mappings an earlier agent left behind, then exit")
    a = ap.parse_args(argv)
    root = Path(os.path.expanduser(a.root))
    (root / "agent").mkdir(parents=True, exist_ok=True)
    logf = open(root / "agent" / "agent.log", "a")

    def log(*x):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(v) for v in x)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    if a.cleanup:
        cfg = read_config(root / "agent" / "config.json")
        left = PortMapper(str(root / "agent" / "mappings.json"), manual=cfg.get("mapped"), log=log).cleanup_stale()
        log(f"[agent] cleanup: {len(left)} port mappings were left behind" + ("" if left else "; nothing to remove"))
        try:        # give the name back, so that a later join of this machine may take it again with a new key
            me = json.loads((root / "agent" / "worker.json").read_text())
            if a.tracker and me.get("name"):
                r = Tracker(*parse(a.tracker), timeout=10.0, key=me["key"]).leave(me["name"])
                log(f"[agent] cleanup: the name {me['name']} " + ("was released at the tracker" if r.get("released") else "was not held at the tracker"))
        except (OSError, ValueError, KeyError, TrackerError) as e:
            log(f"[agent] cleanup: the name was not released at the tracker ({type(e).__name__}: {e}); its operator can release it")
        return 0
    if not a.tracker:
        ap.error("--tracker HOST:PORT is needed")
    agent = Agent(parse(a.tracker), a.name, a.engine_python, root, log, map_ports=not a.no_map)
    agent.mapper.cleanup_stale()                # what a crash left at the router
    def on_signal(*_):          # also ends a poll that is held open
        agent.stopping.set()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    log(f"[agent] {agent.name}: outbound only, tracker {agent.tracker.base}, engine Python {agent.python}, files in {root / 'agent'}")
    try:
        agent.serve()
    finally:
        agent.stop()
        log("[agent] stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
