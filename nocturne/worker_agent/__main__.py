"""Start the worker agent of this host: it announces to the tracker and runs its orders. Outbound connections only.
Usage: python -m nocturne.worker_agent --tracker HOST:PORT [--name NAME] [--engine-python PATH] [--no-map]   |   --retarget HOST:PORT   |   --cleanup"""
import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

from ..net.client import Tracker, TrackerError, parse
from ..net.portmap import PortMapper
from .agent import ROOT, Agent, config_tracker, read_config, write_config


def agent_pid(folder: Path) -> int | None:
    """The pid of the agent the join started, when that process is alive."""
    try:
        pid = int((folder / "agent.pid").read_text().strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def retarget(root: Path, addr: str, wait_s: float, log) -> int:
    """Write the new tracker address into the config. The running agent reads the config before every poll and every
    try, so it moves by itself; nothing is stopped and nothing is installed. 0: moved, or no agent runs. 1: not seen."""
    host, port = parse(addr)
    cfgp, logp = root / "agent" / "config.json", root / "agent" / "agent.log"
    was = read_config(cfgp).get("tracker")
    at = logp.stat().st_size if logp.exists() else 0
    write_config(cfgp, tracker=f"{host}:{port}")
    log(f"[agent] retarget: the tracker of this host is now {host}:{port} in {cfgp} (it was {was or 'not written there'})")
    pid = agent_pid(root / "agent")
    if pid is None:
        log("[agent] retarget: no agent of a join runs here; an agent started without --tracker uses the new address")
        return 0
    mark, end = f"the tracker is now http://{'[' + host + ']' if ':' in host else host}:{port} ", time.time() + wait_s
    while True:
        with open(logp, errors="replace") as f:
            f.seek(at)
            if mark in f.read():
                print(f"the agent (pid {pid}) moved to {host}:{port}; it keeps trying there until the tracker answers", flush=True)
                return 0
        if time.time() >= end:
            break
        time.sleep(0.5)
    print(f"the agent (pid {pid}) did not report the move in {wait_s:.0f} s; it moves after its run or its order ends: see {logp}", flush=True)
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tracker", default=None, help="HOST:PORT of the tracker (default: the address in the agent's config, which every "
                    "start with --tracker and every --retarget writes)")
    ap.add_argument("--retarget", default=None, metavar="HOST:PORT", help="point the agent of this host at another tracker, without a new "
                    "join: the address is written into the config and the running agent follows it; then exit")
    ap.add_argument("--wait-s", type=float, default=120.0, help="with --retarget: how long to wait for the running agent to report the move")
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
    if a.retarget:
        try:
            return retarget(root, a.retarget, a.wait_s, log)
        except ValueError as e:
            ap.error(str(e))
    cfgp = root / "agent" / "config.json"
    if a.tracker:               # the last word wins: a start with --tracker is one, --retarget is the other
        tracker = parse(a.tracker)
        write_config(cfgp, tracker=f"{tracker[0]}:{tracker[1]}")
    else:
        tracker = config_tracker(cfgp)
        if tracker is None:
            ap.error(f"--tracker HOST:PORT is needed ({cfgp} names none)")
    agent = Agent(tracker, a.name, a.engine_python, root, log, map_ports=not a.no_map)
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
