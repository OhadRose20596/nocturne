"""Start the dashboard on the operator machine.
Usage: .venv/bin/python -m nocturne.dashboard [--port 8095] [--host 127.0.0.1] [--peers ~/.nocturne/peers.yaml] [--probe-interval 60] [--restart]
         [--tracker HOST:PORT]   tracker mode: the hosts and the registry of that tracker, orders with this machine's operator key (ADR-011)"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request

from ..engines.torch_tp.transport import is_wildcard
from .peers import PEERS_PATH
from .server import CODE, App, differences, serve, settings_of
from .store import Store


def running(url: str) -> dict | None:
    """What holds the address: None when it is not a dashboard, else its /api/version ({} from a copy too old to have one)."""
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            if b"<title>Nocturne console</title>" not in r.read(2000):
                return None
    except (OSError, ValueError):
        return None
    try:
        with urllib.request.urlopen(url + "api/version", timeout=3) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return {}


def holder(port: int) -> int | None:
    """Pid of the process that listens on a TCP port of this machine."""
    try:
        out = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"], capture_output=True, text=True, timeout=10).stdout.split()
        return int(out[0]) if out else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def replace(host: str, port: int, pid: int):
    """Stop the copy that holds the port and take it. Returns (server, url), or None if the port stays busy."""
    os.kill(pid, signal.SIGTERM)
    for _ in range(40):
        time.sleep(0.25)
        try:
            return serve(None, host, port)
        except OSError:
            continue
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nocturne.dashboard")
    ap.add_argument("--host", "--bind", dest="host", default="127.0.0.1", help="address to listen on; never 0.0.0.0 (no authentication, ADR-009)")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--peers", default=PEERS_PATH)
    ap.add_argument("--probe-interval", type=float, default=60.0, help="seconds between reachability probes of the peers; 0 turns them off")
    ap.add_argument("--state", default=None, help="SQLite file (default ~/.nocturne/dashboard/state.sqlite)")
    ap.add_argument("--restart", action="store_true", help="when a dashboard already holds the port, stop it and take its place")
    ap.add_argument("--placement-v1", action="store_true", help="the New run page uses automatic placement v1 (memory only, expected "
                    "times from past runs) in place of the partition planner (docs/PLANNER.md)")
    ap.add_argument("--registry", default=None, help="the registry file the page reads and enrolls into (default ~/.nocturne/registry.sqlite)")
    ap.add_argument("--no-enroll", action="store_true", help="no background job: a host with no inventory is joined only on its button, "
                    "and the links are not probed again every 30 minutes (docs/DASHBOARD.md)")
    ap.add_argument("--tracker", default=None, help="HOST:PORT of a tracker: the page lists its hosts beside peers.yaml, reads its registry, and sends "
                    "joins, benchmarks, plans and runs through it. The operator key is read from ~/.nocturne/operator_keys.json by this address; "
                    "without one the page is read only. The tracker has no sign in: security is deferred by ADR-009")
    ap.add_argument("--publish", choices=("off", "live", "pages"), default="pages", help="with --tracker and the operator key: what guests see on the "
                    "tracker's read only page. live: the line of the run in flight every 2 s. pages (default): also the run card and the timeline of a "
                    "run when it ends; they hold its prompts and answers, and anyone who reaches the tracker's port reads them (ADR-009). off: nothing")
    a = ap.parse_args(argv)
    tracker = None
    if a.tracker:
        from ..net.client import parse
        try:
            tracker = parse(a.tracker)
        except ValueError as e:
            ap.error(f"--tracker: {e}")
    if is_wildcard(a.host):             # every spelling of all addresses: 0.0.0.0, 0, 0x0, ::, empty
        ap.error("choose one address on purpose; this page starts processes and has no authentication (ADR-009)")
    try:
        srv, url = serve(None, a.host, a.port)
    except OSError as e:
        url = f"http://{a.host}:{a.port}/"
        info = running(url)
        if info is None:
            print(f"[dashboard] cannot listen on {a.host}:{a.port} ({e.strerror}). Another program holds the port; "
                  f"choose one with --port.", flush=True)
            return 1
        current = info.get("code") == CODE
        if current and not a.restart:
            other = differences(info.get("settings"), settings_of(f"{tracker[0]}:{tracker[1]}" if tracker else None, a.publish))
            if other:
                print(f"[dashboard] a dashboard already runs at {url} with other settings, and they stay in force: {'; '.join(other)}. "
                      "Nothing was changed. Replace it: add --restart to this command.", flush=True)
                return 1
            print(f"[dashboard] already running: open {url}", flush=True)
            return 0
        pid = info.get("pid") or holder(a.port)
        if not a.restart or not pid:
            print(f"[dashboard] an older copy of the dashboard holds {a.host}:{a.port}" + (f" (pid {pid})" if pid else "") +
                  ". It was started before the code changed, so parts of the page fail. Replace it: add --restart to this command.", flush=True)
            return 1
        got = replace(a.host, a.port, pid)
        if not got:
            print(f"[dashboard] pid {pid} did not release port {a.port}", flush=True)
            return 1
        srv, url = got
        print(f"[dashboard] stopped the {'running' if current else 'older'} copy (pid {pid})", flush=True)
    try:
        app = App(Store(a.state), a.peers, a.probe_interval, placement_v1=a.placement_v1, registry=a.registry, background_enroll=not a.no_enroll,
                  tracker=tracker, publish=a.publish)
    except RuntimeError as e:           # --registry names a file that cannot be the copy of this tracker's registry
        print(f"[dashboard] {e}", flush=True)
        return 1
    srv.RequestHandlerClass.app = app
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))       # a --restart from another copy: leave through atexit
    print(f"[dashboard] {url}", flush=True)
    if app.view is not None:
        st = app.view.status()
        print("[dashboard] tracker mode: " + ("the tracker does not answer now; the page shows it" if not st["ok"] else
                                              "read only, " + str(st["why_read_only"]) if st["read_only"] else
                                              "this machine may give orders through the tracker (the operator key, ADR-011; security deferred by ADR-009)")
              + f". Its registry is read through {st['registry']}", flush=True)
        if app.pusher.mode != "off" and not st["read_only"]:
            print("[dashboard] guest view: the tracker's page shows the run in flight" + (" and, when a run ends, its run card and its timeline (the prompts "
                  "and the answers of the run; anyone who reaches the tracker's port reads them). --publish live or off narrows this"
                  if app.pusher.mode == "pages" else " (--publish live: no page of a finished run)"), flush=True)
        app.pusher.start()
    if a.host not in ("127.0.0.1", "localhost"):
        print(f"[dashboard] listening on {a.host}: anyone on that network can start runs and edit peers.yaml. "
              "Security is deferred by ADR-009, not forgotten.", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        app.listener.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
