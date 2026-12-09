"""Start the dashboard on the operator machine.
Usage: .venv/bin/python -m nocturne.dashboard [--port 8095] [--host 127.0.0.1] [--peers ~/.nocturne/peers.yaml] [--probe-interval 60] [--restart]"""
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
from .server import CODE, App, serve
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
    ap.add_argument("--no-enroll", action="store_true", help="no background enroll: a host with stale records is enrolled only on its button, "
                    "and the links are not probed again every 30 minutes (docs/DASHBOARD.md)")
    a = ap.parse_args(argv)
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
    app = App(Store(a.state), a.peers, a.probe_interval, placement_v1=a.placement_v1, registry=a.registry, background_enroll=not a.no_enroll)
    srv.RequestHandlerClass.app = app
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))       # a --restart from another copy: leave through atexit
    print(f"[dashboard] {url}", flush=True)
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
