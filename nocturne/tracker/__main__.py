"""Start the tracker: the one process with a public port (HTTP API, pages and the relay on the same port).
Usage: .venv/bin/python -m nocturne.tracker --bind ADDR --port P [--public HOST:PORT] [--operator-key FILE] [--poll-s 25] [--gone-s 90] [--relay-cap-gib 64]"""
import argparse
import asyncio
import ipaddress
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time

import uvicorn

from ..net.relay import Front, Relay
from ..registry.store import DEFAULT_PATH, Registry
from .app import GONE_S, POLL_S, State, build_app
from .pages import torch_pin


def is_wildcard(bind: str) -> bool:
    """True for every spelling of "all addresses": the text is resolved as a number and each result is looked at."""
    b = str(bind).strip()
    if b in ("", "*"):
        return True
    try:
        infos = socket.getaddrinfo(b, None, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST)
    except (socket.gaierror, UnicodeError, ValueError):
        return True                         # not a numeric address: the address must be chosen on purpose, as a number
    return any(ipaddress.ip_address(i[4][0].split("%")[0]).is_unspecified for i in infos)


def coordinator_torch(a) -> str:
    """The torch version guests install: --torch, or what --engine-python imports. Empty: the join script installs nothing."""
    if getattr(a, "torch", None):
        return torch_pin(a.torch)
    py = getattr(a, "engine_python", None)
    if not py:
        return ""
    r = subprocess.run([os.path.expanduser(py), "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise ValueError(f"--engine-python {py}: torch does not import there: {(r.stderr or '').strip().splitlines()[-1:] or ''}")
    return torch_pin(r.stdout.strip())


def operator_key(path: str | None) -> str | None:
    """The operator key of --operator-key FILE (ADR-011): 64 hex digits in a file only its user can read. A missing file
    is made with a random key. None: no file was named, and only the tracker host itself is the operator."""
    if not path:
        return None
    f = os.path.expanduser(path)
    if not os.path.exists(f):
        os.makedirs(os.path.dirname(f) or ".", exist_ok=True)
        fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as out:
            out.write(secrets.token_hex(32) + "\n")
    key = open(f).read().strip()
    if re.fullmatch(r"[0-9a-f]{64}", key) is None:
        raise ValueError(f"--operator-key {path}: the file must hold 64 hex digits")
    os.chmod(f, 0o600)
    return key


async def serve(a, log=print, ready=None) -> None:
    relay = Relay(cap_bytes=int(a.relay_cap_gib * (1 << 30)), pair_s=a.pair_s, log=log)
    inner = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    inner.bind(("127.0.0.1", 0))                    # the HTTP server itself listens on loopback only; the front passes HTTP to it
    front = Front(relay, inner.getsockname(), log=log)
    catalog = json.loads(open(os.path.expanduser(a.catalog)).read()) if a.catalog else []
    st = State(Registry(a.registry), relay, front, a.poll_s, a.gone_s, a.blob_dir, catalog, own_addrs={a.bind}, public=a.public, log=log,
               torch=coordinator_torch(a), keys_path=os.path.expanduser(a.registry) + ".workers.json", bench_at_join=a.bench_at_join,
               operator_key=operator_key(getattr(a, "operator_key", None)),
               pages_dir=getattr(a, "pages_dir", None) or "~/.nocturne/tracker/pages", pages_cap=int(float(getattr(a, "pages_cap_gib", 1.0)) * (1 << 30)))
    if ready is not None:
        ready(st)
    app = build_app(st)
    # an agent's order poll is a request held open: at SIGTERM the server waits 1 s for such requests, then ends them
    # proxy_headers off: the front passes bytes as they came, so a Forwarded or X-Forwarded-For header is the caller's own text
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False, lifespan="off", timeout_graceful_shutdown=1,
                                           proxy_headers=False, server_header=False))
    binds = [a.bind] + ([] if a.bind.startswith("127.") else ["127.0.0.1"])     # the operator on this host always reaches it on loopback
    for b in binds:
        await front.start(b, a.port)
    log(f"[tracker] listening on {', '.join(f'{b}:{a.port}' for b in binds)}: HTTP API, pages and the relay on one port. "
        f"No sign in; security is deferred by ADR-009. Registry {st.reg.path}; relay cap {a.relay_cap_gib:g} GiB per job; "
        f"agents poll every {a.poll_s:g} s, gone after {a.gone_s:g} s")
    if st.operator_key:
        log(f"[tracker] an operator key is on ({a.operator_key}): a request that carries it is treated as this host's own, so a run can be "
            f"operated from another machine (ADR-011). The key travels in clear text; security is deferred by ADR-009")
    log(f"[tracker] guests install torch {st.torch}, the coordinator's version" if st.torch else
        "[tracker] no --torch and no --engine-python: the join script refuses to install; a guest cannot join")

    async def sweeper():
        while True:
            await asyncio.sleep(5.0)
            st.sweep()

    task = asyncio.ensure_future(sweeper())
    try:
        await server.serve(sockets=[inner])
    finally:
        task.cancel()
        front.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bind", required=True, help="the address chosen on purpose: the LAN address the router forwards to, or 127.0.0.1 (never 0.0.0.0)")
    ap.add_argument("--port", type=int, default=50080)
    ap.add_argument("--public", default=None, help="HOST:PORT guests reach the tracker at (the router's outside address and the forwarded port); "
                    "used in the join line. Default: the address of each request")
    ap.add_argument("--operator-key", default=None, metavar="FILE", help="let the operator of a run sit on another machine (ADR-011): a "
                    "request that carries the key of FILE (64 hex digits, made when the file is missing) is treated as this host's own. "
                    "Default: off, only this host gives orders. The key travels in clear text (ADR-009)")
    ap.add_argument("--poll-s", type=float, default=POLL_S, help="how long an agent's order poll is held; it is also its heartbeat")
    ap.add_argument("--gone-s", type=float, default=GONE_S, help="a host silent for this long is shown as gone")
    ap.add_argument("--relay-cap-gib", type=float, default=64.0, help="bytes one job may send through the relay before its links are closed")
    ap.add_argument("--pair-s", type=float, default=600.0, help="how long one half of a relayed link waits for the other")
    ap.add_argument("--registry", default=DEFAULT_PATH)
    ap.add_argument("--blob-dir", default="~/.nocturne/tracker/blobs", help="where collected run files wait for the operator")
    ap.add_argument("--pages-dir", default="~/.nocturne/tracker/pages", help="where the run pages the operator pushes are kept for the read only "
                    "page (docs/INTERNET.md section 14); they hold the model, the placement, the host names and the times of the runs, and anyone who reaches the port reads them")
    ap.add_argument("--pages-cap-gib", type=float, default=1.0, help="the size the pushed run pages may take; past it the runs pushed first are removed")
    ap.add_argument("--torch", default=None, help="the coordinator's torch version, for example 2.14.1; the join script installs exactly it")
    ap.add_argument("--engine-python", default=None, help="the engine Python of this host; its torch version is what guests install "
                    "(instead of --torch)")
    ap.add_argument("--catalog", default=None, help="a JSON list of fixed test items, beside the shapes of the registry: "
                    '[{"shape_key", "mode", "shape"}]. An agent is asked for them at connect only with --bench-at-join')
    ap.add_argument("--bench-at-join", action="store_true", help="ask an agent for the fixed test (the device summary and the profiles it "
                    "lacks) when it announces. Off by default: a join is cold, and benchmarks run on the operator's word "
                    "(python -m nocturne.registry bench HOST --tracker HOST:PORT)")
    a = ap.parse_args(argv)
    if is_wildcard(a.bind):
        ap.error("refusing to bind every address: give the address on purpose (CLAUDE.md rule 7)")

    def log(*x):
        print(time.strftime("%H:%M:%S"), *x, flush=True)

    try:
        asyncio.run(serve(a, log))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
