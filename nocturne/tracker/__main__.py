"""Start the tracker: the one process with a public port (HTTP API, pages and the relay on the same port).
Usage: .venv/bin/python -m nocturne.tracker --bind ADDR --port P [--public HOST:PORT] [--poll-s 25] [--gone-s 90] [--relay-cap-gib 64]"""
import argparse
import asyncio
import json
import os
import socket
import sys
import time

import uvicorn

from ..net.relay import Front, Relay
from ..registry.store import DEFAULT_PATH, Registry
from .app import GONE_S, POLL_S, State, build_app


def is_wildcard(bind: str) -> bool:
    return str(bind).strip() in ("", "0.0.0.0", "::", "0", "*")


async def serve(a, log=print) -> None:
    relay = Relay(cap_bytes=int(a.relay_cap_gib * (1 << 30)), pair_s=a.pair_s, log=log)
    inner = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    inner.bind(("127.0.0.1", 0))                    # the HTTP server itself listens on loopback only; the front passes HTTP to it
    front = Front(relay, inner.getsockname(), log=log)
    catalog = json.loads(open(os.path.expanduser(a.catalog)).read()) if a.catalog else []
    st = State(Registry(a.registry), relay, front, a.poll_s, a.gone_s, a.blob_dir, catalog, own_addrs={a.bind}, public=a.public, log=log)
    app = build_app(st)
    # an agent's order poll is a request held open: at SIGTERM the server waits 1 s for such requests, then ends them
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False, lifespan="off", timeout_graceful_shutdown=1))
    binds = [a.bind] + ([] if a.bind.startswith("127.") else ["127.0.0.1"])     # the operator on this host always reaches it on loopback
    for b in binds:
        await front.start(b, a.port)
    log(f"[tracker] listening on {', '.join(f'{b}:{a.port}' for b in binds)}: HTTP API, pages and the relay on one port. "
        f"No sign in; security is deferred by ADR-009. Registry {st.reg.path}; relay cap {a.relay_cap_gib:g} GiB per job; "
        f"agents poll every {a.poll_s:g} s, gone after {a.gone_s:g} s")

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
    ap.add_argument("--poll-s", type=float, default=POLL_S, help="how long an agent's order poll is held; it is also its heartbeat")
    ap.add_argument("--gone-s", type=float, default=GONE_S, help="a host silent for this long is shown as gone")
    ap.add_argument("--relay-cap-gib", type=float, default=64.0, help="bytes one job may send through the relay before its links are closed")
    ap.add_argument("--pair-s", type=float, default=600.0, help="how long one half of a relayed link waits for the other")
    ap.add_argument("--registry", default=DEFAULT_PATH)
    ap.add_argument("--blob-dir", default="~/.nocturne/tracker/blobs", help="where collected run files wait for the operator")
    ap.add_argument("--catalog", default=None, help="a JSON list of fixed test items every agent is asked for at connect: "
                    '[{"shape_key", "mode", "shape"}] (part 1 of session 14 fills it)')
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
