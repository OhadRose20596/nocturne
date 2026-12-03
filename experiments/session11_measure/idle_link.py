"""Idle link test with plain sockets: one TCP connection, nothing sent for --idle seconds, then one side sends first. One JSON line.
Usage: idle_link.py serve --addr ADDR --port P --idle S --first serve|connect [--keep none|tcp|app] ; idle_link.py connect (same options)"""
import argparse
import json
import socket
import sys
import threading
import time


def tcp_keepalive(sock: socket.socket, idle_s: int, intvl_s: int, cnt: int) -> None:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    idle_opt = getattr(socket, "TCP_KEEPIDLE", None) or getattr(socket, "TCP_KEEPALIVE", 0x10)     # 0x10: macOS
    sock.setsockopt(socket.IPPROTO_TCP, idle_opt, idle_s)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, intvl_s)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, cnt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("role", choices=("serve", "connect"))
    ap.add_argument("--addr", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--idle", type=float, required=True)
    ap.add_argument("--first", choices=("serve", "connect"), required=True)
    ap.add_argument("--keep", choices=("none", "tcp", "app"), default="none")
    ap.add_argument("--interval", type=int, default=30)
    a = ap.parse_args()
    if a.addr.startswith("0.0.0.0"):
        raise SystemExit("refusing 0.0.0.0")
    out = {"role": a.role, "addr": a.addr, "port": a.port, "idle_s": a.idle, "first": a.first, "keep": a.keep, "hb_sent": 0, "hb_recv": 0}
    if a.role == "serve":
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((a.addr, a.port))
        srv.listen(1)
        srv.settimeout(120)
        sock, _ = srv.accept()
        srv.close()
    else:
        sock = socket.create_connection((a.addr, a.port), timeout=60)
    if a.keep == "tcp":
        tcp_keepalive(sock, a.interval, 10, 6)
    lock, stop = threading.Lock(), threading.Event()
    buf = bytearray()

    def say(line: bytes) -> None:
        with lock:
            sock.sendall(line + b"\n")

    def hear(timeout_s: float) -> bytes:
        end = time.monotonic() + timeout_s
        while True:
            while b"\n" not in buf:
                sock.settimeout(max(0.1, end - time.monotonic()))
                got = sock.recv(4096)
                if not got:
                    raise ConnectionError("end of stream")
                buf.extend(got)
            line, _, rest = bytes(buf).partition(b"\n")
            buf[:] = rest
            if line == b"k":
                out["hb_recv"] += 1
                continue
            return line

    def beat() -> None:
        while not stop.wait(a.interval):
            try:
                say(b"k")
                out["hb_sent"] += 1
            except OSError as e:
                out["hb_error"] = f"{type(e).__name__}: {e}"
                return

    try:
        if a.role == "connect":
            say(b"HELLO")
        hear(30)
        if a.role == "serve":
            say(b"HELLO")
        if a.keep == "app":
            threading.Thread(target=beat, daemon=True).start()
        t0 = time.monotonic()
        if a.role == a.first:
            if a.keep == "app":                      # the reader must drain the peer's beats while this side waits
                while time.monotonic() - t0 < a.idle:
                    try:
                        hear(min(5.0, a.idle - (time.monotonic() - t0) + 0.1))
                    except (socket.timeout, TimeoutError):
                        pass
            else:
                time.sleep(a.idle)
            say(b"PING")
            got = hear(30)
            out["result"] = "ok" if got == b"PONG" else f"unexpected {got!r}"
        else:
            got = hear(a.idle + 60)
            say(b"PONG")
            out["result"] = "ok" if got == b"PING" else f"unexpected {got!r}"
        out["waited_s"] = round(time.monotonic() - t0, 1)
    except (OSError, ConnectionError) as e:
        out["result"] = f"{type(e).__name__}: {e}"
    stop.set()
    print(json.dumps(out), flush=True)
    return 0 if out.get("result") == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
