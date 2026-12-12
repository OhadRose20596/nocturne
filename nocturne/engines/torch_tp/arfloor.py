"""The floor of the all-reduces of one token, with no model and no device (session 14, B7). docs/MEASUREMENT.md section 22.
Usage: python -m nocturne.engines.torch_tp.arfloor --peer HOST --hidden 3584 --count 57 --repeats 50 [--port 50077] [--out FILE]
       python -m nocturne.engines.torch_tp.arfloor --serve --bind ADDR [--port 50077]        (the far side, started first)
One exchange is what two ranks of a TP group do in an all-reduce: each sends one hidden state in bf16 (one frame of our
transport), then each reads the other's. `count` exchanges back to back are the all-reduces of one token with zero
compute between them: 57 in a recorded decode step of the 7B model in a group of two (28 layers). The result is
read per exchange; a floor per token is that times the exchanges counted in the run it is compared with. The time of
`count` exchanges is taken `repeats` times, after 5 warm-up rounds, at both ends: this side and the far side each
time their own sends and reads. Both ends make their payload before the first round, so no timed round holds it.
Then torch.distributed on the gloo backend (CPU tensors, the same two addresses, a port in the run range) as an
outside reference. It is not the same work: an all_reduce of gloo also adds the tensors and runs its own algorithm.
So it says what another transport costs for the whole collective, not what part of our exchange could be saved. If
the installed torch has no gloo, that half is skipped and the result says so.
Nothing is installed. With --peer 127.0.0.1 the far side is started here, on loopback.
Security: the far side listens on the address given with --bind and accepts any peer; never 0.0.0.0. In the gloo half
the store of torch listens on a socket this tool binds to the same address (--gloo-port; never 0.0.0.0, checked before
the socket is opened), and the two gloo ranks open their own data ports on one named interface (GLOO_SOCKET_IFNAME:
loopback picks its own, a remote pair needs --gloo-ifname or the gloo half is skipped). --no-gloo leaves that half
out. Nothing checks who connects: deferred by ADR-009, not forgotten."""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

from . import transport

WARMUP = 5
COUNT = 57          # the all-reduces of one decode step of the 7B model in a group of two, counted in a recorded run (B4_7b_tp2_tl_r1)
PORT, GLOO_PORT = 50077, 50078
LOOPBACK = ("127.0.0.1", "localhost")
GLOO_DTYPES = ("bfloat16", "float16", "int16", "float32")       # tried in this order; the first three are the bytes of one bf16 hidden state


def frame(hidden: int) -> bytes:
    return os.urandom(2 * hidden)


def exchange(link: transport.Link, payload: bytes, hidden: int, count: int) -> None:
    """`count` all-reduces of two ranks with no compute: send mine, read the peer's."""
    for _ in range(count):
        link.send(transport.KIND_ALLREDUCE, payload, "bfloat16", (1, hidden), decode=True)
        kind, got, _, _, _, _ = link.recv()
        if kind != transport.KIND_ALLREDUCE or len(got) != len(payload):
            raise RuntimeError(f"expected an all-reduce frame of {len(payload)} bytes, got kind {kind} with {len(got)} bytes")


def stats(ns: list, count: int) -> dict:
    """Pure. ns: the time of `count` exchanges, once per repeat."""
    xs = sorted(ns)
    q = lambda p: xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
    return {"repeats": len(xs), "count": count, "median_ms": statistics.median(xs) / 1e6, "p10_ms": q(0.1) / 1e6, "p90_ms": q(0.9) / 1e6,
            "min_ms": xs[0] / 1e6, "max_ms": xs[-1] / 1e6, "per_exchange_us": statistics.median(xs) / count / 1e3}


def serve(bind: str, port: int, python: str = sys.executable) -> int:
    """The far side: one client, then exit. Every round starts with a PLAN frame from the client."""
    srv = transport.listen(bind, port)
    print("ARFLOOR_READY", flush=True)
    sock, _ = srv.accept()
    srv.close()
    link = transport.Link(sock)
    ns, made = [], {}
    while True:
        kind, payload, _, _, _, _ = link.recv()
        if kind == transport.KIND_SHUTDOWN:
            break
        plan = json.loads(bytes(payload).decode())
        if plan["do"] == "round":
            mine = made.get(plan["hidden"]) or made.setdefault(plan["hidden"], frame(plan["hidden"]))      # made in the first warm-up round, never in a timed one
            t0 = time.perf_counter_ns()
            exchange(link, mine, plan["hidden"], plan["count"])
            ns.append(time.perf_counter_ns() - t0)
        elif plan["do"] == "stats":          # what this side timed, without its warm-up rounds
            link.send(transport.KIND_PLAN, json.dumps(stats(ns[WARMUP:], plan["count"])).encode())
            ns = []
        elif plan["do"] == "gloo":           # rank 0 of the gloo group: it holds the store, on this side's address
            child = subprocess.Popen([python, "-m", "nocturne.engines.torch_tp.arfloor", "--gloo-rank", "0", "--gloo-addr", bind,
                                      "--gloo-port", str(plan["port"]), "--hidden", str(plan["hidden"]), "--count", str(plan["count"]),
                                      "--repeats", str(plan["repeats"]), "--gloo-dtype", plan["dtype"]] +
                                     (["--gloo-ifname", plan["ifname"]] if plan.get("ifname") else []),
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            child.stdout.readline()         # GLOO_STORE_READY: the store listens (or the child ended and the line is empty)
            link.send(transport.KIND_READY)
            try:
                out, err = child.communicate(timeout=plan.get("timeout_s", 180))
            except subprocess.TimeoutExpired:
                child.kill()
                out, err = "", "the gloo child on the far side did not end in time"
            link.send(transport.KIND_PLAN, json.dumps({"ok": child.returncode == 0, "err": err[-400:]}).encode())
    link.close()
    return 0


def ours(link: transport.Link, hidden: int, count: int, repeats: int) -> dict:
    payload, ns = frame(hidden), []
    for i in range(WARMUP + repeats):
        link.send(transport.KIND_PLAN, json.dumps({"do": "round", "hidden": hidden, "count": count}).encode())
        t0 = time.perf_counter_ns()
        exchange(link, payload, hidden, count)
        if i >= WARMUP:
            ns.append(time.perf_counter_ns() - t0)
    link.send(transport.KIND_PLAN, json.dumps({"do": "stats", "count": count}).encode())
    _, far, _, _, _, _ = link.recv()
    return dict(stats(ns, count), frame_bytes=transport.frame_bytes(len(payload), 2), sndbuf=link.sndbuf, rcvbuf=link.rcvbuf,
                far=json.loads(bytes(far).decode()))


def gloo_dtype() -> tuple:
    """(dtype name, None) of the first dtype of GLOO_DTYPES that a gloo all_reduce accepts in this torch, found in a
    group of one process; (None, reason) when torch has no gloo or none works."""
    try:
        import torch
        import torch.distributed as dist
    except ImportError as e:
        return None, f"torch is not installed here ({e})"
    if not (dist.is_available() and getattr(dist, "is_gloo_available", lambda: False)()):
        return None, f"torch {torch.__version__} was built without the gloo backend"
    code = ("import sys, socket, datetime, torch, torch.distributed as d\n"
            "s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); s.bind(('127.0.0.1', %d)); s.listen(4)\n"
            "st = d.TCPStore('127.0.0.1', %d, 1, True, timeout=datetime.timedelta(seconds=30), wait_for_workers=False, master_listen_fd=s.detach())\n"
            "d.init_process_group('gloo', store=st, rank=0, world_size=1)\n"
            "for n in sys.argv[1:]:\n"
            "    try:\n        d.all_reduce(torch.zeros(1, 8, dtype=getattr(torch, n))); print('OK ' + n); break\n"
            "    except Exception as e:\n        print('NO ' + n + ' ' + type(e).__name__)\n")
    env = dict(os.environ, GLOO_SOCKET_IFNAME=loop_ifname())
    r = subprocess.run([sys.executable, "-c", code % (GLOO_PORT, GLOO_PORT), *GLOO_DTYPES], capture_output=True, text=True, timeout=120, env=env)
    ok = [l[3:] for l in r.stdout.splitlines() if l.startswith("OK ")]
    return (ok[0], None) if ok else (None, "no dtype of " + ", ".join(GLOO_DTYPES) + " passed a gloo all_reduce: " + (r.stdout + r.stderr)[-300:])


def loop_ifname() -> str:
    return "lo0" if sys.platform == "darwin" else "lo"


def gloo_guard(addr: str | None, ifname: str | None) -> None:
    """Pure. Refuse a gloo rank whose store address is missing or is every interface, or whose data interface is not
    named: both are chosen on purpose (CLAUDE.md rule 7). Raises before any socket is opened."""
    if not addr or transport.is_wildcard(addr):
        raise ValueError("refusing a gloo store on 0.0.0.0 or on no address: choose the address of the network on purpose (CLAUDE.md rule 7)")
    if not ifname:
        raise ValueError("refusing a gloo rank with no interface name: gloo would pick the interface of its data ports itself (--gloo-ifname)")


def gloo_child(rank: int, addr: str, port: int, hidden: int, count: int, repeats: int, dtype: str, ifname: str | None) -> int:
    """One rank of the gloo pair. Rank 0 holds the store at addr:port. Rank 1 times and prints GLOO_JSON."""
    gloo_guard(addr, ifname)                # before torch is loaded and before any socket is opened
    import datetime
    import socket
    import torch
    import torch.distributed as dist
    os.environ["GLOO_SOCKET_IFNAME"] = ifname
    wait = datetime.timedelta(seconds=90)
    if rank == 0:                           # the store listens on a socket bound here, to this address only: torch alone would take every interface
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((addr, port))
        srv.listen(8)
        store = dist.TCPStore(addr, port, 2, True, timeout=wait, wait_for_workers=False, master_listen_fd=srv.detach())
        print("GLOO_STORE_READY", flush=True)
    else:
        store = dist.TCPStore(addr, port, 2, False, timeout=wait)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=wait)
    t, ns = torch.zeros(1, hidden, dtype=getattr(torch, dtype)), []        # float32 keeps the element count: twice the bytes
    for i in range(WARMUP + repeats):
        t0 = time.perf_counter_ns()
        for _ in range(count):
            dist.all_reduce(t)
        if i >= WARMUP:
            ns.append(time.perf_counter_ns() - t0)
    dist.destroy_process_group()
    if rank == 1:
        print("GLOO_JSON " + json.dumps(dict(stats(ns, count), dtype=dtype, tensor_bytes=t.numel() * t.element_size(), torch=torch.__version__)), flush=True)
    return 0


def gloo(link: transport.Link, peer: str, port: int, hidden: int, count: int, repeats: int, ifname: str | None) -> dict:
    if not ifname:
        return {"skipped": "no --gloo-ifname: the interface of the gloo data ports is chosen on purpose, on both sides"}
    dtype, why = gloo_dtype()
    if dtype is None:
        return {"skipped": why}
    link.send(transport.KIND_PLAN, json.dumps({"do": "gloo", "port": port, "hidden": hidden, "count": count, "repeats": repeats, "dtype": dtype,
                                              "ifname": ifname}).encode())
    kind, _, _, _, _, _ = link.recv()
    if kind != transport.KIND_READY:
        return {"skipped": "the far side did not start its gloo rank"}
    cmd = [sys.executable, "-m", "nocturne.engines.torch_tp.arfloor", "--gloo-rank", "1", "--gloo-addr", peer, "--gloo-port", str(port),
           "--hidden", str(hidden), "--count", str(count), "--repeats", str(repeats), "--gloo-dtype", dtype] + (["--gloo-ifname", ifname] if ifname else [])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        out, err = r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        out, err = "", "the gloo rank on this side did not end in time"
    _, far, _, _, _, _ = link.recv()
    far = json.loads(bytes(far).decode())
    line = [l for l in out.splitlines() if l.startswith("GLOO_JSON ")]
    if not line or not far["ok"]:
        return {"skipped": "the gloo pair failed: " + (err[-300:] or far["err"])}
    res = json.loads(line[0][10:])
    if dtype != "bfloat16":
        res["note"] = f"gloo has no all_reduce for bfloat16 in this torch: {dtype} was used ({res['tensor_bytes']} bytes per tensor)"
    return res


def table(res: dict) -> str:
    rows = [("our transport, this side", res["ours"]), ("our transport, far side", res["ours"]["far"])] + \
           ([("torch.distributed, gloo", res["gloo"])] if "skipped" not in res["gloo"] else [])
    out = [f"{res['count']} exchanges of one hidden state of {res['hidden']} (bf16, {res['ours']['frame_bytes']} bytes per frame), {res['repeats']} repeats, peer {res['peer_kind']}",
           "", "| transport | median ms | p10 ms | p90 ms | min ms | per exchange µs |", "|---|---|---|---|---|---|"]
    for name, r in rows:
        out.append(f"| {name} | {r['median_ms']:.3f} | {r['p10_ms']:.3f} | {r['p90_ms']:.3f} | {r['min_ms']:.3f} | {r['per_exchange_us']:.1f} |")
    if "skipped" in res["gloo"]:
        out += ["", "gloo half skipped: " + res["gloo"]["skipped"]]
    elif res["gloo"].get("note"):
        out += ["", res["gloo"]["note"]]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--peer", default=None, help="address of the far side; 127.0.0.1 starts the far side here")
    ap.add_argument("--serve", action="store_true", help="be the far side")
    ap.add_argument("--bind", default="127.0.0.1", help="with --serve: the address to listen on (never 0.0.0.0)")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--hidden", type=int, default=3584)
    ap.add_argument("--count", type=int, default=COUNT, help="exchanges per round: 57 is one decode step of the 7B model in a group of two")
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--no-gloo", action="store_true", help="our transport only")
    ap.add_argument("--gloo-port", type=int, default=GLOO_PORT)
    ap.add_argument("--gloo-ifname", default=None, help="the network interface gloo uses on both sides (GLOO_SOCKET_IFNAME); loopback picks its own, "
                                                        "a remote pair with none skips the gloo half")
    ap.add_argument("--out", default=None, help="write the result as JSON")
    ap.add_argument("--gloo-rank", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--gloo-addr", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--gloo-dtype", default="bfloat16", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.gloo_rank is not None:
        return gloo_child(a.gloo_rank, a.gloo_addr, a.gloo_port, a.hidden, a.count, a.repeats, a.gloo_dtype, a.gloo_ifname)
    if a.serve:
        return serve(a.bind, a.port)
    if not a.peer:
        ap.error("give --peer HOST, or --serve on the far side")
    child = None
    local = a.peer in LOOPBACK
    if local:
        child = subprocess.Popen([sys.executable, "-m", "nocturne.engines.torch_tp.arfloor", "--serve", "--bind", "127.0.0.1", "--port", str(a.port)],
                                 stdout=subprocess.PIPE, text=True)
        while True:
            line = child.stdout.readline()
            if not line or line.startswith("ARFLOOR_READY"):
                break
    try:
        link = transport.Link(transport.connect("127.0.0.1" if local else a.peer, a.port, timeout_s=30.0))
        res = {"hidden": a.hidden, "count": a.count, "repeats": a.repeats, "peer_kind": "loopback" if local else "remote", "port": a.port,
               "ours": ours(link, a.hidden, a.count, a.repeats)}
        res["gloo"] = {"skipped": "--no-gloo"} if a.no_gloo else gloo(link, "127.0.0.1" if local else a.peer, a.gloo_port, a.hidden, a.count, a.repeats,
                                                                   a.gloo_ifname or (loop_ifname() if local else None))
        link.send(transport.KIND_SHUTDOWN)
        link.close()
    finally:
        if child is not None:
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                child.kill()
    print(table(res))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
