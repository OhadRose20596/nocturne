"""Link profile of the partition planner (session 12, P3): round trip and MB/s between every two hosts, both directions.
Usage: python -m nocturne.engines.torch_tp.linkprofile listen --bind <address> --port 50078     (on the far host)
       python -m nocturne.engines.torch_tp.linkprofile probe --host <address> --port 50078 [--mib 2]
The operator (measure, below) starts a listener on one host of a pair and the probe on the other, one pair at a time.
The probe is the engine's own link probe (probe.py): 16 round trips of a small frame, then `mib` MiB out and back.
Measured before every plan and never cached: a link changes from one hour to the next.
The listener binds the address it is given (the `bind` of peers.yaml), never 0.0.0.0, takes one connection and ends;
with no connection in 60 s it ends as well, so no process stays behind. The port accepts any peer: security is
deferred by ADR-009."""
import argparse
import json
import subprocess
import sys
import time

MARK = "LINK_JSON "
PORT = 50078                # a run port (50070 to 50078): a firewall that allows the run allows the probe (registry/enroll.py LINK_PORT)
MIB = 2
ACCEPT_S = 60.0


def listen_main(bind: str, port: int, accept_s: float = ACCEPT_S) -> int:
    from . import probe, transport
    srv = transport.listen(bind, port)
    srv.settimeout(accept_s)
    try:
        conn, _ = srv.accept()
    except TimeoutError:
        print(f"[linkprofile] no connection in {accept_s:.0f} s; ending", flush=True)
        return 1
    finally:
        srv.close()
    link = transport.Link(conn)
    try:
        probe.serve(link, [], {}, idle_s=accept_s)
    finally:
        link.close()
    return 0


def probe_main(host: str, port: int, mib: int = MIB) -> dict:
    from . import probe, transport
    link = transport.Link(transport.connect(host, port, timeout_s=30.0))
    try:
        res = probe.active(link, mib, timeout_s=60.0)
        link.send(transport.KIND_PROBE, aux0=probe.OP_DONE)
    finally:
        link.close()
    return res


def directed(a: str, b: str, res: dict) -> dict:
    """{(a, b): {"rtt_ms", "mb_per_s"}, (b, a): ...} of one probe from a to b. The round trip is the median."""
    rtt = res["rtt_median_ns"] / 1e6
    return {(a, b): {"rtt_ms": rtt, "rtt_min_ms": res["rtt_min_ns"] / 1e6, "mb_per_s": res["out"]["mb_per_s"]},
            (b, a): {"rtt_ms": rtt, "rtt_min_ms": res["rtt_min_ns"] / 1e6, "mb_per_s": res["back"]["mb_per_s"]}}


def measure_pair(a: str, b: str, peers: dict, port: int = PORT, mib: int = MIB, log=print, start_s: float = 60.0) -> dict:
    """Operator side: the listener on b, the probe on a."""
    import threading
    from .operate import shell_argv, shell_path
    from .transport import is_wildcard
    pa, pb = peers["peers"][a], peers["peers"][b]
    addr = pb.get("bind")
    if is_wildcard(addr):
        raise ValueError(f"host {b} needs a bind address in peers.yaml that is not 0.0.0.0")
    mod = "-u -m nocturne.engines.torch_tp.linkprofile"
    lst = subprocess.Popen(shell_argv(pb, f"{shell_path(pb.get('python') or 'python3')} {mod} listen --bind {addr} --port {port}"),
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    watch = threading.Timer(start_s, lst.kill)        # a listener that prints nothing would block readline for ever
    watch.daemon = True
    watch.start()
    try:
        line = ""
        while "listening on" not in line:
            line = lst.stdout.readline()
            if not line:
                raise RuntimeError(f"the link listener on {b} did not start in {start_s:.0f} s")
        watch.cancel()
        r = subprocess.run(shell_argv(pa, f"{shell_path(pa.get('python') or 'python3')} {mod} probe --host {addr} --port {port} --mib {mib}"),
                           capture_output=True, text=True, timeout=180)
        for ln in r.stdout.splitlines():
            if ln.startswith(MARK):
                return json.loads(ln[len(MARK):])
        raise RuntimeError(f"the link probe {a} to {b} gave no result: {(r.stderr or r.stdout).strip()[-300:]}")
    finally:
        watch.cancel()
        try:
            lst.wait(timeout=10)
        except subprocess.TimeoutExpired:
            lst.kill()             # the remote listener ends by itself: its accept and its socket operations have time limits


def measure(hosts: list, peers: dict, port: int = PORT, mib: int = MIB, log=print, pair=measure_pair) -> dict:
    """Every pair of hosts, one at a time. Returns {"links": {"a -> b": {...}}, "mib", "probes": [...], "s"}."""
    t0 = time.time()
    links, raw = {}, []
    for i, a in enumerate(hosts):
        for b in hosts[i + 1:]:
            res = pair(a, b, peers, port, mib, log)
            raw.append({"a": a, "b": b, **res})
            for (x, y), v in directed(a, b, res).items():
                links[f"{x} -> {y}"] = v
            log(f"[links] {a} - {b}: round trip {res['rtt_median_ns'] / 1e6:.2f} ms, {res['out']['mb_per_s']:.1f} MB/s out, "
                f"{res['back']['mb_per_s']:.1f} MB/s back")
    return {"links": links, "mib": mib, "probes": raw, "s": time.time() - t0, "time": time.time()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("listen")
    ls.add_argument("--bind", required=True, help="the address chosen on purpose (never 0.0.0.0)")
    ls.add_argument("--port", type=int, default=PORT)
    pr = sub.add_parser("probe")
    pr.add_argument("--host", required=True)
    pr.add_argument("--port", type=int, default=PORT)
    pr.add_argument("--mib", type=int, default=MIB)
    a = ap.parse_args(argv)
    if a.cmd == "listen":
        return listen_main(a.bind, a.port)
    print(MARK + json.dumps(probe_main(a.host, a.port, a.mib)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
