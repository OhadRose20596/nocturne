"""The link profile of one pair on one path type (docs/INTERNET.md section 9). Both ends run this module with the same
job and link id; the ladder is walked with only the asked steps on, then the engine's own probe (probe.py: 16 round
trips, then `mib` MiB each way) runs on the socket the ladder gave. The dialing end prints LINK_JSON with the result.
Usage: python -m nocturne.net.linkprobe --net FILE --link pXXXXXXXX [--dial] [--mib 2] [--listen ADDR,ADDR]"""
import argparse
import json
import os
import sys

MARK = "LINK_JSON "


def run(net: dict, link: str, dial: bool, mib: int = 2, listen=(), log=print) -> dict:
    from ..engines.torch_tp import probe, transport
    from .connector import Endpoint
    ep = Endpoint(net["job"], net["token"], tuple(net["tracker"]), net["me"], net.get("steps") or ("lan", "mapped", "reverse", "relay"), listen, log)
    try:
        sock, rec = ep.open(link, dial, float(net.get("wait_s") or 120.0))
    finally:
        ep.close()
    lk = transport.Link(sock)
    try:
        if dial:
            res = probe.active(lk, mib, timeout_s=120.0)
            lk.send(transport.KIND_PROBE, aux0=probe.OP_DONE)
            return {"path": rec["path"], "record": rec, "probe": res, "mib": mib}
        probe.serve(lk, [], {}, idle_s=120.0)
        return {"path": rec["path"], "record": rec}
    finally:
        lk.close()


def directed(a: str, b: str, res: dict) -> dict:
    """{"a -> b": link, "b -> a": link} of one result of the dialing end a, in the form the planner reads."""
    p = res["probe"]
    rtt = p["rtt_median_ns"] / 1e6
    base = {"rtt_ms": rtt, "rtt_min_ms": p["rtt_min_ns"] / 1e6, "path": res["path"], "mib": res.get("mib"),
            "relay_local": res["record"].get("relay_local")}
    return {f"{a} -> {b}": dict(base, mb_per_s=p["out"]["mb_per_s"]), f"{b} -> {a}": dict(base, mb_per_s=p["back"]["mb_per_s"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--net", required=True, help="a JSON file: job, token, tracker, steps, me (this end's candidate)")
    ap.add_argument("--link", required=True)
    ap.add_argument("--dial", action="store_true")
    ap.add_argument("--mib", type=int, default=2)
    ap.add_argument("--listen", default="", help="addresses chosen on purpose for the direct steps (never 0.0.0.0)")
    a = ap.parse_args(argv)
    with open(os.path.expanduser(a.net)) as f:
        net = json.load(f)
    res = run(net, a.link, a.dial, a.mib, [x for x in a.listen.split(",") if x], log=lambda *x: print(*x, flush=True))
    print(MARK + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
