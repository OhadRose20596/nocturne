"""Session 13 part 2, A3: the link profile of every direction between the hosts, several times, and the median per direction.
Usage: p2_links.py --hosts m5,air,gtx,surface --repeats 3 --out phase_a [--mib 8] [--port 50078]   (on the operator)
The port must be one the firewall of every host lets in (50070 to 50079 on a joined host). It has no authentication: security is deferred by ADR-009."""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nocturne.engines.torch_tp import linkprofile  # noqa: E402
from nocturne.engines.torch_tp.launch import load_peers  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mib", type=int, default=8)
    ap.add_argument("--port", type=int, default=50078)
    a = ap.parse_args()
    hosts = a.hosts.split(",")
    peers = load_peers("~/.nocturne/peers.yaml")
    out = Path(a.out)
    seen: dict = {}
    for r in range(1, a.repeats + 1):
        res = linkprofile.measure(hosts, peers, port=a.port, mib=a.mib, log=lambda m: print(f"r{r} {m}", flush=True))
        res["started"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        (out / f"links_r{r}.json").write_text(json.dumps(res, indent=1))
        for k, v in res["links"].items():
            seen.setdefault(k, []).append(v)
    med = {k: {"rtt_ms": st.median(x["rtt_ms"] for x in v), "mb_per_s": st.median(x["mb_per_s"] for x in v),
               "mb_per_s_repeats": [round(x["mb_per_s"], 1) for x in v], "rtt_ms_repeats": [round(x["rtt_ms"], 2) for x in v]} for k, v in seen.items()}
    (out / "links_median.json").write_text(json.dumps({
        "source": f"session 13 part 2 phase A: median of {a.repeats} link profiles of {len(med)} directions on {time.strftime('%Y-%m-%d %H:%M')}, "
                  f"{a.mib} MiB each way, port {a.port} (phase_a/links_r*.json)", "links": med}, indent=1))
    for k, v in med.items():
        print(f"{k}: round trip {v['rtt_ms']:.2f} ms, {v['mb_per_s']:.1f} MB/s, repeats {v['mb_per_s_repeats']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
