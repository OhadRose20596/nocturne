"""Session 13 part 2, A3: the compute profile of every host, several times; a cpu host in several modes. docs/PLANNER.md section 2.
Usage: p2_profile.py --hosts m5,air,gtx,surface --model qwen2.5-7b-bf16 --repeats 3 --out phase_a [--modes surface=bfloat16:chunked,float32:chunked]"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nocturne.engines.torch_tp import autoplan, hostprobe, profile as prof  # noqa: E402
from nocturne.engines.torch_tp.launch import load_peers, model_dir_of  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="", help="host=dtype:residency,dtype:residency ; the first is the host's default mode")
    a = ap.parse_args()
    hosts = a.hosts.split(",")
    peers = load_peers("~/.nocturne/peers.yaml")
    known = peers["peers"]
    requester = next(h for h in known if not known[h].get("ssh"))
    shape = prof.shape_of(autoplan.dims_of(model_dir_of(a.model, peers, requester)))
    devices = {h: autoplan.device_of(known[h]) for h in hosts}
    modes = {}
    for part in filter(None, a.modes.split(";")):
        h, ms = part.split("=")
        modes[h] = [tuple(m.split(":")) for m in ms.split(",")]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for r in range(1, a.repeats + 1):
        rec = {"model": a.model, "repeat": r, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "shape": shape, "devices": devices,
               "hosts": {}, "modes": {}, "host_state": {}, "errors": {}}

        def one(h):
            peer = dict(known[h], name=h)
            py = peer.get("python") or sys.executable
            try:
                for i, (cd, res) in enumerate(modes.get(h) or [(shape["dtype"], "chunked")]):
                    ms = prof.mode_shape(shape, cd if cd != shape["dtype"] else None, res if res != "chunked" else None, peer.get("threads"))
                    t0 = time.time()
                    p = prof.run_remote(peer, py, ms, devices[h], contend=True, timeout=5400)
                    p["bench_wall_s"] = round(time.time() - t0, 1)
                    if h in modes:
                        rec["modes"].setdefault(h, {})[f"{cd}:{res}"] = p
                    if i == 0:
                        rec["hosts"][h] = p
                    print(f"r{r} {h} {cd}:{res} decode ms per layer {[round(k['decode_ms'], 2) for k in p['kinds']]} in {p['bench_wall_s']} s", flush=True)
                if devices[h].split(":")[0] in ("cpu", "xpu"):
                    rec["host_state"][h] = hostprobe.run_remote(peer, py, ["--light"], timeout=60.0)
            except Exception as e:  # noqa: BLE001
                rec["errors"][h] = f"{type(e).__name__}: {str(e)[-400:]}"
                print(f"r{r} {h} FAILED {rec['errors'][h]}", flush=True)

        ts = [threading.Thread(target=one, args=(h,)) for h in hosts]
        [t.start() for t in ts]
        [t.join() for t in ts]
        path = out / f"profile_{a.model}_r{r}.json"
        path.write_text(json.dumps(rec, indent=1, default=str))
        print("wrote", path.name, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
