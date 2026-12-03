"""Phase A of session 12 part 2: the compute profile of every host, several times, and the link profile. docs/PLANNER.md section 2.
Usage: phase_a_profile.py --hosts m5,air,gtx --model qwen2.5-7b-bf16 --repeats 3 --out phase_a [--links]"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nocturne.engines.torch_tp import autoplan, profile as prof  # noqa: E402
from nocturne.engines.torch_tp.launch import load_peers, model_dir_of  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hosts", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--links", action="store_true", help="also measure the link profile of every direction, once per repeat")
    a = ap.parse_args()
    hosts = a.hosts.split(",")
    peers = load_peers("~/.nocturne/peers.yaml")
    known = peers["peers"]
    requester = next(h for h in known if not known[h].get("ssh"))      # the operator reads the model's dimensions
    dims = autoplan.dims_of(model_dir_of(a.model, peers, requester))
    shape = prof.shape_of(dims)
    devices = {h: autoplan.device_of(known[h]) for h in hosts}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for r in range(1, a.repeats + 1):
        rec = {"model": a.model, "repeat": r, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "shape": shape, "devices": devices}
        rec["hosts"] = autoplan.measure_profiles(hosts, peers, shape, devices, reprofile=True)
        if a.links and len(hosts) > 1:
            from nocturne.engines.torch_tp import linkprofile
            rec["links"] = linkprofile.measure(hosts, peers)
        path = out / f"profile_{a.model}_{'-'.join(hosts)}_r{r}.json"
        path.write_text(json.dumps(rec, indent=1, default=str))
        print("wrote", path.name, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
