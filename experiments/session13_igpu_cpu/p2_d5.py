"""Session 13 part 2, D5: the planner's table for 32B Q4_K_M with default budgets. The Surface has no 32B profile (PHASE_A.md), so the hosts are m5, gtx, air.
Usage: p2_d5.py   (from the repository root, engine python; writes phase_b/D5_k1/ and prints the choice)"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nocturne.engines.torch_tp import autoplan  # noqa: E402
from nocturne.engines.torch_tp.launch import load_peers  # noqa: E402

S = "experiments/session13_igpu_cpu"


def main() -> int:
    out = autoplan.auto_plan(["m5", "gtx", "air"], "qwen2.5-32b-q4km", k=1, peers=load_peers("~/.nocturne/peers.yaml"),
                             profiles_file=f"{S}/phase_a/profiles_qwen2.5-32b-q4km_median.json", links_file=f"{S}/phase_a/links_median.json",
                             budgets={}, allow_extra_hosts=False, log=lambda *x: None,
                             workload="experiments/session11_measure/workload_x32.json")
    autoplan.write(out, ROOT / S / "phase_b" / "D5_k1")
    c = next((r for r in out["rows"] if r["chosen"]), None)
    print(json.dumps(out["summary"], default=str)[:1500])
    print("choice:", c and (c["form"], c["layout"], round(c["objective"], 4)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
