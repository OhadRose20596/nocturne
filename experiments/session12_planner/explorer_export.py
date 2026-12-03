"""Session 12 part 2: explorer data for phase B runs, made with the session 11 prototype export.py (not edited; its export() is reused).
Usage: explorer_export.py [--page]   (writes phase_b/explorer/runs.json; --page also builds phase_b/explorer/explorer.html)"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTO = ROOT / "experiments/session11_measure/explorer_proto"
RUNS = [("C1_r1_k1_r1", "C1 choice at K = 1: PP m5 / gtx / air"),
        ("C1_r1_k3_r2", "C1 choice at K = 3: PP m5 / air / gtx"),
        ("C1_r2_k3_r2", "C1 row 2 at K = 3: PP m5 / gtx / air (the hand placement P3)"),
        ("C2_a_k1_r1", "C2 choice at K = 1: PP m5 / gtx"),
        ("C2_a_k3_r1", "C2 choice at K = 3: PP m5 / gtx"),
        ("C3_pp_k3_r1", "C3 comparison at K = 3: PP m5 / air, no gtx"),
        ("C4_a_k1_r1", "C4 choice, 32B Q4_K_M: PP m5 / gtx")]


def main() -> int:
    src = (PROTO / "export.py").read_text()
    head = src.split("\nruns=[", 1)[0]
    lines = [f"R={str(ROOT)!r}" if ln.startswith("R=") else ln for ln in head.splitlines()]
    ns: dict = {}
    exec(compile("\n".join(lines), str(PROTO / "export.py"), "exec"), ns)
    out = []
    for run, label in RUNS:
        x = ns["export"](str(HERE / "runs" / run), label)
        out.append(x)
        print(run, len(x["devices"]), "devices", sum(len(d["events"]) // 9 for d in x["devices"]), "spans", len(x["frames"]) // 6, "frames")
    dest = HERE / "phase_b" / "explorer"
    dest.mkdir(exist_ok=True)
    data = json.dumps(out, separators=(",", ":"))
    (dest / "runs.json").write_text(data)
    print(f"runs.json {len(data) / 1e6:.1f} MB")
    if "--page" in sys.argv:
        page = (PROTO / "explorer_template.html").read_text().replace("__DATA__", data)
        (dest / "explorer.html").write_text(page)
        print(f"explorer.html {len(page) / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
