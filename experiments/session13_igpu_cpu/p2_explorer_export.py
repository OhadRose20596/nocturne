"""Session 13 part 2: explorer data for phase B runs, made with the session 11 prototype export.py (not edited; its export() is reused).
Usage: p2_explorer_export.py [--page]   (writes phase_b/explorer/runs.json; --page also builds phase_b/explorer/explorer.html)"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTO = ROOT / "experiments/session11_measure/explorer_proto"
RUNS = [("D1_c_k1_r2", "D1 choice at K = 1: PP m5 / air / surface (2 layers) / gtx"),
        ("D1_n1_k1_r2", "D1 at K = 1, one layer and the head on the Surface, last stage"),
        ("D1_c_k3_r2", "D1 choice at K = 3: PP m5 / gtx / air / surface (1 layer and the head)"),
        ("D2_c_k3_r2", "D2 choice at K = 3: PP m5 / air / gtx, no Surface"),
        ("D2_four_k3_r2", "D2 with the Surface forced in at K = 3"),
        ("D2_s0_k1_r2", "sweep, 0 layers on the Surface, K = 1"),
        ("D2_s1_k1_r2", "sweep, 1 layer on the Surface, K = 1"),
        ("Q5_f32_k1_r2", "sweep layout of 1 layer, the Surface in float32"),
        ("D3_c_k1_r2", "D3: the Surface is the requester, 1 layer and the embedding"),
        ("D4_cold_r1", "D4: cold start of the Surface, cache empty")]


def main() -> int:
    src = (PROTO / "export.py").read_text()
    head = src.split("\nruns=[", 1)[0]
    lines = [f"R={str(ROOT)!r}" if ln.startswith("R=") else ln for ln in head.splitlines()]
    ns: dict = {}
    exec(compile("\n".join(lines), str(PROTO / "export.py"), "exec"), ns)
    out = []
    for run, label in RUNS:
        if not (HERE / "runs" / run / "record.json").exists():
            print(run, "missing, skipped")
            continue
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
