"""Session 12 part 2, phase B: the planner's tables for the cases C1 to C4 and the list of configs to run, with the predicted rates.
Usage: phase_b_register.py   (from the repository root; writes phase_b/<case>/, phase_b/placements/, phase_b/configs.json and phase_b/REGISTER.md)
Inputs: the calibrated profiles and the median links of phase A, and the fit of calibrate2.py. No phase B run is read."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
B = HERE / "phase_b"
PY = sys.executable
S11 = "experiments/session11_measure"
REL = "experiments/session12_planner"
CAL7 = f"{REL}/phase_a/profiles_qwen2.5-7b-bf16_calibrated.json"
RAW7 = f"{REL}/phase_a/profiles_qwen2.5-7b-bf16_median.json"
RAW32 = f"{REL}/phase_a/profiles_qwen2.5-32b-q4km_median.json"
LINKS = f"{REL}/phase_a/links_median.json"
W7 = ["--workload-tokens", f"{REL}/workload_w1_tokens_7b.json"]


def plan(name: str, model: str, profiles: str, k: int, budget: str | None, workload: list) -> dict:
    out = B / name
    argv = [PY, "-m", "nocturne.engines.torch_tp", "plan", "--auto", "--hosts", "m5,gtx,air", "--model", model, "--k", str(k),
            "--profiles", profiles, "--links", LINKS, "--out", str(out), *workload] + (["--budget", budget] if budget else [])
    r = subprocess.run(argv, capture_output=True, text=True)
    if not (out / "plan_table.json").exists():
        raise SystemExit(f"{name}: {r.stdout[-400:]} {r.stderr[-400:]}")
    return json.loads((out / "plan_table.json").read_text())


def row_of(table: dict, layout: str) -> dict | None:
    return next((r for r in table["rows"] if r["layout"] == layout and r["feasible"]), None)


def rate(table: dict, layout: str):
    r = row_of(table, layout)
    return r["workload"]["tokens_per_s"] if r else None


def main() -> int:
    (B / "placements").mkdir(parents=True, exist_ok=True)
    configs = []

    def add(cid: str, case: str, role: str, row: dict, k: int, pred: float, raw: float | None, workload: str, note: str = ""):
        path = B / "placements" / f"{cid}.yaml"
        path.write_text(f"# Session 12 part 2, phase B, config {cid}: {row['form']} {row['layout']}, K = {k}. From the planner's table.\n" + yaml.safe_dump(row["placement"], sort_keys=False))
        configs.append({"id": cid, "case": case, "role": role, "form": row["form"], "layout": row["layout"], "k": k, "predicted_tok_s": pred,
                        "predicted_raw_profile_tok_s": raw, "placement": f"{REL}/phase_b/placements/{cid}.yaml", "workload": workload, "note": note})

    b1 = "m5=7.0,gtx=6.5,air=6.0"
    t = {(k, kind): plan(f"C1_k{k}{'' if kind == 'cal' else '_raw'}", "qwen2.5-7b-bf16", CAL7 if kind == "cal" else RAW7, k, b1, W7)
         for k in (1, 3) for kind in ("cal", "raw")}
    for k in (1, 3):
        for row in t[(k, "cal")]["rows"][:3]:
            role = "the choice" if row["chosen"] else f"row {row['rank']} of the table"
            add(f"C1_r{row['rank']}_k{k}", "C1", role, row, k, row["workload"]["tokens_per_s"], rate(t[(k, "raw")], row["layout"]), f"{S11}/workload_w1.json")

    b2 = "m5=11.0,gtx=6.5,air=6.0"
    for k in (1, 3):
        tc, tr = plan(f"C2_k{k}", "qwen2.5-7b-bf16", CAL7, k, b2, W7), plan(f"C2_k{k}_raw", "qwen2.5-7b-bf16", RAW7, k, b2, W7)
        row = tc["rows"][0]
        add(f"C2_a_k{k}", "C2", "the choice (two hosts)", row, k, row["workload"]["tokens_per_s"], rate(tr, row["layout"]), f"{S11}/workload_w1.json")
        if k == 3:
            pp2 = next(r for r in tc["rows"] if r["feasible"] and r["form"] == "PP" and r["n_hosts"] == 2 and "gtx" not in r["layout"])
            c3pp, c3pp_raw = pp2, rate(tr, pp2["layout"])

    b3 = "m5=7.0,gtx=4.0,air=6.0"
    tc, tr = plan("C3_k3", "qwen2.5-7b-bf16", CAL7, 3, b3, W7), plan("C3_k3_raw", "qwen2.5-7b-bf16", RAW7, 3, b3, W7)
    row = tc["rows"][0]
    add(f"C3_a_k{row['k']}", "C3", f"the choice (K asked 3, K used {row['k']})", row, int(row["k"]), row["workload"]["tokens_per_s"], rate(tr, row["layout"]), f"{S11}/workload_w1.json")
    add("C3_pp_k3", "C3", "the best pipeline without gtx; it needs the M5 budget of C2 (11.0 GB), so it is not a candidate of the C3 table", c3pp, 3,
        c3pp["workload"]["tokens_per_s"], c3pp_raw, f"{S11}/workload_w1.json")

    wx = ["--workload", f"{S11}/workload_x32.json"]
    t4 = plan("C4_k1", "qwen2.5-32b-q4km", RAW32, 1, None, wx)
    row = t4["rows"][0]
    kk = int(row.get("recommended_k") or 1)
    if kk != 1:
        t4 = plan(f"C4_k{kk}", "qwen2.5-32b-q4km", RAW32, kk, None, wx)
        row = t4["rows"][0]
    add(f"C4_a_k{row['k']}", "C4", "the choice, recommended K; the 32B profiles are not calibrated", row, int(row["k"]), row["workload"]["tokens_per_s"], None, f"{S11}/workload_x32.json")

    (B / "configs.json").write_text(json.dumps(configs, indent=1) + "\n")
    lines = ["| config | case | what | form | layout | K | predicted tok/s (gated) | predicted with the raw profile (not gated) |", "|---|---|---|---|---|---|---|---|"]
    for c in configs:
        raw = "" if c["predicted_raw_profile_tok_s"] is None else f"{c['predicted_raw_profile_tok_s']:.2f}"
        lines.append(f"| {c['id']} | {c['case']} | {c['role']} | {c['form']} | {c['layout'].replace('|', '/')} | {c['k']} | {c['predicted_tok_s']:.3f} | {raw} |")
    (B / "REGISTER.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
