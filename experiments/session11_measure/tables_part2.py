"""Session 11 part 2: the Markdown tables of experiments/RESULTS.md, from the six reports and the run records.
Usage: .venv/bin/python experiments/session11_measure/tables_part2.py   (from the repository root; prints Markdown)"""
import csv
import glob
import json
from pathlib import Path

S = Path("experiments/session11_measure")
DEVS = (("m5", "m5 mps"), ("gtx", "gtx cuda:0"), ("air", "air mps"))
ASYNC = ("P3_all", "P6_all", "T3_pair_async")


def load(name: str) -> dict:
    with open(S / "reports" / name / "report.csv") as f:
        return {(r["config"], r["metric"]): r for r in csv.DictReader(f)}


def num(rows: dict, cfg: str, metric: str, digits: int = 2, scale: float = 1.0, spread: bool = True) -> str:
    r = rows.get((cfg, metric))
    if not r or r["mean"] == "":
        return "none"
    m, lo, hi = (float(r[k]) * scale for k in ("mean", "min", "max"))
    return f"{m:,.{digits}f} ({lo:,.{digits}f} to {hi:,.{digits}f})" if spread else f"{m:,.{digits}f}"


def verdict(rows: dict, cfg: str, metric: str) -> str:
    r = rows.get((cfg, metric))
    if not r or r["verdict"] in ("baseline", "not recorded"):
        return r["verdict"] if r else "none"
    if r["verdict"] == "no clear change":
        return "no clear change"
    return f"{r['verdict']}, {float(r['delta_percent']):+.0f}%" if r["delta_percent"] else r["verdict"]


def shares(rows: dict, cfg: str) -> str:
    out = []
    for short, dev in DEVS:
        r = rows.get((cfg, f"state.window.{dev}.compute"))
        if r and r["mean"]:
            out.append(f"{short} {float(r['mean']):.0f}")
    return ", ".join(out) + (" (thread time)" if cfg in ASYNC else "")


def waits(rows: dict, cfg: str) -> str:
    """Transfer and the two waits together, per device: the part of the window that is not compute and not idle."""
    out = []
    for short, dev in DEVS:
        k = [rows.get((cfg, f"state.window.{dev}.{s}")) for s in ("transfer", "net_wait", "peer_wait")]
        if all(r and r["mean"] for r in k):
            out.append(f"{short} {float(k[0]['mean']):.0f} + {float(k[1]['mean']) + float(k[2]['mean']):.0f}")
    return ", ".join(out)


def config_table(rows: dict, cfgs: list, extra: tuple = ()) -> None:
    head = ["config", "runs", "tokens per second", "against the baseline", "ms per decode step", "compute share of the window, percent",
            "transfer + wait, percent", "device seconds per token"] + [e[0] for e in extra]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for c in cfgs:
        cells = [f"`{c}`", rows[(c, "tokens_per_s")]["n"], num(rows, c, "tokens_per_s"), verdict(rows, c, "tokens_per_s"),
                 num(rows, c, "decode_ms_per_step", 0), shares(rows, c), waits(rows, c), num(rows, c, "device_s_per_token", 3)]
        cells += [num(rows, c, e[1], e[2], e[3] if len(e) > 3 else 1.0, e[4] if len(e) > 4 else True) for e in extra]
        print("| " + " | ".join(cells) + " |")
    print()


def correctness() -> None:
    """Per config: the rule and the count against each reference, over the three runs."""
    print("| config | against the single machine run `S1_off_r1` | against a run of the same placement (options off, or round 1 of the same config) |")
    print("|---|---|---|")
    for cfg in ("S1_off", "E1_cold", "E1_warm", "P3_off", "P3_s2", "P3_s3", "P3_all", "P6_off", "P6_s2", "P6_s3", "P6_all",
                "T3_off", "T3_pair", "T3_pair_async", "H2_off", "H2_best"):
        cols = {"single": [], "off": []}
        for d in sorted(glob.glob(str(S / "runs" / f"{cfg}_r[123]"))):
            rec = json.loads((Path(d) / "record.json").read_text())
            for ref, c in (rec.get("correctness") or {}).items():
                name = Path(ref).name
                if c["rule"] == "every token":
                    txt = f"every token, {c['identical']} of {c['of']} prompts" + ("" if c["criterion_met"] else " NOT MET")
                else:
                    txt = f"{c['identical']} of {c['of']} eval prompts" + (", long prompts identical" if c.get("long_identical") else
                                                                         f", long prompts differ from token {min(c['long_first_div'].values())}" if c.get("long_first_div") else "")
                    txt += "" if c["criterion_met"] else " NOT MET"
                cols["single" if name.startswith(("S1_", "R0_")) and not (cfg == "S1_off" and name.startswith("S1_")) else "off"].append(f"{txt} (`{name}`)")
        cell = lambda v: "none" if not v else "; ".join(dict.fromkeys(v))
        print(f"| `{cfg}` | {cell(cols['single'])} | {cell(cols['off'])} |")
    print()


def main() -> None:
    e1, e2, e3, e4, e5, e6 = (load(n) for n in ("E1_shipping", "E2_pp_overlap", "E3_pp_interleaved", "E4_tp", "E5_hybrid", "E6_pp_vs_tp"))
    print("### E1\n")
    print("| metric | cold cache | warm cache | cold against warm |")
    print("|---|---|---|---|")
    for label, metric, digits, scale in (("GB sent to gtx", "shipped_bytes.s1/0", 3, 1e-9), ("GB sent to the Air", "shipped_bytes.s2/0", 3, 1e-9),
                                         ("seconds to send to gtx", "ship_s.s1/0", 1, 1), ("seconds to send to the Air", "ship_s.s2/0", 1, 1),
                                         ("setup seconds (bring up, ship, load)", "setup_s", 1, 1),
                                         ("tokens per second", "tokens_per_s", 2, 1), ("ms per decode step", "decode_ms_per_step", 1, 1),
                                         ("prefill ms per prompt token", "prefill_ms_per_prompt_token", 2, 1), ("device seconds per token", "device_s_per_token", 3, 1)):
        print(f"| {label} | {num(e1, 'E1_cold', metric, digits, scale)} | {num(e1, 'E1_warm', metric, digits, scale)} | {verdict(e1, 'E1_cold', metric)} |")
    print("\n### E2\n")
    config_table(e2, ["P3_off", "P3_s2", "P3_s3", "P3_all"])
    print("### E3\n")
    config_table(e3, ["P3_off", "P3_s2", "P3_s3", "P3_all", "P6_off", "P6_s2", "P6_s3", "P6_all"], (("bytes per decode step", "bytes_per_decode_step", 0, 1.0, False),))
    print("### E4\n")
    config_table(e4, ["T3_off", "T3_pair", "T3_pair_async"], (("bytes per decode step", "bytes_per_decode_step", 0, 1.0, False),))
    print("### E5\n")
    config_table(e5, ["P3_off", "H2_off", "H2_best", "T3_off"], (("bytes per decode step", "bytes_per_decode_step", 0, 1.0, False),))
    print("### E6\n")
    cfgs6 = [c for c in ("S1_off", "P3_s3", "T3_pair_async", "P3_off", "T3_off") if (c, "tokens_per_s") in e6]
    config_table(e6, cfgs6, (("compute seconds per token, all devices", "compute_s_per_token.sum", 3), ("efficiency against one machine", "efficiency_vs_single", 3)))
    print("### Correctness\n")
    correctness()


if __name__ == "__main__":
    main()
