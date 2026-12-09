"""Session 14 part 1, B4: the table of the recorder cost from the B4 run records. Reads only.
Usage: .venv/bin/python experiments/session14_trust/b4_table.py [--json FILE]"""
import json
import statistics
import sys
from pathlib import Path

RUNS = Path(__file__).parent / "runs"
MODELS = (("15b", "1.5B bf16"), ("7b", "7B bf16"))
PLACES = (("single", "one rank"), ("tp2", "TP 2"), ("pp2", "PP 2"))


def rates(rec: dict) -> dict:
    """Tokens per second of the whole window (prefill included), and of decode alone: the tokens after the first of every request over the time after it."""
    reqs = [q for q in rec.get("requests") or [] if not q.get("warmup")]
    dec_s = sum(q["t1_mono_ns"] - q["first_token_mono_ns"] for q in reqs) / 1e9
    dec_n = sum(q["n_gen"] - 1 for q in reqs)
    return {"all": rec["throughput"]["tokens_per_s"], "decode": dec_n / dec_s if dec_s else None, "tokens": rec["throughput"]["tokens"]}


def cell(model: str, place: str, mode: str) -> list:
    out = []
    for r in (1, 2, 3):
        f = RUNS / f"B4_{model}_{place}_{mode}_r{r}" / "record.json"
        rec = json.loads(f.read_text()) if f.exists() else {}
        out.append(rates(rec) if rec.get("outcome") == "completed" else None)
    return out


def main() -> int:
    data, lines = {}, []
    for key in ("all", "decode"):
        lines += ["", {"all": "Tokens per second, all prompts, prefill included (the number of the run card):", "decode": "Tokens per second of decode alone:"}[key], "",
                  "| model | placement | without `--timeline`, r1 r2 r3 | median | with `--timeline`, r1 r2 r3 | median | difference of the medians | spread of the runs without |", "|---|---|---|---|---|---|---|---|"]
        for m, mname in MODELS:
            for p, pname in PLACES:
                off, tl = cell(m, p, "off"), cell(m, p, "tl")
                if not any(off) and not any(tl):
                    continue
                vo, vt = [c[key] for c in off if c], [c[key] for c in tl if c]
                show = lambda cs: " ".join(f"{c[key]:.2f}" if c else "none" for c in cs)
                mo, mt = (statistics.median(vo) if vo else None), (statistics.median(vt) if vt else None)
                diff = f"{(mt - mo) / mo * 100:+.1f}%" if mo and mt else ""
                spread = f"{(max(vo) - min(vo)) / mo * 100:.1f}%" if len(vo) > 1 else ""
                lines.append(f"| {mname} | {pname} | {show(off)} | {mo:.2f} | {show(tl)} | {mt:.2f} | {diff} | {spread} |" if mo and mt else f"| {mname} | {pname} | {show(off)} | | {show(tl)} | | | |")
                data.setdefault(f"{m}_{p}", {})[key] = {"off": vo, "tl": vt, "median_off": mo, "median_tl": mt}
    print("\n".join(lines))
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(data, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
