"""Backtest of the cost model on the 16 configs of session 11 part 2 (PREDICTIONS.md has the gate, BACKTEST.md the result).
Usage: python experiments/session12_planner/backtest.py [--gate-model] [--write]
       (--write: backtest_review.json and backtest_review_table.md, or backtest_gate_review.* with --gate-model, and the
       input files links_s11.json and workload_w1_tokens_7b.json)
backtest_gate.* (the registered gate) and backtest.* were written at commit 6a11d2b and are kept as they are; they
reproduce there. Since the fixes after the Codex review (BACKTEST.md section 8: a link carries one frame at a time, the
first logits travel back, pairs go through pipeline stages in turn) this script writes the *_review files.
Inputs of a prediction: the layout and the options of the config (its placement, --slots, --tp-interleave), the hand
timing (hand_timing_7b.json, hand_timing_15b.json), the link probes of the config's own runs (median per host pair),
the token counts of its requests, and the constants of nocturne/placement/fit.json (session 10 part 3). No measured
time of the 16 configs goes into a prediction."""
import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from nocturne.placement.cost import Constants, HostProfile, Link, Shape, Stage, World, rate, tau1_ms  # noqa: E402
from nocturne.placement.sim import simulate  # noqa: E402

RUNS = ROOT / "experiments" / "session11_measure" / "runs"
CONFIGS = ["S1_off", "P3_off", "P3_s2", "P3_s3", "P3_all", "P6_off", "P6_s2", "P6_s3", "P6_all", "T3_off", "T3_pair", "T3_pair_async",
           "H2_off", "H2_best", "E1_cold", "E1_warm"]
MEASURED_7B = None
MODELS = {"7b": ("hand_timing_7b.json", 3584, 28, 152064), "1.5b": ("hand_timing_15b.json", 1536, 12, 151936)}
GATE_MEDIAN_PCT = 25.0


def records(cfg: str) -> list:
    out = []
    for d in sorted(RUNS.glob(f"{cfg}_r[0-9]")):
        r = json.loads((d / "record.json").read_text())
        if r.get("outcome") == "completed":
            out.append(r)
    return out


def stages_of(rec: dict, n_heads: int) -> list:
    by = {}
    for p in rec["planned"]:
        by.setdefault(p["stage"], []).append(p)
    out = []
    for si in sorted(by):
        ranks = by[si]
        heads = [p["q1"] - p["q0"] for p in ranks]
        out.append(Stage(tuple(p["host"] for p in ranks), tuple(ranks[0]["layers"]),
                         tuple(h / sum(heads) for h in heads) if len(ranks) > 1 else (1.0,),
                         embed=ranks[0].get("embed_rows") is not None, head=ranks[0].get("head_rows") is not None))
    return out


def links_of(recs: list) -> dict:
    """{(a, b): Link}: the median over every probe of that host pair in these runs (control and data links)."""
    rtt, mb = {}, {}
    for r in recs:
        for l in (r.get("link_probe") or {}).get("links") or []:
            a, b = l["a_host"], l["b_host"]
            if a == b:
                continue
            for x, y, side in ((a, b, "out"), (b, a, "back")):
                rtt.setdefault((x, y), []).append(l["rtt_median_ns"] / 1e6)
                mb.setdefault((x, y), []).append(l[side]["mb_per_s"])
    return {k: Link(statistics.median(rtt[k]), statistics.median(mb[k])) for k in rtt}


def requests_of(rec: dict) -> list:
    return [q for q in rec["requests"] if not str(q["rid"]).startswith("warmup")]


def steady_measured(rec: dict, k: int) -> float | None:
    """Tokens per second while k requests decode together: the longest stretch with exactly k requests between their
    first token and their end, each at its own mean decode rate."""
    qs = [q for q in requests_of(rec) if q["n_gen"] > 1]
    times = sorted({t for q in qs for t in (q["first_token_mono_ns"], q["t1_mono_ns"])})
    best = None
    for a, b in zip(times, times[1:]):
        live = [q for q in qs if q["first_token_mono_ns"] <= a and q["t1_mono_ns"] >= b]
        if len(live) == k and (best is None or b - a > best[0]):
            best = (b - a, live)
    if best is None:
        return None
    return sum((q["n_gen"] - 1) / ((q["t1_mono_ns"] - q["first_token_mono_ns"]) / 1e9) for q in best[1])


def predict(cfg: str, const: Constants) -> dict:
    recs = records(cfg)
    rec = recs[0]
    key = next(m for m in MODELS if m in str(rec["model"]["key"]).lower())
    timing, hidden, n_heads, vocab = MODELS[key]
    hand = json.loads((HERE / timing).read_text())["hosts"]
    stages = stages_of(rec, n_heads)
    hosts = sorted({h for s in stages for h in s.hosts})
    profiles = {h: HostProfile(h, v["decode_ms"], v["prefill_ms"], v["head_ms"], v["embed_ms"], v["step_ms"], v["contention"])
                for h, v in hand.items() if h in hosts}
    if key == "7b" and MEASURED_7B:            # part 2 check: the measured profiles of phase A in place of the hand timing
        from nocturne.engines.torch_tp.autoplan import host_profile
        measured = json.loads(Path(MEASURED_7B).read_text())["hosts"]
        profiles = {h: host_profile(h, measured[h], 28) for h in hosts}
    w = World(profiles, links_of(recs), Shape(sum(s.n_layers for s in stages), hidden, first_logits_bytes=vocab * 2), const)
    k, pair = int(rec["args"]["slots"]), int(rec["args"]["tp_interleave"]) == 2
    reqs = [(q["prompt_n"], q["n_gen"]) for q in requests_of(rec)]
    sim = simulate(stages, w, reqs, k, pair)
    meas = [r["throughput"]["tokens_per_s"] for r in recs]
    steady = [v for v in (steady_measured(r, k) for r in recs) if v]
    r_k = rate(stages, w, k, pair)
    first = rec["planned"][0]["name"]
    step = [r["timeline"]["per_rank_ms_per_step"][first]["total_ms"] for r in recs if isinstance(r.get("timeline"), dict) and not r["timeline"].get("error")]
    return {"config": cfg, "model": key, "k": k, "pair": pair, "runs": len(recs), "hosts": hosts,
            "layout": " | ".join(f"{'+'.join(s.hosts)} {s.layers[0]}-{s.layers[1]}" for s in stages),
            "predicted": sim["tokens_per_s"], "measured_mean": statistics.mean(meas), "measured_min": min(meas), "measured_max": max(meas),
            "error_pct": (sim["tokens_per_s"] - statistics.mean(meas)) / statistics.mean(meas) * 100,
            "steady_predicted": r_k.tokens_per_s, "steady_limit": r_k.limit, "steady_measured": statistics.mean(steady) if steady else None,
            "tau1_ms": tau1_ms(stages, w, pair=pair and k >= 2), "step_ms_measured": statistics.mean(step) if step and k == 1 else None,
            "requests": reqs, "links": {f"{a} -> {b}": {"rtt_ms": l.rtt_ms, "mb_per_s": l.mb_per_s} for (a, b), l in sorted(w.links.items())}}


def gate(rows: list) -> dict:
    """G1: every pair of configs whose measured ranges do not overlap is predicted in the measured order (a predicted
    tie is wrong). G2: the median absolute error of the workload rate is under 25 percent."""
    wrong, checked = [], 0
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a["measured_min"] <= b["measured_max"] and b["measured_min"] <= a["measured_max"]:
                continue
            checked += 1
            if (a["measured_mean"] - b["measured_mean"]) * (a["predicted"] - b["predicted"]) <= 0:
                wrong.append([a["config"], b["config"]])
    med = statistics.median(abs(r["error_pct"]) for r in rows)
    return {"pairs_checked": checked, "pairs_wrong": wrong, "g1_rank_order": not wrong, "median_abs_error_pct": med,
            "g2_median_error": med < GATE_MEDIAN_PCT, "passed": not wrong and med < GATE_MEDIAN_PCT}


def table(rows: list) -> str:
    out = ["| config | layout | K | predicted tok/s | measured mean (min to max) | error % | steady R(K) predicted | steady measured | step ms predicted (K = 1) | step ms measured |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda v, nd=2: "" if v is None else f"{v:.{nd}f}"      # noqa: E731
        out.append(f"| {r['config']} | {r['layout'].replace(' | ', ' / ')} | {r['k']}{' pair' if r['pair'] else ''} | {r['predicted']:.2f} | {r['measured_mean']:.2f} "
                   f"({r['measured_min']:.2f} to {r['measured_max']:.2f}) | {r['error_pct']:+.0f} | {r['steady_predicted']:.2f} | "
                   f"{f(r['steady_measured'])} | {f(r['tau1_ms'], 0) if r['k'] == 1 else ''} | {f(r['step_ms_measured'], 0)} |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--gate-model", action="store_true", help="the model as it was when the gate ran: no fixed time per all-reduce "
                    "in the compute of a TP rank (writes backtest_gate_review.json and backtest_gate_review_table.md)")
    ap.add_argument("--profiles-7b", help="part 2 check: a profiles file (phase_a/profiles_..._median.json) for the 7B configs in place of the hand timing")
    ap.add_argument("--stem", help="name of the output files; with it the input files of part 1 are not written again")
    a = ap.parse_args()
    global MEASURED_7B
    MEASURED_7B = a.profiles_7b
    fit = json.loads((ROOT / "nocturne" / "placement" / "fit.json").read_text())
    if a.gate_model:
        fit["constants"]["tp_fixed_ms"] = 0.0
    const = Constants(**fit["constants"])
    stem = a.stem or ("backtest_gate" if a.gate_model else "backtest") + "_review"
    rows = [predict(c, const) for c in CONFIGS]
    g = gate(rows)
    print(table(rows))
    print(json.dumps(g, indent=1))
    if a.write:
        (HERE / f"{stem}.json").write_text(json.dumps({"constants": fit["constants"], "gate": g, "rows": rows}, indent=1) + "\n")
        (HERE / f"{stem}_table.md").write_text(table(rows))
        if a.stem:
            return 0
        recs = [r for c in CONFIGS if not c.startswith(("S1", "E1")) for r in records(c)]
        links = links_of(recs)
        (HERE / "links_s11.json").write_text(json.dumps({
            "source": "session 11 part 2: median over the link probes of the 7B result runs on three hosts (P3, P6, T3, H2)",
            "links": {f"{x} -> {y}": {"rtt_ms": l.rtt_ms, "mb_per_s": l.mb_per_s} for (x, y), l in sorted(links.items())}}, indent=1) + "\n")
        (HERE / "workload_w1_tokens_7b.json").write_text(json.dumps({
            "source": "workload_w1.json as the 7B model ran it in session 11 (P3_off_r1): prompt tokens and generated tokens per request",
            "requests": next(r["requests"] for r in rows if r["config"] == "P3_off")}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
