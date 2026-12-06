"""Session 13 part 2, A5: compute per layer and fixed time per step of the Surface rank in the calibration runs, against its profile.
Usage: p2_a5_fit.py   (from the repository root; reads runs/CAL15_s2, CAL15_s8, CAL7_s1, CAL7_s3 and the phase A medians; writes phase_a/a5_fit.json)
Per model: two runs with a different number of layers on the Surface give a slope (ms per layer) and an intercept (ms per step)."""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nocturne.placement import cost  # noqa: E402
from nocturne.engines.torch_tp import autoplan  # noqa: E402

S = ROOT / "experiments" / "session13_igpu_cpu"
PAIRS = {"qwen2.5-1.5b-bf16": ("CAL15_s2", "CAL15_s8"), "qwen2.5-7b-bf16": ("CAL7_s1", "CAL7_s3")}


def rank_rows(run: str) -> list:
    r = json.loads((S / "runs" / run / "record.json").read_text())
    pr = r["timeline"]["per_rank_ms_per_step"]
    rows = []
    for p in r["planned"]:
        x = pr[p["name"]]
        rows.append({"run": run, "rank": p["name"], "host": p["host"], "layers": p["layers"][1] - p["layers"][0], "head": p.get("head_rows") is not None,
                     "embed": p.get("embed_rows") is not None, "compute_ms": x["compute"] + x["host_copy"], "total_ms": x["total_ms"], "recv_wait_ms": x["recv_wait"],
                     "send_ms": x["send"], "steps": x["decode_steps"]})
    links = {(l["a_host"], l["b_host"]): l for l in (r.get("link_probe") or {}).get("links", [])}
    return rows, r, links


def main() -> int:
    const, _ = autoplan.load_constants()
    med7 = json.loads((S / "phase_a" / "profiles_qwen2.5-7b-bf16_median.json").read_text())["hosts"]
    m1 = [json.loads(x) for x in open(S / "records" / "m1_surface.jsonl")]
    p15 = sorted((r["profile"] for r in m1 if r["model"] == "Qwen2.5-1.5B-Instruct" and r["compute_dtype"] == "bfloat16" and not r["quantized"] and r.get("threads_asked") is None), key=lambda p: p["kinds"][0]["decode_ms"])
    prof = {"qwen2.5-7b-bf16": med7["surface"], "qwen2.5-1.5b-bf16": p15[len(p15) // 2] if p15 else None}
    out = {"host": "surface", "models": {}, "rows": [], "hops": []}
    for model, (lo, hi) in PAIRS.items():
        pts = []
        for run in (lo, hi):
            rows, rec, links = rank_rows(run)
            out["rows"] += rows
            s = next(x for x in rows if x["host"] == "surface")
            pts.append((s["layers"], s["compute_ms"]))
            step = st.mean(x["total_ms"] for x in rows)
            comp = sum(x["compute_ms"] for x in rows)
            lk = links.get(("m5", "surface")) or links.get(("surface", "m5"))
            rtt = lk["rtt_median_ns"] / 1e6 if lk else None
            out["hops"].append({"run": run, "step_ms": step, "compute_sum_ms": comp, "outside_compute_ms": step - comp, "rtt_ms_m5_surface": rtt,
                                "tokens_per_s": rec["throughput"]["tokens_per_s"],
                                "modeled_two_wifi_hops_ms": None if rtt is None else 2 * (const.hop_rtt * rtt + const.hop_fixed_ms) + const.hop_fixed_ms})
        (n0, c0), (n1, c1) = pts
        slope = (c1 - c0) / (n1 - n0)
        icpt = c0 - slope * n0
        p = prof[model]
        d = {"layers": [n0, n1], "compute_ms": [c0, c1], "layer_ms": slope, "step_ms": icpt}
        if p:
            d.update(profile_layer_ms=p["kinds"][0]["decode_ms"], profile_step_ms=p["step_ms"], layer_factor=slope / p["kinds"][0]["decode_ms"],
                     profile_predicts_ms=[n0 * p["kinds"][0]["decode_ms"] + p["step_ms"], n1 * p["kinds"][0]["decode_ms"] + p["step_ms"]])
        out["models"][model] = d
        print(model, json.dumps({k: (round(v, 3) if isinstance(v, float) else [round(x, 2) for x in v]) for k, v in d.items()}))
    # prefill: the time to the first token of each counted request in the two 7B runs; what a further layer on the Surface adds per prompt token
    qa, qb = ({q["rid"]: q for q in json.loads((S / "runs" / run / "record.json").read_text())["requests"] if not q.get("warmup")} for run in PAIRS["qwen2.5-7b-bf16"])
    ttft = lambda q: (q["first_token_mono_ns"] - q["t0_mono_ns"]) / 1e6  # noqa: E731
    d7 = out["models"]["qwen2.5-7b-bf16"]
    per = [(ttft(qb[i]) - ttft(qa[i])) / (d7["layers"][1] - d7["layers"][0]) / qa[i]["prompt_n"] for i in qa]
    d7["prefill_ms_per_token_and_layer"] = st.median(per)
    d7["prefill_ms_requests"] = per
    d7["profile_prefill_ms"] = prof["qwen2.5-7b-bf16"]["kinds"][0]["prefill_ms"]
    print("7B prefill on the Surface per further layer and prompt token:", [round(x, 2) for x in per], "median", round(st.median(per), 2), "ms; profile", round(d7["profile_prefill_ms"], 2))
    out["hop_excess_ms"] = st.median(h["outside_compute_ms"] - h["modeled_two_wifi_hops_ms"] for h in out["hops"])
    for d in out["models"].values():
        d["step_ms_gated"] = d["step_ms"] + out["hop_excess_ms"]
    print("time outside compute over the modeled hops, median of the four runs:", round(out["hop_excess_ms"], 2), "ms per step; added to the fixed time per step of the Surface rank")
    for h in out["hops"]:
        print("hops", json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in h.items()}))
    for x in out["rows"]:
        if x["host"] != "surface":
            p = med7.get(x["host"]) if x["run"].startswith("CAL7") else None
            want = None if p is None else x["layers"] * p["kinds"][0]["decode_ms"] + p["step_ms"] + (p["head_ms"] if x["head"] else 0) + (p["embed_ms"] if x["embed"] else 0)
            x["profile_ms"] = want
            print(x["run"], x["rank"], x["host"], x["layers"], "layers", "compute", round(x["compute_ms"], 1), "profile", None if want is None else round(want, 1),
                  "ratio", None if want is None else round(x["compute_ms"] / want, 2))
    (S / "phase_a" / "a5_fit.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
