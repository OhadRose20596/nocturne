"""Part 6, S3: the numbers of each run from its record. Prints Markdown, writes s3/table.json.
Usage: PY s3_table.py RUN_ID_PREFIX [RUN_ID_PREFIX ...]   (from the repository root; runs under experiments/session14_trust/runs)"""
import glob, json, os, sys

RUNS = "experiments/session14_trust/runs"
OUT = "experiments/session14_trust/tp_close/s3"


def row(d):
    r = json.load(open(d + "/record.json"))
    tl, th = r.get("timeline") or {}, r.get("throughput") or {}
    per = tl.get("per_rank_ms_per_step") or {}
    crit = tl.get("critical") or {}
    steps = tl.get("decode_steps") or 0
    ar = (r.get("frames") or {}).get("allreduces_per_step")
    ranks = {}
    for k, v in sorted(per.items()):
        ranks[k] = {"host": v["host"], "device": v["device"], "step_ms": round(v["total_ms"], 2), "compute_ms": round(v["compute"], 2),
                    "allreduce_wait_ms": round(v.get("allreduce_wait", 0.0), 2), "host_copy_ms": round(v.get("host_copy", 0.0), 2),
                    "send_ms": round(v.get("send", 0.0), 2), "recv_wait_ms": round(v.get("recv_wait", 0.0), 2), "other_ms": round(v.get("other", 0.0), 2)}
    corr = next(iter((r.get("correctness") or {}).values()), {})
    probe = [(l["a_host"], l["b_host"], l["ch"], round(l["rtt_median_ns"] / 1e6, 2)) for l in (r.get("link_probe") or {}).get("links", [])]
    power = {h: ((v.get("start") or v).get("state") or {}).get("power") for h, v in (r.get("host_probe") or {}).items() if isinstance(v, dict)}
    return {"run": os.path.basename(d), "date": r.get("date"), "git": (r.get("git") or {}).get("sha", "")[:7], "model": r.get("model"), "outcome": r.get("outcome"),
            "tokens": th.get("tokens"), "tok_s": round(th.get("tokens_per_s", 0.0), 2), "decode_steps": steps,
            "decode_step_ms": round(max(v["total_ms"] for v in per.values()), 2) if per else None,
            "critical_compute_ms_per_token": round(1e3 * crit.get("critical_compute_s_per_token", 0.0), 2),
            "compute_summed_ms_per_token": round(sum(v["compute_ms"] for v in ranks.values()), 2), "ranks": ranks,
            "identical": f'{corr.get("identical")}/{corr.get("of")}' if corr else None, "probe": probe, "power": power,
            "frames_per_step": (r.get("frames") or {}).get("measured_per_step"), "validity": (r.get("validity") or {}).get("valid", r.get("validity"))}


def main():
    rows = []
    for p in sys.argv[1:]:
        for d in sorted(glob.glob(f"{RUNS}/{p}*")):
            if os.path.exists(d + "/record.json"):
                rows.append(row(d))
    print("| run | tok/s | decode step, ms | critical compute per token, ms | compute summed over devices per token, ms | per rank: compute, all-reduce wait, ms per step | identical |")
    print("|---|---|---|---|---|---|---|")
    for x in rows:
        per = "; ".join(f'{v["host"]} {v["compute_ms"]:.1f}, {v["allreduce_wait_ms"]:.1f}' for v in x["ranks"].values())
        print(f'| {x["run"]} | {x["tok_s"]} | {x["decode_step_ms"]} | {x["critical_compute_ms_per_token"]} | {x["compute_summed_ms_per_token"]} | {per} | {x["identical"]} |')
    os.makedirs(OUT, exist_ok=True)
    old = []
    if os.path.exists(OUT + "/table.json"):
        old = [o for o in json.load(open(OUT + "/table.json")) if o["run"] not in {x["run"] for x in rows}]
    json.dump(sorted(old + rows, key=lambda o: o["run"]), open(OUT + "/table.json", "w"), indent=1)


main()
