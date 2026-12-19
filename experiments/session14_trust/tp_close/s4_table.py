"""Part 6, S4: device seconds per token and latency per token of one request, side by side, per configuration.
Usage: PY s4_table.py   (from the repository root; prints Markdown, writes tp_close/s4/table.json)
Latency per token: the time of the counted requests divided by their tokens (prefill included), so a run with three
requests in flight is read as one request sees it. Device seconds per token: the compute of every device in the
inference window divided by the tokens. Both are the median over the runs of a row."""
import glob, json, os, statistics

RUNS = "experiments/session14_trust/runs"
OUT = "experiments/session14_trust/tp_close/s4"
# model, label, run pattern, compute pieces per device per token, ms per exchange of the link (None: no link), how that number was read
ROWS = [
    ("7B", "one machine (M5), part 2", "V3_r0_single_m5_tl_r*", 1, None, ""),
    ("7B", "one machine (M5), today", "T6_7b_single_m5_r*", 1, None, ""),
    ("7B", "PP3, K 1, home Wi-Fi (part 2, V5)", "V5_k1_r*", 1, 4.7, "floor of the pairs with gtx; the Mac pair 7.6 to 18"),
    ("7B", "PP3, K 3, home Wi-Fi (part 2, V5)", "V5_k3_r*", 1, 4.7, "the same"),
    ("7B", "PP2, K 1, between homes (part 5, C2)", "AW_net_pp2_7b_ladder_r*", 1, 7.0, "half the round trip of 14 ms"),
    ("7B", "TP2 on one M5, loopback (rung 1)", "V3_r1_tp2_m5_loop_tl_r*", 57, 0.052, "floor"),
    ("7B", "TP2, M5 and gtx, home Wi-Fi (rung 5)", "V3_r5_tp2_m5_gtx_tl_r[12]", 57, 4.7, "floor"),
    ("7B", "TP2, M5 and Air, home Wi-Fi (rung 3)", "V3_r3_tp2_m5_air_21_7_tl_r*", 57, 17.0, "floor, the slow state of that link"),
    ("7B", "TP2, M5 and Air, between homes (part 5, C4)", "AW_net_tp2_7b_r1", 57, 7.9, "the wait of one all-reduce in the run, not a floor"),
    ("7B", "TP2, M5 and lior, Lior's Wi-Fi, today", "T6_7b_tp2_m5_lior_r*", 57, 5.0, "floor"),
    ("7B", "the same, both devices kept awake", "T6_7b_tp2_m5_lior_awake_r*", 57, 5.0, "floor"),
    ("1.5B", "one machine (M5), today", "T6_15b_single_m5_r*", 1, None, ""),
    ("1.5B", "one machine (M5) with the warmer beside it", "T6_15b_single_m5_warm_r*", 1, None, ""),
    ("1.5B", "one machine (lior), today", "T6_15b_single_lior_r*", 1, None, ""),
    ("1.5B", "TP2 on one M5, loopback (part 1, B4)", "B4_15b_tp2_tl_r*", 57, 0.052, "floor at hidden 3584"),
    ("1.5B", "TP2, M5 and lior, Lior's Wi-Fi, today", "T6_15b_tp2_m5_lior_r*", 57, 4.2, "floor"),
    ("1.5B", "the same, lior's GPU clock locked", "T6_15b_tp2_m5_lior_lgc_r*", 57, 4.2, "floor"),
    ("1.5B", "the same, clock locked and the warmer on the M5", "T6_15b_tp2_m5_lior_awake_r*", 57, 4.2, "floor"),
    ("1.5B", "TP2, M5 and lior, between homes (relay), plain", "T6N_15b_tp2_m5_lior_plain_r*", 57, 26.0, "the wait of one all-reduce in these runs, not a floor"),
    ("1.5B", "TP2, M5 and lior, between homes (relay), warmer on the M5", "T6N_15b_tp2_m5_lior_warm_r*", 57, 26.0, "the same"),
    ("1.5B", "TP2, M5 and lior, between homes (relay), lior's clock locked", "T6N_15b_tp2_m5_lior_lgc_r*", 57, 26.0, "the same"),
    ("1.5B", "TP2, M5 and lior, between homes (relay), both kept awake", "T6N_15b_tp2_m5_lior_awake_r*", 57, 26.0, "the same"),
]
ONE = {"7B": "one machine (M5), part 2", "1.5B": "one machine (M5), today"}


def one(d):
    r = json.load(open(d + "/record.json"))
    tl = r.get("timeline") or {}
    c = tl.get("critical") or {}
    reqs = [q for q in c.get("requests", []) if q.get("counted", True)]
    steps = sum(q["steps"] for q in reqs)
    if not steps or r.get("outcome") not in (None, "ok", "completed"):
        return None
    per = tl["per_rank_ms_per_step"]
    dev = sum(x["seconds"]["compute"] for x in tl["table"]["devices"])
    return {"run": os.path.basename(d), "tok_s": r["throughput"]["tokens_per_s"], "latency_ms": 1e3 * sum(q["time_s"] for q in reqs) / steps,
            "device_ms": 1e3 * dev / r["throughput"]["tokens"], "step_ms": max(v["total_ms"] for v in per.values()),
            "critical_ms": 1e3 * c.get("critical_compute_s_per_token", 0.0), "slots": (r.get("args") or {}).get("slots") or 1}


def main():
    med = lambda xs: statistics.median(xs)
    out = []
    for model, label, pat, pieces, x, how in ROWS:
        runs = [o for o in (one(d) for d in sorted(glob.glob(f"{RUNS}/{pat}")) if os.path.exists(d + "/record.json")) if o]
        if not runs:
            continue
        out.append({"model": model, "label": label, "runs": [o["run"] for o in runs], "n": len(runs), "pieces": pieces, "exchange_ms": x, "exchange_source": how,
                    "tok_s": round(med([o["tok_s"] for o in runs]), 2), "latency_ms": round(med([o["latency_ms"] for o in runs]), 1),
                    "device_ms": round(med([o["device_ms"] for o in runs]), 1), "step_ms": round(med([o["step_ms"] for o in runs]), 1),
                    "critical_ms": round(med([o["critical_ms"] for o in runs]), 1), "slots": runs[0]["slots"],
                    "step_min": round(min(o["step_ms"] for o in runs), 1), "step_max": round(max(o["step_ms"] for o in runs), 1)})
    ref = {m: next((o for o in out if o["label"] == ONE[m] and o["model"] == m), None) for m in ONE}
    for model in ("7B", "1.5B"):
        print(f"\n**{model} bf16**\n")
        print("| configuration | runs | pieces per device per token | latency per token, ms | against one machine | device seconds per token, ms | against one machine | tokens per second |")
        print("|---|---|---|---|---|---|---|---|")
        for o in out:
            if o["model"] != model:
                continue
            r = ref[model]
            o["latency_factor"] = round(o["latency_ms"] / r["latency_ms"], 2) if r else None
            o["device_factor"] = round(o["device_ms"] / r["device_ms"], 2) if r else None
            print(f'| {o["label"]} | {o["n"]} | {o["pieces"]} | {o["latency_ms"]} | {o["latency_factor"]} | {o["device_ms"]} | {o["device_factor"]} | {o["tok_s"]} |')
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(OUT + "/table.json", "w"), indent=1)


main()
