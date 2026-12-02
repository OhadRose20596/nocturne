"""Session 11 part 1, verify step 3: every new flag against its base run on the M5 loopback. Reads the records, writes flag_check.json.
Usage: [PRE=LF] ~/dev/nocturne-torch/bin/python experiments/session11_measure/check_flags.py [pp3 tp3]   (repository root, after loopback_series.sh)"""
import json
import os
import sys
import time
from pathlib import Path

from nocturne.engines.torch_tp import recorder

S = Path("experiments/session11_measure")
PRE = os.environ.get("PRE", "LF")
FRAME_KEYS = ("predicted", "prefill_predicted", "prefill_measured", "prefill_chunks", "decode_steps", "measured_per_step", "bytes_per_step")
STATES = ("compute", "transfer", "net_wait", "peer_wait", "idle")


def rec(rid):
    return json.loads((S / "runs" / rid / "record.json").read_text())


def data_links(frames):
    return {k: v for k, v in frames["per_link_per_step"].items() if "ctl" not in k}


def tokens(r):
    return {p["id"]: p["tokens"] for p in r["prompts"]}


def same_inference(r, base):
    """The checks every flagged run must pass against its base: the same tokens, frames and bytes of the counted requests."""
    c = (r.get("correctness") or {}).get(base["run_id"]) or {}
    out = {
        "completed": r["outcome"] == "completed",
        "tokens_identical": tokens(r) == tokens(base),
        "first_logits_identical": c.get("logit_maxdiff") == 0.0,
        "criterion_met": bool(c.get("criterion_met")),
        "frames_equal": all(r["frames"].get(k) == base["frames"].get(k) for k in FRAME_KEYS),
        "data_links_per_step_equal": data_links(r["frames"]) == data_links(base["frames"]),
        "counted_tokens_equal": r["throughput"]["tokens"] == base["throughput"]["tokens"],
    }
    out["ok"] = all(out.values())
    return out


def partition_exact(r):
    part = (r.get("timeline") or {}).get("partition")
    if not part:
        return None
    worst = 0
    for row in part["per_device"].values():
        for w in ("window", "prefill", "decode"):
            x = row[w]
            worst = max(worst, abs(sum(x["ns"][s] for s in STATES) - x["window_ns"]), abs(x["sum_ns"] - x["window_ns"]))
            if not x["exact"]:
                worst = max(worst, 1)
    return {"exact": worst == 0 and bool(part["exact"]), "worst_ns": worst, "devices": len(part["per_device"])}


def outside_window(r):
    """Every recorded phase span must end before the inference window starts or start after it ends."""
    ph = r.get("phases") or {}
    if not ph.get("recorded"):
        return None
    a, b = ph["inference"]["start_ns"], ph["inference"]["end_ns"]
    inside = [f"{s['name']}@{s['rank']}" for s in ph["spans"] if s["end_ns"] > a and s["start_ns"] < b]
    co = min(ph["spans"], key=lambda s: s["start_ns"])["rank"]          # the first span of a run is the coordinator's
    ships = [s for s in ph["spans"] if s["name"] == "ship"]
    names = sorted({s["name"] for s in ph["spans"]})
    probe = [s for s in ph["spans"] if s["name"] == "link_probe"]
    return {"spans": len(ph["spans"]), "names": names, "inside_inference": inside,
            "ship_spans_are_the_coordinators": all(s["rank"] == co and s.get("to") not in (None, co) for s in ships),
            "setup_ends_at_the_window": ph["setup"]["end_ns"] == a,
            "ok": not inside and all(s["rank"] == co and s.get("to") not in (None, co) for s in ships) and ph["setup"]["end_ns"] == a
            and "tokenizer" in names,
            "probe_spans": len(probe), "probe_ms_before_inference": [round((a - s["end_ns"]) / 1e6, 1) for s in probe],
            "setup_ms": ph["setup"]["ms"], "inference_ms": ph["inference"]["ms"], "teardown_ms": (ph.get("teardown") or {}).get("ms")}


def shipped(r):
    ranks = (r.get("shipping") or {}).get("ranks") or {}
    return {k: v.get("shipped_bytes") for k, v in sorted(ranks.items())}


def span_cost_ns(n=200000):
    """Cost of one recorded phase span, and of the same call with no recorder (the path of a run without --timeline)."""
    rc = recorder.Recorder("s0/0", 0, "m5", "cpu")
    t = time.perf_counter_ns()
    for _ in range(n):
        with recorder.phase_span(rc, "x"):
            pass
    on = (time.perf_counter_ns() - t) / n
    t = time.perf_counter_ns()
    for _ in range(n):
        with recorder.phase_span(None, "x"):
            pass
    off = (time.perf_counter_ns() - t) / n
    return {"recorded_ns": round(on), "no_recorder_ns": round(off), "n": n}


def placement(p):
    out = {"runs": {}}
    sb, big = rec(f"{PRE}_{p}_s_base"), rec(f"{PRE}_{p}_base")
    out["base_tokens_per_s"] = {"small": sb["throughput"]["tokens_per_s"], "full": big["throughput"]["tokens_per_s"]}
    for rid, base in ([(f"{PRE}_{p}_s_{x}", sb) for x in ("tl", "probe", "warm", "net", "cold", "tl2")]
                      + [(f"{PRE}_{p}_wl", big)] + [(f"{PRE}_{p}_all_r{i}", big) for i in (1, 2, 3)]):
        r = rec(rid)
        a = r["args"]
        row = {"flags": " ".join(f"--{k.replace('_', '-')}" + ("" if a[k] is True else f" {a[k]}") for k in
                                 ("timeline", "link_probe", "warmup", "workload", "network", "cold_cache") if a.get(k)),
               "base": base["run_id"], "same": same_inference(r, base), "tokens_per_s": r["throughput"]["tokens_per_s"],
               "partition": partition_exact(r), "phases": outside_window(r), "shipped_bytes": shipped(r),
               "engine_sha256": sorted({h.get("engine_sha256") for h in r["preflight"]["hosts"].values()}),
               "cache": r["config"]["cache"], "has_card": (S / "runs" / rid / "run_card.html").is_file()}
        if r.get("warmup"):
            w = r["warmup"]
            marked = [q for q in r["requests"] if q.get("warmup")]
            row["warmup"] = {"n": w["n"], "tokens": w["tokens"], "marked_requests": len(marked),
                             "counted_requests": len(r["requests"]) - len(marked), "prompts_in_record": len(r["prompts"]),
                             "ok": w["n"] == len(marked) and len(r["prompts"]) == len(base["prompts"])
                             and not any(q["rid"].startswith("warmup") for q in r["requests"] if not q.get("warmup"))}
        if r.get("link_probe"):
            lp = r["link_probe"]
            row["link_probe"] = {"links": len(lp["links"]), "probe_s": lp["probe_s"],
                                 "mb_per_s": [round(x[d]["mb_per_s"], 1) for x in lp["links"] for d in ("out", "back")],
                                 "rtt_min_ms": [round(x["rtt_min_ns"] / 1e6, 3) for x in lp["links"]]}
        if r.get("cold_cache"):
            cc = r["cold_cache"]
            row["cold_cache"] = {"hosts": cc["hosts"], "ok": all(h["removed"] and h["bytes"] > 0 for h in cc["hosts"].values())
                                 and all(v and v > 0 for v in row["shipped_bytes"].values()) and r["config"]["cache"] == "cold"
                                 and not Path(cc["dir"]).expanduser().exists()}
        if r["config"]["workload"].get("file"):
            row["workload"] = {k: r["config"]["workload"].get(k) for k in ("name", "id", "file")}
        out["runs"][rid] = row
    tl2 = out["runs"][f"{PRE}_{p}_s_tl2"]
    hashes = sorted({h for row in out["runs"].values() for h in row["engine_sha256"]}
                    | {h.get("engine_sha256") for b in (sb, big) for h in b["preflight"]["hosts"].values()})
    out["engine_sha256"] = hashes
    out["warm_after_cold"] = {"shipped_bytes": tl2["shipped_bytes"], "cache": tl2["cache"],
                              "ok": all(v == 0 for v in tl2["shipped_bytes"].values()) and tl2["cache"] == "warm"}
    return out


def main():
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "prefix": PRE, "phase_span_cost": span_cost_ns(), "placements": {p: placement(p) for p in sys.argv[1:] or ("pp3", "tp3")}}
    bad = []
    for p, pl in res["placements"].items():
        if len(pl["engine_sha256"]) != 1:
            bad.append(f"{p}: the runs are not all from one engine version: {pl['engine_sha256']}")
        if not pl["warm_after_cold"]["ok"]:
            bad.append(f"{p}: warm run after the cold run shipped bytes")
        for rid, row in pl["runs"].items():
            for k in ("same", "partition", "phases", "warmup", "cold_cache"):
                v = row.get(k)
                if v is not None and not v.get("ok", v.get("exact")):
                    bad.append(f"{rid}: {k} {json.dumps(v)[:300]}")
            if "--timeline" in row["flags"] and not (row["partition"] and row["has_card"]):
                bad.append(f"{rid}: timeline run without partition or card")
            print(f"{rid:22s} same {row['same']['ok']!s:5s} {row['tokens_per_s']:.3f} tok/s  partition {row['partition'] and row['partition']['exact']!s:5s} "
                  f"spans in window {row['phases'] and len(row['phases']['inside_inference'])!s:5s} cache {row['cache']}")
    res["failed"] = bad
    (S / "flag_check.json").write_text(json.dumps(res, indent=1) + "\n")
    print("phase span cost", res["phase_span_cost"])
    print("FAILED:\n  " + "\n  ".join(bad) if bad else "all checks hold")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
