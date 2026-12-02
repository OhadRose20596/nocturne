"""Session 11 part 1, verify step 3: every new flag against its base run on the M5 loopback. Reads the records, writes flag_check.json.
Usage: [PRE=LI] ~/dev/nocturne-torch/bin/python experiments/session11_measure/check_flags.py [pp3 tp3]   (repository root, after loopback_series.sh)"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from nocturne.engines.torch_tp import recorder

S = Path("experiments/session11_measure")
PRE = os.environ.get("PRE", "LI")
FRAME_KEYS = ("predicted", "prefill_predicted", "prefill_measured", "prefill_chunks", "decode_steps", "measured_per_step", "bytes_per_step")
STATES = ("compute", "transfer", "net_wait", "peer_wait", "idle")
FLAGS = ("timeline", "link_probe", "warmup", "workload", "network", "cold_cache")
W1 = str(S / "workload_w1.json")
# what loopback_series.sh asks of every flagged run, by the end of its id. A flag that is not named is off.
PROBE_MIB, WARMUP_TOKENS = 8, 8          # the defaults of the operator, which the series does not change
INTENDED = {"s_tl": {"timeline": True}, "s_probe": {"link_probe": True}, "s_warm": {"warmup": 2}, "s_net": {"network": "loopback"},
            "s_cold": {"timeline": True, "cold_cache": True}, "s_tl2": {"timeline": True}, "wl": {"workload": W1},
            "all": {"timeline": True, "link_probe": True, "warmup": 1, "workload": W1, "network": "loopback"}}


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
    # the partition must be of the whole run: every planned rank under a device, every link's frames matched
    ranks = sorted(n for row in part["per_device"].values() for n in row["ranks"])
    whole = ranks == sorted(x["name"] for x in r["planned"]) and not part["unmatched_links"]
    return {"exact": worst == 0 and bool(part["exact"]) and whole, "worst_ns": worst, "devices": len(part["per_device"]), "ranks": ranks,
            "unmatched_links": part["unmatched_links"]}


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
    parts = [ph[k]["ms"] for k in ("setup", "inference", "post", "teardown") if ph.get(k)]
    whole = len(parts) == 4 and abs(sum(parts) - ph["run"]["ms"]) < 1e-3          # the four phases follow each other with no gap
    return {"spans": len(ph["spans"]), "names": names, "inside_inference": inside, "four_phases_cover_the_run": whole,
            "ship_spans_are_the_coordinators": all(s["rank"] == co and s.get("to") not in (None, co) for s in ships),
            "setup_ends_at_the_window": ph["setup"]["end_ns"] == a,
            "ok": not inside and all(s["rank"] == co and s.get("to") not in (None, co) for s in ships) and ph["setup"]["end_ns"] == a
            and "tokenizer" in names and "results" in names and whole,
            "probe_spans": len(probe), "probe_ms_before_inference": [round((a - s["end_ns"]) / 1e6, 1) for s in probe],
            "setup_ms": ph["setup"]["ms"], "inference_ms": ph["inference"]["ms"], "teardown_ms": (ph.get("teardown") or {}).get("ms")}


def expected_links(r):
    """The links of a run, from its frame counters and not from its probe block: the coordinator's control link to every
    other rank, and every pair of ranks with an open data link (the counters list every open link, also one that carried
    no frame). A data link is written (a, b, "d")."""
    names = [x["name"] for x in sorted(r["planned"], key=lambda x: x["gid"])]
    out = {(names[0], n, "c") for n in names[1:]}
    for k in r["frames"]["per_link_per_step"]:
        a, _, b = k.partition("->")
        if "ctl" not in k and a in names and b in names:
            out.add((*sorted((a, b), key=names.index), "d"))
    return sorted(out)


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
    out["base_flags"] = {b["run_id"]: {k: b["args"][k] for k in FLAGS + ("async_send", "prefill_chunk") if b["args"].get(k)}
                         | {k: b["args"][k] for k, v in (("slots", 1), ("tp_interleave", 1), ("link_probe_mib", PROBE_MIB)) if b["args"].get(k) != v}
                         for b in (sb, big)}     # a base run has no flag and no overlap option
    for rid, base in ([(f"{PRE}_{p}_s_{x}", sb) for x in ("tl", "probe", "warm", "net", "cold", "tl2")]
                      + [(f"{PRE}_{p}_wl", big)] + [(f"{PRE}_{p}_all_r{i}", big) for i in (1, 2, 3)]):
        r = rec(rid)
        a = r["args"]
        want = INTENDED["all" if "_all_r" in rid else rid.split(f"{PRE}_{p}_", 1)[1]]
        got = {k: a[k] for k in FLAGS if a.get(k)}
        # every other argument is the base run's: a flag that is not in FLAGS (slots, async send, probe size) is not changed by the series
        skip = set(FLAGS) | {"run_id", "reference"} | ({"subset", "tokens", "long", "fixed"} if want.get("workload") else set())
        other = sorted(k for k in set(a) | set(base["args"]) if k not in skip and a.get(k) != base["args"].get(k))
        row = {"flags": " ".join(f"--{k.replace('_', '-')}" + ("" if a[k] is True else f" {a[k]}") for k in
                                 FLAGS if a.get(k)),
               "intended": {"want": want, "got": got, "other_args_that_differ_from_the_base": other, "ok": got == want and not other},
               "base": base["run_id"], "same": same_inference(r, base), "tokens_per_s": r["throughput"]["tokens_per_s"],
               "partition": partition_exact(r), "phases": outside_window(r), "shipped_bytes": shipped(r),
               "engine_sha256": sorted({h.get("engine_sha256") or "" for h in r["preflight"]["hosts"].values()}),
               "cache": r["config"]["cache"], "has_card": (S / "runs" / rid / "run_card.html").is_file()}
        # every block a flag asks for must be in the record: a flag that silently did nothing is a failure
        asked = {"warmup": bool(want.get("warmup")), "link_probe": bool(want.get("link_probe")), "cold_cache": bool(want.get("cold_cache")),
                 "phases": bool(want.get("timeline")), "partition": bool(want.get("timeline"))}
        have = {"warmup": r.get("warmup"), "link_probe": r.get("link_probe"), "cold_cache": (r.get("cold_cache") or {}).get("hosts"),
                "phases": (r.get("phases") or {}).get("recorded"), "partition": (r.get("timeline") or {}).get("partition")}
        row["missing_blocks"] = sorted(k for k, on in asked.items() if on and not have[k])
        row["unasked_blocks"] = sorted(k for k, on in asked.items() if not on and have[k])
        if r.get("warmup"):
            w = r["warmup"]
            marked = [q for q in r["requests"] if q.get("warmup")]
            row["warmup"] = {"n": w["n"], "tokens": w["tokens"], "marked_requests": len(marked),
                             "counted_requests": len(r["requests"]) - len(marked), "prompts_in_record": len(r["prompts"]),
                             "ok": w["n"] == len(marked) == want.get("warmup") and w["tokens"] == w["n"] * WARMUP_TOKENS
                             and len(r["prompts"]) == len(base["prompts"])
                             and not any(q["rid"].startswith("warmup") for q in r["requests"] if not q.get("warmup"))}
        if r.get("link_probe"):
            lp = r["link_probe"]
            probed = sorted((x["a"], x["b"], "c" if x["ch"] == recorder.CH_CTL else "d") for x in lp["links"])
            row["link_probe"] = {"links": len(lp["links"]), "probe_s": lp["probe_s"], "expected_links": len(expected_links(r)),
                                 "ok": probed == [tuple(x) for x in expected_links(r)] and lp["mib"] == a["link_probe_mib"] == PROBE_MIB
                                 and all(x[d]["bytes"] >= lp["mib"] << 20 and x[d]["mb_per_s"] > 0 for x in lp["links"] for d in ("out", "back")),
                                 "mb_per_s": [round(x[d]["mb_per_s"], 1) for x in lp["links"] for d in ("out", "back")],
                                 "rtt_min_ms": [round(x["rtt_min_ns"] / 1e6, 3) for x in lp["links"]]}
        if r.get("cold_cache"):
            cc = r["cold_cache"]
            row["cold_cache"] = {"hosts": cc["hosts"], "dir": cc["dir"],
                                 "ok": bool(cc["hosts"]) and all(h["removed"] and h["bytes"] > 0 for h in cc["hosts"].values())
                                 and cc["dir"].rsplit("/", 1)[-1].startswith(rid + ".") and cc["dir"].rsplit("/", 1)[-1] != rid
                                 and all(v and v > 0 for v in row["shipped_bytes"].values()) and r["config"]["cache"] == "cold"
                                 and not Path(cc["dir"]).expanduser().exists()}
        row["workload"] = {k: r["config"]["workload"].get(k) for k in ("name", "id", "file", "source")}
        row["workload"]["ok"] = row["workload"]["source"] == "record" and row["workload"]["id"] == base["config"]["workload"]["id"]
        if want.get("workload"):       # the file the series names is the file the record holds, by its bytes
            row["workload"]["file_sha256"] = r["config"]["workload"].get("file_sha256")
            row["workload"]["ok"] = row["workload"]["ok"] and row["workload"]["file_sha256"] == hashlib.sha256(Path(want["workload"]).read_bytes()).hexdigest()
        row["network"] = {"asked": want.get("network"), "config": r["config"].get("network"), "ok": r["config"].get("network") == want.get("network")}
        out["runs"][rid] = row
    tl2 = out["runs"][f"{PRE}_{p}_s_tl2"]
    hashes = sorted({h for row in out["runs"].values() for h in row["engine_sha256"]}
                    | {h.get("engine_sha256") or "" for b in (sb, big) for h in b["preflight"]["hosts"].values()})
    out["engine_sha256"] = hashes
    out["warm_after_cold"] = {"shipped_bytes": tl2["shipped_bytes"], "cache": tl2["cache"],
                              "ok": all(v == 0 for v in tl2["shipped_bytes"].values()) and tl2["cache"] == "warm"}
    return out


def main():
    res = {"date": time.strftime("%Y-%m-%d %H:%M"), "prefix": PRE, "phase_span_cost": span_cost_ns(), "placements": {p: placement(p) for p in sys.argv[1:] or ("pp3", "tp3")}}
    bad = []
    res["engine_sha256"] = sorted({h or "" for pl in res["placements"].values() for h in pl["engine_sha256"]})
    if len(res["engine_sha256"]) != 1 or not res["engine_sha256"][0]:      # across the placements too: the series is one comparison
        bad.append(f"the runs are not all from one engine version: {res['engine_sha256']}")
    for p, pl in res["placements"].items():
        for rid, got in pl["base_flags"].items():
            if got:
                bad.append(f"{rid}: a base run with flags {got}")
        if not pl["warm_after_cold"]["ok"]:
            bad.append(f"{p}: warm run after the cold run shipped bytes")
        for rid, row in pl["runs"].items():
            if row["missing_blocks"] or row["unasked_blocks"]:
                bad.append(f"{rid}: asked for and missing {row['missing_blocks']}, present and not asked for {row['unasked_blocks']}")
            for k in ("intended", "same", "partition", "phases", "warmup", "link_probe", "cold_cache", "workload", "network"):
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
