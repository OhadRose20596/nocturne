"""Part 5 (away run): the table of the runs between two homes, and copies of their records with the two homes' public addresses replaced by names.
Usage: ~/dev/nocturne-torch/bin/python experiments/session14_trust/aw_table.py  (writes away/table.json, away/table.md, away/records/)"""
import glob, hashlib, ipaddress, json, os, re, statistics

S = "experiments/session14_trust"
ADDR = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def is_global(a):
    try:
        return ipaddress.ip_address(a).is_global
    except ValueError:
        return False


def homes(r):
    net = r["network"]
    names = {str(net["tracker"]).rsplit(":", 1)[0]: "HOME_PUBLIC_ADDR"}
    for h, c in sorted((net.get("candidates") or {}).items()):
        o = (c or {}).get("observed")
        if o and is_global(o) and o not in names:
            names[o] = "LIOR_PUBLIC_ADDR"
    for h, m in sorted((net.get("mapping") or {}).items()):
        o = (m or {}).get("router_external")
        if o and is_global(o) and o not in names:
            names[o] = "LIOR_PUBLIC_ADDR"
    return names


def row(d):
    r = json.load(open(d + "/record.json"))
    net, tl, t = r["network"], r["timeline"], r["throughput"]
    pairs = {}
    for p in net["paths"]:
        k = " - ".join(p["hosts"])
        label = p["path"] + (" (on the Air)" if p.get("relay_local") else "")
        pairs.setdefault(k, {})[p["kind"]] = label
    probe = {}
    for l in r["link_probe"]["links"]:
        if l["ch"] == "c" and any(x["a_host"] == l["a_host"] and x["b_host"] == l["b_host"] and x["ch"] != "c" for x in r["link_probe"]["links"]):
            continue
        probe[f'{l["a_host"]} - {l["b_host"]}'] = {"rtt_ms": round(l["rtt_median_ns"] / 1e6, 1), "out_mb_s": round(l["out"]["mb_per_s"], 1), "back_mb_s": round(l["back"]["mb_per_s"], 1)}
    per = tl["per_rank_ms_per_step"]
    c = next(iter(r["correctness"].values()))
    ship = r["shipping"]["ranks"]
    maps = {}
    for h, m in net["mapping"].items():
        cl = m.get("cleanup") or {}
        maps[h] = {"backend": m.get("backend"), "mapped": cl.get("mapped"), "left": cl.get("left"), "clean": cl.get("clean"), "entries_before": cl.get("entries_before"), "entries_after": cl.get("entries_after")}
    return {
        "run": r["run_id"], "date": r["date"], "git": r["git"]["sha"][:7], "dirty": r["git"]["dirty"], "model": r["model"]["key"], "split": r["config"]["split"],
        "hosts": [x["host"] for x in per.values()], "slots": r["overlap"]["slots"], "steps": net["steps"], "paths": pairs, "probe": probe,
        "tokens": t["tokens"], "tok_s": round(t["tokens_per_s"], 2), "wall_s": round(t["wall_s"], 1),
        "step_ms": round(per["s0/0"]["total_ms"], 1) if r["overlap"]["slots"] == 1 else None,
        "compute_ms": {v["host"]: round(v["compute"], 1) for v in per.values()},
        "allreduce_wait_ms": {v["host"]: round(v["allreduce_wait"], 1) for v in per.values() if v.get("allreduce_wait")},
        "critical_compute_ms_per_token": round(tl["critical"]["critical_compute_s_per_token"] * 1e3, 1),
        "frames_per_step": r["frames"]["measured_per_step"], "bytes_per_step": r["frames"]["bytes_per_step"],
        "shipped_bytes": {k: v["shipped_bytes"] for k, v in ship.items()}, "cache_bytes": {k: v["cache_bytes"] for k, v in ship.items()},
        "identical": f'{c["identical"]} of {c["of"]}', "criterion_met": c["criterion_met"], "reference": c["reference"],
        "setup_s": round(r["phases"]["setup"]["ms"] / 1e3, 1), "final_gap_s": round(net["final"]["gap_s"], 2), "before_first_request": net["final"]["before_first_request"],
        "relayed_links": net.get("relayed_links"), "mapping": maps,
    }


def main():
    os.makedirs(f"{S}/away/records", exist_ok=True)
    rows, sums = [], []
    for d in sorted(glob.glob(f"{S}/runs/AW_net_*"), key=lambda d: json.load(open(d + "/record.json"))["date"]):
        rows.append(row(d))
        raw = open(d + "/record.json").read()
        names = homes(json.loads(raw))
        red = raw
        for a, n in names.items():
            red = red.replace(a, n)
        left = sorted({a for a in ADDR.findall(red) if is_global(a) and not a.startswith("17.")})
        assert not left, (d, len(left))
        open(f"{S}/away/records/{os.path.basename(d)}.record.json", "w").write(red)
        for f in ("record.json", "job.json"):
            sums.append(f'{hashlib.sha256(open(d + "/" + f, "rb").read()).hexdigest()}  runs/{os.path.basename(d)}/{f}')
    open(f"{S}/away/records/SHA256SUMS", "w").write("\n".join(sums) + "\n")
    json.dump(rows, open(f"{S}/away/table.json", "w"), indent=1)
    out = ["| run | split, K | path per pair (control link, data link) | round trip per pair, ms | shipped | tokens | workload tok/s | decode step, ms | compute per step, ms | identity |", "|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        paths = "; ".join(f'{k}: {v.get("control", "none")}, {v.get("data", "none")}' if v.get("control") != v.get("data") else f'{k}: {v.get("control")}' for k, v in x["paths"].items())
        rtt = "; ".join(f'{k} {v["rtt_ms"]}' for k, v in x["probe"].items())
        sh = sum(x["shipped_bytes"].values())
        comp = ", ".join(f"{h} {v}" for h, v in x["compute_ms"].items())
        out.append(f'| {x["run"]} | {x["split"].upper()}{len(x["hosts"])}, {x["slots"]} | {paths} | {rtt} | {sh / 1e9:.3f} GB | {x["tokens"]} | {x["tok_s"]:.2f} | {x["step_ms"] or ""} | {comp} | {x["identical"]} |')
    open(f"{S}/away/table.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    g = {}
    for x in rows:
        g.setdefault(x["run"].rsplit("_r", 1)[0], []).append(x["tok_s"])
    for k, v in g.items():
        print(k, v, "mean", round(statistics.mean(v), 2))


main()
