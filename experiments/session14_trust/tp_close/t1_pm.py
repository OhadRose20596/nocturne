"""Part 6, T1 on a Mac: the GPU and CPU clocks per series from a powermetrics text file taken beside t1_gap.py.
Usage: PY t1_pm.py POWERMETRICS.txt DIR   (prints Markdown, writes DIR/pm_samples.csv and DIR/t1_pm.json)"""
import csv, datetime, glob, json, os, re, statistics, sys

HEAD = re.compile(r"\*\*\* Sampled system activity \((.+?)\) \(([\d.]+)ms elapsed\)")
NUM = {"gpu_mhz": r"GPU HW active frequency: (\d+) MHz", "gpu_active_pct": r"GPU HW active residency:\s+([\d.]+)%", "gpu_mw": r"GPU Power: (\d+) mW",
       "cpu_mw": r"CPU Power: (\d+) mW", "e_mhz": r"E-Cluster HW active frequency: (\d+) MHz", "e_idle_pct": r"E-Cluster idle residency:\s+([\d.]+)%",
       "s_mhz": r"[PS]-Cluster HW active frequency: (\d+) MHz", "s_idle_pct": r"[PS]-Cluster idle residency:\s+([\d.]+)%"}
NUM = {k: re.compile(v) for k, v in NUM.items()}
RES = re.compile(r"GPU HW active residency:[^(]*\((.*)\)")


def samples(path):
    """One dict per sample. The header has whole seconds only, so a sample's time is its second plus its place among the samples of that second."""
    out, cur = [], None
    for line in open(path, errors="replace"):
        m = HEAD.search(line)
        if m:
            sec = datetime.datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y %z").timestamp()
            cur = {"sec": sec, "elapsed_ms": float(m.group(2))}
            out.append(cur)
            continue
        if cur is None:
            continue
        for k, rx in NUM.items():
            m = rx.match(line)
            if m:
                cur[k] = float(m.group(1))
        m = RES.match(line)
        if m:
            cur["gpu_res"] = {int(a): float(b) for a, b in re.findall(r"(\d+) MHz:\s*([\d.]+)%", m.group(1))}
    by = {}
    for s in out:
        by.setdefault(s["sec"], []).append(s)
    for sec, group in by.items():
        for i, s in enumerate(group):
            s["t"] = sec + i / len(group)
    return out


def med(xs):
    return round(statistics.median(xs), 1) if xs else None


def main():
    pm, d = sys.argv[1], sys.argv[2]
    ss = samples(pm)
    keys = ["t", "elapsed_ms", "gpu_mhz", "gpu_active_pct", "gpu_mw", "cpu_mw", "e_mhz", "e_idle_pct", "s_mhz", "s_idle_pct"]
    with open(os.path.join(d, "pm_samples.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for s in ss:
            w.writerow([round(s[k], 3) if isinstance(s.get(k), float) else "" for k in keys])
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "t1_*.json"))):
        if f.endswith(("_short.json", "t1_table.json", "t1_pm.json")):
            continue
        j = json.load(open(f))
        print(f'\n### {j["host"]}, {j["device"]}, {j["shape_file"]}, share {j["share"]}, powermetrics every {med([s["elapsed_ms"] for s in ss])} ms ({len(ss)} samples)\n')
        print("| mode | gap asked, ms | piece median, ms | factor | samples | GPU clock when active, MHz | share of GPU time by clock | GPU active, % | GPU mW | CPU mW | fast cluster MHz | fast cluster idle, % | E cluster MHz |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for s in j["series"]:
            w = [x for x in ss if s["wall_start"] <= x["t"] <= s["wall_end"]]
            res = {}
            for x in w:
                for mhz, pct in x.get("gpu_res", {}).items():
                    res[mhz] = res.get(mhz, 0.0) + pct
            tot = sum(res.values())
            dist = " ".join(f"{m}:{100 * v / tot:.0f}%" for m, v in sorted(res.items()) if tot and 100 * v / tot >= 3)
            col = lambda k: med([x[k] for x in w if k in x])
            row = {"host": j["host"], "shape": j["shape_file"], "mode": s["mode"], "gap_ms": s["gap_ms"], "piece_ms": s["all"]["piece"]["median"], "factor": s["factor"]["piece"],
                   "samples": len(w), "gpu_mhz": col("gpu_mhz"), "gpu_clock_share": dist, "gpu_active_pct": col("gpu_active_pct"), "gpu_mw": col("gpu_mw"), "cpu_mw": col("cpu_mw"),
                   "s_mhz": col("s_mhz"), "s_idle_pct": col("s_idle_pct"), "e_mhz": col("e_mhz")}
            rows.append(row)
            print(f'| {row["mode"]} | {row["gap_ms"]:g} | {row["piece_ms"]:.2f} | {row["factor"]:.2f} | {row["samples"]} | {row["gpu_mhz"]} | {dist} | {row["gpu_active_pct"]} | {row["gpu_mw"]} | {row["cpu_mw"]} | {row["s_mhz"]} | {row["s_idle_pct"]} | {row["e_mhz"]} |')
    json.dump(rows, open(os.path.join(d, "t1_pm.json"), "w"), indent=1)


main()
