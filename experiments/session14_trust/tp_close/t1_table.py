"""Part 6, T1: the table of a device from the files of t1_gap.py, with the GPU clock per series where nvidia-smi sampled it.
Usage: PY t1_table.py DIR [DIR ...]   (prints Markdown, writes DIR/t1_table.json)"""
import csv, datetime, glob, json, os, statistics, sys


def clocks(path, at):
    """[(epoch seconds, sm MHz, mem MHz, pstate, watts, util)] from the nvidia-smi file; the zone is that of the run's own stamp."""
    if not os.path.exists(path):
        return []
    tz = datetime.datetime.strptime(at, "%Y-%m-%dT%H:%M:%S%z").tzinfo
    out = []
    for r in csv.reader(open(path)):
        try:
            t = datetime.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
            num = lambda x: float(x) if x.strip().replace(".", "", 1).isdigit() else None
            out.append((t, num(r[1]), num(r[2]), r[3].strip(), num(r[4]), num(r[5])))
        except (ValueError, IndexError):
            continue
    return out


def main():
    for d in sys.argv[1:]:
        rows = []
        for f in sorted(glob.glob(os.path.join(d, "t1_*.json"))):
            if f.endswith(("_short.json", "t1_table.json")):
                continue
            j = json.load(open(f))
            smi = clocks(f.replace(".json", "_smi.csv"), j["at"])
            print(f'\n### {j["host"]}, {j["device"]}, {j["shape_file"]}, share {j["share"]} ({j.get("gpu") or "Apple GPU"}, torch {j["torch"]}, {j["at"]})\n')
            print("| mode | gap asked, ms | waited, ms | piece median, ms | piece p90 | factor | issue, ms | sync, ms | host CPU in issue, ms | reduce, ms | GPU clock median, MHz | state | watts |")
            print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
            for s in j["series"]:
                a = s["all"]
                w = [x for x in smi if s["wall_start"] <= x[0] <= s["wall_end"]]
                sm = [x[1] for x in w if x[1] is not None]
                ps = sorted({x[3] for x in w})
                pw = [x[4] for x in w if x[4] is not None]
                row = {"host": j["host"], "device": j["device"], "shape": j["shape_file"], "mode": s["mode"], "gap_ms": s["gap_ms"], "waited_ms": a["gap"]["median"], "piece_ms": a["piece"]["median"],
                       "piece_p90": a["piece"]["p90"], "factor": s["factor"]["piece"], "issue_ms": a["issue"]["median"], "sync_ms": a["sync"]["median"], "cpu_issue_ms": a["cpu_issue"]["median"],
                       "reduce_ms": a["reduce"]["median"], "clock_mhz": statistics.median(sm) if sm else None, "clock_min": min(sm) if sm else None, "clock_max": max(sm) if sm else None,
                       "pstates": ps, "watts": statistics.median(pw) if pw else None, "smi_samples": len(w)}
                rows.append(row)
                ck = f'{row["clock_mhz"]:.0f} ({row["clock_min"]:.0f} to {row["clock_max"]:.0f})' if sm else ""
                print(f'| {s["mode"]} | {s["gap_ms"]:g} | {row["waited_ms"]:.2f} | {row["piece_ms"]:.2f} | {row["piece_p90"]:.2f} | {row["factor"]:.2f} | {row["issue_ms"]:.2f} | {row["sync_ms"]:.2f} | {row["cpu_issue_ms"]:.2f} | {row["reduce_ms"]:.2f} | {ck} | {" ".join(ps)} | {row["watts"] if pw else ""} |')
        json.dump(rows, open(os.path.join(d, "t1_table.json"), "w"), indent=1)


main()
