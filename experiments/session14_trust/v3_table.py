"""Session 14 part 2, V3: one row per run of the TP ladder, from the run folders and the floor files.
Usage: PYTHONPATH=. .venv/bin/python experiments/session14_trust/v3_table.py [--json OUT] [run id prefix, default V3_]"""
import glob, json, statistics, sys
from pathlib import Path
from nocturne.engines.torch_tp import timeline, tpcost

T = Path("experiments/session14_trust")
PARTS = ("compute", "sync", "copy_out", "send", "net_wait", "peer_wait", "copy_back", "total")


def row(d: Path) -> dict | None:
    rec = json.loads((d / "record.json").read_text())
    if rec.get("outcome") != "completed":
        return {"run": d.name, "outcome": rec.get("outcome")}
    rq = [q for q in rec["requests"] if not q.get("warmup")]
    ttft = sum(q["first_token_mono_ns"] - q["t0_mono_ns"] for q in rq) / 1e9
    dec = sum(q["t1_mono_ns"] - q["first_token_mono_ns"] for q in rq) / 1e9
    steps = sum(q["n_gen"] - 1 for q in rq)
    out = {"run": d.name, "outcome": "completed", "tokens_per_s": rec["throughput"]["tokens_per_s"], "wall_s": rec["throughput"]["wall_s"],
           "ttft_sum_s": ttft, "decode_s": dec, "decode_steps": steps, "step_ms": 1000 * dec / steps,
           "bytes_per_step": (rec.get("frames") or {}).get("bytes_per_step"), "frames_per_step": (rec.get("frames") or {}).get("measured_per_step"),
           "timeline": bool(rec["args"].get("timeline")), "identity": next((c for c in [rec.get("identity"), rec.get("criterion")] if c), None),
           "links": [{"pair": f'{l["a_host"]}-{l["b_host"]}', "ch": l.get("ch"), "rtt_median_ms": l["rtt_median_ns"] / 1e6,
                      "out_mb_s": l["out"]["mb_per_s"], "back_mb_s": l["back"]["mb_per_s"]} for l in (rec.get("link_probe") or {}).get("links", [])]}
    if out["timeline"]:
        run = timeline.load(d, rec.get("clock"))
        c = timeline.critical_compute(run, rec["requests"])
        out.update(compute_sum_s=c["compute_sum_s"], critical_s=c["critical_compute_s"], critical_decode_s=c["decode_s"], critical_prefill_s=c["prefill_s"],
                   critical_decode_ms_per_step=1000 * c["decode_s"] / c["decode_steps"], window_s=c["window_s"], critical_by_device=c["per_device_s"],
                   complete=c["complete"])
        try:
            data = tpcost.collect(run, rec.get("requests"), rec.get("clock"))
            out["tpcost"] = {g: {rk: {"host": v["host"], "device": v["device"], "n_decode": v["decode"]["n"],
                                      **{p: [v["decode"][p]["median_ms"], v["decode"][p]["p90_ms"], v["decode"][p]["mean_ms"]] for p in PARTS if p in v["decode"]}}
                                 for rk, v in grp["ranks"].items() if v.get("decode")} for g, grp in data["groups"].items()}
            first = next(iter(next(iter(out["tpcost"].values())).values()), None) if out["tpcost"] else None
            if first:
                out["allreduces_per_decode_step"] = first["n_decode"] / c["decode_steps"]
        except Exception as e:      # noqa: BLE001 - a run with no TP group has no all-reduce
            out["tpcost"] = {"none": f"{type(e).__name__}: {e}"[:120]}
    return out


def floors() -> dict:
    out = {}
    for f in sorted(glob.glob(str(T / "v3" / "floor_*.json"))):
        j = json.loads(Path(f).read_text())
        o = j["ours"]
        out[Path(f).stem[6:]] = {"per_exchange_ms": o["per_exchange_us"] / 1e3, "round_median_ms": o["median_ms"], "round_p10_ms": o["p10_ms"],
                                 "round_p90_ms": o["p90_ms"], "at": j.get("at")}
    return out


def main(argv) -> int:
    js = argv[argv.index("--json") + 1] if "--json" in argv else None
    pre = next((a for a in argv if not a.startswith("--") and a != js), "V3_")
    rows = [row(Path(d)) for d in sorted(glob.glob(str(T / "runs" / (pre + "*")))) if (Path(d) / "record.json").exists()]
    fl = floors()
    for r in rows:
        if r.get("outcome") != "completed":
            print(f'{r["run"]}: {r.get("outcome")}'); continue
        s = f'{r["run"]}: {r["tokens_per_s"]:.3f} tok/s, wall {r["wall_s"]:.0f} s, first tokens {r["ttft_sum_s"]:.1f} s, step {r["step_ms"]:.0f} ms, bytes/step {r["bytes_per_step"]}'
        if r["timeline"]:
            s += (f', all-reduces/step {r.get("allreduces_per_decode_step", 0):.1f}, compute sum {r["compute_sum_s"]:.1f} s, critical {r["critical_s"]:.1f} s '
                  f'({r["critical_decode_ms_per_step"]:.0f} ms per decode step), window {r["window_s"]:.0f} s')
        print(s)
        for g, ranks in (r.get("tpcost") or {}).items():
            for rk, v in ranks.items() if isinstance(ranks, dict) else ():
                print(f'    {rk} {v["host"]} {v["device"]}: ' + ", ".join(f'{p} {v[p][0]:.2f} ({v[p][1]:.2f}; mean {v[p][2]:.2f})' for p in PARTS if p in v))
    for k, v in fl.items():
        print(f'floor {k}: {v["per_exchange_ms"]:.2f} ms per exchange (round p10 {v["round_p10_ms"]:.0f}, p90 {v["round_p90_ms"]:.0f} ms) at {v["at"]}')
    if js:
        Path(js).write_text(json.dumps({"runs": rows, "floors": fl}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
