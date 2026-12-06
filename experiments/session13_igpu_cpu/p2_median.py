"""Session 13 part 2, A3: the median of the repeated profiles of every host and mode, as files for plan --auto --profiles.
Usage: p2_median.py <phase_a folder> <model key> [--factor m5=1.293,air=1.241,gtx=1.076] [--surface-fit phase_a/a5_fit.json]
Writes profiles_<model>_median.json (the Surface in its first mode), profiles_<model>_median_<mode>.json for its other modes,
and with --factor or --surface-fit the same files with the stem `gated`: every compute time of a host times its factor."""
import argparse
import glob
import json
import statistics as st
from pathlib import Path

FIELDS = ("step_ms", "head_ms", "embed_ms", "contention")


def median_of(ps: list) -> tuple:
    med = json.loads(json.dumps(ps[len(ps) // 2]))
    for f in FIELDS:
        med[f] = st.median(p[f] for p in ps)
    spread = 0.0
    for i, kind in enumerate(med["kinds"]):
        for f in ("decode_ms", "prefill_ms"):
            kind[f] = st.median(p["kinds"][i][f] for p in ps)
        dec = [p["kinds"][i]["decode_ms"] for p in ps]
        spread = max(spread, (max(dec) - min(dec)) / st.median(dec) * 100)
    med["median_of"] = len(ps)
    med["decode_ms_repeats"] = [[round(p["kinds"][i]["decode_ms"], 3) for p in ps] for i in range(len(med["kinds"]))]
    return med, spread


def scaled(p: dict, layer: float, fixed: float | None = None, prefill: float | None = None) -> dict:
    out = json.loads(json.dumps(p))
    for f in ("step_ms", "head_ms", "embed_ms"):
        out[f] *= layer
    if fixed is not None:
        out["step_ms"] = fixed
    for kind in out["kinds"]:
        kind["decode_ms"] *= layer
        kind["prefill_ms"] = kind["prefill_ms"] * layer if prefill is None else kind["prefill_ms"] * prefill
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("model")
    ap.add_argument("--factor", default="")
    ap.add_argument("--surface-fit", default=None)
    a = ap.parse_args()
    folder = Path(a.folder)
    runs, modes = {}, {}
    files = sorted(glob.glob(str(folder / f"profile_{a.model}_r*.json")))
    for f in files:
        j = json.loads(Path(f).read_text())
        for h, p in j["hosts"].items():
            runs.setdefault(h, []).append(p)
        for h, pm in j.get("modes", {}).items():
            for m, p in pm.items():
                modes.setdefault((h, m), []).append(p)
    src = f"session 13 part 2 phase A: median of {len(files)} profiles per host ({folder.name}/profile_{a.model}_r*.json)"
    base = {"source": src, "model": a.model, "hosts": {}, "spread_pct": {}}
    for h, ps in sorted(runs.items()):
        base["hosts"][h], sp = median_of(ps)
        base["spread_pct"][h] = round(sp, 1)
        print(h, "profiles", len(ps), "decode ms per layer", base["hosts"][h]["decode_ms_repeats"], "largest spread", round(sp, 1), "percent")
    outs = {"": base}
    for (h, m), ps in sorted(modes.items()):
        med, sp = median_of(ps)
        print(h, m, "profiles", len(ps), "decode ms per layer", med["decode_ms_repeats"], "largest spread", round(sp, 1), "percent")
        if base["hosts"][h]["shape_key"] == med["shape_key"]:
            continue
        o = json.loads(json.dumps(base))
        o["hosts"][h], o["spread_pct"][h] = med, round(sp, 1)
        o["source"] = src + f"; {h} in the mode {m}"
        outs["_" + m.replace(":", "_")] = o
    factor = {k: float(v) for k, v in (x.split("=") for x in a.factor.split(",") if x)}
    fit = json.loads(Path(a.surface_fit).read_text()) if a.surface_fit else None
    for stem, o in outs.items():
        (folder / f"profiles_{a.model}_median{stem}.json").write_text(json.dumps(o, indent=1))
        if not factor and not fit:
            continue
        g = json.loads(json.dumps(o))
        note = []
        for h in g["hosts"]:
            if h in factor:
                g["hosts"][h] = scaled(g["hosts"][h], factor[h])
                note.append(f"{h} times {factor[h]}")
            elif fit and h == fit["host"] and a.model in fit["models"]:
                fm = fit["models"][a.model]
                g["hosts"][h] = scaled(g["hosts"][h], fm["layer_factor"], fm["step_ms_gated"], fm["prefill_ms_per_token_and_layer"] / fm["profile_prefill_ms"] if not stem else 1.0)
                note.append(f"{h}: layer times {fm['layer_factor']:.3f}, step_ms {fm['step_ms_gated']:.2f} (the A5 fit: {fm['step_ms']:.2f} of compute and {fit['hop_excess_ms']:.2f} outside compute), prefill times {(fm['prefill_ms_per_token_and_layer'] / fm['profile_prefill_ms'] if not stem else 1.0):.3f}")
        g["source"] = o["source"] + "; gated inputs: " + ", ".join(note)
        g["factor"], g["surface_fit"] = factor, fit
        (folder / f"profiles_{a.model}_gated{stem}.json").write_text(json.dumps(g, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
