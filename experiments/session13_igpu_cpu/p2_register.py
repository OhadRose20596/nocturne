"""Session 13 part 2, A4: the planner's tables for the cases D1 to D5 and the list of phase B configs with their predicted rates.
Usage: p2_register.py --surface-budget 2.13   (from the repository root; writes phase_b/<case>/, phase_b/placements/, phase_b/configs.json, phase_b/REGISTER.md)
Inputs: the profiles and links of phase A and the fit of fit.json. No phase B run is read."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nocturne.engines.torch_tp import autoplan  # noqa: E402
from nocturne.engines.torch_tp.launch import load_peers  # noqa: E402
from nocturne.placement import cost, search, sim  # noqa: E402
from nocturne.placement.budget import device_of  # noqa: E402

REL = "experiments/session13_igpu_cpu"
S = ROOT / REL
B = S / "phase_b"
A = f"{REL}/phase_a"
M7 = "qwen2.5-7b-bf16"
GATED, RAW = f"{A}/profiles_{M7}_gated.json", f"{A}/profiles_{M7}_median.json"
GATED_F32, RAW_F32 = f"{A}/profiles_{M7}_gated_float32_chunked.json", f"{A}/profiles_{M7}_median_float32_chunked.json"
RAW32 = f"{A}/profiles_qwen2.5-32b-q4km_median.json"
LINKS = f"{A}/links_median.json"
WTOK = "experiments/session12_planner/workload_w1_tokens_7b.json"
W1, X32 = "experiments/session11_measure/workload_w1.json", "experiments/session11_measure/workload_x32.json"
H4 = ["m5", "gtx", "air", "surface"]
WL = [(int(n), int(g)) for n, g in json.loads((ROOT / WTOK).read_text())["requests"]]
PEERS = load_peers("~/.nocturne/peers.yaml")


def plan(name, profiles, k, budgets, extra=False, requester=None, model=M7, workload=None, dims=None):
    kw = dict(workload_tokens_file=WTOK) if workload is None else dict(workload=workload)
    out = autoplan.auto_plan(H4, model, k=k, peers=PEERS, profiles_file=profiles, links_file=LINKS, budgets=budgets,
                             allow_extra_hosts=extra, requester=requester, dims=dims, log=lambda *x: None, **kw)
    if name:
        autoplan.write(out, B / name)
    return out


def chosen(out):
    return next((r for r in out["rows"] if r["chosen"]), None)


def hosts_of(budgets):
    return {h: search.Host(h, device_of(PEERS["peers"][h]), float(budgets[h])) for h in H4}


def predict(out, stages, k):
    w = out["world"]
    s = sim.simulate(stages, w, WL, k)
    return {"tokens_per_s": s["tokens_per_s"], "ms_per_decode_step": s["ms_per_decode_step"], "tau1_ms": cost.tau1_ms(stages, w),
            "busy_ms": cost.busy_ms(stages, w, shared=k > 1), "rate": {str(kk): cost.rate(stages, w, kk).tokens_per_s for kk in (1, 2, 3, 4)},
            "bottleneck": cost.rate(stages, w, k).why}


def layout_text(stages):
    return " | ".join(f"{st.hosts[0]} {st.layers[0]}-{st.layers[1]}" for st in stages)


def best_with(out, budgets, k, n_surface, orders=None, requester="m5"):
    """The pipeline with the highest predicted workload rate in which the Surface holds exactly n_surface layers and the engine planner accepts the memory.
    n_surface 0: three hosts. Every order with the requester first, every split; the engine planner checks the best ones in turn."""
    hosts, mb, verify = hosts_of(budgets), out["mb"], autoplan.verifier(out["dims"])
    opt = search.Options(k=k)
    names = [h for h in H4 if h != "surface" or n_surface > 0]
    cands = []
    for order in (orders or [(requester,) + p for p in itertools.permutations([h for h in names if h != requester])]):
        n, L = len(order), 28
        si = order.index("surface") if "surface" in order else None
        for cuts in itertools.combinations(range(1, L), n - 1):
            edges = (0,) + cuts + (L,)
            if si is not None and edges[si + 1] - edges[si] != n_surface:
                continue
            stages = [cost.Stage((h,), (edges[i], edges[i + 1]), embed=i == 0, head=i == n - 1) for i, h in enumerate(order)]
            est = search.estimate_memory(stages, hosts, mb, k)
            if any(v > search.room(hosts[h]) * 1.02 for h, v in est.items()):
                continue
            cands.append((sim.simulate(stages, out["world"], WL, k)["tokens_per_s"], stages))
    cands.sort(key=lambda c: -c[0])
    for _, stages in cands[:40]:
        pl = search.placement_of(stages, hosts, mb, opt)
        v = verify(stages, pl, k)
        if v["ok"]:
            return {"stages": stages, "placement": pl, "layout": layout_text(stages), "form": "PP", "k": k, "pred": predict(out, stages, k),
                    "memory_gb": {h: [round(x["total"] / 1e9, 3), round(x["budget"] / 1e9, 3)] for h, x in v["hosts"].items()}}
    return None


def stages_of_row(row):
    st = row["placement"]["stages"]
    return [cost.Stage(tuple(r["host"] for r in s["ranks"]), tuple(s["layers"]), embed=bool(s.get("embed")), head=bool(s.get("lm_head")),
                       shares=tuple(r.get("weight", 28) / 28 for r in s["ranks"]) if len(s["ranks"]) > 1 else (1.0,)) for s in st]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface-budget", type=float, required=True)
    a = ap.parse_args()
    sb = a.surface_budget
    (B / "placements").mkdir(parents=True, exist_ok=True)
    configs, notes = [], []

    def add(cid, case, role, form, layout, placement, k, pred, raw, n_surface, flags="", workload=W1, note=""):
        path = B / "placements" / f"{cid}.yaml"
        path.write_text(f"# Session 13 part 2, phase B, config {cid}: {form} {layout}, K = {k}. {role}.\n" + yaml.safe_dump(placement, sort_keys=False))
        configs.append({"id": cid, "case": case, "role": role, "form": form, "layout": layout, "k": k, "surface_layers": n_surface,
                        "predicted_tok_s": pred and pred["tokens_per_s"], "predicted_raw_profile_tok_s": raw, "predicted": pred,
                        "placement": f"{REL}/phase_b/placements/{cid}.yaml", "flags": flags, "workload": workload, "note": note})

    def row_pred(row):
        return {"tokens_per_s": row["workload"]["tokens_per_s"], "ms_per_decode_step": row["workload"]["ms_per_decode_step"], "tau1_ms": row["tau1_ms"],
                "busy_ms": row["busy_ms"], "rate": row["rate"], "bottleneck": row["bottleneck"]}

    def n_surf(stages):
        return sum(st.n_layers for st in stages if "surface" in st.hosts)

    # ---- D1: the three strong hosts cannot hold the model, the Surface is needed
    bd1 = None
    for i in range(0, 17):
        bb = 3.0 + 0.25 * i
        b = {"m5": bb, "gtx": bb, "air": bb, "surface": sb}
        try:
            o = plan(None, GATED, 1, b)
        except Exception as e:  # noqa: BLE001
            notes.append(f"D1 scan, {bb} GB each: {type(e).__name__}: {str(e)[:160]}")
            continue
        c = chosen(o)
        notes.append(f"D1 scan, {bb} GB each: smallest group {o['summary']['n_min']}, choice {c and (c['form'] + ' ' + c['layout'])}")
        if c and c["form"] == "PP" and o["summary"]["n_min"] == 4:
            bd1 = b
            break
    if bd1 is None:
        raise SystemExit("D1: no equal budget of the strong hosts gives a pipeline over four hosts\n" + "\n".join(notes))
    for k in (1, 3):
        o, oraw = plan(f"D1_k{k}", GATED, k, bd1), plan(f"D1_k{k}_raw", RAW, k, bd1)
        c = chosen(o)
        kk = int(c["k"])
        cs = stages_of_row(c)
        add(f"D1_c_k{kk}" if kk == k else f"D1_c_k{kk}of{k}", "D1", f"the planner's choice (K asked {k}, K used {kk})", c["form"], c["layout"], c["placement"], kk, row_pred(c),
            predict(oraw, cs, kk)["tokens_per_s"], n_surf(cs))
        for n in (1, 2, 3):
            if n == n_surf(cs):
                continue
            bw = best_with(o, bd1, kk, n)
            if bw is None:
                notes.append(f"D1 K = {kk}: no pipeline with {n} layers on the Surface fits these budgets")
                continue
            add(f"D1_n{n}_k{kk}", "D1", f"the best pipeline with {n} layers on the Surface", "PP", bw["layout"], bw["placement"], kk, bw["pred"],
                predict(oraw, bw["stages"], kk)["tokens_per_s"], n)

    # ---- D2: three hosts suffice
    bd2 = {"m5": 7.0, "gtx": 6.5, "air": 6.0, "surface": sb}
    o3, o3raw = plan("D2_k3", GATED, 3, bd2), plan("D2_k3_raw", RAW, 3, bd2)
    c = chosen(o3)
    add("D2_c_k3", "D2", "the planner's choice", c["form"], c["layout"], c["placement"], 3, row_pred(c), predict(o3raw, stages_of_row(c), 3)["tokens_per_s"], n_surf(stages_of_row(c)))
    p3 = [cost.Stage(("m5",), (0, 10), embed=True), cost.Stage(("gtx",), (10, 22)), cost.Stage(("air",), (22, 28), head=True)]
    if layout_text(p3) != c["layout"]:
        add("D2_p3_k3", "D2", "the hand placement P3 of session 11 with three slots (P3_s3)", "PP", layout_text(p3),
            search.placement_of(p3, hosts_of(bd2), o3["mb"], search.Options(k=3)), 3, predict(o3, p3, 3), predict(o3raw, p3, 3)["tokens_per_s"], 0)
    ox = plan("D2_k3_extra", GATED, 3, bd2, extra=True)
    best4 = max((best_with(ox, bd2, 3, n) for n in (1, 2, 3)), key=lambda x: x["pred"]["tokens_per_s"] if x else -1)
    add("D2_four_k3", "D2", "the best pipeline over four hosts (the Surface with the planner's best share)", "PP", best4["layout"], best4["placement"], 3, best4["pred"],
        predict(o3raw, best4["stages"], 3)["tokens_per_s"], n_surf(best4["stages"]))
    # the sweep of Q4 inside D2, K = 1: the order of the best four host pipeline, the Surface with 0 to 3 layers
    o1, o1raw = plan("D2_k1", GATED, 1, bd2), plan("D2_k1_raw", RAW, 1, bd2)
    c1 = chosen(o1)
    best41 = max((best_with(o1, bd2, 1, n) for n in (1, 2, 3)), key=lambda x: x["pred"]["tokens_per_s"] if x else -1)
    order = tuple(st.hosts[0] for st in best41["stages"])
    notes.append(f"D2 sweep: the order of the best four host pipeline at K = 1 is {' | '.join(order)}; the planner's own choice at K = 1 is {c1['layout']}")
    for n in (0, 1, 2, 3):
        bw = best_with(o1, bd2, 1, n, orders=[tuple(h for h in order if h != "surface" or n > 0)])
        if bw is None:
            notes.append(f"D2 sweep: {n} layers on the Surface do not fit")
            continue
        add(f"D2_s{n}_k1", "D2 sweep", f"the sweep: {n} layers on the Surface, the other hosts in the same order", "PP", bw["layout"], bw["placement"], 1, bw["pred"],
            predict(o1raw, bw["stages"], 1)["tokens_per_s"], n)
        if n == 1:      # Q5: the same layout with the Surface in float32 (the layer does not change, its bytes double)
            of = plan(None, GATED_F32, 1, bd2)
            pl = json.loads(json.dumps(bw["placement"]))
            for st in pl["stages"]:
                for r in st["ranks"]:
                    if r["host"] == "surface":
                        r["compute_dtype"] = "float32"
            v = autoplan.verifier(of["dims"])(bw["stages"], pl, 1)
            if v["ok"]:
                ofr = plan(None, RAW_F32, 1, bd2)
                add("Q5_f32_k1", "Q5", "the layout of D2_s1_k1 with the Surface computing in float32", "PP", bw["layout"], pl, 1, predict(of, bw["stages"], 1),
                    predict(ofr, bw["stages"], 1)["tokens_per_s"], 1)
            else:
                notes.append(f"Q5 float32: the layout of D2_s1_k1 does not fit in float32: {v['error'][:200]}")

    # ---- D3: the Surface is the requester and the coordinator
    try:
        od3 = plan("D3_k1", GATED, 1, bd1, requester="surface", dims=o1["dims"])      # the 7B folder is not on the Surface yet: the M5 reads the dimensions
        c = chosen(od3)
        if c:
            add("D3_c_k1", "D3", "the planner's choice with the Surface as requester and coordinator", c["form"], c["layout"], c["placement"], int(c["k"]), row_pred(c),
                predict(plan(None, RAW, 1, bd1, requester="surface", dims=o1["dims"]), stages_of_row(c), int(c["k"]))["tokens_per_s"], n_surf(stages_of_row(c)))
        else:
            notes.append(f"D3: nothing fits with the Surface as requester: {od3['summary']['reason']}")
    except Exception as e:  # noqa: BLE001
        notes.append(f"D3: {type(e).__name__}: {str(e)[:300]}")

    # ---- D5: 32B Q4_K_M, default budgets plus the Surface
    try:
        if not (ROOT / RAW32).exists():
            raise FileNotFoundError("the 32B profiles of phase A are not taken yet (PHASE_A.md); the table of D5 is made when they are")
        o5 = plan("D5_k1", RAW32, 1, {"surface": sb}, model="qwen2.5-32b-q4km", workload=X32)
        c = chosen(o5)
        notes.append(f"D5: 32B Q4_K_M, default budgets {o5['summary']['hosts']}: the choice is {c and (c['form'] + ' ' + c['layout'])}, "
                     f"predicted {c and round(c['objective'], 4)} tokens per second; the Surface is {'in' if c and 'surface' in c['hosts'] else 'not in'} the group")
        if c and "surface" in c["hosts"]:
            add(f"D5_c_k{c['k']}", "D5", "the planner's choice for 32B", c["form"], c["layout"], c["placement"], int(c["k"]), row_pred(c), None, n_surf(stages_of_row(c)), workload=X32)
    except Exception as e:  # noqa: BLE001
        notes.append(f"D5: {type(e).__name__}: {str(e)[:300]}")

    (B / "configs.json").write_text(json.dumps(configs, indent=1, default=str) + "\n")
    lines = [f"Budgets of D1 and D3 (GB): {bd1}. Budgets of D2 (GB): {bd2}.", "",
             "| config | case | what | layout | K | layers on the Surface | predicted tok/s (gated) | predicted with the raw profiles (not gated) | tau1 ms | U_h ms per token | R(1..4) | bottleneck |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in configs:
        p = c["predicted"]
        raw = "" if c["predicted_raw_profile_tok_s"] is None else f"{c['predicted_raw_profile_tok_s']:.2f}"
        lines.append(f"| {c['id']} | {c['case']} | {c['role']} | {c['layout'].replace('|', '/')} | {c['k']} | {c['surface_layers']} | {p['tokens_per_s']:.2f} | {raw} | {p['tau1_ms']:.0f} | "
                     + ", ".join(f"{h} {v:.0f}" for h, v in p["busy_ms"].items()) + " | " + ", ".join(f"{float(v):.2f}" for v in p["rate"].values()) + f" | {p['bottleneck']} |")
    lines += ["", "Notes of the registration:", ""] + [f"- {n}" for n in notes]
    (B / "REGISTER.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
