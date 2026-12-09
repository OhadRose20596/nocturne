"""The candidate table of the partition planner as rows, CSV text and Markdown text. Pure: no I/O. docs/PLANNER.md."""
from .search import Candidate, Result


def layout_text(stages: list, n_heads: int = 0) -> str:
    """m5 0-10 | gtx 10-22 | air 22-28; a TP group as TP(m5 11h + gtx 17h) 0-28."""
    out = []
    for st in stages:
        rng = f"{st.layers[0]}-{st.layers[1]}"
        if st.group:
            parts = [f"{h} {round(s * n_heads)}h" if n_heads else f"{h} {s:.2f}" for h, s in zip(st.hosts, st.shares)]
            out.append(f"TP({' + '.join(parts)}) {rng}")
        else:
            out.append(f"{st.hosts[0]} {rng}")
    return " | ".join(out)


def row(c: Candidate, i: int, n_heads: int = 0) -> dict:
    return {"rank": i + 1, "chosen": c.chosen, "feasible": c.feasible, "hosts": list(dict.fromkeys(c.hosts)), "n_hosts": c.n_hosts,
            "form": c.form, "layout": layout_text(c.stages, n_heads), "k": c.k,
            "tau1_ms": c.tau1_ms, "ttft_ms": c.ttft_ms, "busy_ms": c.busy_ms,
            "rate": {str(r.k): r.tokens_per_s for r in c.rates if r is not None},
            "limit": {str(r.k): r.limit for r in c.rates if r is not None},
            "recommended_k": c.recommended_k, "workload": c.workload, "objective": c.objective,
            "bytes_per_token": c.bytes_per_token, "bottleneck": c.bottleneck,
            "memory_gb": {h: [round(a, 3), round(b, 3)] for h, (a, b) in c.memory_gb.items()}, "margin": c.margin,
            "note": c.note, "reason": c.reason, "placement": c.placement}


def rows(res: Result, n_heads: int = 0) -> list:
    return [row(c, i, n_heads) for i, c in enumerate(res.candidates)]


def _f(v, nd: int = 1) -> str:
    return "" if v is None else f"{v:.{nd}f}"


def _cells(r: dict, k_max: int, objective: str) -> list:
    busy = ", ".join(f"{h} {v:.0f}" for h, v in sorted(r["busy_ms"].items()))
    mem = ", ".join(f"{h} {a:.1f}/{b:.1f}" for h, (a, b) in sorted(r["memory_gb"].items()))
    wl = (r["workload"] or {}).get("tokens_per_s")
    return ([str(r["rank"]), "yes" if r["chosen"] else "", r["form"], str(r["n_hosts"]), r["layout"], str(r["k"]) if r["feasible"] else "",
             _f(r["tau1_ms"]), _f(r["ttft_ms"], 0), busy]
            + [_f(r["rate"].get(str(k)), 2) for k in range(1, k_max + 1)]
            + ["" if r["recommended_k"] is None else str(r["recommended_k"]), _f(wl, 2),
               "" if r["bytes_per_token"] is None else str(r["bytes_per_token"]), r["bottleneck"], mem, r["note"]])


def header(k_max: int) -> list:
    return (["rank", "chosen", "form", "hosts", "layout", "K", "tau1 ms", "TTFT ms", "U_h ms per token"]
            + [f"R({k}) tok/s" for k in range(1, k_max + 1)]
            + ["recommended K", "workload tok/s", "bytes per token", "what limits it at K", "memory GB (planned/budget)", "note"])


def csv_text(rs: list, k_max: int, objective: str = "") -> str:
    import csv
    import io
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header(k_max))
    for r in rs:
        w.writerow(_cells(r, k_max, objective))
    return buf.getvalue()


def md_text(rs: list, k_max: int, summary: dict) -> str:
    """summary: model, requester, n_min, k_asked, k, objective, reason, allow_extra_hosts, hosts {name: budget}, notes [..]."""
    s = summary
    out = [f"# Planner table: {s['model']}", "",
           f"Requester: {s['requester']}. Hosts and budgets: " + ", ".join(f"{h} {b:.1f} GB" for h, b in s["hosts"].items()) + ".",
           f"Smallest group that holds the model: {s['n_min']} host{'s' if (s['n_min'] or 0) != 1 else ''}. "
           f"K asked: {s['k_asked']}, K used: {s['k']}. Objective: {s['objective']}.",
           f"Choice: {s['reason']}."]
    if s.get("allow_extra_hosts"):
        out.append("`--allow-extra-hosts` was on: a larger group could win on speed (experiments only).")
    out += [f"{n}" for n in s.get("notes") or []]
    if s.get("source_lines"):
        out += ["", "Where the numbers come from (docs/PLANNER.md section 13):"] + [f"- {x}" for x in s["source_lines"]]
    if s.get("path_lines"):
        out += ["", "Paths of the chosen layout (link profile per path type):"] + [f"- {x}" for x in s["path_lines"]]
    out += ["", "| " + " | ".join(header(k_max)) + " |", "|" + "---|" * len(header(k_max))]
    for r in rs:
        out.append("| " + " | ".join(c.replace("|", "/") for c in _cells(r, k_max, s["objective"])) + " |")
    return "\n".join(out) + "\n"
