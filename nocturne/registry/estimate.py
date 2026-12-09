"""The profile of a shape a host has never run, estimated (docs/PLANNER.md section 13.4). Pure: no I/O, no torch.
The decode time of a layer is close to memory bound: weights of each stored type times a rate of that type, plus a
fixed time per layer. The rates come from the device summary of the host (profile.py summary), scaled by what the
host's profiles of other shapes measured; without a summary, from those profiles alone."""
import statistics

from .catalog import DEFAULT_MODE, kind_params, role_params

GATE = 0.15                 # median absolute error of decode_ms a host must meet for "estimated" without "low confidence"
PLAIN = ("BF16", "FLOAT32")


class EstimateError(ValueError):
    pass


def kind_weights(shape: dict, kind: dict) -> dict:
    """{rate name: weights} of one layer in the mode the shape names. A dense or unquantized layer computes on plain
    weights in its dtype; a chunked quantized layer expands every stored type."""
    if shape.get("resident") == "dense" or not kind.get("qtypes"):
        return {"FLOAT32" if shape.get("dtype") == "float32" else "BF16": sum(role_params(shape).values())}
    return kind_params(shape, kind)


def _side(shape: dict, which: str) -> str:
    q = shape.get(which)
    if shape.get("resident") == "dense" or not q:
        return "FLOAT32" if shape.get("dtype") == "float32" else "BF16"
    return str(q).upper()


def family(weights: dict) -> str:
    return "plain" if max(weights, key=weights.get) in PLAIN else "quant"


def shape_family(shape: dict) -> str:
    """plain: every layer kind of the shape is unquantized. quant: some kind is stored quantized. The two are estimated
    from different rates and are checked apart (gate)."""
    return "quant" if any(family(kind_weights(shape, k)) == "quant" for k in shape["kinds"]) else "plain"


def _solve(a: list, b: list) -> list | None:
    """Gaussian elimination with pivoting; None when the system is singular."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-30:
            return None
        m[c], m[piv] = m[piv], m[c]
        for r in range(n):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def rates_from_profiles(known: list) -> dict:
    """{rate name: ns per weight} by least squares through the origin over every kind of every known (shape, profile).
    A type the equations cannot separate from another gets the rate of the pooled fit of its family."""
    eqs = []
    for shape, prof in known:
        by = {tuple(k["layers"]): k for k in shape["kinds"]}
        for pk in prof.get("kinds") or []:
            kind = by.get(tuple(pk["layers"])) or (shape["kinds"][0] if len(shape["kinds"]) == 1 else None)
            if kind is not None and pk.get("decode_ms"):
                eqs.append((kind_weights(shape, kind), float(pk["decode_ms"])))
    names = sorted({t for w, _ in eqs for t in w})
    out: dict = {}
    if not names:
        return out
    ata = [[sum(w.get(i, 0) * w.get(j, 0) for w, _ in eqs) for j in names] for i in names]
    atb = [sum(w.get(i, 0) * y for w, y in eqs) for i in names]
    sol = _solve(ata, atb) if len(eqs) >= len(names) else None
    if sol is not None and all(v > 0 for v in sol):
        return {t: v * 1e6 for t, v in zip(names, sol)}
    for fam in ("plain", "quant"):          # too few equations, or a negative rate: one rate per family
        rows = [(sum(w.values()), y) for w, y in eqs if family(w) == fam]
        if rows:
            r = sum(n * y for n, y in rows) / sum(n * n for n, _ in rows) * 1e6
            out.update({t: r for t in names if (t in PLAIN) == (fam == "plain")})
    return out


def _decode(weights: dict, rates: dict, fixed: dict) -> float:
    missing = [t for t in weights if t not in rates]
    if missing:
        raise EstimateError(f"no rate for the stored type {', '.join(sorted(missing))}")
    total = sum(weights.values())
    return sum(n * rates[t] / 1e6 + fixed.get(t, 0.0) * n / total for t, n in weights.items())


def estimate(shape: dict, summary: dict | None = None, known=()) -> dict:
    """A profile of `shape` as the planner reads it, with "source": "estimated" and how it was made under "estimate".
    summary: the device summary of the host, or None. known: [(shape, profile)] of the host's other shapes, in the same
    mode. EstimateError when neither gives a rate for a stored type of the shape."""
    known = [(s, p) for s, p in known if p.get("kinds")]
    types = (summary or {}).get("types") or {}
    rates = {t: v["ns_per_weight"] for t, v in types.items()}
    fixed = {t: v.get("layer_ms") or 0.0 for t, v in types.items()}
    from_prof = rates_from_profiles(known)
    basis = []
    if rates:
        basis.append("the device summary")
    for t, r in from_prof.items():          # a type the summary did not measure takes its rate from the host's profiles
        if t not in rates:
            rates[t] = r
    factor = {"plain": 1.0, "quant": 1.0}
    if types and known:
        ratio: dict = {"plain": [], "quant": []}
        for s, p in known:
            by = {tuple(k["layers"]): k for k in s["kinds"]}
            for pk in p["kinds"]:
                kind = by.get(tuple(pk["layers"])) or s["kinds"][0]
                w = kind_weights(s, kind)
                try:
                    ratio[family(w)].append(float(pk["decode_ms"]) / _decode(w, rates, fixed))
                except (EstimateError, ZeroDivisionError):
                    pass
        factor = {f: (statistics.median(v) if v else 1.0) for f, v in ratio.items()}
    if known:
        basis.append(f"the host's profiles of {len(known)} other shape{'s' if len(known) != 1 else ''}")
    if not basis:
        raise EstimateError("the host has no device summary and no profile of another shape")
    plain = types.get("FLOAT32" if shape.get("dtype") == "float32" else "BF16") or types.get("BF16")
    pre_known = [(sum(kind_weights(s, s["kinds"][0]).values()), p["kinds"][0]["prefill_ms"]) for s, p in known if p["kinds"][0].get("prefill_ms")]
    kinds = []
    for kind in shape["kinds"]:
        w = kind_weights(shape, kind)
        total = sum(w.values())
        if plain:
            pre = plain.get("prefill_layer_ms", 0.0) + total * plain.get("prefill_ns_per_weight", 0.0) / 1e6
        elif pre_known:
            pre = total * sum(n * y for n, y in pre_known) / sum(n * n for n, _ in pre_known)
        else:
            pre = 0.0
        kinds.append({"layers": list(kind["layers"]), "qtypes": kind.get("qtypes"), "decode_ms": _decode(w, rates, fixed) * factor[family(w)],
                      "prefill_ms": pre})
    side = shape["vocab"] * shape["hidden"]
    ht = _side(shape, "head_qtype")
    if ht not in rates:
        raise EstimateError(f"no rate for the stored type {ht} of the output head")

    def med(field, default):
        vals = [p[field] for _, p in known if isinstance(p.get(field), (int, float))]
        return statistics.median(vals) if vals else default

    out = {"kinds": kinds, "head_ms": (side * rates[ht] / 1e6 + fixed.get(ht, 0.0)) * factor["plain" if ht in PLAIN else "quant"],
           "step_ms": (summary or {}).get("step_ms") if (summary or {}).get("step_ms") is not None else med("step_ms", 0.0),
           "embed_ms": (summary or {}).get("embed_ms") if (summary or {}).get("embed_ms") is not None else med("embed_ms", 0.0),
           "contention": med("contention", 1.0), "source": "estimated",
           "estimate": {"basis": basis, "factor": factor, "rates_ns_per_weight": {t: rates[t] for t in sorted(rates)}}}
    for k in ("device", "torch", "hardware", "compute_sha256", "host"):
        v = (summary or {}).get(k) if summary else next((p.get(k) for _, p in known if p.get(k)), None)
        if v is not None:
            out[k] = v
    return out


def mean_decode(profile: dict) -> float:
    ks = profile["kinds"]
    n = sum(len(k["layers"]) for k in ks)
    return sum(k["decode_ms"] * len(k["layers"]) for k in ks) / n


def mean_prefill(profile: dict) -> float:
    ks = profile["kinds"]
    n = sum(len(k["layers"]) for k in ks)
    return sum(k["prefill_ms"] * len(k["layers"]) for k in ks) / n


def leave_one_out(recorded: dict, summary: dict | None = None) -> list:
    """recorded: {shape key: (shape, profile)} of one host in one mode. Each shape in turn is estimated from the others
    (and the summary). A row per shape: measured and estimated decode_ms and prefill_ms (mean over the layers), the
    relative errors, or the reason no estimate could be made."""
    rows = []
    for key in sorted(recorded):
        shape, prof = recorded[key]
        others = [v for k, v in recorded.items() if k != key]
        row = {"shape_key": key, "family": shape_family(shape), "decode_ms": mean_decode(prof), "prefill_ms": mean_prefill(prof)}
        try:
            est = estimate(shape, summary, others)
        except EstimateError as e:
            rows.append(dict(row, error=str(e)))
            continue
        d, p = mean_decode(est), mean_prefill(est)
        rows.append(dict(row, est_decode_ms=d, est_prefill_ms=p, decode_error=d / row["decode_ms"] - 1,
                         prefill_error=(p / row["prefill_ms"] - 1) if row["prefill_ms"] else None, basis=est["estimate"]["basis"]))
    return rows


MIN_CHECKS = 3


def gate(rows: list, limit: float = GATE, min_n: int = MIN_CHECKS, family: str | None = None) -> dict:
    """The median absolute error of decode_ms over the rows that have an estimate, and whether it meets the gate.
    Fewer than min_n estimates are not a check: the gate is then not met, whatever the median.
    family: only the rows of that family (shape_family). An estimate of a plain shape is trusted by what the check
    says about plain shapes: on the M5 the quantized shapes are estimated within 1 percent and the plain ones are not."""
    errs = [abs(r["decode_error"]) for r in rows if "decode_error" in r and (family is None or r.get("family") == family)]
    med = statistics.median(errs) if errs else None
    return {"n": len(errs), "median_abs_error": med, "limit": limit, "min_n": min_n, "family": family,
            "ok": med is not None and med <= limit and len(errs) >= min_n}


def confidence(gate_result: dict | None) -> str:
    return "estimated" if gate_result and gate_result.get("ok") else "estimated, low confidence"


def share_factor(summary: dict | None, qtype: str = "BF16", share: float = 0.5) -> float | None:
    """The share factor of a TP rank from the device summary (profile.py, session 14 B6): the factor of the measured
    share nearest to `share` for this stored type, or None when the summary has none. Not used by the cost model yet."""
    rows = [r for r in (((summary or {}).get("types") or {}).get(qtype) or {}).get("shares") or [] if r.get("factor")]
    return min(rows, key=lambda r: abs(r["share"] - share))["factor"] if rows else None


__all__ = ["GATE", "EstimateError", "DEFAULT_MODE", "estimate", "leave_one_out", "gate", "confidence", "rates_from_profiles", "kind_weights",
           "share_factor", "shape_family"]
