"""Check of every palette of palette.py for the common color vision deficiencies (session 14, C3). Pure, no package.
Usage: python -m nocturne.engines.torch_tp.palette_check [--json]
A color is taken to linear RGB, through the matrix of Machado, Oliveira and Fernandes (2009) for protanopia,
deuteranopia or tritanopia at severity 1.0, and to OKLab. The difference of two colors is the distance in OKLab times
100. For every palette: the smallest difference between neighbours, for full color vision and for each of the three.
Neighbours are the colors that can touch in a chart: the next one in the stack, or the next request, or every color
an overlay is drawn on (the range selection of the lanes).
The bar (palette.py): 14 or more for the three deficiencies, 16 or more for full color vision. A pair under the bar
passes only when palette.py gives the two a second encoding (a hatch, a pattern or a number) and the report names it.
docs/LEARNING_RESOURCES.md has the source of the matrices."""
import json
import sys

from . import palette

MACHADO = {"protanopia": ((0.152286, 1.052583, -0.204868), (0.114503, 0.786281, 0.099216), (-0.003882, -0.048116, 1.051998)),
           "deuteranopia": ((0.367322, 0.860646, -0.227968), (0.280085, 0.672501, 0.047413), (-0.011820, 0.042940, 0.968881)),
           "tritanopia": ((1.255528, -0.076749, -0.178779), (-0.078411, 0.930809, 0.147602), (0.004733, 0.691367, 0.303900))}
KINDS = ("full", "protanopia", "deuteranopia", "tritanopia")
CVD_BAR, FULL_BAR = 14.0, 16.0


def linear(hex_color: str) -> tuple:
    h = hex_color.lstrip("#")
    return tuple((c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4) for c in (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)))


def simulate(rgb: tuple, kind: str) -> tuple:
    if kind == "full":
        return rgb
    return tuple(min(1.0, max(0.0, sum(m * c for m, c in zip(row, rgb)))) for row in MACHADO[kind])


def oklab(rgb: tuple) -> tuple:
    r, g, b = rgb
    l = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def difference(a: str, b: str, kind: str = "full") -> float:
    x, y = oklab(simulate(linear(a), kind)), oklab(simulate(linear(b), kind))
    return 100 * sum((p - q) ** 2 for p, q in zip(x, y)) ** 0.5


def neighbours(colors: list, cyclic: bool | str = False) -> list:
    n = len(colors)
    if cyclic == "star":        # the first color is drawn over each of the others
        return [(0, j) for j in range(1, n)]
    return [(i, (i + 1) % n) for i in range(n if cyclic and n > 2 else n - 1)]


def check(name: str, colors: list, labels: list, cyclic: bool | str = False, second: dict | None = None) -> dict:
    """One palette. second: {frozenset of two labels: what else tells them apart}; such a pair may be under the bar."""
    second = second or {}
    rows, worst, ok = [], {}, True
    for i, j in neighbours(colors, cyclic):
        d = {k: difference(colors[i], colors[j], k) for k in KINDS}
        under = [k for k in KINDS if d[k] < (FULL_BAR if k == "full" else CVD_BAR)]
        also = second.get(frozenset((labels[i], labels[j])))
        ok = ok and (not under or bool(also))
        rows.append({"a": labels[i], "b": labels[j], "difference": d, "under": under, "second": also})
    for k in KINDS:
        r = min(rows, key=lambda r: r["difference"][k])
        worst[k] = {"min": r["difference"][k], "pair": [r["a"], r["b"]]}
    return {"palette": name, "colors": dict(zip(labels, colors)), "pairs": rows, "min": worst, "ok": ok}


def report() -> list:
    return [check(name, colors, labels, cyclic, second) for name, colors, labels, cyclic, second in palette.checked_palettes()]


def text(rep: list) -> str:
    out = ["| palette | neighbours | full color | protanopia | deuteranopia | tritanopia | passes |", "|---|---|---|---|---|---|---|"]
    for r in rep:
        cells = [f"{r['min'][k]['min']:.1f} ({r['min'][k]['pair'][0]} and {r['min'][k]['pair'][1]})" for k in KINDS]
        out.append(f"| {r['palette']} | {len(r['pairs'])} | " + " | ".join(cells) + f" | {'yes' if r['ok'] else 'NO'} |")
    notes = [f"- {r['palette']}: {p['a']} and {p['b']} are under the bar for {', '.join(p['under'])}; they are told apart by {p['second']}"
             for r in rep for p in r["pairs"] if p["under"] and p["second"]]
    notes += [f"- {r['palette']}: {p['a']} and {p['b']} are under the bar for {', '.join(p['under'])} and have no second encoding"
              for r in rep for p in r["pairs"] if p["under"] and not p["second"]]
    return "\n".join(out + [""] + notes)


def main(argv=None) -> int:
    rep = report()
    print(json.dumps(rep, indent=1) if "--json" in (argv if argv is not None else sys.argv[1:]) else text(rep))
    return 0 if all(r["ok"] for r in rep) else 1


if __name__ == "__main__":
    sys.exit(main())
