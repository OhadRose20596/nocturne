"""One palette for the run card, the report and the dashboard (session 11, M6). A color means one thing everywhere.
States of a device (timeline.partition): the hue says the group, a hatch says "waiting".
  compute    blue, solid            group compute
  transfer   orange, solid          group communication
  net_wait   light orange, hatched  group communication
  peer_wait  gray, hatched          group idle (the sender has not started to send: it computes, or it waits itself)
  idle       light gray, solid      group idle
  wait       mauve gray, cross hatched: the two waits as one, drawn for a device whose wait split cannot be read
             (timeline.split_reliable); then the bar has compute, transfer, wait and idle, and no group
The peer of a wait or of a frame is never a color: it is a label, or a line between the two device rows.
Phases of a run use hues that no state uses. Checked with the validator of the chart guidelines on the white surface:
neighbours in the stack differ by 14 or more for the common color vision deficiencies and 16 or more for full color
vision. The two grays and the light orange are pale on purpose (idle and waiting recede), so every chart that uses them
carries a legend and stands next to a table of the same numbers.
Session 14 (C3): requests take the eight colors of Okabe and Ito. A block of a request also carries its number where it is
wide enough; the request row above the lanes and the tooltip of a block name the request at any width.
The page colors of the dashboard, the timeline page and the tracker page live here too (PAGE), so no other file holds a
hex color; a test greps for one. palette_check.py checks every palette below for protanopia, deuteranopia and
tritanopia and prints the smallest difference between neighbours."""

STATE_COLOR = {"compute": "#257de0", "transfer": "#f47230", "net_wait": "#fbb98c", "peer_wait": "#7b8794", "idle": "#c9ced6"}
STATE_HATCH = {"compute": None, "transfer": None, "net_wait": "////", "peer_wait": "////", "idle": None}
STATE_LABEL = {"compute": "compute", "transfer": "transfer (copy, send)", "net_wait": "wait, data in flight",
               "peer_wait": "wait, peer has not started to send", "idle": "idle"}
STATE_ORDER = ("compute", "transfer", "net_wait", "peer_wait", "idle")
WAIT_COLOR, WAIT_HATCH = "#9a8c98", "xxxx"
WAIT_LABEL = "wait (network or peer, not separable at this clock bound)"
GROUP_COLOR = {"compute": "#257de0", "communication": "#f47230", "idle": "#7b8794"}
GROUP_ORDER = ("compute", "communication", "idle")
PHASE_COLOR = {"setup": "#6a4ce2", "warmup": "#ee7fac", "prefill": "#00b894", "decode": "#008a17", "post": "#dcb93a", "teardown": "#5b4636"}
PHASE_HATCH = {"warmup": "////"}       # the warm-up request is hatched: its pink and the green of a prefill differ by 4 for deuteranopia
PHASE_LABEL = {"setup": "setup (connect, clocks, probe, shipping, load)", "warmup": "warm-up request (not counted)",
               "prefill": "prefill", "decode": "decode", "post": "after the last token (results, end clock)", "teardown": "teardown"}
FLIGHT = "#191919"          # a frame in flight between two device rows
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e4e6ea"

WARN_BG = "#fff4e5"         # the ground of a warning line in the run card
SELECT = "#191919"          # the range a Shift drag marks on the lanes: its outline, and its fill at SELECT_FILL over the blocks
SELECT_FILL = 0.12

# ---- requests (session 14, C3) -----------------------------------------------------------------------------------------------
# The eight colors of Okabe and Ito (2008). The order is the one of the 5040 cyclic orders with the largest smallest
# difference between neighbours (palette_check.py). No order of the eight meets the bar for every pair: orange and
# bluish green stay at 11.4 for protanopia. So a request is never told by its color alone: a block carries the
# request number where it fits, the request row and the tooltip name it at any width, and the color is a thin strip.
OKABE_ITO = {"blue": "#0072b2", "orange": "#e69f00", "bluish green": "#009e73", "yellow": "#f0e442", "reddish purple": "#cc79a7",
             "black": "#000000", "vermillion": "#d55e00", "sky blue": "#56b4e9"}
REQUEST_ORDER = ("blue", "orange", "bluish green", "yellow", "reddish purple", "black", "vermillion", "sky blue")
REQUEST_COLORS = tuple(OKABE_ITO[n] for n in REQUEST_ORDER)
REQUEST_SECOND = "the request number: on a block wide enough for it, in the request row above the lanes, and in the tooltip of every block"


def request_color(req: int) -> str:
    """The color of a request: its number picks one of the eight, in REQUEST_ORDER, and starts again after the eighth."""
    return REQUEST_COLORS[req % len(REQUEST_COLORS)]


# ---- the parts of one all-reduce (tpcost.py) ---------------------------------------------------------------------------------
# A part takes the color of the device state it belongs to. Parts of one state differ by a pattern.
TPCOST_ORDER = ("compute", "sync", "copy_out", "send", "net_wait", "peer_wait", "copy_back")
TPCOST_COLOR = {"compute": STATE_COLOR["compute"], "sync": STATE_COLOR["compute"], "copy_out": STATE_COLOR["transfer"], "send": STATE_COLOR["transfer"],
                "net_wait": STATE_COLOR["net_wait"], "peer_wait": STATE_COLOR["peer_wait"], "copy_back": STATE_COLOR["transfer"]}
TPCOST_PATTERN = {"compute": None, "sync": "dots", "copy_out": None, "send": "lines", "net_wait": "hatch", "peer_wait": "hatch", "copy_back": "cross"}
TPCOST_FILL = {k: (f"url(#pat-{k})" if TPCOST_PATTERN[k] else TPCOST_COLOR[k]) for k in TPCOST_ORDER}
TPCOST_FILL["wait"] = "url(#pat-state-wait)"          # the two waits as one, where their split cannot be read
PATTERN_WORDS = {"dots": "dots", "lines": "upright lines", "hatch": "a slanted hatch", "cross": "a cross hatch"}


def _pattern(pid: str, color: str, kind: str) -> str:
    ink = f'stroke="{SURFACE}" stroke-width="1.4" stroke-opacity="0.85"'
    marks = {"dots": f'<circle cx="3" cy="3" r="1.3" fill="{SURFACE}" fill-opacity="0.9"/>',
             "lines": f'<path d="M3 0V6" {ink}/>',
             "hatch": f'<path d="M-1 7L7 -1M-1 1L1 -1M5 7L7 5" {ink}/>',
             "cross": f'<path d="M0 0L6 6M6 0L0 6" {ink}/>'}[kind]
    return f'<pattern id="{pid}" width="6" height="6" patternUnits="userSpaceOnUse"><rect width="6" height="6" fill="{color}"/>{marks}</pattern>'


def svg_patterns() -> str:
    """<defs> with one pattern per patterned part of TPCOST_FILL and per hatched state (ids pat-<part>, pat-state-<state>, pat-state-wait)."""
    out = [_pattern(f"pat-{k}", TPCOST_COLOR[k], TPCOST_PATTERN[k]) for k in TPCOST_ORDER if TPCOST_PATTERN[k]]
    out += [_pattern(f"pat-state-{k}", STATE_COLOR[k], "hatch") for k in STATE_ORDER if STATE_HATCH[k]]
    out.append(_pattern("pat-state-wait", WAIT_COLOR, "cross"))
    return "<defs>" + "".join(out) + "</defs>"


# ---- page colors -------------------------------------------------------------------------------------------------------------
# The colors of a page around its charts, light and dark. s1 to s3 are the series of the dashboard's own charts.
# s3 was green until session 14: green and the orange of s2 differ by 9 for deuteranopia. It is now a violet.
PAGE = {"light": {"plane": "#f9f9f7", "surface": "#fcfcfb", "raised": "#f1f0ec", "text": "#0b0b0b", "text2": "#52514e", "muted": "#898781",
                  "grid": "#e1e0d9", "axis": "#c3c2b7", "border": "rgba(11, 11, 11, .10)", "border2": "rgba(11, 11, 11, .18)",
                  "s1": "#2a78d6", "s2": "#eb6834", "s3": "#6250d6", "s1-soft": "#b7d3f6", "idle": "#c3c2b7", "idle-ink": "#0b0b0b",
                  "good": "#0ca30c", "warn": "#fab219", "serious": "#ec835a", "critical": "#d03b3b", "good-text": "#006300", "warn-text": "#b26a00",
                  "critical-text": "#a32a2a", "accent": "#1c5cab", "accent-ink": "#ffffff", "focus": "#2a78d6", "track": "#cde2fb", "on-series": "#ffffff",
                  "shadow": "rgba(0, 0, 0, .14)"},
        "dark": {"plane": "#0d0d0d", "surface": "#1a1a19", "raised": "#242423", "text": "#f0efec", "text2": "#c3c2b7", "muted": "#898781",
                 "grid": "#2c2c2a", "axis": "#383835", "border": "rgba(255, 255, 255, .10)", "border2": "rgba(255, 255, 255, .20)",
                 "s1": "#3987e5", "s2": "#d95926", "s3": "#9085e9", "s1-soft": "#184f95", "idle": "#5c5b55", "idle-ink": "#f0efec",
                 "good": "#0ca30c", "warn": "#fab219", "serious": "#ec835a", "critical": "#d03b3b", "good-text": "#0ca30c", "warn-text": "#fab219",
                 "critical-text": "#e66767", "accent": "#3987e5", "accent-ink": "#0d0d0d", "focus": "#6da7ec", "track": "#1b2f49", "on-series": "#ffffff",
                 "shadow": "rgba(0, 0, 0, .5)"}}
SERIES = ("s1", "s2", "s3", "idle")       # the stack of the dashboard's per rank bar: compute, transfer, wait for the group, wait for input
STATUS = ("good", "warn", "serious", "critical")


def css_vars() -> str:
    """The same colors as CSS custom properties, for a page that draws with HTML or SVG."""
    rows = [f"--state-{k.replace('_', '-')}: {v};" for k, v in STATE_COLOR.items()]
    rows += [f"--state-wait: {WAIT_COLOR};"] + [f"--group-{k}: {v};" for k, v in GROUP_COLOR.items()]
    rows += [f"--phase-{k}: {v};" for k, v in PHASE_COLOR.items()]
    rows += [f"--req-{i}: {c};" for i, c in enumerate(REQUEST_COLORS)]
    rows += [f"--flight: {FLIGHT};", f"--chart-surface: {SURFACE};", f"--chart-text: {TEXT};", f"--chart-text2: {TEXT_2};", f"--chart-grid: {GRID};",
             f"--warn-bg: {WARN_BG};"]
    return " ".join(rows)


def page_css() -> str:
    """One CSS block for a page: the chart colors (the same in light and dark: a chart is drawn on the white surface it
    was checked on) and the page colors for light and for dark."""
    one = lambda mode: " ".join(f"--{k}: {v};" for k, v in PAGE[mode].items())
    return (f":root {{ color-scheme: light; {css_vars()} {one('light')} }}\n"
            f"@media (prefers-color-scheme: dark) {{ :root {{ color-scheme: dark; {one('dark')} }} }}\n")


def js_colors() -> dict:
    """The colors a page script draws with (a canvas cannot read a CSS pattern): states, the merged wait, requests, the rest."""
    return {"state": dict(STATE_COLOR), "hatched": [k for k in STATE_ORDER if STATE_HATCH[k]], "wait": WAIT_COLOR, "label": dict(STATE_LABEL),
            "wait_label": WAIT_LABEL, "order": list(STATE_ORDER), "request": list(REQUEST_COLORS), "flight": FLIGHT, "surface": SURFACE, "text": TEXT,
            "text2": TEXT_2, "grid": GRID, "select": SELECT, "select_fill": SELECT_FILL}


def checked_palettes() -> list:
    """[(name, colors, labels, cyclic, second)]: every palette a chart draws with, in the order its colors can touch.
    cyclic "star": the first color lies on each of the others. second: {frozenset of two labels: what else tells the two apart}."""
    hatch = "a hatch on the waiting state"
    out = [("device states (stack order)", [STATE_COLOR[k] for k in STATE_ORDER], list(STATE_ORDER), False,
            {frozenset(("transfer", "net_wait")): hatch, frozenset(("net_wait", "peer_wait")): "the hue; both are hatched",
             frozenset(("peer_wait", "idle")): hatch}),
           ("device states, the two waits as one", [STATE_COLOR["compute"], STATE_COLOR["transfer"], WAIT_COLOR, STATE_COLOR["idle"]],
            ["compute", "transfer", "wait", "idle"], False, {frozenset(("transfer", "wait")): "a cross hatch on the wait",
                                                             frozenset(("wait", "idle")): "a cross hatch on the wait"}),
           ("groups", [GROUP_COLOR[k] for k in GROUP_ORDER], list(GROUP_ORDER), False,
            {frozenset(("communication", "idle")): "a column head: the groups are table columns, no chart stacks them"}),
           ("phases of a run (time order)", list(PHASE_COLOR.values()), list(PHASE_COLOR), False,
            {frozenset(("setup", "warmup")): "a hatch on the warm-up request", frozenset(("warmup", "prefill")): "a hatch on the warm-up request"}),
           ("requests (Okabe and Ito, cyclic)", list(REQUEST_COLORS), list(REQUEST_ORDER), True,
            {frozenset((REQUEST_ORDER[i], REQUEST_ORDER[(i + 1) % len(REQUEST_ORDER)])): REQUEST_SECOND for i in range(len(REQUEST_ORDER))}),
           ("parts of an all-reduce (stack order)", [TPCOST_COLOR[k] for k in TPCOST_ORDER], list(TPCOST_ORDER), False,
            {frozenset(p): "a pattern: " + ", ".join(f"{k} has {PATTERN_WORDS[TPCOST_PATTERN[k]]}" for k in p if TPCOST_PATTERN[k])
             for p in zip(TPCOST_ORDER, TPCOST_ORDER[1:])}),
           ("range selection (its outline on every color under it)", [SELECT] + [STATE_COLOR[k] for k in STATE_ORDER] + [WAIT_COLOR, SURFACE],
            ["selection"] + list(STATE_ORDER) + ["wait", "surface"], "star", {})]
    for mode in ("light", "dark"):
        out.append((f"dashboard series, {mode}", [PAGE[mode][k] for k in SERIES], list(SERIES), False, {}))
        out.append((f"status, {mode}", [PAGE[mode][k] for k in STATUS], list(STATUS), False,
                    {frozenset(p): "a text label beside every status color" for p in zip(STATUS, STATUS[1:])}))
    return out
