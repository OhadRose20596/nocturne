"""One palette for the run card, the report and the dashboard (session 11, M6). A color means one thing everywhere.
States of a device (timeline.partition): the hue says the group, a hatch says "waiting".
  compute    blue, solid            group compute
  transfer   orange, solid          group communication
  net_wait   light orange, hatched  group communication
  peer_wait  gray, hatched          group idle
  idle       light gray, solid      group idle
The peer of a wait or of a frame is never a color: it is a label, or a line between the two device rows.
Phases of a run use hues that no state uses. Checked with the validator of the chart guidelines on the white surface:
neighbours in the stack differ by 14 or more for the common color vision deficiencies and 16 or more for full color
vision. The two grays and the light orange are pale on purpose (idle and waiting recede), so every chart that uses them
carries a legend and stands next to a table of the same numbers."""

STATE_COLOR = {"compute": "#257de0", "transfer": "#f47230", "net_wait": "#fbb98c", "peer_wait": "#7b8794", "idle": "#c9ced6"}
STATE_HATCH = {"compute": None, "transfer": None, "net_wait": "////", "peer_wait": "////", "idle": None}
STATE_LABEL = {"compute": "compute", "transfer": "transfer (copy, send)", "net_wait": "wait, data in flight",
               "peer_wait": "wait, peer still computing", "idle": "idle"}
STATE_ORDER = ("compute", "transfer", "net_wait", "peer_wait", "idle")
GROUP_COLOR = {"compute": "#257de0", "communication": "#f47230", "idle": "#7b8794"}
GROUP_ORDER = ("compute", "communication", "idle")
PHASE_COLOR = {"setup": "#6a4ce2", "warmup": "#ee7fac", "prefill": "#00b894", "decode": "#008a17", "teardown": "#5b4636"}
PHASE_LABEL = {"setup": "setup (connect, clocks, probe, shipping, load)", "warmup": "warm-up request (not counted)",
               "prefill": "prefill", "decode": "decode", "teardown": "teardown"}
FLIGHT = "#191919"          # a frame in flight between two device rows
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e4e6ea"


def css_vars() -> str:
    """The same colors as CSS custom properties, for a page that draws with HTML or SVG."""
    rows = [f"--state-{k.replace('_', '-')}: {v};" for k, v in STATE_COLOR.items()]
    rows += [f"--group-{k}: {v};" for k, v in GROUP_COLOR.items()]
    rows += [f"--phase-{k}: {v};" for k, v in PHASE_COLOR.items()]
    return " ".join(rows)
