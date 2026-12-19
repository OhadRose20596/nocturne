"""Session 14 part 1, pages (docs/MEASUREMENT.md section 23): the two lanes per device, the table under a timeline,
the palette check, and no color outside palette.py. Pure: runs under either Python.
Run: python -m pytest tests/bench/test_session14_pages.py"""
import copy
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from nocturne.engines.torch_tp import palette, palette_check, timeline

from .test_session11_report import E, REQ, mk

ROOT = Path(__file__).resolve().parents[2]
MS = 1_000_000
KIND = {k: i for i, k in enumerate(timeline.LANE_KINDS)}


def R0(e, r0):
    return dict(e, r0=float(r0))


def pair(read=True):
    """Two stages on two machines. a computes 0 to 10 ms and sends; b reads 11 to 12, computes 12 to 30 and sends back;
    a reads 39 to 40. With read=False the spans carry no start of the read, as a run from before session 14."""
    wa = E("recv_wait", 10.2 * MS, 40 * MS, "b", 16, ch="p")
    wb = E("recv_wait", 0, 12 * MS, "a", 64, ch="p")
    a = [E("compute", 0, 10 * MS), E("send", 10 * MS, 10.2 * MS, "b", 64, ch="p"), R0(wa, 39 * MS) if read else wa]
    b = [R0(wb, 11 * MS) if read else wb, E("compute", 12 * MS, 30 * MS), E("send", 30 * MS, 30.1 * MS, "a", 16, ch="p")]
    return mk(("a", 0, "m5", "mps", a), ("b", 1, "gtx", "cuda", b))


def lanes(run, clocks=None, **kw):
    reqs = [REQ(1, 0, 40 * MS)]
    return timeline.lanes_data(run, timeline.partition(run, reqs, clocks, intervals=True), reqs, **kw)


def blocks(L, rank, kind):
    return [c[2:4] for c in L["comm"] if c[0] == rank and c[1] == KIND[kind]]


# ---- C1 and C2: what a lane holds --------------------------------------------------------------------------------------------
def test_a_send_block_is_the_send_call_and_a_receive_block_is_the_read():
    L = lanes(pair())
    assert L["ranks"] == ["a", "b"] and [d["name"] for d in L["devices"]] == ["m5 mps", "gtx cuda:0"] and L["domain"] == [0, 40.0]
    assert L["compute"] == [[0, 0.0, 10.0, 1, 0, 0], [1, 12.0, 30.0, 1, 0, 0]]
    assert blocks(L, 0, "send") == [[10.0, 10.2]] and blocks(L, 1, "send") == [[30.0, 30.1]]
    assert blocks(L, 0, "read") == [[39.0, 40.0]] and blocks(L, 1, "read") == [[11.0, 12.0]]
    assert L["has_read"] is True and L["notes"] == [] and L["blocks"] == len(L["compute"]) + len(L["comm"])


def test_the_wait_before_a_read_is_split_at_the_start_of_the_send_it_waits_for():
    L = lanes(pair())
    assert all(d["split"] for d in L["devices"])
    assert blocks(L, 1, "peer_wait") == [[0.0, 10.0]] and blocks(L, 1, "net_wait") == [[10.0, 11.0]]          # a started to send at 10
    assert blocks(L, 0, "peer_wait") == [[10.2, 30.0]] and blocks(L, 0, "net_wait") == [[30.0, 39.0]]         # b started to send at 30
    assert blocks(L, 0, "wait") == [] and blocks(L, 1, "wait") == []


def test_a_frame_is_in_flight_from_the_end_of_the_send_call_to_the_start_of_the_read_with_the_bytes_of_both_ends():
    L = lanes(pair())
    assert L["flights"] == [[0, 1, 10.2, 11.0, 64, 1, 0, 64, 0], [1, 0, 30.1, 39.0, 16, 1, 0, 16, 0]]       # the last: the start of the read was recorded
    send = next(c for c in L["comm"] if c[0] == 0 and c[1] == KIND["send"])
    read = next(c for c in L["comm"] if c[0] == 1 and c[1] == KIND["read"])
    assert send[4:] == [1, 1, 64, 64, 0, 0, 0] and read[4:] == [1, 0, 64, 64, 0, 0, 0]       # request, peer, bytes, bytes at the other end, frame, step, holds the read


def test_a_run_from_before_the_read_start_has_one_block_for_the_wait_and_the_read_and_says_so():
    L = lanes(pair(read=False))
    assert L["has_read"] is False and not [c for c in L["comm"] if c[1] == KIND["read"]]
    assert blocks(L, 1, "peer_wait") == [[0.0, 10.0]] and blocks(L, 1, "net_wait") == [[10.0, 12.0]]
    assert L["flights"][0][2:4] == [10.2, 12.0] and "before the start of a read was recorded" in L["notes"][0]


def test_a_device_whose_split_cannot_be_read_gets_one_wait_block_and_one_wait_state():
    clocks = {"b": {"start": {"rtt_ns": 20 * MS, "rounds": 16}}}                     # a bound of 10 ms on every time of b
    L = lanes(pair(), clocks)
    assert [d["split"] for d in L["devices"]] == [False, False]
    assert blocks(L, 1, "wait") == [[0.0, 11.0]] and blocks(L, 0, "wait") == [[10.2, 39.0]]
    assert not [c for c in L["comm"] if c[1] in (KIND["net_wait"], KIND["peer_wait"])]
    assert {s[1] for s in L["states"]} <= {0, 1, 4, 5} and 5 in {s[1] for s in L["states"]}
    assert "cannot be told apart" in L["notes"][0] and "m5 mps, gtx cuda:0" in L["notes"][0]


def test_the_one_lane_view_gives_every_instant_of_a_device_one_state():
    L = lanes(pair())
    for di in (0, 1):
        iv = sorted(s[2:4] for s in L["states"] if s[0] == di)
        assert iv[0][0] == 0.0 and iv[-1][1] == 40.0 and all(a[1] == b[0] for a, b in zip(iv, iv[1:]))
    assert [s[1:] for s in L["states"] if s[0] == 0 and s[1] == 0] == [[0, 0.0, 10.0]]
    assert L["requests"] == [[1, 0.0, 40.0, 0, 0]] and L["colors"]["request"] == list(palette.REQUEST_COLORS)


def test_a_window_cuts_every_block_and_moves_the_origin():
    L = lanes(pair(), window=(5 * MS, 20 * MS), origin="time since the start of step 3", presets=[["step 3", 0, 15]])
    assert L["domain"] == [0, 15.0] and L["origin"] == "time since the start of step 3" and L["presets"] == [["step 3", 0, 15]]
    assert L["compute"] == [[0, 0.0, 5.0, 1, 0, 0], [1, 7.0, 15.0, 1, 0, 0]]
    assert blocks(L, 0, "peer_wait") == [[5.2, 15.0]] and blocks(L, 0, "read") == [] and len(L["flights"]) == 1


def test_the_scope_of_a_page_is_the_request_when_it_is_short_enough():
    run, reqs = pair(), [REQ(1, 0, 40 * MS)]
    t0, t1, words = timeline.lanes_scope(run, reqs, 1, 100)
    assert (t0, t1, words) == (0, 40 * MS, "time since the start of request 1")
    assert timeline.lanes_scope(run, reqs, 1, 5) is None and timeline.lanes_scope(run, reqs, 9, 100) is None


def test_the_table_under_a_timeline_has_seconds_the_critical_compute_and_the_bytes_of_both_ends():
    run, reqs = pair(), [REQ(1, 0, 40 * MS)]
    part = timeline.partition(run, reqs, None)
    tab = timeline.device_table(part, timeline.critical_compute(run, reqs), timeline.frame_check(run))
    page = timeline.table_page(tab)
    assert page["rows"][0][:3] == ["device", "compute", "transfer"] and page["rows"][0][-1] == "on the critical path"
    assert page["rows"][1][0] == "m5 mps" and page["rows"][1][1].startswith("0.0100 s (25.0%)") and page["rows"][-1][0] == "all 2 devices (sum)"
    assert page["links"] == [["link, sender to receiver", "frames checked", "differ", "one end only", "bytes sent", "bytes received"],
                             ["a to b", "1", "0", "0", "64", "64"], ["b to a", "1", "0", "0", "16", "16"]]
    assert page["lines"][0].startswith("Compute on the critical path: 0.0280 s (70.0%)") and page["lines"][1].startswith("Frames checked at both ends: 2, differ: 0")
    assert timeline.table_page(None) is None


def test_a_filled_page_has_the_palette_the_renderer_and_the_data():
    for name in ("timeline_page.html", "explorer_page.html"):
        tpl = (Path(timeline.__file__).parent / name).read_text()
        assert all(mark in tpl for mark in ("/*PALETTE*/", "/*LANES*/", "/*DATA*/null")), name
        html = timeline.fill_page(tpl, {"x": "</script>"})
        assert not re.search(r"/\*(PALETTE|LANES|PATTERNS|DATA)\*/", html) and "const Lanes = " in html and "--state-compute:" in html
        assert '{"x":"<\\/script>"}' in html


# ---- C3: colors for every reader ---------------------------------------------------------------------------------------------
def test_every_palette_meets_the_bar_or_names_what_else_tells_two_neighbours_apart():
    rep = palette_check.report()
    assert len(rep) >= 9 and all(r["ok"] for r in rep), [r["palette"] for r in rep if not r["ok"]]
    for r in rep:
        for p in r["pairs"]:
            assert not p["under"] or p["second"], (r["palette"], p["a"], p["b"])
    states = next(r for r in rep if r["palette"].startswith("device states (stack"))
    assert all(states["min"][k]["min"] >= (16 if k == "full" else 14) for k in palette_check.KINDS)


def test_the_range_selection_of_the_lanes_is_a_palette_color_checked_against_every_color_under_it():
    sel = next(r for r in palette_check.report() if r["palette"].startswith("range selection"))
    assert sel["ok"] and len(sel["pairs"]) == 7 and all(p["a"] == "selection" and not p["under"] for p in sel["pairs"])
    assert {p["b"] for p in sel["pairs"]} == set(palette.STATE_ORDER) | {"wait", "surface"}
    assert palette_check.neighbours(list("abcd"), "star") == [(0, 1), (0, 2), (0, 3)]
    c = palette.js_colors()
    assert c["select"] == palette.SELECT and 0 < c["select_fill"] < 0.3


def test_a_palette_with_two_colors_one_cannot_tell_apart_fails_without_a_second_encoding():
    red_green = ["#d03b3b", "#3ba33b"]
    r = palette_check.check("x", red_green, ["a", "b"])
    assert not r["ok"] and "deuteranopia" in r["pairs"][0]["under"] and r["min"]["full"]["min"] > 16
    assert palette_check.check("x", red_green, ["a", "b"], second={frozenset(("a", "b")): "a number"})["ok"]
    assert palette_check.difference("#000000", "#000000") == 0 and palette_check.difference("#000000", "#ffffff") == pytest.approx(100, abs=0.1)


def test_requests_take_the_eight_colors_of_okabe_and_ito_and_a_number():
    assert len(palette.REQUEST_COLORS) == 8 == len(set(palette.REQUEST_COLORS)) and set(palette.REQUEST_COLORS) == set(palette.OKABE_ITO.values())
    assert palette.request_color(0) == palette.request_color(8) != palette.request_color(1)
    req = next(r for r in palette_check.report() if r["palette"].startswith("requests"))
    assert len(req["pairs"]) == 8 and all(p["second"] == palette.REQUEST_SECOND for p in req["pairs"])
    js = (Path(timeline.__file__).parent / "lanes.js").read_text()
    assert "C.request[it[2] % C.request.length]" in js and "ctx.fillText(s, a + 3, y + h - 3)" in js        # the strip and the number of a block


HEX = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b|\brgba?\(|\bhsla?\(")
OWN = "nocturne/engines/torch_tp/palette.py"
LIVE = ("nocturne/bench/live/page.html", "nocturne/bench/live/hybrid_page.html")       # the live bench pages of session 5 and 6: not charts of a run


def test_no_color_is_defined_outside_palette_py():
    found = {}
    for top in ("nocturne", "scripts"):
        for f in sorted((ROOT / top).rglob("*")):
            rel = f.relative_to(ROOT).as_posix()
            if f.suffix not in (".py", ".html", ".js", ".css") or rel == OWN or rel in LIVE or "__pycache__" in rel:
                continue
            hits = HEX.findall(f.read_text(errors="replace"))
            if hits:
                found[rel] = hits[:5]
    assert not found, found
    assert HEX.search(palette.page_css()) and len(HEX.findall((ROOT / OWN).read_text())) > 60


# ---- the review of part 1 (REVIEW_CODEX.md): M8, M9, M13, M15, L2, L3 ----------------------------------------------------------
def test_m8_a_wait_with_no_clock_relation_is_one_block_and_its_frames_have_no_flight():
    """The reviewer's case: the remote rank has no clock measurement. Before, its device was "not aligned" and still
    showed two kinds of wait and a timed flight."""
    run, reqs = pair(), [REQ(1, 0, 40 * MS)]
    run["ranks"][1]["aligned"] = False
    part = timeline.partition(run, reqs, None, intervals=True)
    L = timeline.lanes_data(run, part, reqs)
    assert part["no_clock_ranks"] == ["b"] and [(d["aligned"], d["split"]) for d in L["devices"]] == [(True, False), (False, False)]
    assert L["flights"] == [] and blocks(L, 1, "wait") == [[0.0, 11.0]] and blocks(L, 0, "wait") == [[10.2, 39.0]]
    assert not [c for c in L["comm"] if c[1] in (KIND["net_wait"], KIND["peer_wait"])]
    assert blocks(L, 0, "send") == [[10.0, 10.2]] and L["compute"][1][1:3] == [12.0, 30.0]            # a span keeps its own length
    assert any("no measured relation" in n and "2 frames" in n for n in L["notes"])
    for dev in part["per_device"].values():
        w = dev["window"]
        assert w["no_clock_wait_ns"] == w["wait_ns"] > 0 and w["ns"]["peer_wait"] == 0 and not timeline.split_reliable(w)
        assert w["hidden_comm_ns"] is None                           # no frame of this pair has a time in flight
    assert all(r[4] == "not separable" for r in timeline.table_text(timeline.device_table(part))[1:])
    run["ranks"][1]["aligned"] = True                                # with the relation the same spans split again
    assert timeline.lanes_data(run, timeline.partition(run, reqs, None, intervals=True), reqs) == lanes(pair())
    three = mk(("a", 0, "m5", "mps", [E("recv_wait", 0, 10 * MS, "c", 8, ch="p"), E("recv_wait", 10 * MS, 20 * MS, "b", 8, ch="g")]),
               ("b", 1, "gtx", "cuda", [E("send", 15 * MS, 15.1 * MS, "a", 8, ch="g")]), ("c", 2, "pc", "cuda", [E("send", 5 * MS, 5.1 * MS, "a", 8, ch="p")]))
    three["ranks"][2]["aligned"] = False                             # one peer of three without a relation: only its waits are in doubt
    w = timeline.partition(three, [REQ(1, 0, 20 * MS)])["per_device"]["m5 mps"]["window"]
    assert w["no_clock_wait_ns"] == 10 * MS and w["ns"]["peer_wait"] == 5 * MS and w["near_split_share_of_wait"] == 0.5


def test_m9_every_flight_says_whether_the_start_of_its_read_was_recorded():
    run = pair()
    del run["ranks"][1]["events"][0]["r0"]                           # one link of a run of today: its frames were read by another thread
    L = lanes(run)
    assert L["has_read"] is True
    assert L["flights"] == [[0, 1, 10.2, 12.0, 64, 1, 0, 64, 1], [1, 0, 30.1, 39.0, 16, 1, 0, 16, 0]]
    assert any("not recorded for 1 of the frames on a -> b" in n and "part of the wait block" in n for n in L["notes"])
    net = next(c for c in L["comm"] if c[0] == 1 and c[1] == KIND["net_wait"])
    assert net[2:4] == [10.0, 12.0] and net[10] == 1 and all(c[10] == 0 for c in L["comm"] if c is not net)
    old = lanes(pair(read=False))
    assert [f[8] for f in old["flights"]] == [1, 1] and "part of the wait block" in old["notes"][0] and "data in flight" in old["notes"][0]
    run = pair()
    run["ranks"][1]["events"][0]["r0_at"] = 10.6 * MS                # the reader thread had the header before the scheduler asked for the frame
    assert lanes(run)["flights"][0] == [0, 1, 10.2, 10.6, 64, 1, 0, 64, 0]


def test_m9_the_reader_thread_gives_the_start_of_the_read_to_the_span(tmp_path):
    from nocturne.engines.torch_tp import recorder
    rec = recorder.Recorder("s0/0", 0, "m5", "cpu")
    head = rec.t - 500                                                           # the header was read 500 ns before the span starts
    rec.lap_to("recv_wait", recorder.now_ns(), "s1/0", 40, recorder.CH_CTL, head)
    rec.lap("recv_wait", "s1/0", 40, recorder.CH_PIPE, None)
    assert rec.ev[0][10] == head and rec.ev[1][10] is None
    rec.write(tmp_path)
    e = timeline.load(tmp_path)["ranks"][0]["events"][0]
    assert e["r0_at"] == head < e["t0"] == e["r0"] <= e["t1"]                    # the block is clamped into its span, the flight is not


def test_m15_a_row_whose_request_is_not_a_whole_number_is_refused_before_a_page_is_built(tmp_path):
    import gzip
    good = ["recv_wait", 10, 20, 0, 1, "s1/0", 40, 1, 0, "c", 15]
    assert timeline.row_fault(dict(zip(timeline.COLS, good))) is None
    assert timeline.row_fault(dict(zip(timeline.COLS, good[:10]))) is None       # a file of ten columns, from before the read start
    for i, v, word in ((4, "<img src=x onerror=alert(1)>", "req is not a whole number"), (3, 1.5, "step"), (6, True, "bytes"), (5, 7, "peer is not text"),
                       (1, "0", "t0_ns"), (10, "x", "r0_ns"), (0, None, "kind")):
        bad = list(good)
        bad[i] = v
        assert word in timeline.row_fault(dict(zip(timeline.COLS, bad))), word
    with gzip.open(tmp_path / "timeline_s0_0.jsonl.gz", "wt") as f:
        f.write(json.dumps({"rank": "s0/0", "gid": 0, "host": "m5", "device": "cpu"}) + "\n" + json.dumps(good) + "\n")
        f.write(json.dumps(good[:4] + ["<b>x</b>"] + good[5:]) + "\n")
    with pytest.raises(ValueError, match="timeline_s0_0.jsonl.gz, event 2: req is not a whole number"):
        timeline.load(tmp_path)


def test_l2_a_span_of_38_ns_keeps_its_two_ends():
    L = lanes(mk(("a", 0, "m5", "mps", [E("compute", 0, 1000), E("compute", 1_000_011, 1_000_049), E("compute", 2 * MS, 40 * MS)])))
    assert L["compute"][1][1:3] == [1.000011, 1.000049] and L["domain"] == [0, 40.0]       # ms with six decimals: whole ns


def test_l3_a_run_with_no_decode_step_keeps_its_table_and_shows_its_inference_window():
    run, reqs = pair(), [REQ(1, 0, 40 * MS)]
    for rk in run["ranks"]:
        for e in rk["events"]:
            e["tokens"] = 4
    part = timeline.partition(run, reqs, None, intervals=True)
    rows = timeline.breakdown(run, reqs)
    assert timeline.pick_window(rows, None, None, 3) is None             # a prompt of four tokens and one step: no decode step
    tab = timeline.table_page(timeline.device_table(part, timeline.critical_compute(run, reqs), timeline.frame_check(run)))
    d = timeline.page_data(run, rows, timeline.summary(rows), {}, {}, {}, None, None, part, reqs, tab)
    assert d["table"] == tab and d["lanes"]["compute"] and d["lanes"]["domain"] == [0, 40.0]
    assert d["window"]["first_step"] is None and "no decode step" in d["window"]["scope"]
    tpl = (Path(timeline.__file__).parent / "timeline_page.html").read_text()
    assert tpl.index('Lanes.table($("tl-table"), D.table)') < tpl.index("No step was recorded") < tpl.index("Lanes.mount(")


def busy():
    """A warm-up request (0 to 1 ms), request 1 in slot 0 (2 to 40 ms, a pipeline exchange) and request 2 in slot 1,
    whose one compute block is 4 µs: under a pixel in the whole window."""
    wa = R0(E("recv_wait", 10.2 * MS, 40 * MS, "b", 16, step=1, ch="p"), 39 * MS)
    a = [E("compute", 0, 1 * MS, req=0, tokens=4), E("compute", 2 * MS, 10 * MS, step=1), E("send", 10 * MS, 10.2 * MS, "b", 64, step=1, ch="p"), wa,
         E("compute", 40 * MS, 40.004 * MS, step=2, req=2, slot=1)]
    b = [R0(E("recv_wait", 0, 12 * MS, "a", 64, step=1, ch="p"), 11 * MS), E("compute", 12 * MS, 30 * MS, step=1), E("send", 30 * MS, 30.1 * MS, "a", 16, step=1, ch="p")]
    run = mk(("a", 0, "m5", "mps", a), ("b", 1, "gtx", "cuda", b))
    reqs = [REQ(0, 0, 1 * MS, warmup=True), REQ(1, 2 * MS, 40 * MS), dict(REQ(2, 40 * MS, 41 * MS), slot=1)]
    return timeline.lanes_data(run, timeline.partition(run, reqs, None, intervals=True), reqs, window=(0, 41 * MS))


def drawn(data, moves=(), tmp_path=None, **kw):
    """What lanes.js draws for `data` on a canvas 1000 px wide, and the tooltip at each of `moves` (lanes_harness.js)."""
    node = shutil.which("node")
    if not node:
        pytest.skip("no node on this machine: the lanes are not drawn here")
    f = tmp_path / "in.json"
    f.write_text(json.dumps(dict({"data": data, "width": 1000, "moves": list(moves)}, **kw)))
    r = subprocess.run([node, str(ROOT / "tests/bench/lanes_harness.js"), str(Path(timeline.__file__).parent / "lanes.js"), str(f)],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


X = lambda t: 176 + t / 41 * (1000 - 176 - 14)  # noqa: E731 - the place of a time (ms) of busy() on that canvas


def test_m13_the_lanes_draw_a_hatched_warm_up_and_name_the_request_of_a_narrow_block_and_of_a_wait(tmp_path):
    """The canvas itself, at the zoom the page opens with: not a search for a drawing instruction in the source."""
    L = busy()
    assert [q[0::3] for q in L["requests"]] == [[0, 1], [1, 0], [2, 0]] and [q[4] for q in L["requests"]] == [0, 0, 1]
    C = L["colors"]
    out = drawn(L, [(X(40.002), 60), (X(40.002), 30), (X(0.5), 10), (X(20), 92)], tmp_path)
    rects = [c for c in out["calls"] if c[0] == "rect"]
    texts = [c[1] for c in out["calls"] if c[0] == "text"]
    warm = [r for r in rects if r[1] == {"pattern": C["request"][0]}]
    assert warm and warm[0][3] == 8 and warm[0][5] == 7, "the band of the warm-up request is hatched, in the row of slot 0"
    assert [r for r in rects if r[1] == C["request"][2] and r[3] == 8 + 19 and r[5] == 7], "request 2 has its band in the row of slot 1"
    assert "w0" in texts and "request 1" in texts and "request 2" not in texts and "2" not in texts       # the band and the block of request 2 are 1 px wide
    strips = [r for r in rects if r[1] == C["request"][1] and r[5] == 3 and r[3] == 87]
    assert len(strips) == 3 and sum(r[4] > 100 for r in strips) == 2, "the two waits of rank a carry the strip of request 1, as its read does"
    assert texts.count("1") >= 6                                              # and its number: compute, send side, waits and reads of both ranks
    block, band, warm_band, wait = out["tips"]
    assert "request 2" in block and "step 2" in block and "compute" in block             # the narrow block names its request in the tooltip
    assert band.startswith("<b>request 2</b>") and "slot 1" in band
    assert warm_band.startswith("<b>warm-up request 0</b> (not counted)")
    assert "request 1" in wait and "wait, the peer has not started to send" in wait
    assert any(l.startswith("warm-up request (hatched") for l in out["legend"]) and any("its number where it fits" in l for l in out["legend"])


# ---- part 7, D2: the interaction of the explorer in the one renderer -------------------------------------------------------
T = lambda x: (x - 176) / (1000 - 176 - 14) * 41   # noqa: E731 - the time (ms) at a place of that canvas, at the opening view of busy()


def test_d2_the_wheel_zooms_at_the_cursor_with_no_key_and_shift_or_a_sideways_swipe_moves(tmp_path):
    x = X(20.0)
    out = drawn(busy(), tmp_path=tmp_path, events=[
        {"type": "wheel", "x": x, "dy": -200}, {"type": "wheel", "x": x, "dy": 200},                  # in at the cursor, and back
        {"type": "wheel", "x": x, "dy": -400}, {"type": "wheel", "x": x, "dy": 60, "shift": True},     # in, then Shift and the wheel: later
        {"type": "wheel", "x": x, "dx": -90, "dy": 10}, {"type": "wheel", "x": 100, "dy": -200}])       # a sideways swipe: earlier; over the device names: nothing
    v = out["views"]
    assert v[0][1] - v[0][0] == pytest.approx(41 * 2.718281828 ** -0.4, rel=1e-6)                     # no Ctrl, no Cmd
    assert (20.0 - v[0][0]) / (v[0][1] - v[0][0]) == pytest.approx(20.0 / 41, rel=1e-6), "the time under the cursor stays under it"
    assert v[1] == pytest.approx([0, 41], abs=1e-6)
    span = v[2][1] - v[2][0]
    assert v[3][1] - v[3][0] == pytest.approx(span) and v[3][0] - v[2][0] == pytest.approx(60 / 810 * span), "Shift and the wheel move, the zoom stays"
    assert v[4][1] - v[4][0] == pytest.approx(span) and v[4][0] - v[3][0] == pytest.approx(-90 / 810 * span), "a sideways swipe moves"
    assert v[5] == v[4] and out["prevented"] == [True] * 5 + [False], "over the names of the devices the wheel scrolls the page"
    lines = drawn(busy(), tmp_path=tmp_path, events=[{"type": "wheel", "x": x, "dy": -3, "mode": 1}])["views"][0]      # a wheel that counts lines
    assert lines[1] - lines[0] == pytest.approx(41 * 2.718281828 ** (-48 * 0.002), rel=1e-6)


def test_d2_drag_moves_shift_drag_zooms_to_the_range_and_double_click_zooms(tmp_path):
    zoomed = [10.0, 30.0]
    drag = drawn(busy(), tmp_path=tmp_path, view=zoomed, events=[{"type": "pointerdown", "x": 600}, {"type": "pointermove", "x": 500}, {"type": "pointerup", "x": 500},
                                                              {"type": "pointermove", "x": 400}])
    assert drag["views"][0] == zoomed and drag["views"][1] == pytest.approx([10 + 100 / 810 * 20, 30 + 100 / 810 * 20]) and drag["views"][3] == drag["views"][2]
    a, b = X(8.0), X(16.0)
    out = drawn(busy(), tmp_path=tmp_path, events=[{"type": "pointerdown", "x": a, "shift": True}, {"type": "pointermove", "x": b, "shift": True},
                                                   {"type": "pointerup", "x": b}])
    assert out["views"][1] == pytest.approx([0, 41]) and out["views"][2] == pytest.approx([8.0, 16.0], abs=1e-6), "the view moves when the range is let go"
    C = busy()["colors"]
    sel = [c for c in out["calls"] if c[0] == "rect" and c[1] == C["select"] and c[2] == pytest.approx(a) and c[4] == pytest.approx(b - a)]
    assert sel, "the range is drawn in the palette's selection color while it is dragged"
    tiny = drawn(busy(), tmp_path=tmp_path, events=[{"type": "pointerdown", "x": a, "shift": True}, {"type": "pointerup", "x": a}])
    assert tiny["views"][1] == pytest.approx([0, 41]), "a Shift click with no range changes nothing"
    names = drawn(busy(), tmp_path=tmp_path, view=zoomed, events=[{"type": "pointerdown", "x": 90}, {"type": "pointermove", "x": 40}])
    assert names["views"][1] == zoomed, "a drag that starts on the device names moves nothing"
    right = drawn(busy(), tmp_path=tmp_path, view=zoomed, events=[{"type": "pointerdown", "x": 600, "button": 2}, {"type": "pointermove", "x": 500}])
    assert right["views"][1] == zoomed
    dbl = drawn(busy(), tmp_path=tmp_path, view=zoomed, events=[{"type": "dblclick", "x": 176 + 810 / 2}, {"type": "dblclick", "x": 176 + 810 / 2, "shift": True}])
    assert dbl["views"][0] == pytest.approx([17.5, 22.5]) and dbl["views"][1] == pytest.approx([10.0, 30.0]), "double click in, Shift and double click out"


def test_review_l2_a_range_that_is_cancelled_zooms_nothing_and_a_second_pointer_is_ignored(tmp_path):
    a, b = X(8.0), X(16.0)
    for how in ("pointercancel", "lostpointercapture"):
        out = drawn(busy(), tmp_path=tmp_path, events=[{"type": "pointerdown", "x": a, "shift": True}, {"type": "pointermove", "x": b, "shift": True},
                                                       {"type": how, "x": b}, {"type": "pointermove", "x": X(30.0)}])
        assert [v == pytest.approx([0, 41]) for v in out["views"]] == [True] * 4, f"{how}: the range is dropped and the view stays"
    two = drawn(busy(), tmp_path=tmp_path, events=[{"type": "pointerdown", "x": a, "shift": True}, {"type": "pointermove", "x": b, "shift": True},
                                                   {"type": "pointerdown", "x": X(30.0), "id": 2}, {"type": "pointermove", "x": X(35.0), "id": 2},
                                                   {"type": "pointerup", "x": X(35.0), "id": 2}, {"type": "pointerup", "x": b}])
    assert two["views"][4] == pytest.approx([0, 41]) and two["views"][5] == pytest.approx([8.0, 16.0], abs=1e-6), "the second pointer changes nothing; the first ends its range"
    after = drawn(busy(), tmp_path=tmp_path, view=[10.0, 30.0], events=[{"type": "pointerdown", "x": 600}, {"type": "pointerup", "x": 600}, {"type": "lostpointercapture", "x": 600},
                                                                      {"type": "pointerdown", "x": 600}, {"type": "pointermove", "x": 519}])
    assert after["views"][4] == pytest.approx([12.0, 32.0]), "the capture that ends after a release ends nothing twice"


def test_d2_a_touch_drag_moves_and_leaves_vertical_scrolling_and_the_tooltip_alone(tmp_path):
    out = drawn(busy(), tmp_path=tmp_path, view=[10.0, 30.0], events=[{"type": "pointermove", "x": X(20), "y": 92, "pointer": "touch"},
                                                                    {"type": "pointerdown", "x": 600, "pointer": "touch"}, {"type": "pointermove", "x": 519, "pointer": "touch"},
                                                                    {"type": "pointercancel", "x": 519, "pointer": "touch"}, {"type": "pointermove", "x": 300, "pointer": "touch"}])
    assert out["touchAction"] == "pan-y" and out["tipAfter"][0] is None, "a finger gets no tooltip, and the browser keeps the vertical scroll"
    assert out["views"][2] == pytest.approx([12.0, 32.0]) and out["views"][4] == out["views"][2], "the drag ends when the browser takes the gesture"
    assert {"pointerdown", "pointermove", "pointerup", "pointercancel", "wheel", "dblclick"} <= set(out["listeners"])
    assert not {"mousedown", "mousemove"} & set(out["listeners"])


def test_d2_two_runs_share_one_time_axis_and_each_tells_the_other_its_view(tmp_path):
    L = busy()
    assert L["domain"] == [0, 41.0]
    out = drawn(L, tmp_path=tmp_path, domain=[0, 100.0], endLabel="all 4 tokens done: 41 ms", events=[{"type": "wheel", "x": 176 + 405, "dy": -200}])
    texts = [c for c in out["calls"] if c[0] == "text"]
    assert out["told"][0] == pytest.approx([50 - 50 * 2.718281828 ** -0.4, 50 + 50 * 2.718281828 ** -0.4]) and out["views"][0] == out["told"][0]
    label = [t for t in texts if t[1] == "all 4 tokens done: 41 ms"]
    end_x = 176 + 41 / 100 * 810
    assert label and label[0][2] == pytest.approx(end_x + 6), "the end of the run is marked on the shared axis, where its own window ends"
    assert ["line", [5, 4]] in out["calls"], "with a dashed line"
    alone = drawn(L, tmp_path=tmp_path)
    assert alone["start"] == [0, 41.0] and not [c for c in alone["calls"] if c[0] == "text" and "tokens done" in c[1]] and ["line", [5, 4]] not in alone["calls"]
    wide = drawn(L, tmp_path=tmp_path, domain=[0, 100.0], events=[{"type": "pointermove", "x": 500}])
    assert wide["views"][0] == [0, 100.0], "with a shared axis the panel opens on the whole of it"
    js = (Path(timeline.__file__).parent / "lanes.js").read_text()
    assert "C.select" in js and not re.search(r"rgba\(|#[0-9a-fA-F]{6}\b", js), "the renderer holds no color of its own"


def test_m15_m9_the_tooltip_writes_no_field_of_the_data_as_markup_and_says_what_a_flight_ends_at(tmp_path):
    L = copy.deepcopy(busy())
    send = next(c for c in L["comm"] if c[0] == 0 and c[1] == KIND["send"])
    send[4] = send[8] = send[9] = "<img src=x onerror=alert(1)>"              # request, frame and step of a page that did not come from our loader
    L["flights"][0][8] = 1                                                    # the start of this read was not recorded
    L["flights"][0][5] = "<i>1</i>"
    mid = ((X(10.2) + X(11.0)) / 2, (82 + 157) / 2)
    out = drawn(L, [(X(10.1), 80), mid], tmp_path)
    tip, flight = out["tips"]
    assert "send call" in tip and "<img" not in tip and "onerror" not in tip and "request" not in tip
    assert "frame in flight" in flight and "<i>" not in flight and "the start of this read was not recorded" in flight
    assert ["line", [4, 3]] in out["calls"] and ["line", []] in out["calls"]                  # that flight is dashed, the other is not
    assert any("dashed" in l for l in out["legend"])


def test_m14_a_file_that_leads_outside_the_run_folder_is_not_opened(tmp_path):
    import gzip
    run, out = tmp_path / "exp" / "s" / "runs" / "R1", tmp_path / "elsewhere"
    run.mkdir(parents=True)
    out.mkdir()
    row = ["compute", 0, 10, 0, 1, None, 0, 1, 0, None, None]
    for d, name in ((run, "timeline_s0_0.jsonl.gz"), (out, "timeline_s9_9.jsonl.gz"), (out, "samples_rank_s9_9.jsonl.gz")):
        with gzip.open(d / name, "wt") as f:
            f.write(json.dumps({"rank": name[9:13].replace("_", "/"), "gid": 0, "host": "m5", "device": "cpu"}) + "\n" + json.dumps(row) + "\n")
    assert len(timeline.load(run)["ranks"]) == 1 and timeline.contained(run / "timeline_s0_0.jsonl.gz", run)
    for name in ("timeline_s9_9.jsonl.gz", "samples_rank_s9_9.jsonl.gz", "timeline_s9_9.jsonl"):       # the compressed and the plain pattern
        link = run / name
        link.symlink_to(out / name.replace(".jsonl", ".jsonl.gz").replace(".gz.gz", ".gz"))
        assert not timeline.contained(link, run)
        with pytest.raises(ValueError, match=f"{name} leads outside the run folder: not read"):
            timeline.load(run)
        link.unlink()
    inner = run / "timeline_s1_0.jsonl.gz"
    inner.symlink_to(run / "timeline_s0_0.jsonl.gz")                 # a link that stays inside the folder is read
    assert timeline.contained(inner, run) and not timeline.contained(run / "nope" / ".." / ".." / "x", run)
