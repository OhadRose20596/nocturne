"""Session 14 part 1, pages (docs/MEASUREMENT.md section 23): the two lanes per device, the table under a timeline,
the palette check, and no color outside palette.py. Pure: runs under either Python.
Run: python -m pytest tests/bench/test_session14_pages.py"""
import re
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
    assert L["flights"] == [[0, 1, 10.2, 11.0, 64, 1, 0, 64], [1, 0, 30.1, 39.0, 16, 1, 0, 16]]
    send = next(c for c in L["comm"] if c[0] == 0 and c[1] == KIND["send"])
    read = next(c for c in L["comm"] if c[0] == 1 and c[1] == KIND["read"])
    assert send[4:] == [1, 1, 64, 64, 0, 0] and read[4:] == [1, 0, 64, 64, 0, 0]       # request, peer, bytes, bytes at the other end, frame, step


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
