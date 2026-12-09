"""The ladder (pure), the first frame handshake, the relay, and the connector on loopback with fake hosts.
Run: .venv/bin/python -m pytest tests/net   (no torch)."""
import socket
import threading
import time

import pytest

from nocturne.net import handshake, ladder
from nocturne.net.connector import Endpoint, LinkFailed
from nocturne.net.handshake import pack

from .util import RelayThread, free_port

JOB, TOKEN = "job_a", "ab" * 32


# ---- the pure ladder -------------------------------------------------------------------------------------------------
def cand(host, lan, port, observed, mapped=None):
    return {"host": host, "lan": lan, "port": port, "observed": observed, "mapped": mapped}


def test_address_kinds():
    assert ladder.address_kind("127.0.0.1") == "loopback"
    assert ladder.address_kind("192.168.1.5") == "private"
    assert ladder.address_kind("100.64.3.1") == "cgnat"
    assert ladder.address_kind("8.8.8.8") == "public"
    assert ladder.address_kind("not an address") == "invalid"


def test_nat_guess():
    assert ladder.nat_guess(["192.168.1.5"], "84.1.2.3", "84.1.2.3") == "nat"
    assert ladder.nat_guess(["192.168.1.5"], "100.70.0.9", "84.1.2.3") == "cgnat"
    assert ladder.nat_guess(["192.168.1.5"], "84.1.2.3", "84.9.9.9") == "cgnat"
    assert ladder.nat_guess(["192.168.1.5"], None, "84.1.2.3") == "unknown"
    assert ladder.nat_guess(["84.1.2.3"], None, "84.1.2.3") == "public"


def test_link_ids():
    assert ladder.link_id("c", 3) == "c3"
    assert ladder.link_id("d", 2, 1) == "d1.2"
    assert ladder.valid_link("c3") and ladder.valid_link("d1.2") and ladder.valid_link("p0123abcd")
    for bad in ("", "x1", "c", "d1", "c1; rm", None, 7, "d1.2.3"):
        assert not ladder.valid_link(bad)


def test_same_home_and_order():
    a = cand("a", ["192.168.1.5"], 50071, "84.1.2.3")
    b = cand("b", ["192.168.1.6"], 50072, "84.1.2.3")
    c = cand("c", ["10.0.0.4"], 50073, "91.5.5.5", ["91.5.5.5", 40000])
    assert ladder.same_home(a, b) and not ladder.same_home(a, c)
    home = ladder.attempts(a, b)
    assert [e["step"] for e in home] == list(ladder.STEPS)
    assert home[0]["addrs"] == [["192.168.1.6", 50072]] and home[0]["skip"] is None
    assert home[1]["skip"] and home[3]["skip"] == "not built" and home[4]["skip"] is None
    assert home[2]["by"] == "acceptor" and home[2]["addrs"] == [["192.168.1.5", 50071]]
    far = ladder.attempts(a, c)
    assert far[0]["skip"] == "not in the same home"
    assert far[1]["addrs"] == [["91.5.5.5", 40000]] and far[1]["by"] == "dialer"
    assert far[2]["skip"]                                   # a has no mapping and is in another home
    back = ladder.attempts(c, a)
    assert back[1]["skip"] and back[2]["addrs"] == [["91.5.5.5", 40000]] and back[2]["by"] == "acceptor"


def test_steps_off_and_tracker_lan():
    a = cand("a", ["192.168.1.5"], 1, "192.168.1.5")
    b = cand("b", ["192.168.1.6"], 2, "127.0.0.1")
    assert ladder.same_home(a, b)                           # both seen by the tracker with addresses of its own network
    only = ladder.attempts(a, b, ("relay",))
    assert [e["skip"] for e in only] == ["off", "off", "off", "off", None]
    assert ladder.best_path({"relay": 1, "mapped": 2}) == "mapped" and ladder.best_path({}) is None


# ---- the handshake ---------------------------------------------------------------------------------------------------
def test_handshake_frame_and_match():
    raw = pack({"job": JOB, "token": TOKEN, "link": "c1"})
    assert handshake.looks_like_hello(raw[:5])
    assert not handshake.looks_like_hello(b"GET /")
    assert not handshake.looks_like_hello(b"POST ")
    a, b = socket.socketpair()
    a.sendall(raw)
    msg = handshake.read(b)
    assert handshake.matches(msg, JOB, TOKEN)
    assert not handshake.matches(msg, JOB, "cd" * 32)
    assert not handshake.matches(msg, "job_b", TOKEN)
    assert not handshake.matches({"job": JOB}, JOB, TOKEN)
    a.close(), b.close()


def test_handshake_refuses_large_wrong_and_slow():
    a, b = socket.socketpair()
    a.sendall(handshake.HEADER.pack(1 << 30, handshake.KIND_HELLO, handshake.UINT8, 1, 0, 0))
    with pytest.raises(handshake.HandshakeError):
        handshake.read(b)                                   # a header that asks for 1 GiB is refused before any allocation
    a.close(), b.close()
    a, b = socket.socketpair()
    a.sendall(handshake.HEADER.pack(8, 3, handshake.UINT8, 1, 0, 0) + b"\0" * 12)
    with pytest.raises(handshake.HandshakeError):
        handshake.read(b)                                   # not a HELLO frame
    a.close(), b.close()
    a, b = socket.socketpair()
    t0 = time.monotonic()
    with pytest.raises(handshake.HandshakeError):
        handshake.read(b, timeout=0.3)                      # silence
    assert time.monotonic() - t0 < 2
    a.close(), b.close()


# ---- the relay -------------------------------------------------------------------------------------------------------
@pytest.fixture()
def rt():
    r = RelayThread()
    r.call(r.relay.add_job, JOB, TOKEN)
    yield r
    r.stop()


def half(port, link, job=JOB, token=TOKEN, host="h"):
    s = socket.create_connection(("127.0.0.1", port), timeout=5)
    s.sendall(pack({"job": job, "token": token, "link": link, "relay": True, "host": host}))
    return s


def test_relay_splices_and_counts(rt):
    a, b = half(rt.port, "d0.1", host="x"), half(rt.port, "d0.1", host="y")
    assert handshake.read(a).get("ok") is True and handshake.read(b).get("ok") is True
    blob = bytes(range(256)) * 4096                         # 1 MiB, more than one chunk
    got = bytearray()

    def drain():
        while len(got) < len(blob):
            d = b.recv(1 << 16)
            if not d:
                break
            got.extend(d)

    t = threading.Thread(target=drain)
    t.start()
    a.sendall(blob)
    t.join(10)
    assert bytes(got) == blob
    b.sendall(b"pong" * 10)
    assert a.recv(40, socket.MSG_WAITALL) == b"pong" * 10
    a.close()
    assert b.recv(16) == b""                                # closing one half closes the other
    b.close()
    time.sleep(0.2)
    st = rt.call(rt.relay.stats, JOB)
    link = st["links"]["d0.1"]
    assert link["bytes_ab"] == len(blob) and link["bytes_ba"] == 40 and st["bytes"] == len(blob) + 40
    assert link["sides"] == ["x", "y"] and link["state"] == "closed"


def test_relay_refuses_bad_token_wrong_job_and_bad_link(rt):
    for s in (half(rt.port, "c1", token="00" * 32), half(rt.port, "c1", job="other"), half(rt.port, "c1; x")):
        s.settimeout(3)
        assert s.recv(16) == b""                            # closed with no answer
        s.close()
    assert rt.call(rt.relay.stats, JOB)["links"] == {}
    assert rt.relay.dropped == 3


def test_relay_third_connection_dropped_and_link_reusable(rt):
    a, b = half(rt.port, "c2"), half(rt.port, "c2")
    handshake.read(a), handshake.read(b)
    c = half(rt.port, "c2")
    c.settimeout(3)
    assert c.recv(16) == b""
    a.sendall(b"still here")
    assert b.recv(64) == b"still here"
    a.close(), b.close(), c.close()
    time.sleep(0.2)
    a, b = half(rt.port, "c2"), half(rt.port, "c2")           # after it closed, the same link id pairs again
    assert handshake.read(a).get("ok") is True and handshake.read(b).get("ok") is True
    a.close(), b.close()


def test_relay_cap_closes_the_job():
    r = RelayThread(cap_bytes=100_000)
    r.call(r.relay.add_job, JOB, TOKEN)
    a, b = half(r.port, "c1"), half(r.port, "c1")
    handshake.read(a), handshake.read(b)
    try:
        a.sendall(b"\0" * 400_000)
    except OSError:
        pass
    b.settimeout(5)
    n = 0
    while True:
        try:
            d = b.recv(1 << 16)
        except OSError:
            break
        if not d:
            break
        n += len(d)
    assert n <= 100_000
    time.sleep(0.2)
    assert r.call(r.relay.stats, JOB)["closed"] == "cap"
    c = half(r.port, "c3")
    c.settimeout(3)
    assert c.recv(16) == b""                                # a closed job takes no new link
    for s in (a, b, c):
        s.close()
    r.stop()


def test_relay_unpaired_half_times_out_and_leaves():
    r = RelayThread(pair_s=0.5)
    r.call(r.relay.add_job, JOB, TOKEN)
    a = half(r.port, "c1")
    a.settimeout(3)
    assert a.recv(16) == b""
    assert r.call(r.relay.stats, JOB)["links"]["c1"]["state"] == "no partner"
    b = half(r.port, "c4")
    time.sleep(0.1)
    b.close()
    time.sleep(0.3)
    assert r.call(r.relay.stats, JOB)["links"]["c4"]["state"] == "left"
    r.stop()


def test_front_refuses_wildcard_bind():
    import asyncio
    from nocturne.net.relay import Front, Relay
    with pytest.raises(ValueError):
        asyncio.run(Front(Relay()).start("0.0.0.0", free_port()))


# ---- the connector on loopback ---------------------------------------------------------------------------------------
def pair(rt, a_me, b_me, link="d0.1", steps=ladder.STEPS, b_steps=None, a_listen=("127.0.0.1",), b_listen=("127.0.0.1",),
         b_token=TOKEN):
    """Endpoint a dials, b accepts. Returns ((sock_a, rec_a), (sock_b, rec_b)) or raises what a raised."""
    quiet = lambda *_: None                                 # noqa: E731
    ea = Endpoint(JOB, TOKEN, ("127.0.0.1", rt.port), a_me, steps, a_listen, log=quiet)
    eb = Endpoint(JOB, b_token, ("127.0.0.1", rt.port), b_me, b_steps or steps, b_listen, log=quiet)
    out = {}

    def run(name, ep, dial):
        try:
            out[name] = ep.open(link, dial, timeout_s=8)
        except Exception as e:      # noqa: BLE001
            out[name] = e

    ts = [threading.Thread(target=run, args=("a", ea, True)), threading.Thread(target=run, args=("b", eb, False))]
    [t.start() for t in ts]
    [t.join(40) for t in ts]
    ea.close(), eb.close()
    for v in out.values():
        if isinstance(v, Exception):
            for w in out.values():
                if not isinstance(w, Exception):
                    w[0].close()
            raise v
    return out["a"], out["b"]


def talk(sa, sb):
    sa.sendall(b"from a")
    assert sb.recv(16) == b"from a"
    sb.sendall(b"from b")
    assert sa.recv(16) == b"from b"
    sa.close(), sb.close()


def test_ladder_lan_first(rt):
    pa, pb = free_port(), free_port()
    (sa, ra), (sb, rb) = pair(rt, cand("m", [], pa, "127.0.0.1"), cand("m", [], pb, "127.0.0.1"))
    assert ra["path"] == rb["path"] == "lan" and ra["dialed"] and not rb["dialed"]
    assert ra["steps"][0]["ok"] and ra["steps"][0]["addr"] == ["127.0.0.1", pb] and rb["steps"] == ra["steps"]
    assert ra["relay_local"] is None
    talk(sa, sb)
    time.sleep(0.2)
    st = rt.call(rt.relay.stats, JOB)["links"]["d0.1"]
    assert st["bytes_ab"] + st["bytes_ba"] < 4096            # only the path frames went through the tracker


def test_ladder_lan_fails_then_mapped(rt):
    pa, pb = free_port(), free_port()
    b = cand("m", [], free_port(), "127.0.0.1", ["127.0.0.1", pb])      # the offered LAN port is closed, the mapped one answers
    b_real = dict(b, port=pb)
    quiet = lambda *_: None                                 # noqa: E731
    ea = Endpoint(JOB, TOKEN, ("127.0.0.1", rt.port), cand("m", [], pa, "127.0.0.1"), listen=("127.0.0.1",), log=quiet)
    eb = Endpoint(JOB, TOKEN, ("127.0.0.1", rt.port), b_real, listen=("127.0.0.1",), log=quiet)
    eb.me = b                                               # it listens on pb but offers the closed port for the LAN step
    out = {}
    ts = [threading.Thread(target=lambda: out.update(a=ea.open("c1", True, 8))),
          threading.Thread(target=lambda: out.update(b=eb.open("c1", False, 8)))]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    (sa, ra), (sb, rb) = out["a"], out["b"]
    assert ra["path"] == rb["path"] == "mapped"
    assert [(s["step"], s["ok"]) for s in ra["steps"]] == [("lan", False), ("mapped", True)]
    assert "refused" in ra["steps"][0]["why"].lower()
    talk(sa, sb)
    ea.close(), eb.close()


def test_ladder_reverse_dial(rt):
    pa = free_port()
    a = cand("a", [], pa, "84.1.1.1", ["127.0.0.1", pa])     # only the dialing side can be reached
    b = cand("b", [], free_port(), "91.2.2.2")
    (sa, ra), (sb, rb) = pair(rt, a, b, link="d1.2", b_listen=())
    assert ra["path"] == rb["path"] == "reverse"
    assert [(s["step"], s["ok"]) for s in ra["steps"]] == [("lan", False), ("mapped", False), ("reverse", True)]
    assert ra["steps"][0]["why"] == "not in the same home"
    talk(sa, sb)


def test_ladder_all_direct_fail_then_relay(rt):
    a = cand("a", [], free_port(), "84.1.1.1", ["127.0.0.1", free_port()])   # every offered address is closed
    b = cand("b", [], free_port(), "91.2.2.2", ["127.0.0.1", free_port()])
    (sa, ra), (sb, rb) = pair(rt, a, b, link="c5", a_listen=(), b_listen=())
    assert ra["path"] == rb["path"] == "relay"
    assert [(s["step"], s["ok"]) for s in ra["steps"]] == [("lan", False), ("mapped", False), ("reverse", False), ("punch", False),
                                                           ("relay", True)]
    assert ra["steps"][3]["why"] == "not built"
    assert ra["relay_local"] is True                        # the test tracker is on loopback
    sa.sendall(b"x" * 1000)
    got = b""
    while len(got) < 1000:
        got += sb.recv(4096)
    talk(sa, sb)
    time.sleep(0.2)
    st = rt.call(rt.relay.stats, JOB)["links"]["c5"]
    assert st["bytes_ab"] + st["bytes_ba"] >= 1000


def test_ladder_relay_only_and_relay_off(rt):
    pa, pb = free_port(), free_port()
    a, b = cand("m", [], pa, "127.0.0.1"), cand("m", [], pb, "127.0.0.1")
    (sa, ra), (sb, rb) = pair(rt, a, b, link="c6", steps=("relay",))
    assert ra["path"] == "relay" and all(s["why"] == "off" for s in ra["steps"][:4])
    talk(sa, sb)
    far_a, far_b = cand("a", [], pa, "84.1.1.1"), cand("b", [], pb, "91.2.2.2")
    with pytest.raises(LinkFailed) as e:
        pair(rt, far_a, far_b, link="c7", steps=("lan", "mapped", "reverse"))
    assert "no path worked" in str(e.value)


def test_steps_are_the_intersection_of_both_sides(rt):
    a, b = cand("m", [], free_port(), "127.0.0.1"), cand("m", [], free_port(), "127.0.0.1")
    (sa, ra), (sb, rb) = pair(rt, a, b, link="c8", b_steps=("relay",))
    assert ra["path"] == "relay" and ra["steps"][0]["why"] == "off"
    talk(sa, sb)


def test_every_link_type_reverse(rt):
    for link in ("c1", "d0.1", "d2.3", "p0123abcd"):
        pa = free_port()
        (sa, ra), (sb, rb) = pair(rt, cand("a", [], pa, "84.1.1.1", ["127.0.0.1", pa]), cand("b", [], free_port(), "91.2.2.2"),
                                  link=link, b_listen=())
        assert ra["path"] == rb["path"] == "reverse" and ra["link"] == link
        talk(sa, sb)


def test_wrong_token_gets_no_partner(rt):
    a, b = cand("m", [], free_port(), "127.0.0.1"), cand("m", [], free_port(), "127.0.0.1")
    with pytest.raises(LinkFailed):
        pair(rt, a, b, link="c9", b_token="00" * 32)


def test_direct_listener_refuses_bad_token_wrong_job_and_plain_bytes(rt):
    port = free_port()
    ep = Endpoint(JOB, TOKEN, ("127.0.0.1", rt.port), cand("m", [], port, "127.0.0.1"), listen=("127.0.0.1",), log=lambda *_: None)
    for first in (pack({"job": JOB, "token": "00" * 32, "link": "c1", "direct": True, "n": 1}),
                  pack({"job": "other", "token": TOKEN, "link": "c1", "direct": True, "n": 1}),
                  pack({"job": JOB, "token": TOKEN, "link": "bad link", "direct": True, "n": 1}),
                  pack({"job": JOB, "token": TOKEN, "link": "c1"}),
                  b"GET / HTTP/1.1\r\n\r\n" + b"\0" * 16):
        s = socket.create_connection(("127.0.0.1", port), timeout=3)
        s.sendall(first)
        s.settimeout(3)
        try:
            assert s.recv(64) == b""
        except ConnectionResetError:
            pass                                            # closed with unread bytes: a reset is also "no answer"
        s.close()
    assert ep._held == {}
    s = socket.create_connection(("127.0.0.1", port), timeout=3)
    s.sendall(pack({"job": JOB, "token": TOKEN, "link": "c1", "direct": True, "n": 1}))
    assert handshake.read(s).get("ok") is True
    time.sleep(0.1)
    assert list(ep._held) == [("c1", 1)]
    ep.close(), s.close()


def test_endpoint_refuses_wildcard_bind(rt):
    for bad in ("0.0.0.0", "", "::"):
        with pytest.raises(ValueError):
            Endpoint(JOB, TOKEN, ("127.0.0.1", rt.port), cand("m", [], free_port(), None), listen=(bad,), log=lambda *_: None)


def test_no_tracker_fails_with_a_clear_message():
    ep = Endpoint(JOB, TOKEN, ("127.0.0.1", free_port()), cand("m", [], free_port(), None), log=lambda *_: None)
    with pytest.raises(LinkFailed) as e:
        ep.open("c1", True, timeout_s=1.5)
    assert "tracker" in str(e.value)


def test_the_record_holds_the_moment_of_the_move_and_the_relay_carries_nothing_after_it(rt):
    pa, pb = free_port(), free_port()
    w0 = time.time_ns()
    (sa, ra), (sb, rb) = pair(rt, cand("m", [], pa, "127.0.0.1"), cand("m", [], pb, "127.0.0.1"))
    for r in (ra, rb):
        assert r["path"] == "lan" and w0 <= r["relay_wall_ns"] <= r["final_wall_ns"] <= time.time_ns()
        assert 0 < r["relay_mono_ns"] <= r["final_mono_ns"]
    time.sleep(0.2)
    before = rt.call(rt.relay.stats, JOB)["links"]["d0.1"]
    assert before["state"] == "closed"                      # the relayed connection is gone before the caller sends a byte
    talk(sa, sb)
    time.sleep(0.2)
    after = rt.call(rt.relay.stats, JOB)["links"]["d0.1"]
    assert (after["bytes_ab"], after["bytes_ba"]) == (before["bytes_ab"], before["bytes_ba"])


def test_a_relayed_link_has_its_moment_too(rt):
    (sa, ra), (sb, rb) = pair(rt, cand("m", [], free_port(), "127.0.0.1"), cand("m", [], free_port(), "127.0.0.1"), steps=["relay"])
    assert ra["path"] == rb["path"] == "relay" and ra["relay_mono_ns"] <= ra["final_mono_ns"] and rb["final_wall_ns"] >= rb["relay_wall_ns"]
    talk(sa, sb)
