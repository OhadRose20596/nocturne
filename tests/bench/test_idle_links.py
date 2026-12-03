"""Idle links (session 11 part 2, VERIFY_part2.md section 3): every engine link asks the kernel for TCP keepalive.
Run: ~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_idle_links.py"""
import json
import socket
import threading

import pytest

pytest.importorskip("torch")
from nocturne.engines.torch_tp import hybrid, transport  # noqa: E402

IDLE_LIMIT_S = 300      # a link that carried nothing for longer than this was dead afterwards (home Wi-Fi, 2026-12-02)


def _socks():
    srv = transport.listen("127.0.0.1", 0)
    port = srv.getsockname()[1]
    box = {}
    t = threading.Thread(target=lambda: box.update(sock=srv.accept()[0]))
    t.start()
    c = transport.connect("127.0.0.1", port)
    t.join()
    srv.close()
    return c, box["sock"]


def _idle_opt():
    return getattr(socket, "TCP_KEEPIDLE", None) or getattr(socket, "TCP_KEEPALIVE", 0x10)


def test_the_probes_start_long_before_the_idle_limit_and_a_dead_peer_is_an_error_in_two_minutes():
    assert transport.KEEPALIVE_IDLE_S * 5 <= IDLE_LIMIT_S
    assert 0 < transport.KEEPALIVE_INTVL_S <= transport.KEEPALIVE_IDLE_S and transport.KEEPALIVE_CNT >= 3
    assert transport.KEEPALIVE_IDLE_S + transport.KEEPALIVE_INTVL_S * transport.KEEPALIVE_CNT <= 120


def test_a_link_has_keepalive_on_both_ends_with_the_engine_values():
    c, a = _socks()
    for s in (c, a):
        assert s.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) == 0          # a plain socket has none
    want = {"idle_s": transport.KEEPALIVE_IDLE_S, "intvl_s": transport.KEEPALIVE_INTVL_S, "cnt": transport.KEEPALIVE_CNT}
    for s in (c, a):
        link = transport.Link(s)
        assert link.keepalive == want
        assert s.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
        assert s.getsockopt(socket.IPPROTO_TCP, _idle_opt()) == transport.KEEPALIVE_IDLE_S
        assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL) == transport.KEEPALIVE_INTVL_S
        assert s.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT) == transport.KEEPALIVE_CNT
        link.close()


def test_keepalive_changes_no_byte_and_no_counter_of_a_frame():
    c, a = _socks()
    la, lb = transport.Link(c), transport.Link(a)
    la.send(transport.KIND_HIDDEN, b"\x01\x02\x03\x04", "uint8", (4,), aux0=7, aux1=9)
    raw = lb.sock.recv(64, socket.MSG_PEEK)
    assert raw == transport.HEADER.pack(4, transport.KIND_HIDDEN, transport.DTYPE_CODES["uint8"], 1, 7, 9) + (4).to_bytes(4, "little") + b"\x01\x02\x03\x04"
    assert lb.recv()[:2] == (transport.KIND_HIDDEN, b"\x01\x02\x03\x04")
    assert la.counters.snapshot()["sent_frames"] == 1 and la.counters.snapshot()["sent_bytes"] == len(raw)
    assert lb.counters.snapshot()["recv_frames"] == 1 and lb.counters.snapshot()["recv_bytes"] == len(raw)
    la.close(), lb.close()


def test_a_socket_that_takes_no_tcp_option_gives_none():
    class Sock:
        def setsockopt(self, *a):
            raise OSError(102, "Operation not supported on socket")
    assert transport.keepalive(Sock()) is None


def test_the_links_the_engine_opens_and_accepts_have_keepalive():
    phase = transport.Phase()
    listener = hybrid.Listener(["127.0.0.1"], 0, phase, log=lambda *a: None)
    port = listener.socks[0].getsockname()[1]
    out = hybrid.connect_link("127.0.0.1", port, {"role": "data", "gid": 3}, phase, timeout_s=10)
    hello, accepted = listener.q.get(timeout=10)
    assert hello == {"role": "data", "gid": 3}
    for link in (out, accepted):
        assert link.keepalive and link.keepalive["idle_s"] == transport.KEEPALIVE_IDLE_S
        assert link.sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE) != 0
        link.close()
    listener.close()
    assert json.dumps(out.keepalive)
