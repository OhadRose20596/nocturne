"""The tracker (announce, gone hosts, the order channel, who may give orders, jobs, blobs, the registry API, the pages)
and the worker agent against it (orders, reconnect, a lost order). Run: .venv/bin/python -m pytest tests/tracker"""
import hashlib
import io
import json
import socket
import sys
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from nocturne.net import handshake
from nocturne.net.client import Tracker, TrackerError
from nocturne.net.handshake import pack
from nocturne.tracker import __main__ as tracker_main
from nocturne.tracker import pages
from nocturne.tracker.app import State
from nocturne.worker_agent.agent import Agent

from ..net.util import free_port
from .util import TrackerThread

TOKEN = "ab" * 32
KEY = "cd" * 32                # the worker key of the test's agent side
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture()
def tt(tmp_path):
    t = TrackerThread(tmp_path)
    yield t
    t.stop()


@pytest.fixture()
def tr(tt):
    c = Tracker("127.0.0.1", tt.port, key=KEY)
    yield c
    c.close()


def announce(tr, host="w1", **kw):
    return tr.announce({"host": host, "agent_version": 1, "inventory": {"os": "Darwin", "ram_gb": 16}, "addrs": {"lan": ["192.168.1.9"]}, **kw})


# ---- hosts -----------------------------------------------------------------------------------------------------------
def test_announce_list_and_a_gone_host_stays_listed(tt, tr):
    r = announce(tr)
    assert r["ok"] and r["observed"] == "127.0.0.1" and r["poll_s"] == 2.0 and r["gone_s"] == 1.5 and r["want"] == []
    h = tr.hosts()["hosts"]
    assert [(x["host"], x["state"]) for x in h] == [("w1", "online")] and h[0]["inventory"]["ram_gb"] == 16 and h[0]["addrs"]["lan"] == ["192.168.1.9"]
    time.sleep(1.8)
    h = tr.hosts()["hosts"]
    assert [(x["host"], x["state"]) for x in h] == [("w1", "gone")] and h[0]["silent_s"] > 1.5          # shown as gone, not deleted
    assert tr.call("POST", "/api/heartbeat", json={"host": "w1"})["ok"]
    assert tr.hosts()["hosts"][0]["state"] == "online"
    assert tr.call("POST", "/api/heartbeat", json={"host": "nobody"}) == {"ok": False, "announce": True}


def test_a_host_of_the_registry_is_listed_as_gone_after_a_tracker_restart(tmp_path):
    t = TrackerThread(tmp_path)
    c = Tracker("127.0.0.1", t.port, key=KEY)
    announce(c)
    announce(c)                                         # the same inventory again writes no second row
    assert len(c.call("GET", "/api/registry/history/w1")["rows"]) == 1
    t.stop()
    t2 = TrackerThread(tmp_path)
    c2 = Tracker("127.0.0.1", t2.port, key=KEY)
    h = c2.hosts()["hosts"]
    assert [(x["host"], x["state"]) for x in h] == [("w1", "gone")] and h[0]["last_seen"] is not None
    assert c2.poll("w1", 0)["announce"] is True         # the agent is told to announce again
    t2.stop()


def test_bad_names_and_bodies_are_refused(tt, tr):
    for body in ({"host": "a b"}, {"host": "../x"}, {"host": ""}, {}):
        with pytest.raises(TrackerError, match="400"):
            tr.call("POST", "/api/announce", json=body)
    r = httpx.post(tt.url + "/api/announce", content=b"not json", trust_env=False)
    assert r.status_code == 400
    big = httpx.post(tt.url + "/api/announce", content=b'{"host": "w1", "pad": "' + b"x" * (5 << 20) + b'"}', trust_env=False)
    assert big.status_code == 413                               # a body over 4 MiB is refused, also without a content length it trusts


# ---- who may give orders ---------------------------------------------------------------------------------------------
def test_local_means_a_loopback_peer_or_the_bind_address():
    front = SimpleNamespace(peers={4242: ("84.1.2.3", 5555), 4243: ("192.168.1.242", 6000)})
    st = State(None, None, front, own_addrs={"192.168.1.242"})
    req = lambda host, port: SimpleNamespace(client=SimpleNamespace(host=host, port=port))      # noqa: E731
    assert st.peer(req("127.0.0.1", 4242)) == "84.1.2.3" and not st.is_local(req("127.0.0.1", 4242))     # through the front, from outside
    assert st.is_local(req("127.0.0.1", 4243))                                                          # through the front, from this host's own address
    assert st.peer(req("127.0.0.1", 9999)) == "unknown" and not st.is_local(req("127.0.0.1", 9999))    # no record at the front: never local
    assert State(None, None, None).is_local(req("127.0.0.1", 9999))                                     # without a front the transport peer is the peer
    assert not st.is_local(req("10.0.0.7", 1))


def test_the_front_keeps_the_real_peer_for_the_application(tt):
    with httpx.Client(trust_env=False) as c:
        r = c.get(tt.url + "/api/whoami").json()
    assert r["observed"] == "127.0.0.1" and r["local"] is True and r["bind"] == ["127.0.0.1"]


def test_an_outside_peer_cannot_give_orders_open_jobs_or_read_blobs(tmp_path):
    from fastapi.testclient import TestClient
    from nocturne.net.relay import Relay
    from nocturne.registry.store import Registry
    from nocturne.tracker.app import build_app
    st = State(Registry(str(tmp_path / "r.sqlite")), Relay(), None, blob_dir=str(tmp_path / "b"))
    c = TestClient(build_app(st))                       # its peer is not a loopback address
    assert c.post("/api/announce", json={"host": "w1"}).status_code == 403            # no worker key
    assert c.post("/api/announce", json={"host": "w1"}, headers={"X-Nocturne-Worker": KEY}).status_code == 200
    assert c.get("/api/jobs/j").status_code == 403
    prof = {"host": "w1", "shape_key": "s", "profile": {"x": 1}}
    assert c.post("/api/registry/profile", json=prof).status_code == 403                  # a profile of a host comes from that host's worker
    assert c.post("/api/registry/profile", json=prof, headers={"X-Nocturne-Worker": "ef" * 32}).status_code == 403
    assert c.post("/api/registry/profile", json=prof, headers={"X-Nocturne-Worker": KEY}).status_code == 200
    assert c.post("/api/registry/link", json={"a": "w1", "b": "w2", "path": "lan", "link": {}}).status_code == 403
    assert c.post("/api/orders", json={"host": "w1", "op": "status", "args": {"tag": "t"}}).status_code == 403
    assert c.post("/api/jobs", json={"job": "j", "token": TOKEN}).status_code == 403
    assert c.delete("/api/jobs/j").status_code == 403
    assert c.get("/api/blobs/j/w1").status_code == 403
    assert c.get("/api/orders/abc").status_code == 403
    assert c.get("/api/hosts").status_code == 200       # reading stays open: no sign in (ADR-009)


class Outside(dict):
    """The front's table of real peers, with every proxied connection recorded as one from another network."""

    def __setitem__(self, port, peer):
        super().__setitem__(port, ("203.0.113.9", peer[1]))


FORGED = {"X-Forwarded-For": "127.0.0.1", "X-Forwarded-Port": "50080", "Forwarded": "for=127.0.0.1;proto=http", "X-Real-IP": "127.0.0.1"}


def test_forwarding_headers_do_not_make_an_outside_request_local(tt):
    """The server as `python -m nocturne.tracker` configures it, with a caller that is not on the tracker host."""
    tt.st.front.peers = Outside()
    with httpx.Client(trust_env=False, headers=FORGED) as c:
        for _ in range(2):                              # the second request rides the same connection
            who = c.get(tt.url + "/api/whoami").json()
            assert who["observed"] == "203.0.113.9" and who["local"] is False and "bind" not in who
            assert c.post(tt.url + "/api/orders", json={"host": "w1", "op": "status", "args": {"tag": "t"}}).status_code == 403
            assert c.post(tt.url + "/api/jobs", json={"job": "j", "token": TOKEN}).status_code == 403
            assert c.get(tt.url + "/api/jobs/j").status_code == 403
            assert c.delete(tt.url + "/api/hosts/w1/key").status_code == 403
            assert c.get(tt.url + "/api/blobs/j/w1").status_code == 403


# ---- the operator on another machine (ADR-011) --------------------------------------------------------------------------
OPKEY = "0f" * 32


def test_the_operator_key_makes_an_outside_request_the_tracker_hosts(tt, tmp_path):
    tt.st.front.peers = Outside()
    order = {"host": "w1", "op": "status", "args": {"tag": "t"}}
    with httpx.Client(trust_env=False, headers={"X-Nocturne-Operator": OPKEY}) as c:       # no key is set on this tracker: the header is only text
        assert c.get(tt.url + "/api/whoami").json()["local"] is False
        assert c.post(tt.url + "/api/orders", json=order).status_code == 403
    tt.st.operator_key = OPKEY
    with httpx.Client(trust_env=False) as c:                                                # an outside caller without the key
        assert c.get(tt.url + "/api/whoami").json()["local"] is False
        assert c.post(tt.url + "/api/jobs", json={"job": "j", "token": TOKEN}).status_code == 403
    for wrong in ("0f" * 31, "0f" * 33, "0e" * 32, ""):
        with httpx.Client(trust_env=False, headers={"X-Nocturne-Operator": wrong}) as c:
            assert c.post(tt.url + "/api/orders", json=order).status_code == 403
            assert c.get(tt.url + "/api/blobs/j/w1").status_code == 403
    with httpx.Client(trust_env=False, headers={"X-Nocturne-Operator": OPKEY}) as c:
        who = c.get(tt.url + "/api/whoami").json()
        assert who["local"] is True and who["observed"] == "203.0.113.9"                    # the operator's own address, as the tracker sees it
        assert c.post(tt.url + "/api/jobs", json={"job": "j", "token": TOKEN}).status_code == 200
        assert c.get(tt.url + "/api/jobs/j").status_code == 200
        assert c.post(tt.url + "/api/orders", json=order).status_code in (200, 409)        # allowed: w1 has no agent here, so the order itself may be refused
        assert c.post(tt.url + "/api/registry/link", json={"a": "w1", "b": "w2", "path": "relay", "link": {"rtt_ms": 1.0}}).status_code != 403
        assert c.delete(tt.url + "/api/jobs/j").status_code == 200
    with httpx.Client(trust_env=False, headers={"X-Nocturne-Worker": OPKEY}) as c:          # the operator key is not a worker key and the reverse
        assert c.post(tt.url + "/api/orders", json=order).status_code == 403


def test_the_operator_key_file_is_made_once_private_and_checked(tmp_path):
    f = tmp_path / "t" / "operator.key"
    assert tracker_main.operator_key(None) is None
    k = tracker_main.operator_key(str(f))
    assert len(k) == 64 and int(k, 16) >= 0 and oct(f.stat().st_mode & 0o777) == "0o600"
    assert tracker_main.operator_key(str(f)) == k                                           # the same key at the next start
    f.write_text("short\n")
    with pytest.raises(ValueError, match="64 hex digits"):
        tracker_main.operator_key(str(f))


def test_the_client_sends_the_operator_key_only_to_its_own_tracker(tmp_path, monkeypatch):
    from nocturne.net import client
    keys = tmp_path / "operator_keys.json"
    keys.write_text(json.dumps({"84.1.2.3:50080": OPKEY, "10.0.0.9:50080": "not a key"}))
    monkeypatch.setenv("NOCTURNE_OPERATOR_KEYS", str(keys))
    assert client.operator_key("84.1.2.3", 50080) == OPKEY
    assert client.operator_key("84.1.2.3", 50081) is None and client.operator_key("10.0.0.9", 50080) is None
    assert Tracker("84.1.2.3", 50080).http.headers.get("x-nocturne-operator") == OPKEY
    assert "x-nocturne-operator" not in Tracker("127.0.0.1", 50080).http.headers           # another tracker: nothing is sent
    w = Tracker("84.1.2.3", 50080, key=KEY).http.headers                                     # an agent sends its worker key, never the operator's
    assert w.get("x-nocturne-worker") == KEY and "x-nocturne-operator" not in w
    monkeypatch.setenv("NOCTURNE_OPERATOR_KEYS", str(tmp_path / "none.json"))
    assert client.operator_key("84.1.2.3", 50080) is None


def test_a_remote_operator_with_the_key_runs_an_order_through_the_agent(tt, agent, tmp_path, monkeypatch):
    keys = tmp_path / "operator_keys.json"
    keys.write_text(json.dumps({f"127.0.0.1:{tt.port}": OPKEY}))
    monkeypatch.setenv("NOCTURNE_OPERATOR_KEYS", str(keys))
    tt.st.operator_key = OPKEY
    tt.st.front.peers = Outside()                               # from now on every new connection is one from another network
    with pytest.raises(TrackerError, match="403"):
        Tracker("127.0.0.1", tt.port, key=KEY).order("w1", "status", {"tag": "x"})
    op = Tracker("127.0.0.1", tt.port)                          # the operator's client reads the key file by itself
    assert op.whoami()["local"] is True
    assert op.run("w1", "status", {"tag": "x"}, 15) == {"ranks": {}}


def test_a_request_the_front_has_no_record_of_is_not_local(tt):
    class Forgetful(dict):
        def __setitem__(self, port, peer):
            pass

    tt.st.front.peers = Forgetful()
    with httpx.Client(trust_env=False, headers=FORGED) as c:
        who = c.get(tt.url + "/api/whoami").json()
        assert who["observed"] == "unknown" and who["local"] is False
        assert c.post(tt.url + "/api/jobs", json={"job": "j", "token": TOKEN}).status_code == 403


def test_every_spelling_of_all_addresses_is_refused():
    for bind in ("0.0.0.0", "::", "0", "", "*", "0x0.0.0.0", "0.0", "::0", "0:0:0:0:0:0:0:0", "000.000.000.000", "localhost", "tracker.example"):
        assert tracker_main.is_wildcard(bind), bind
    for bind in ("127.0.0.1", "192.168.1.242", "::1", "fe80::1"):
        assert not tracker_main.is_wildcard(bind), bind


# ---- a worker name belongs to one worker key ---------------------------------------------------------------------------
def test_a_stranger_who_knows_a_worker_name_gets_no_orders_and_no_job_token(tt, tr):
    announce(tr)
    stranger, nokey = Tracker("127.0.0.1", tt.port, key="ef" * 32), httpx.Client(trust_env=False)
    oid = tr.order("w1", "start_rank", {"tag": "run1", "name": "s1/0", "port": 50071, "device": "cpu", "listen": ["127.0.0.1"], "net": net_block(50071)})
    for call in (lambda: stranger.poll("w1", 0), lambda: stranger.announce({"host": "w1"}),
                 lambda: stranger.call("POST", "/api/heartbeat", json={"host": "w1"})):
        with pytest.raises(TrackerError, match="403"):
            call()
    for path, body in (("/api/orders/poll", {"host": "w1", "wait": 0}), ("/api/announce", {"host": "w1"})):
        r = nokey.post(tt.url + path, json=body)
        assert r.status_code == 403 and TOKEN not in r.text
    assert tr.call("GET", f"/api/orders/{oid}")["state"] == "queued"            # nobody but the enrolled worker took it
    got = tr.poll("w1", 0)["orders"]
    assert [o["id"] for o in got] == [oid] and got[0]["args"]["net"]["token"] == TOKEN
    with pytest.raises(TrackerError, match="403"):
        stranger.result(oid, True, {"pid": 1})                                  # nor can a stranger answer for it
    assert nokey.post(tt.url + f"/api/orders/{oid}/result", json={"ok": True}).status_code == 403
    assert tr.result(oid, True, {"pid": 7})["ok"] and tr.call("GET", f"/api/orders/{oid}")["result"] == {"pid": 7}


def test_the_name_binding_survives_a_tracker_restart_and_can_be_released(tmp_path):
    t = TrackerThread(tmp_path)
    c = Tracker("127.0.0.1", t.port, key=KEY)
    announce(c)
    mode = (tmp_path / "registry.sqlite.workers.json").stat().st_mode & 0o777
    assert mode == 0o600 and KEY not in (tmp_path / "registry.sqlite.workers.json").read_text()        # a digest, not the key
    t.stop()
    t2 = TrackerThread(tmp_path)
    c2, stranger = Tracker("127.0.0.1", t2.port, key=KEY), Tracker("127.0.0.1", t2.port, key="ef" * 32)
    with pytest.raises(TrackerError, match="403.*another worker"):
        announce(stranger)                              # the restart did not open the name to the first caller
    assert announce(c2)["ok"]
    with pytest.raises(TrackerError, match="403"):
        stranger.leave("w1")
    assert c2.leave("w1") == {"ok": True, "released": True} and c2.hosts()["hosts"][0]["state"] == "gone"
    assert announce(stranger)["ok"]                     # the name is free again
    assert c2.release_name("w1")["released"] is True    # the operator on the tracker host can free a name too
    assert announce(c2)["ok"]
    t2.stop()


# ---- the order channel -----------------------------------------------------------------------------------------------
def test_an_order_reaches_the_poll_at_once_and_its_result_comes_back(tt, tr):
    announce(tr)
    got = {}
    t = threading.Thread(target=lambda: got.update(r=tr2.poll("w1", 5.0)))
    tr2 = Tracker("127.0.0.1", tt.port, key=KEY)
    t0 = time.time()
    t.start()
    time.sleep(0.3)
    oid = tr.order("w1", "status", {"tag": "run1", "tail": 3})
    t.join(5)
    assert time.time() - t0 < 2.0                       # the held poll returned when the order came
    assert got["r"]["orders"] == [{"id": oid, "op": "status", "args": {"tag": "run1", "tail": 3}}]
    assert tr.call("GET", f"/api/orders/{oid}")["state"] == "sent"
    tr2.result(oid, True, {"ranks": {}})
    o = tr.wait(oid, 5)
    assert o["state"] == "done" and o["result"] == {"ranks": {}}
    with pytest.raises(TrackerError, match="404"):
        tr2.result(oid, True, {})                       # a result is taken once
    tr2.close()


def test_orders_are_checked_and_need_an_online_agent(tt, tr):
    with pytest.raises(TrackerError, match="409"):
        tr.order("w1", "status", {"tag": "t"})
    announce(tr)
    for op, args in (("shell", {"cmd": "id"}), ("status", {"tag": "a/b"}), ("start_rank", {"tag": "t"}), ("remove_cache", {"tag": "t", "cold": "other.12345678"}),
                     ("map_ports", {"ports": [22], "job": "j"})):
        with pytest.raises(TrackerError, match="400"):
            tr.order("w1", op, args)


def test_an_order_nobody_takes_expires(tt, tr):
    announce(tr)
    oid = tr.order("w1", "status", {"tag": "t"}, ttl_s=0.5)
    time.sleep(0.7)
    o = tr.wait(oid, 3)
    assert o["state"] == "expired" and "did not take" in o["result"]
    with pytest.raises(TrackerError, match="expired"):
        tr.run("w1", "status", {"tag": "t"}, timeout_s=3, ttl_s=0.3)


def test_only_the_newest_poll_takes_orders_and_a_lost_order_is_sent_again(tt, tr, monkeypatch):
    from nocturne.tracker import app
    monkeypatch.setattr(app, "REDELIVER_S", 0.3)
    announce(tr)
    old, new = Tracker("127.0.0.1", tt.port, key=KEY), Tracker("127.0.0.1", tt.port, key=KEY)
    got = {}
    t1 = threading.Thread(target=lambda: got.update(old=old.poll("w1", 4.0)))
    t1.start()
    time.sleep(0.2)
    t2 = threading.Thread(target=lambda: got.update(new=new.poll("w1", 4.0)))
    t2.start()
    time.sleep(0.2)
    oid = tr.order("w1", "status", {"tag": "t"})
    t1.join(6), t2.join(6)
    assert got["old"] == {"orders": [], "superseded": True}             # the older poll (a connection that may be dead) takes nothing
    assert [o["id"] for o in got["new"]["orders"]] == [oid]
    time.sleep(0.4)
    assert [o["id"] for o in new.poll("w1", 0, running=[oid])["orders"]] == []     # the agent holds it: not sent again
    assert [o["id"] for o in new.poll("w1", 0, running=[])["orders"]] == [oid]      # the agent does not hold it: it was lost, sent again
    old.close(), new.close()


# ---- jobs, the relay on the same port, blobs -------------------------------------------------------------------------
def test_job_relay_and_blob_on_one_port(tt, tr):
    assert tr.add_job("job1", TOKEN)["ok"]
    with pytest.raises(TrackerError, match="409"):
        tr.add_job("job1", TOKEN)
    with pytest.raises(TrackerError, match="400"):
        tr.add_job("job2", "short")
    halves = []
    for host in ("x", "y"):
        s = socket.create_connection(("127.0.0.1", tt.port), timeout=5)
        s.sendall(pack({"job": "job1", "token": TOKEN, "link": "d0.1", "relay": True, "host": host}))
        halves.append(s)
    assert all(handshake.read(s).get("ok") is True for s in halves)
    halves[0].sendall(b"z" * 5000)
    got = b""
    while len(got) < 5000:
        got += halves[1].recv(8192)
    st = tr.job("job1")
    assert st["bytes"] == 5000 and st["links"]["d0.1"]["sides"] == ["x", "y"] and "token" not in json.dumps(st)
    with pytest.raises(TrackerError, match="403.*announce first"):
        tr.put_blob("job1", "w1", TOKEN, b"tar bytes")          # the job token alone is not enough: the name must be this worker's
    announce(tr)
    assert tr.put_blob("job1", "w1", TOKEN, b"tar bytes")["bytes"] == 9
    other = Tracker("127.0.0.1", tt.port, key="ef" * 32)
    with pytest.raises(TrackerError, match="403.*another worker"):
        other.put_blob("job1", "w1", TOKEN, b"replaced")       # another worker cannot replace this one's files
    with pytest.raises(TrackerError, match="403"):
        tr.put_blob("job1", "w1", "00" * 32, b"x")
    with pytest.raises(TrackerError, match="403"):
        tr.put_blob("nojob", "w1", TOKEN, b"x")
    assert tr.get_blob("job1", "w1") == b"tar bytes"
    closed = tr.close_job("job1")
    assert closed["closed"] == "ended"
    time.sleep(0.2)
    halves[1].settimeout(3)
    assert halves[1].recv(16) == b""                    # closing the job closes its links
    for s in halves:
        s.close()
    with pytest.raises(TrackerError, match="403.*closed"):
        tr.put_blob("job1", "w1", TOKEN, b"late")               # a closed job takes no more files
    assert tr.get_blob("job1", "w1") == b"tar bytes"
    assert tr.add_job("job1", TOKEN)["ok"]              # a closed job id can be opened again


# ---- the registry API ------------------------------------------------------------------------------------------------
def test_registry_api(tt, tr):
    announce(tr)
    tr.call("POST", "/api/registry/profile", json={"host": "w1", "shape_key": "shapeA", "mode": "default", "profile": {"decode_ms": 12.0}})
    tr.call("POST", "/api/registry/link", json={"a": "w1", "b": "m5", "path": "relay", "link": {"rtt_ms": 30.0, "mb_per_s": 2.0}})
    tr.call("POST", "/api/registry/link", json={"a": "w1", "b": "m5", "path": "mapped", "link": {"rtt_ms": 12.0, "mb_per_s": 3.0}})
    tr.call("POST", "/api/registry/device", json={"host": "w1", "summary": {"bandwidth_gb_s": 50}})
    assert tr.call("GET", "/api/registry/profiles", params={"hosts": "w1,m5", "shape_key": "shapeA"})["w1"]["default"]["decode_ms"] == 12.0
    assert tr.call("GET", "/api/registry/links", params={"hosts": "w1,m5"})["w1 -> m5"]["path"] == "mapped"
    assert set(tr.call("GET", "/api/registry/links", params={"hosts": "w1,m5", "by_path": 1})["w1 -> m5"]) == {"relay", "mapped"}
    s = tr.call("GET", "/api/registry/host/w1")
    assert s["device_summary"] and len(s["profiles"]) == 1 and len(s["links"]) == 2
    with pytest.raises(TrackerError, match="400"):
        tr.call("POST", "/api/registry/link", json={"a": "w1", "b": "m5", "path": "pigeon", "link": {}})
    with pytest.raises(TrackerError, match="404"):
        tr.call("GET", "/api/registry/host/nobody")


def test_a_join_is_cold_the_announce_asks_for_no_benchmark(tmp_path):
    """Ohad, 2026-12-12: a join records what the host is, not how fast it computes. The catalog owes a profile and the
    device summary, and the answer to the announce still asks for neither."""
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps([{"shape_key": "shapeA", "mode": "default", "shape": {"hidden": 8}}]))
    t = TrackerThread(tmp_path, catalog=str(cat))
    c = Tracker("127.0.0.1", t.port, key=KEY)
    r = announce(c)
    assert r["ok"] and r["want"] == [] and r["want_summary"] is False
    assert t.st.wanted("w1")[0][0]["shape_key"] == "shapeA" and t.st.wanted("w1")[1] is True      # it is owed, and not asked for
    assert c.call("GET", "/api/registry/host/w1")["inventory"]["os"] == "Darwin"                  # the inventory is the join record
    t.stop()


def test_with_bench_at_join_the_catalog_is_what_a_new_host_is_asked_for(tmp_path):
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps([{"shape_key": "shapeA", "mode": "default", "shape": {"hidden": 8}}]))
    t = TrackerThread(tmp_path, catalog=str(cat), bench_at_join=True)
    c = Tracker("127.0.0.1", t.port, key=KEY)
    assert [i["shape_key"] for i in announce(c)["want"]] == ["shapeA"]
    c.call("POST", "/api/registry/profile", json={"host": "w1", "shape_key": "shapeA", "mode": "default", "profile": {"decode_ms": 1.0}})
    assert [i["shape_key"] for i in announce(c)["want"]] == ["shapeA"]      # a record without the compute code hash is stale (session 14 part 1)
    from nocturne.registry import compute_hash
    c.call("POST", "/api/registry/profile", json={"host": "w1", "shape_key": "shapeA", "mode": "default",
                                                  "profile": {"decode_ms": 1.0, "compute_sha256": compute_hash()}})
    assert announce(c)["want"] == []                    # the record is there and fresh: nothing to measure
    assert announce(c)["want_summary"] is True          # the device summary is still owed
    c.call("POST", "/api/registry/device", json={"host": "w1", "summary": {"copy_gb_s": 50.0, "compute_sha256": compute_hash()}})
    assert announce(c)["want_summary"] is False
    t.stop()


# ---- pages -----------------------------------------------------------------------------------------------------------
def test_join_script_dist_and_page(tt):
    with httpx.Client(trust_env=False) as c:
        js = c.get(tt.url + "/join")
        assert js.status_code == 200 and f'TRACKER="127.0.0.1:{tt.port}"' in js.text and "__TRACKER__" not in js.text
        assert 'TORCH="2.14.1"' in js.text and 'PACKAGES="torch==$TORCH ' in js.text and "__TORCH__" not in js.text
        assert c.get(tt.url + "/join", headers={"host": "evil.example;rm -rf ~:80"}).status_code == 400
        assert c.get(tt.url + "/join", headers={"host": "$(id):80"}).status_code == 400
        d = c.get(tt.url + "/dist/nocturne.tar.gz")
        page = c.get(tt.url + "/")
        assert page.status_code == 200 and "Read only" in page.text and "ADR-009" in page.text
        assert c.get(tt.url + "/view/files/s/r/record.json").status_code == 404        # pages only, no records or logs
        assert c.get(tt.url + "/view/files/../../etc/passwd").status_code == 404
        assert c.post(tt.url + "/api/view/runs").status_code == 405
    names = tarfile.open(fileobj=io.BytesIO(d.content), mode="r:gz").getnames()
    assert "nocturne/engines/torch_tp/hybrid.py" in names and "nocturne/worker_agent/agent.py" in names and "nocturne/net/connector.py" in names
    assert not [n for n in names if "/results/" in n or n.endswith((".html", ".js", ".sqlite"))]
    assert all(n.startswith("nocturne/") and ".." not in n for n in names)


def test_the_served_engine_files_have_the_operators_engine_hash(tt):
    data = httpx.get(tt.url + "/dist/nocturne.tar.gz", trust_env=False).content
    tf = tarfile.open(fileobj=io.BytesIO(data), mode="r:gz")
    h = hashlib.sha256()
    for m in sorted((m for m in tf.getmembers() if m.name.startswith("nocturne/engines/torch_tp/") and m.name.count("/") == 3 and m.name.endswith(".py")),
                    key=lambda m: m.name):
        h.update(m.name.rsplit("/", 1)[1].encode() + tf.extractfile(m).read())
    local = hashlib.sha256()
    for f in sorted((REPO / "nocturne" / "engines" / "torch_tp").glob("*.py")):
        local.update(f.name.encode() + f.read_bytes())
    assert h.hexdigest() == local.hexdigest()           # a guest that installs from the tracker passes the engine hash check


def test_join_script_is_bash_32_safe_text():
    text = pages.join_script("tracker.example:50080")
    assert "declare -A" not in text and "mapfile" not in text and "${NAME,,}" not in text and "sudo" not in text.replace("no sudo", "")
    with pytest.raises(ValueError):
        pages.join_script("no port")


def test_the_join_script_pins_the_coordinators_torch_version():
    assert pages.torch_pin("2.14.1+cu121") == "2.14.1" and pages.torch_pin(" 2.15.0rc1 ") == "2.15.0rc1" and pages.torch_pin(None) == ""
    for bad in ("latest", "2.14.1; rm -rf ~", "$(id)", "2", ">=2.14"):
        with pytest.raises(ValueError):
            pages.torch_pin(bad)
    assert 'TORCH="2.14.1"' in pages.join_script("t.example:1", "2.14.1+cpu") and 'TORCH=""' in pages.join_script("t.example:1")
    ns = SimpleNamespace
    assert tracker_main.coordinator_torch(ns(torch="2.14.1", engine_python=None)) == "2.14.1"
    assert tracker_main.coordinator_torch(ns(torch=None, engine_python=None)) == ""
    with pytest.raises(ValueError):
        tracker_main.coordinator_torch(ns(torch="newest", engine_python=None))


def test_the_public_run_row_has_a_fixed_list_of_fields():
    b = {"run_id": "r1", "session": "s", "ts": 1.0, "outcome": "failed", "error": "ssh ohad@10.0.0.7 refused", "model": "m", "model_path": "/Users/x/models/m",
         "placement_file": "experiments/x.yaml", "hosts": ["m5"], "ms_per_step": 30.0, "has_card": True, "has_timeline": False, "git": {"sha": "abc"}}
    p = pages.public_run(b)
    assert p["pages"] == ["run_card.html"] and p["run_id"] == "r1" and p["hosts"] == ["m5"]
    assert not {"error", "model_path", "placement_file", "git"} & set(p)


# ---- the agent against the tracker ------------------------------------------------------------------------------------
FAKE_RANK = '''#!/bin/sh
echo "[net] listening on 127.0.0.1:1; fake rank $*"
exec sleep 60
'''


@pytest.fixture()
def agent(tt, tmp_path):
    fake = tmp_path / "fake_python"
    fake.write_text(FAKE_RANK)
    fake.chmod(0o755)
    logs = []
    a = Agent(("127.0.0.1", tt.port), "w1", str(fake), tmp_path / "home" / ".nocturne", logs.append, map_ports=False)
    a.inventory = {"os": "Test", "device": "cpu"}
    a.lan = ["127.0.0.1"]
    a.logs = logs
    t = threading.Thread(target=a.serve, daemon=True)
    t.start()
    end = time.time() + 5
    while not a.observed and time.time() < end:
        time.sleep(0.05)
    yield a
    a.stop()
    t.join(5)


def net_block(port, gid=1):
    return {"job": "run1", "token": TOKEN, "tracker": ["127.0.0.1", 9], "steps": ["relay"], "gid": gid,
            "me": {"host": "w1", "lan": [], "port": port, "observed": None, "mapped": None}}


def test_agent_runs_orders_start_status_collect_stop_remove(tt, tr, agent, tmp_path):
    root = tmp_path / "home" / ".nocturne"
    tr.add_job("run1", TOKEN)
    r = tr.run("w1", "start_rank", {"tag": "run1", "name": "s1/0", "port": 50071, "device": "cpu", "listen": ["127.0.0.1"], "net": net_block(50071),
                                    "cold": "run1.0123abcd"}, 30)
    assert r["pid"] > 0 and "fake rank" in r["log"][0]
    line = (root / "runs" / "run1" / "rank_s1_0.log").read_text()
    assert "--cache-dir " + str(root / "cache_cold" / "run1.0123abcd") in line and "--net " + str(root / "net" / "run1.1.json") in line
    netf = json.loads((root / "net" / "run1.1.json").read_text())
    assert netf["tracker"] == ["127.0.0.1", tt.port]            # the agent's own tracker, not the order's
    assert oct((root / "net" / "run1.1.json").stat().st_mode & 0o777) == "0o600"
    st = tr.run("w1", "status", {"tag": "run1", "tail": 2}, 10)["ranks"]["s1/0"]
    assert st["alive"] is True and st["tail"]
    assert tr.hosts()["hosts"][0]["agent_state"]["runs"] in ({}, {"run1": ["s1/0"]})
    (root / "runs" / "run1" / "timeline_s1_0.jsonl.gz").write_bytes(b"x" * 100)
    got = tr.run("w1", "collect", {"tag": "run1", "token": TOKEN}, 30)
    assert sorted(got["files"]) == ["rank_s1_0.log", "timeline_s1_0.jsonl.gz"]
    names = tarfile.open(fileobj=io.BytesIO(tr.get_blob("run1", "w1"))).getnames()
    assert sorted(names) == ["rank_s1_0.log", "timeline_s1_0.jsonl.gz"]
    (root / "cache_cold" / "run1.0123abcd").mkdir(parents=True)
    (root / "cache_cold" / "run1.0123abcd" / "slice").write_bytes(b"y" * 4096)
    assert tr.run("w1", "stop_run", {"tag": "run1"}, 30)["ended"] == ["s1/0"]
    assert tr.run("w1", "status", {"tag": "run1"}, 10)["ranks"]["s1/0"]["alive"] is False
    assert not (root / "net" / "run1.1.json").exists()          # the token file goes with the run
    assert tr.run("w1", "remove_cache", {"tag": "run1", "cold": "run1.0123abcd"}, 10) == {"bytes": 4096, "removed": True}
    with pytest.raises(TrackerError, match="not an address of this host"):
        tr.run("w1", "start_rank", {"tag": "run2", "name": "s1/0", "port": 50072, "device": "cpu", "listen": ["192.168.77.77"], "net": net_block(50072)}, 30)
    r = tr.run("w1", "map_ports", {"ports": [50071], "job": "run1"}, 10)
    assert r["ports"]["50071"]["public"] is None and "off on this host" in r["ports"]["50071"]["why"]
    got = tr.run("w1", "list_ports", {}, 10)                    # --no-map: not even the router's table is read
    assert got["list"] is None and "the router is not asked" in got["why"] and agent.mapper.backend is None and agent.mapper.why is None


def test_agent_reconnects_after_the_tracker_restarts(tmp_path, monkeypatch):
    from nocturne.worker_agent import agent as agent_mod
    monkeypatch.setattr(agent_mod, "BACKOFF_MAX_S", 0.5)
    port = free_port()
    t = TrackerThread(tmp_path, port=port)
    logs = []
    a = Agent(("127.0.0.1", port), "w1", sys.executable, tmp_path / "home" / ".nocturne", logs.append, map_ports=False)
    a.inventory = {"os": "Test"}
    th = threading.Thread(target=a.serve, daemon=True)
    th.start()
    c = Tracker("127.0.0.1", port, key=KEY)
    end = time.time() + 5
    while not c.hosts()["hosts"] and time.time() < end:
        time.sleep(0.05)
    assert c.hosts()["hosts"][0]["state"] == "online"
    t.stop()
    time.sleep(1.0)
    assert any("trying again" in line for line in logs)
    t2 = TrackerThread(tmp_path, port=port)
    end = time.time() + 10
    while time.time() < end:
        h = c.hosts()["hosts"]
        if h and h[0]["state"] == "online":
            break
        time.sleep(0.1)
    assert c.hosts()["hosts"][0]["state"] == "online" and sum("announced as w1" in line for line in logs) >= 2
    oid = c.order("w1", "status", {"tag": "x"})                  # and it takes orders again
    assert c.wait(oid, 10)["state"] == "done"
    a.stop()
    t2.stop()


# ---- another tracker without a new join (session 14 part 5: docs/INTERNET.md section 4, point 10) -------------------------
def online(c, host="w1"):
    return any(h["host"] == host and h["state"] == "online" for h in c.hosts()["hosts"])


def until(cond, s=10.0):
    end = time.time() + s
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.05)
    return bool(cond())


@pytest.fixture()
def second(tmp_path):
    (tmp_path / "second").mkdir()
    t = TrackerThread(tmp_path / "second")
    c = Tracker("127.0.0.1", t.port, key=KEY)
    yield SimpleNamespace(t=t, c=c, addr=f"127.0.0.1:{t.port}")
    c.close()
    t.stop()


def test_an_agent_follows_the_tracker_address_of_its_config(tt, tr, agent, second, tmp_path):
    from nocturne.worker_agent.__main__ import main as worker_main
    root = tmp_path / "home" / ".nocturne"
    (root / "cache" / "model").mkdir(parents=True)
    (root / "cache" / "model" / "slice").write_bytes(b"z" * 4096)
    cfgp = root / "agent" / "config.json"
    cfgp.write_text(json.dumps({"map_ports": False, "mapped": {"50071": ["84.1.2.3", 40071]}}))
    key = (root / "agent" / "worker.json").read_text()
    assert online(tr) and not online(second.c)
    assert worker_main(["--retarget", second.addr, "--root", str(root), "--wait-s", "0"]) == 0        # no pid file of a join here
    assert json.loads(cfgp.read_text()) == {"map_ports": False, "mapped": {"50071": ["84.1.2.3", 40071]}, "tracker": second.addr}
    assert until(lambda: online(second.c))
    assert sum(f"the tracker is now http://{second.addr} (it was http://127.0.0.1:{tt.port})" in line for line in agent.logs) == 1
    assert second.c.wait(second.c.order("w1", "status", {"tag": "x"}), 10)["state"] == "done"         # it takes orders there
    assert until(lambda: not online(tr))                                                             # and is gone at the old one
    assert (root / "agent" / "worker.json").read_text() == key                                       # the same worker key: no new join
    assert (root / "cache" / "model" / "slice").read_bytes() == b"z" * 4096                          # the slice cache is not touched
    assert not (root / "agent" / "config.json.tmp").exists()


def test_the_retarget_command_waits_for_the_running_agent_to_report_the_move(tt, second, tmp_path, capsys):
    import os
    from nocturne.worker_agent.__main__ import main as worker_main
    root = tmp_path / "home" / ".nocturne"
    (root / "agent").mkdir(parents=True)
    logf = root / "agent" / "agent.log"

    def log(*x):
        with logf.open("a") as f:
            f.write(" ".join(str(v) for v in x) + "\n")

    a = Agent(("127.0.0.1", tt.port), "w1", sys.executable, root, log, map_ports=False)
    a.inventory = {"os": "Test"}
    th = threading.Thread(target=a.serve, daemon=True)
    th.start()
    try:
        assert until(lambda: a.observed)
        (root / "agent" / "agent.pid").write_text(str(os.getpid()))
        assert worker_main(["--retarget", second.addr, "--root", str(root), "--wait-s", "15"]) == 0
        assert f"moved to {second.addr}" in capsys.readouterr().out
        assert a.tracker_addr == ("127.0.0.1", second.t.port) and until(lambda: online(second.c))
        with pytest.raises(SystemExit):
            worker_main(["--retarget", "no-port", "--root", str(root)])
        assert json.loads((root / "agent" / "config.json").read_text())["tracker"] == second.addr      # a bad address changes nothing
    finally:
        a.stop()
        th.join(5)


def test_an_agent_does_not_move_while_a_rank_of_a_run_is_alive(tt, tr, agent, second, tmp_path):
    from nocturne.worker_agent.agent import write_config
    root = tmp_path / "home" / ".nocturne"
    tr.add_job("run1", TOKEN)
    tr.run("w1", "start_rank", {"tag": "run1", "name": "s1/0", "port": 50071, "device": "cpu", "listen": ["127.0.0.1"], "net": net_block(50071)}, 30)
    write_config(root / "agent" / "config.json", tracker=second.addr)
    time.sleep(5.0)                                             # more than two polls of 2 s
    assert online(tr) and not online(second.c) and agent.tracker_addr == ("127.0.0.1", tt.port)
    assert sum("the move waits: a rank of a run is alive here" in line for line in agent.logs) == 1
    assert tr.run("w1", "stop_run", {"tag": "run1"}, 30)["ended"] == ["s1/0"]
    assert until(lambda: online(second.c))
    assert agent.tracker_addr == ("127.0.0.1", second.t.port)


def test_an_agent_keeps_trying_a_tracker_that_does_not_answer_and_logs_every_try(tmp_path, monkeypatch):
    import re
    from nocturne.worker_agent import agent as agent_mod
    monkeypatch.setattr(agent_mod, "BACKOFF_MAX_S", 2.0)
    logs = []
    a = Agent(("127.0.0.1", free_port()), "w1", sys.executable, tmp_path / "home" / ".nocturne", logs.append, map_ports=False)
    a.inventory = {"os": "Test"}
    th = threading.Thread(target=a.serve, daemon=True)
    th.start()
    time.sleep(5.6)                                             # tries at 0, 1, 3 and 5 s
    a.stop()
    th.join(5)
    tries = [re.search(r"try (\d+) failed, trying again in (\d+) s", line).groups() for line in logs if "trying again" in line]
    assert tries[:4] == [("1", "1"), ("2", "2"), ("3", "2"), ("4", "2")] and all("does not answer" in line for line in logs if "trying again" in line)


def test_the_agent_starts_at_the_tracker_of_its_config_and_a_start_with_an_address_writes_it(tmp_path, monkeypatch):
    from nocturne.worker_agent import __main__ as wm
    seen = []

    class Fake:
        def __init__(self, tracker, *a, **k):
            seen.append(tracker)
            self.mapper, self.name, self.python = SimpleNamespace(cleanup_stale=lambda: []), "w1", "py"
            self.tracker, self.stopping = SimpleNamespace(base="http://x"), threading.Event()

        def serve(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(wm, "Agent", Fake)
    monkeypatch.setattr(wm.signal, "signal", lambda *a: None)
    root = tmp_path / ".nocturne"
    with pytest.raises(SystemExit):                             # no address anywhere
        wm.main(["--root", str(root)])
    (root / "agent" / "config.json").write_text(json.dumps({"name": "w1", "tracker": "not an address"}))
    with pytest.raises(SystemExit):
        wm.main(["--root", str(root)])
    assert wm.main(["--root", str(root), "--tracker", "10.0.0.5:50080"]) == 0
    assert json.loads((root / "agent" / "config.json").read_text()) == {"name": "w1", "tracker": "10.0.0.5:50080"}
    assert wm.main(["--retarget", "84.1.2.3:50080", "--root", str(root), "--wait-s", "0"]) == 0
    assert wm.main(["--root", str(root)]) == 0                  # a start without --tracker: the address of the config
    assert wm.main(["--root", str(root), "--tracker", "10.0.0.5:50080"]) == 0       # the last word wins
    assert seen == [("10.0.0.5", 50080), ("84.1.2.3", 50080), ("10.0.0.5", 50080)]
    assert json.loads((root / "agent" / "config.json").read_text())["tracker"] == "10.0.0.5:50080"


def test_an_order_is_never_run_twice(tt, tr, agent):
    seen = []
    agent.do_status = lambda a: seen.append(a["tag"]) or {"ranks": {}}
    o = {"id": "abc", "op": "status", "args": {"tag": "t"}}
    agent.taken.add("abc")
    oid = tr.order("w1", "status", {"tag": "real"})
    assert tr.wait(oid, 10)["state"] == "done"
    end = time.time() + 5                   # the agent posts the result first and clears the order after it
    while oid in agent.running and time.time() < end:
        time.sleep(0.01)
    assert seen == ["real"] and oid in agent.taken and oid not in agent.running


def test_an_agent_that_joins_runs_no_benchmark(tmp_path):
    """The agent side of the cold join: the catalog owes a profile, the agent connects, and its Python is never called."""
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps([{"shape_key": "shapeA", "mode": "default", "shape": {"hidden": 8, "intermediate": 16}}]))
    fake = tmp_path / "fake_python"
    fake.write_text('#!/bin/sh\necho "$@" >> "%s"\n' % (tmp_path / "calls"))
    fake.chmod(0o755)
    t = TrackerThread(tmp_path, catalog=str(cat))
    c = Tracker("127.0.0.1", t.port, key=KEY)
    a = Agent(("127.0.0.1", t.port), "w1", str(fake), tmp_path / "home" / ".nocturne", lambda *x: None, map_ports=False)
    a.inventory = {"os": "Test", "device": "cpu"}
    th = threading.Thread(target=a.serve, daemon=True)
    th.start()
    end = time.time() + 10
    while time.time() < end and "w1" not in t.st.live:
        time.sleep(0.05)
    assert "w1" in t.st.live
    time.sleep(1.0)
    assert not (tmp_path / "calls").exists() and a.busy is None             # no benchmark and no summary started
    assert c.call("GET", "/api/registry/profiles", params={"hosts": "w1", "shape_key": "shapeA"}) == {}
    a.stop(), th.join(5)
    t.stop()


def test_with_bench_at_join_the_fixed_test_runs_at_first_connect_and_only_when_a_record_is_missing(tmp_path):
    cat = tmp_path / "catalog.json"
    cat.write_text(json.dumps([{"shape_key": "shapeA", "mode": "default", "shape": {"hidden": 8, "intermediate": 16}}]))
    fake = tmp_path / "fake_python"
    from nocturne.registry import compute_hash
    body = '{"decode_ms": 1.5, "device": "cpu", "compute_sha256": "%s"}' % compute_hash()
    fake.write_text('#!/bin/sh\necho "$@" >> "%s"\necho \'PROFILE_JSON %s\'\necho \'SUMMARY_JSON %s\'\n' % (tmp_path / "calls", body, body))
    fake.chmod(0o755)
    t = TrackerThread(tmp_path, catalog=str(cat), bench_at_join=True)
    c = Tracker("127.0.0.1", t.port, key=KEY)

    def start():
        logs = []
        a = Agent(("127.0.0.1", t.port), "w1", str(fake), tmp_path / "home" / ".nocturne", logs.append, map_ports=False)
        a.inventory = {"os": "Test", "device": "cpu"}
        th = threading.Thread(target=a.serve, daemon=True)
        th.start()
        return a, th, logs

    a, th, logs = start()
    end = time.time() + 10
    got = {}
    while time.time() < end and not (got.get("w1") or {}).get("default"):
        got = c.call("GET", "/api/registry/profiles", params={"hosts": "w1", "shape_key": "shapeA"})
        time.sleep(0.1)
    assert got["w1"]["default"]["decode_ms"] == 1.5                        # the agent measured and posted by itself
    calls = (tmp_path / "calls").read_text().splitlines()
    end = time.time() + 10
    while time.time() < end and len(calls) < 2:         # then the device summary, once
        time.sleep(0.1)
        calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 2 and "nocturne.engines.torch_tp.profile bench --shape" in calls[0] and "--device cpu" in calls[0]
    assert "nocturne.engines.torch_tp.profile summary --device cpu" in calls[1]
    while time.time() < end and c.call("GET", "/api/registry/host/w1")["device_summary"] is False:
        time.sleep(0.1)
    a.stop(), th.join(5)
    a2, th2, _ = start()                                                # a second connect: the record is there and fresh
    time.sleep(1.0)
    assert len((tmp_path / "calls").read_text().splitlines()) == 2      # the benchmark and the summary of the first connect, nothing more
    a2.stop(), th2.join(5)
    t.stop()


def test_only_the_two_generated_pages_of_a_run_are_served(tt, tmp_path, monkeypatch):
    """The review of a17024d, H9: an HTML file that a worker put into a run folder, and a link in the place of a page."""
    from nocturne.tracker import pages
    run = tmp_path / "exp" / "runs" / "r1"
    run.mkdir(parents=True)
    (run / "run_card.html").write_text("<p>card</p>")
    (run / "extra.html").write_text("<script>alert(1)</script>")
    (run / "from_guest").mkdir()
    (run / "from_guest" / "run_card.html").write_text("<p>theirs</p>")
    (tmp_path / "secret.html").write_text("<p>elsewhere</p>")
    (run / "timeline.html").symlink_to(tmp_path / "secret.html")

    class Index:
        def run_dir(self, session, run_id):
            return run if (session, run_id) == ("s", "r1") else None

    monkeypatch.setitem(pages._index, "v", (Index(), None, None))
    with httpx.Client(trust_env=False) as c:
        ok = c.get(tt.url + "/view/files/s/r1/run_card.html")
        assert ok.status_code == 200 and ok.text == "<p>card</p>"
        for name in ("extra.html", "timeline.html", "from_guest", "record.json", "from_guest%2Frun_card.html"):
            assert c.get(tt.url + f"/view/files/s/r1/{name}").status_code == 404, name
        assert c.get(tt.url + "/view/files/s/r2/run_card.html").status_code == 404


# ---- the review of part 1 (REVIEW_CODEX.md), H5 ------------------------------------------------------------------------------
def test_h5_a_name_enrolled_over_ssh_is_not_given_to_an_agent_of_another_machine(tt, tr):
    tt.st.reg.put_host({"host": "gtx", "hostname": "DESKTOP-A", "device": "cuda:0"}, source="enroll")       # a LAN enroll on the tracker host
    inv = lambda name: {"host": "gtx", "agent_version": 1, "inventory": {"hostname": name, "device": "cpu"}, "addrs": {}}  # noqa: E731
    with pytest.raises(TrackerError, match="409.*belongs to another machine") as e:
        tr.announce(inv("LAPTOP-B"))
    assert "DESKTOP-A" not in str(e.value) and "gtx" not in tt.st.keys                       # the machine name stays on the tracker; the name got no key
    assert tt.st.reg.hosts()["gtx"]["hostname"] == "DESKTOP-A" and "gtx" not in tt.st.live
    assert tr.announce(inv("desktop-a"))["ok"]                                              # the same machine may also join through its agent
    prof = {"host": "gtx", "shape_key": "s", "profile": {"host": "LAPTOP-B", "decode_ms": 1.0}}
    with httpx.Client(trust_env=False) as local:                                             # the tracker host itself, with no worker key
        assert local.post(tt.url + "/api/registry/profile", json=prof).status_code == 409
        assert local.post(tt.url + "/api/registry/device", json={"host": "gtx", "summary": {"host": "LAPTOP-B"}}).status_code == 409
        ok = dict(prof, profile={"host": "DESKTOP-A", "decode_ms": 1.0})
        assert local.post(tt.url + "/api/registry/profile", json=ok).status_code == 200      # the operator's import path stays
    assert tt.st.reg.host_profiles("gtx")[("s", "default")]["host"] == "DESKTOP-A"
    assert tr.release_name("gtx")["released"] is True and tt.st.reg.machine_of("gtx") is None
    other = Tracker("127.0.0.1", tt.port, key="ef" * 32)
    assert other.announce(inv("LAPTOP-B"))["ok"] and tt.st.reg.machine_of("gtx") == "LAPTOP-B"   # released by the operator: the name moves
    other.close()
