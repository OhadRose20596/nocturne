"""Port mapping against a fake router: NAT-PMP over loopback UDP and a fake UPnP client. No real router is asked.
Run: .venv/bin/python -m pytest tests/net/test_portmap.py"""
import json
import socket
import struct
import threading

import pytest

from nocturne.net.portmap import MapError, NatPmp, PortMapper, Upnp


class FakeNatPmpRouter:
    """Answers RFC 6886 requests on a loopback UDP port. `refuse`: result code for map requests. `shift`: outside port = inside + shift."""

    def __init__(self, external="84.228.10.20", refuse=0, shift=0, silent=False):
        self.external, self.refuse, self.shift, self.silent = external, refuse, shift, silent
        self.maps: dict[int, dict] = {}
        self.requests: list = []
        self.s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.s.bind(("127.0.0.1", 0))
        self.port = self.s.getsockname()[1]
        self.s.settimeout(0.1)
        self.stopping = False
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while not self.stopping:
            try:
                data, addr = self.s.recvfrom(64)
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                return
            if self.silent or len(data) < 2 or data[0] != 0:
                continue
            if data[1] == 0:
                self.requests.append(("external",))
                self.s.sendto(struct.pack("!BBHI", 0, 128, 0, 1) + socket.inet_aton(self.external), addr)
            elif data[1] == 2 and len(data) >= 12:
                _, inner, outer, life = struct.unpack("!HHHI", data[2:12])
                self.requests.append(("map", inner, outer, life))
                if self.refuse:
                    self.s.sendto(struct.pack("!BBHIHHI", 0, 130, self.refuse, 1, inner, 0, 0), addr)
                    continue
                if life == 0:
                    self.maps.pop(inner, None)
                    self.s.sendto(struct.pack("!BBHIHHI", 0, 130, 0, 1, inner, 0, 0), addr)
                else:
                    self.maps[inner] = {"outer": inner + self.shift, "life": life}
                    self.s.sendto(struct.pack("!BBHIHHI", 0, 130, 0, 1, inner, inner + self.shift, life), addr)

    def stop(self):
        self.stopping = True
        self.t.join(2)
        self.s.close()


@pytest.fixture()
def router():
    r = FakeNatPmpRouter()
    yield r
    r.stop()


def natpmp(r, **kw):
    return NatPmp(gateway="127.0.0.1", port=r.port, wait_s=0.05, **kw)


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def mapper(tmp_path, backends, **kw):
    logs = []
    m = PortMapper(str(tmp_path / "agent" / "mappings.json"), backends=backends, lan="192.168.1.9", log=logs.append, **kw)
    m.logs = logs
    return m


# ---- the NAT-PMP client ----------------------------------------------------------------------------------------------
def test_natpmp_external_add_and_remove(router):
    n = natpmp(router)
    assert n.external() == "84.228.10.20"
    assert n.add(50071, 7200) == 50071 and router.maps[50071] == {"outer": 50071, "life": 7200}
    n.remove(50071)
    assert router.maps == {} and router.requests[-1] == ("map", 50071, 0, 0)        # RFC 6886: lifetime 0 and outside port 0


def test_natpmp_takes_the_port_the_router_gives():
    r = FakeNatPmpRouter(shift=1000)
    try:
        assert natpmp(r).add(50071, 7200) == 51071
    finally:
        r.stop()


def test_natpmp_refusal_and_silence_are_map_errors():
    r = FakeNatPmpRouter(refuse=2)
    try:
        with pytest.raises(MapError, match="refused .result code 2"):
            natpmp(r).add(50071, 7200)
    finally:
        r.stop()
    r = FakeNatPmpRouter(silent=True)
    try:
        with pytest.raises(MapError, match="did not answer"):
            natpmp(r, tries=2).external()
    finally:
        r.stop()


# ---- the mapper: add, lease, renew, remove ---------------------------------------------------------------------------
def test_add_writes_state_renews_at_half_lease_and_removes(router, tmp_path):
    clock = Clock()
    m = mapper(tmp_path, [natpmp(router)], clock=clock, observed="84.228.10.20")
    got = m.add(50071, "job1")
    assert got == {"port": 50071, "public": ["84.228.10.20", 50071], "backend": "natpmp", "why": None}
    assert any("accepts any peer with the job token (ADR-009)" in line for line in m.logs)
    state = json.loads((tmp_path / "agent" / "mappings.json").read_text())["mappings"]
    assert [(s["port"], s["outer"], s["backend"], s["job"]) for s in state] == [(50071, 50071, "natpmp", "job1")]
    n = len(router.requests)
    assert m.add(50071, "job2")["public"] == ["84.228.10.20", 50071] and len(router.requests) == n     # known port: the router is not asked again
    assert m.info()["nat"] == "nat" and m.info()["mapped"] == {"50071": ["84.228.10.20", 50071]}
    clock.t += 3599
    assert m.renew_due() == [] and len(router.requests) == n
    clock.t += 2
    assert m.renew_due() == [{"port": 50071, "renewed": True}] and router.requests[-1] == ("map", 50071, 50071, 7200)
    assert m.renew_due() == []                                  # the lease starts again
    m.add(50072, "job2")
    assert m.remove_job("job2") == [50071, 50072] and router.maps == {} and m.active == {}
    assert json.loads((tmp_path / "agent" / "mappings.json").read_text())["mappings"] == []


def test_a_failed_renewal_drops_the_mapping(router, tmp_path):
    clock = Clock()
    m = mapper(tmp_path, [natpmp(router)], clock=clock)
    m.add(50071, "job1")
    router.refuse = 3
    clock.t += 4000
    r = m.renew_due()
    assert r[0]["renewed"] is False and "result code 3" in r[0]["why"] and m.active == {} and m.info()["mapped"] == {}


def test_a_start_after_a_crash_removes_what_was_left(router, tmp_path):
    first = mapper(tmp_path, [natpmp(router)])
    first.add(50071, "job1")
    first.add(50072, "job1")
    assert set(router.maps) == {50071, 50072}                   # the agent dies here: nothing is removed
    second = mapper(tmp_path, [natpmp(router)])
    assert second.cleanup_stale() == [{"port": 50071, "removed": True}, {"port": 50072, "removed": True}]
    assert router.maps == {} and not (tmp_path / "agent" / "mappings.json").exists()
    assert second.cleanup_stale() == []                         # nothing left to do
    assert sum("left by an earlier agent" in line for line in second.logs) == 2


def test_cleanup_reports_a_router_that_is_gone(tmp_path):
    r = FakeNatPmpRouter()
    m = mapper(tmp_path, [natpmp(r, tries=1)])
    m.add(50071, "job1")
    r.silent = True
    try:
        out = mapper(tmp_path, [natpmp(r, tries=1)]).cleanup_stale()
    finally:
        r.stop()
    assert out[0]["removed"] is False and "did not answer" in out[0]["why"]
    assert not (tmp_path / "agent" / "mappings.json").exists()  # it ends with its lease; the file does not grow old


def test_remove_all_at_agent_stop(router, tmp_path):
    m = mapper(tmp_path, [natpmp(router)])
    m.add(50071, "a"), m.add(50072, "b")
    assert m.remove_all() == [50071, 50072] and router.maps == {}


# ---- a router that refuses, no router, carrier NAT, a mapping made by hand ---------------------------------------------
def test_a_refusing_router_gives_no_mapping_and_nothing_fails(tmp_path):
    r = FakeNatPmpRouter(refuse=2)
    try:
        m = mapper(tmp_path, [natpmp(r)])
        got = m.add(50071, "job1")
    finally:
        r.stop()
    assert got["public"] is None and got["why"].startswith("no mapping: NAT-PMP: the router refused") and m.active == {}
    assert not (tmp_path / "agent" / "mappings.json").exists()


def test_no_router_at_all_gives_every_reason(tmp_path):
    class Dead:
        name = "upnp"

        def external(self):
            raise MapError("UPnP: no router answered")

    r = FakeNatPmpRouter(silent=True)
    try:
        m = mapper(tmp_path, [Dead(), natpmp(r, tries=1)])
        got = m.add(50071, "job1")
        again = m.add(50072, "job1")
    finally:
        r.stop()
    assert got["public"] is None and got["why"] == "no mapping: UPnP: no router answered; NAT-PMP: the router did not answer"
    assert again["why"] == got["why"] and m.info()["nat"] == "unknown"      # the search is made once


def test_carrier_nat_is_seen_and_no_mapping_is_made(tmp_path):
    r = FakeNatPmpRouter(external="100.72.3.4")                 # the router's outside address is itself behind the carrier's NAT
    try:
        m = mapper(tmp_path, [natpmp(r)], observed="84.228.10.20")
        got = m.add(50071, "job1")
        asked = [q for q in r.requests if q[0] == "map"]
    finally:
        r.stop()
    assert got["public"] is None and "carrier NAT" in got["why"] and asked == [] and m.info()["nat"] == "cgnat"
    r = FakeNatPmpRouter(external="84.228.10.20")               # public, but not the address the tracker saw
    try:
        m = mapper(tmp_path, [natpmp(r)], observed="31.154.7.7")
        assert m.add(50071, "job1")["public"] is None and m.info()["nat"] == "cgnat"
    finally:
        r.stop()


def test_a_mapping_made_by_hand_wins_and_is_never_touched(router, tmp_path):
    m = mapper(tmp_path, [natpmp(router)], manual={"50071": ["84.228.10.20", 40071]})
    assert m.add(50071, "job1") == {"port": 50071, "public": ["84.228.10.20", 40071], "backend": "manual", "why": None}
    assert router.requests == [] and m.remove(50071) is False and m.remove_all() == []
    assert m.info()["mapped"] == {"50071": ["84.228.10.20", 40071]}
    assert not (tmp_path / "agent" / "mappings.json").exists()


# ---- UPnP through a fake miniupnpc client ------------------------------------------------------------------------------
class FakeIgd:
    lanaddr = "192.168.1.9"

    def __init__(self, ok=True, boom=None):
        self.ok, self.boom, self.calls = ok, boom, []

    def externalipaddress(self):
        return "84.228.10.20"

    def addportmapping(self, *a):
        self.calls.append(("add",) + a)
        if self.boom:
            raise Exception(self.boom)
        return self.ok

    def deleteportmapping(self, *a):
        self.calls.append(("del",) + a)
        self.table = [e for e in self.table if not (e[0] == a[0] and e[1] == a[1])]
        return True

    table: list = []
    end = "none"

    def getgenericportmapping(self, i):
        if i < len(self.table):
            return self.table[i]
        if self.end == "raise":
            raise Exception("SpecifiedArrayIndexInvalid")
        return None


class TableIgd(FakeIgd):
    """A router that keeps its table: one mapping of another device, and what addportmapping puts in."""

    def __init__(self, end="none"):
        super().__init__()
        self.table, self.end = [(6881, "UDP", ("192.168.1.30", 6881), "console", "1", "", 0)], end

    def addportmapping(self, outer, proto, lan, inner, desc, rhost, lease):
        self.table.append((outer, proto, (lan, inner), desc, "1", rhost, lease))
        return True


@pytest.mark.parametrize("end", ["none", "raise"])
def test_the_routers_table_before_and_after_a_mapping(tmp_path, end):
    igd = TableIgd(end)
    m = mapper(tmp_path, [Upnp(client=igd)])
    before = m.router_list()
    assert before["backend"] == "upnp" and before["ours"] == [] and before["held"] == [] and before["why"] is None
    assert before["list"] == [{"outer": 6881, "proto": "UDP", "lan": "192.168.1.30", "inner": 6881, "desc": "console", "lease_s": 0}]
    m.add(50071, "job1")
    during = m.router_list()
    assert during["ours"] == [{"outer": 50071, "proto": "TCP", "lan": "192.168.1.9", "inner": 50071, "desc": "nocturne", "lease_s": 7200}]
    assert during["held"] == [50071] and len(during["list"]) == 2
    m.remove(50071)
    after = m.router_list()
    assert after["list"] == before["list"] and after["ours"] == [] and after["held"] == []
    assert not [c for c in igd.calls if c[0] == "add" and c[1] != 50071]      # listing adds nothing


def test_an_odd_table_entry_is_kept_as_text_and_the_list_is_bounded(tmp_path):
    igd = TableIgd()
    igd.table = [("x",)] + [(1000 + i, "TCP", ("192.168.1.2", 1000 + i), "other", "1", "", 0) for i in range(400)]
    got = Upnp(client=igd).list()
    assert got[0] == {"raw": "('x',)"} and len(got) == 256


def test_natpmp_has_no_list_and_says_so(router, tmp_path):
    m = mapper(tmp_path, [natpmp(router)])
    m.add(50071, "job1")
    got = m.router_list()
    assert got["backend"] == "natpmp" and got["list"] is None and got["ours"] is None and got["held"] == [50071]
    assert got["why"].startswith("NAT-PMP has no call that lists")


def test_no_router_gives_no_list_with_the_reason(tmp_path):
    class Dead:
        name = "upnp"

        def external(self):
            raise MapError("UPnP: no router answered")

    got = mapper(tmp_path, [Dead()]).router_list()
    assert got["backend"] is None and got["list"] is None and got["why"] == "UPnP: no router answered"


def test_the_portmap_command_prints_a_runs_before_and_after(tmp_path, capsys):
    from nocturne.net import portmap
    from nocturne.net.pathrec import cleanup_check
    e = lambda port, desc: {"outer": port, "proto": "TCP", "lan": "192.168.1.9", "inner": port, "desc": desc, "lease_s": 7200}      # noqa: E731
    note = {"backend": "upnp", "router_external": "84.228.10.20", "run_ports": [50071],
            "router_before": {"list": [e(6881, "console")], "ours": [], "held": []},
            "router_after": {"list": [e(6881, "console")], "ours": [], "held": []}}
    note["cleanup"] = cleanup_check(note)
    f = tmp_path / "record.json"
    f.write_text(json.dumps({"run_id": "N1_r1", "network": {"mapping": {"m5": note, "air": {"note": "by hand"}}}}))
    assert portmap.main(["md", str(f)]) == 0
    out = capsys.readouterr().out
    assert "**N1_r1, host m5** (upnp; run ports 50071): cleanup clean." in out and "84.228.10.20" not in out and "air" not in out
    assert "| before | 6881 | TCP | 192.168.1.9:6881 | console | 7200 |" in out and "| after | 6881 | TCP | 192.168.1.9:6881 | console | 7200 |" in out


def test_upnp_add_and_remove_through_the_client(tmp_path):
    igd = FakeIgd()
    m = mapper(tmp_path, [Upnp(client=igd)])
    assert m.add(50071, "job1")["public"] == ["84.228.10.20", 50071] and m.info()["backend"] == "upnp"
    assert igd.calls == [("add", 50071, "TCP", "192.168.1.9", 50071, "nocturne", "", 7200)]
    assert m.remove(50071) is True and igd.calls[-1] == ("del", 50071, "TCP")


def test_upnp_refusals_are_no_mapping(tmp_path):
    for igd in (FakeIgd(ok=False), FakeIgd(boom="ConflictInMappingEntry")):
        got = mapper(tmp_path, [Upnp(client=igd)]).add(50071, "job1")
        assert got["public"] is None and got["why"].startswith("no mapping: UPnP: the router refused the mapping")


def test_upnp_is_tried_first_and_natpmp_second(router, tmp_path):
    class Dead:
        name = "upnp"

        def external(self):
            raise MapError("UPnP: no router answered")

    m = mapper(tmp_path, [Dead(), natpmp(router)])
    assert m.add(50071, "job1")["backend"] == "natpmp"
