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


def state(tmp_path) -> dict:
    return json.loads((tmp_path / "agent" / "mappings.json").read_text())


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
    assert [(s["port"], s["outer"], s["backend"], s["job"]) for s in state(tmp_path)["mappings"]] == [(50071, 50071, "natpmp", "job1")]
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
    assert not (tmp_path / "agent" / "mappings.json").exists()         # no file: nothing mapped, nothing unresolved


def test_a_failed_renewal_keeps_the_mapping_on_record_until_its_lease_ends(router, tmp_path):
    clock = Clock()
    m = mapper(tmp_path, [natpmp(router)], clock=clock)
    m.add(50071, "job1")
    router.refuse = 3
    clock.t += 4000
    r = m.renew_due()
    assert r == [{"port": 50071, "renewed": False, "why": "NAT-PMP: the router refused (result code 3)", "until": 8200.0}]
    assert m.outstanding() == [50071] and state(tmp_path)["mappings"][0]["port"] == 50071      # the old lease still runs
    n = len(router.requests)
    assert m.renew_due() == [] and len(router.requests) == n            # not asked again within a minute
    clock.t += 61
    assert m.renew_due()[0]["renewed"] is False and len(router.requests) == n + 1
    router.refuse = 0
    clock.t += 61
    assert m.renew_due() == [{"port": 50071, "renewed": True}] and m.active[50071]["until"] == clock.t + 7200
    router.refuse = 3
    clock.t += 7300                                                     # past the end of the lease: the router dropped it
    assert m.renew_due()[0].get("expired") is True and m.outstanding() == [] and not (tmp_path / "agent" / "mappings.json").exists()


def test_a_lost_renewal_answer_may_have_renewed_the_lease(tmp_path):
    r = FakeNatPmpRouter()
    clock = Clock()
    try:
        m = mapper(tmp_path, [natpmp(r, tries=1)], clock=clock)
        m.add(50071, "job1")
        r.silent = True
        clock.t += 4000
        got = m.renew_due()
        assert got[0]["renewed"] is False and got[0]["until"] == clock.t + 7200     # the request may have arrived
        assert m.remove_job("job1") == [] and m.outstanding("job1") == [50071]      # the release is not confirmed either
        assert state(tmp_path)["unresolved"][0]["port"] == 50071 and "release failed" in state(tmp_path)["unresolved"][0]["why"]
        r.silent = False
        clock.t += 61
        assert m.settle_unresolved() == [50071] and r.maps == {} and m.outstanding() == []
    finally:
        r.stop()


def test_a_start_after_a_crash_removes_what_was_left(router, tmp_path):
    first = mapper(tmp_path, [natpmp(router)])
    first.add(50071, "job1")
    first.add(50072, "job1")
    assert set(router.maps) == {50071, 50072}                   # the agent dies here: nothing is removed
    second = mapper(tmp_path, [natpmp(router)])
    assert second.cleanup_stale() == [{"port": 50071, "removed": True}, {"port": 50072, "removed": True}]
    assert router.maps == {} and not (tmp_path / "agent" / "mappings.json").exists()
    assert second.cleanup_stale() == []                         # nothing left to do
    assert sum("left by an earlier process" in line for line in second.logs) == 2


def test_cleanup_reports_a_router_that_is_gone(tmp_path):
    r = FakeNatPmpRouter()
    m = mapper(tmp_path, [natpmp(r, tries=1)], clock=Clock())
    m.add(50071, "job1")
    r.silent = True
    try:
        out = mapper(tmp_path, [natpmp(r, tries=1)], clock=Clock()).cleanup_stale()
    finally:
        r.stop()
    assert out[0]["removed"] is False and "did not answer" in out[0]["why"] and out[0]["until"] == 1000.0 + 7200
    assert [u["port"] for u in state(tmp_path)["unresolved"]] == [50071]         # the record stays: the next start tries again
    back = FakeNatPmpRouter()
    try:
        again = mapper(tmp_path, [natpmp(back, tries=1)], clock=Clock())
        assert again.cleanup_stale() == [{"port": 50071, "removed": True}] and back.requests[-1] == ("map", 50071, 0, 0)
    finally:
        back.stop()
    assert not (tmp_path / "agent" / "mappings.json").exists()


def test_cleanup_forgets_a_mapping_only_when_its_lease_has_ended(tmp_path):
    r = FakeNatPmpRouter()
    clock = Clock()
    m = mapper(tmp_path, [natpmp(r, tries=1)], clock=clock)
    m.add(50071, "job1")
    r.silent = True
    clock.t += 7201
    try:
        out = mapper(tmp_path, [natpmp(r, tries=1)], clock=clock).cleanup_stale()
    finally:
        r.stop()
    assert out[0]["removed"] is False and out[0]["expired"] is True and not (tmp_path / "agent" / "mappings.json").exists()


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
        if self.delete == "boom":
            raise Exception("Miniupnpc HTTP error")
        if not any(e[0] == a[0] and e[1] == a[1] for e in self.table) and self.delete == "strict":
            raise Exception("NoSuchEntryInArray")
        if self.delete is False:
            return False
        self.table = [e for e in self.table if not (e[0] == a[0] and e[1] == a[1])]
        return True

    table: list = []
    end = "none"
    delete = True               # False: a negative answer. "boom": no answer. "strict": error 714 for a port that is not mapped
    broken_at = None            # the index at which reading the table fails

    def getgenericportmapping(self, i):
        if self.broken_at is not None and i >= self.broken_at:
            raise Exception("Miniupnpc HTTP error")
        if i < len(self.table):
            return self.table[i]
        if self.end == "raise":
            raise Exception("SpecifiedArrayIndexInvalid")
        return None

    def getspecificportmapping(self, outer, proto):
        if self.broken_at is not None:
            raise Exception("Miniupnpc HTTP error")
        for e in self.table:
            if len(e) > 2 and e[0] == outer and e[1] == proto:
                return (e[2][0], e[2][1], e[3], "1", e[6])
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
    assert got["list"][0] == {"raw": "('x',)"} and len(got["list"]) == 256
    assert got["status"] == "partial" and "longer than 256" in got["why"]         # a clipped table is never called complete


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


# ---- the review of a17024d: run ports only (H3), an honest table (H6), no lost record (H7) ----------------------------
def test_a_port_outside_the_run_range_never_reaches_the_router(router, tmp_path):
    m = mapper(tmp_path, [natpmp(router)])
    for port in (50079, 50069, 22, 8095):
        got = m.add(port, "job1")
        assert got["public"] is None and got["backend"] is None and "is not a run port (50070 to 50078); the router was not asked" in got["why"]
    assert router.requests == [] and m.outstanding() == [] and not (tmp_path / "agent" / "mappings.json").exists()
    assert m.add(50078, "job1")["public"] == ["84.228.10.20", 50078]
    narrow = mapper(tmp_path, [natpmp(router)], ports=(50071, 50071))
    assert narrow.add(50072, "job1")["public"] is None and narrow.add(50071, "job1")["public"]


def test_an_outside_port_the_router_offers_outside_the_range_is_released_and_declined():
    import tempfile
    from pathlib import Path
    r = FakeNatPmpRouter(shift=1000)
    try:
        m = mapper(Path(tempfile.mkdtemp()), [natpmp(r)])
        got = m.add(50071, "job1")
        assert got["public"] is None and "outside port 51071, which is not a run port" in got["why"] and "it was released" in got["why"]
        assert r.maps == {} and r.requests[-1] == ("map", 50071, 0, 0) and m.outstanding() == [] and m.info()["mapped"] == {}
    finally:
        r.stop()


def test_the_lifetime_the_router_gives_sets_the_renewal(tmp_path):
    class Short(FakeNatPmpRouter):
        def _run(self):
            while not self.stopping:
                try:
                    data, addr = self.s.recvfrom(64)
                except (TimeoutError, socket.timeout):
                    continue
                except OSError:
                    return
                if data[1] == 0:
                    self.s.sendto(struct.pack("!BBHI", 0, 128, 0, 1) + socket.inet_aton(self.external), addr)
                    continue
                _, inner, outer, life = struct.unpack("!HHHI", data[2:12])
                self.requests.append(("map", inner, outer, life))
                self.s.sendto(struct.pack("!BBHIHHI", 0, 130, 0, 1, inner, inner if life else 0, min(life, 600)), addr)

    r, clock = Short(), Clock()
    try:
        m = mapper(tmp_path, [natpmp(r)], clock=clock)
        m.add(50071, "job1")
        assert m.active[50071]["lease_s"] == 600 and m.active[50071]["until"] == 1600.0
        clock.t += 299
        assert m.renew_due() == []
        clock.t += 2
        assert m.renew_due() == [{"port": 50071, "renewed": True}]          # at half of the 600 s the router gave, not of 7200
    finally:
        r.stop()


def test_natpmp_removal_needs_the_routers_confirmation():
    class Liar(FakeNatPmpRouter):
        def _run(self):
            while not self.stopping:
                try:
                    data, addr = self.s.recvfrom(64)
                except (TimeoutError, socket.timeout):
                    continue
                except OSError:
                    return
                _, inner, outer, life = struct.unpack("!HHHI", data[2:12])
                self.s.sendto(struct.pack("!BBHIHHI", 0, 130, 0, 1, inner, inner, 7200), addr)      # answers a removal with a mapping

    r = Liar()
    try:
        with pytest.raises(MapError, match="does not confirm the removal of port 50071"):
            natpmp(r).remove(50071)
    finally:
        r.stop()


@pytest.mark.parametrize("delete", [False, "boom"])
def test_a_failed_upnp_removal_is_reported_kept_and_tried_again(tmp_path, delete):
    igd, clock = TableIgd(), Clock()
    m = mapper(tmp_path, [Upnp(client=igd)], clock=clock)
    m.add(50071, "job1")
    igd.delete = delete
    assert m.remove_job("job1") == [] and m.outstanding("job1") == [50071] and m.active == {}       # not reported as removed
    assert any("port 50071: NOT removed at the router" in line for line in m.logs)
    lst = m.router_list([50071])
    assert lst["held"] == [] and [u["port"] for u in lst["unresolved"]] == [50071] and lst["ports"]["50071"]["entry"]["lan"] == "192.168.1.9"
    assert [u["port"] for u in state(tmp_path)["unresolved"]] == [50071]
    assert m.remove_all() == []                                                                     # still failing: still on record
    igd.delete = True
    second = mapper(tmp_path, [Upnp(client=igd)], clock=clock)                                      # a later start retries from the journal
    assert second.cleanup_stale() == [{"port": 50071, "removed": True}]
    assert not [e for e in igd.table if e[0] == 50071] and not (tmp_path / "agent" / "mappings.json").exists()


def test_a_mapping_that_is_already_gone_counts_as_removed(tmp_path):
    igd = TableIgd()
    igd.delete = "strict"
    m = mapper(tmp_path, [Upnp(client=igd)])
    m.add(50071, "job1")
    igd.table = igd.table[:1]                                   # the router dropped it by itself
    assert m.remove(50071) is True and m.outstanding() == []


def test_a_request_with_no_clear_answer_is_on_record_and_settled(tmp_path):
    class Lossy(TableIgd):
        """The mapping is made, and the answer is lost."""
        def addportmapping(self, *a):
            super().addportmapping(*a)
            raise Exception("Miniupnpc HTTP error")

    igd = Lossy()
    m = mapper(tmp_path, [Upnp(client=igd)])
    got = m.add(50071, "job1")
    assert got["public"] is None and not [e for e in igd.table if e[0] == 50071]            # found at the router and removed
    assert m.outstanding() == [] and not (tmp_path / "agent" / "mappings.json").exists()
    igd.table.append((50072, "TCP", ("192.168.1.30", 50072), "other", "1", "", 0))          # another host's mapping on a run port
    assert m.add(50072, "job1")["public"] is None and [e for e in igd.table if e[0] == 50072 and e[2][0] == "192.168.1.30"]
    igd.delete = "boom"
    assert m.add(50073, "job1")["public"] is None and m.outstanding() == [50073]             # made, not removable: kept on record
    assert "not known to be removed" in state(tmp_path)["unresolved"][0]["why"]


def test_a_crash_between_the_request_and_the_answer_leaves_a_name(tmp_path):
    class Dies(TableIgd):
        def addportmapping(self, *a):
            super().addportmapping(*a)
            raise KeyboardInterrupt

    igd = Dies()
    m = mapper(tmp_path, [Upnp(client=igd)])
    with pytest.raises(KeyboardInterrupt):
        m.add(50071, "job1")
    assert [u["port"] for u in state(tmp_path)["unresolved"]] == [50071]
    igd.__class__ = TableIgd
    assert mapper(tmp_path, [Upnp(client=igd)]).cleanup_stale() == [{"port": 50071, "removed": True}] and len(igd.table) == 1


def test_a_table_that_could_not_be_read_is_not_an_empty_table(tmp_path):
    igd = TableIgd()
    igd.broken_at = 0
    m = mapper(tmp_path, [Upnp(client=igd)])
    got = m.router_list([50071])
    assert got["status"] == "unavailable" and got["list"] == [] and "reading entry 0 failed" in got["why"]
    assert got["ports"]["50071"]["entry"] is None and "HTTP error" in got["ports"]["50071"]["why"]
    igd.broken_at = 1
    assert m.router_list()["status"] == "partial"
    igd.broken_at = None
    assert m.router_list([50071])["status"] == "complete" and m.router_list([50071])["ports"]["50071"] == {"outer": 50071, "entry": None, "why": None}


def test_a_table_that_hides_a_held_mapping_is_partial(tmp_path):
    class Blind(TableIgd):
        """The router answers "no more entries" where its table goes on (a timeout looks the same to miniupnpc)."""
        def getgenericportmapping(self, i):
            return self.table[i] if i < 1 else None

    m = mapper(tmp_path, [Upnp(client=Blind())])
    m.add(50071, "job1")
    got = m.router_list([50071])
    assert got["status"] == "partial" and "does not show the mapping of [50071]" in got["why"] and got["held"] == [50071]
    assert got["ports"]["50071"]["entry"]["desc"] == "nocturne"                 # the call for the one port still sees it


def test_removal_by_job_leaves_another_jobs_mapping(router, tmp_path):
    m = mapper(tmp_path, [natpmp(router)])
    m.add(50071, "job1")
    assert m.remove(50071, "job0") is False and m.outstanding() == [50071] and 50071 in router.maps
    assert m.add(50071, "job2")["public"] and any("job2 takes the mapping over" in line for line in m.logs)
    assert m.remove(50071, "job1") is False and m.remove(50071, "job2") is True and router.maps == {}
