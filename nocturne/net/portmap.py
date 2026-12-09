"""Port mapping on the home router (docs/INTERNET.md section 8): UPnP IGD through miniupnpc, NAT-PMP (RFC 6886) with a
client of our own, and mappings made by hand. Only run ports are ever asked for (RUN_PORTS, or the range the caller
gives): another port is refused here, before the router hears of it, and an outside port the router offers outside the
range is released and declined. A mapping has a lease, is renewed at half of it, is removed when its job ends or the
agent stops, and is written to a state file. The file keeps every mapping that was asked for until the router confirmed
its removal or its lease has ended: a release or a renewal that fails loses nothing, and the next start tries again.
A router that does not answer or refuses gives "no mapping" with the reason; nothing fails.
A mapping opens a port of this host to the internet: the listener behind it asks for the job token and nothing more
(security is deferred by ADR-009).
router_list() reads the router's own table of mappings (UPnP only; NAT-PMP has no such call) and says whether the table
is complete, partial or unavailable. A run records it before it asks for a mapping, while it holds its mappings and
after it removed them, which is the proof of the cleanup on a real router.
Usage: python -m nocturne.net.portmap list | md RECORD.json     (list reads the router's table; md prints a run's before and after)"""
import json
import os
import socket
import struct
import subprocess
import time

from .ladder import address_kind, nat_guess

LEASE_S = 7200
NATPMP_PORT = 5351
DESC = "nocturne"
LIST_MAX = 256
RUN_PORTS = (50070, 50078)
RETRY_S = 60.0
NO_ENTRY = ("714", "NoSuchEntryInArray")
TABLE_END = ("713", "SpecifiedArrayIndexInvalid")


class MapError(RuntimeError):
    """`refused`: the router answered and said no, so the request left no mapping behind."""

    def __init__(self, msg: str, refused: bool = False):
        super().__init__(msg)
        self.refused = refused


def default_gateway() -> str | None:
    """The default router of this host: `route -n get default` on macOS, `ip route` on Linux."""
    for argv, key in ((["route", "-n", "get", "default"], "gateway:"), (["ip", "route", "show", "default"], "via")):
        try:
            out = subprocess.run(argv, capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        words = out.split()
        if key in words and words.index(key) + 1 < len(words):
            gw = words[words.index(key) + 1]
            if address_kind(gw) in ("private", "cgnat", "public"):
                return gw
    return None


class NatPmp:
    """RFC 6886. One UDP request, repeated with a doubling wait; the router answers from port 5351."""
    name = "natpmp"

    def __init__(self, gateway: str | None = None, port: int = NATPMP_PORT, tries: int = 3, wait_s: float = 0.25):
        self.gateway, self.port, self.tries, self.wait_s = gateway, port, tries, wait_s

    def _ask(self, req: bytes, size: int) -> bytes:
        gw = self.gateway or default_gateway()
        if not gw:
            raise MapError("no default router found")
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            wait = self.wait_s
            for _ in range(self.tries):
                s.settimeout(wait)
                try:
                    s.sendto(req, (gw, self.port))
                    data, addr = s.recvfrom(64)
                except (TimeoutError, socket.timeout):
                    wait *= 2
                    continue
                except OSError as e:
                    raise MapError(f"NAT-PMP: {e}") from e
                if addr[0] != gw or len(data) < size or data[0] != 0 or data[1] != req[1] + 128:
                    continue
                code = struct.unpack("!H", data[2:4])[0]
                if code:
                    raise MapError(f"NAT-PMP: the router refused (result code {code})", refused=True)
                return data
            raise MapError("NAT-PMP: the router did not answer")
        finally:
            s.close()

    def external(self) -> str:
        return socket.inet_ntoa(self._ask(struct.pack("!BB", 0, 0), 12)[8:12])

    def grant(self, port: int, lease_s: int, lan: str | None = None) -> tuple:      # noqa: ARG002 - the router maps to the sender
        """Ask for the same outside port; the router may give another, and another lifetime. (outside port, lifetime in s)."""
        data = self._ask(struct.pack("!BBHHHI", 0, 2, 0, port, port, lease_s), 16)
        _, inner, outer, life = struct.unpack("!IHHI", data[4:16])
        if inner != port or not life:
            raise MapError("NAT-PMP: the router gave no mapping", refused=True)
        return outer, life

    def add(self, port: int, lease_s: int, lan: str | None = None) -> int:
        return self.grant(port, lease_s, lan)[0]

    def list(self) -> dict:
        raise MapError("NAT-PMP has no call that lists the router's mappings (RFC 6886)")

    def find(self, outer: int) -> dict | None:      # noqa: ARG002
        raise MapError("NAT-PMP has no call that reads one mapping of the router (RFC 6886)")

    def remove(self, port: int, outer: int | None = None) -> None:               # noqa: ARG002 - RFC 6886: lifetime 0, outside port 0
        data = self._ask(struct.pack("!BBHHHI", 0, 2, 0, port, 0, 0), 16)
        _, inner, _, life = struct.unpack("!IHHI", data[4:16])
        if inner != port or life:
            raise MapError(f"NAT-PMP: the router's answer does not confirm the removal of port {port}")

    def settle(self, port: int, outer: int, lan: str | None = None) -> None:     # noqa: ARG002
        """After a request with no clear answer. A removal touches only the sender's own mapping (RFC 6886 section 3.4)."""
        self.remove(port)


def _says(e: Exception, words: tuple) -> bool:
    return any(w in str(e) for w in words)


class Upnp:
    """UPnP IGD through the miniupnpc module (docs/LEARNING_RESOURCES.md). `client`: a ready object, for tests."""
    name = "upnp"

    def __init__(self, client=None, delay_ms: int = 2000):
        self.u, self.delay_ms, self.ready = client, delay_ms, client is not None

    def _igd(self):
        if not self.ready:
            try:
                import miniupnpc
            except ImportError as e:
                raise MapError("UPnP: the miniupnpc module is not installed") from e
            u = miniupnpc.UPnP()
            u.discoverdelay = self.delay_ms
            try:
                if not u.discover():
                    raise MapError("UPnP: no router answered")
                u.selectigd()
            except MapError:
                raise
            except Exception as e:      # noqa: BLE001 - miniupnpc raises plain Exception, also for "nothing found"
                raise MapError(f"UPnP: no router answered ({e})") from e
            self.u, self.ready = u, True
        return self.u

    def external(self) -> str:
        try:
            return self._igd().externalipaddress()
        except MapError:
            raise
        except Exception as e:      # noqa: BLE001
            raise MapError(f"UPnP: {e}") from e

    def add(self, port: int, lease_s: int, lan: str | None = None) -> int:
        u = self._igd()
        try:
            if not u.addportmapping(port, "TCP", lan or u.lanaddr, port, DESC, "", lease_s):
                raise MapError("UPnP: the router refused the mapping")
        except MapError:
            raise
        except Exception as e:      # noqa: BLE001
            raise MapError(f"UPnP: the router refused the mapping ({e})") from e
        return port

    @staticmethod
    def _entry(outer, proto, lan, inner, desc, lease) -> dict:
        return {"outer": int(outer), "proto": str(proto), "lan": str(lan), "inner": int(inner), "desc": str(desc),
                "lease_s": int(lease) if lease is not None else None}

    def list(self) -> dict:
        """{"list": every mapping the router returned, "status", "why"}. complete: the router said where its table ends.
        partial: a call failed after some entries, or the table is longer than LIST_MAX. unavailable: the first call failed.
        An entry: {"outer", "proto", "lan", "inner", "desc", "lease_s"}."""
        u, out = self._igd(), []
        for i in range(LIST_MAX + 1):
            if i == LIST_MAX:
                return {"list": out, "status": "partial", "why": f"the table is longer than {LIST_MAX} entries: the rest was not read"}
            try:
                e = u.getgenericportmapping(i)
            except Exception as x:      # noqa: BLE001 - miniupnpc raises plain Exception
                if _says(x, TABLE_END):
                    break
                return {"list": out, "status": "partial" if out else "unavailable", "why": f"UPnP: reading entry {i} failed ({x})"}
            if not e:
                break
            try:
                out.append(self._entry(e[0], e[1], e[2][0], e[2][1], e[3], e[6] if len(e) > 6 else None))
            except (TypeError, ValueError, IndexError):
                out.append({"raw": repr(e)[:200]})
        return {"list": out, "status": "complete", "why": None}

    def find(self, outer: int) -> dict | None:
        """The router's TCP entry of one outside port, or None when it has none."""
        u = self._igd()
        try:
            e = u.getspecificportmapping(int(outer), "TCP")
        except Exception as x:      # noqa: BLE001
            if _says(x, NO_ENTRY):
                return None
            raise MapError(f"UPnP: {x}") from x
        if not e:
            return None
        try:
            return self._entry(outer, "TCP", e[0], e[1], e[2], e[4] if len(e) > 4 else None)
        except (TypeError, ValueError, IndexError):
            return {"outer": int(outer), "proto": "TCP", "raw": repr(e)[:200]}

    def remove(self, port: int, outer: int | None = None) -> None:
        try:
            ok = self._igd().deleteportmapping(outer or port, "TCP")
        except MapError:
            raise
        except Exception as e:      # noqa: BLE001
            if _says(e, NO_ENTRY):
                return                  # the router holds no such mapping: that is what a removal asks for
            raise MapError(f"UPnP: {e}") from e
        if not ok:
            raise MapError("UPnP: the router did not confirm the removal")

    def settle(self, port: int, outer: int, lan: str | None = None) -> None:
        """After a request with no clear answer: remove the mapping when the router shows it as this host's own. An entry
        that leads to another host is left alone."""
        e = self.find(outer)
        if e is None or e.get("inner") != int(port) or e.get("lan") != (lan or self._igd().lanaddr):
            return
        self.remove(port, outer)


class PortMapper:
    def __init__(self, state_path: str = "~/.nocturne/agent/mappings.json", lease_s: int = LEASE_S, manual: dict | None = None,
                 backends: list | None = None, lan: str | None = None, observed: str | None = None, log=print, clock=time.time,
                 ports: tuple = RUN_PORTS):
        self.state_path = os.path.expanduser(state_path)
        self.lease_s, self.lan, self.observed, self.log, self.clock = lease_s, lan, observed, log, clock
        self.ports = (int(ports[0]), int(ports[1]))                                            # the only ports the router is asked for
        self.manual = {int(k): [str(v[0]), int(v[1])] for k, v in (manual or {}).items()}     # port -> [address, port], made by hand
        self.backends = backends if backends is not None else [Upnp(), NatPmp()]
        self.active: dict[int, dict] = {}
        self.unresolved: dict[int, dict] = {}       # asked for or held, and the router has not confirmed the removal
        self.backend = None
        self.router_external: str | None = None
        self.why: str | None = None

    def allowed(self, port: int) -> bool:
        return self.ports[0] <= int(port) <= self.ports[1]

    # ---- the state file ----------------------------------------------------------------------------------------------
    def _save(self) -> None:
        """No file means nothing is mapped and nothing is unresolved."""
        if not self.active and not self.unresolved:
            try:
                os.remove(self.state_path)
            except OSError:
                pass
            return
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        keys = ("outer", "backend", "job", "t", "lease_s", "until")
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"mappings": [{"port": p, **{k: m.get(k) for k in keys}} for p, m in self.active.items()],
                       "unresolved": [{"port": p, **{k: m.get(k) for k in keys + ("why",)}} for p, m in self.unresolved.items()]}, f)
        os.replace(tmp, self.state_path)

    def _backend_of(self, m: dict):
        return next((b for b in self.backends if b.name == m.get("backend")), None)

    def _release(self, port: int, m: dict) -> str | None:
        """Ask the router to remove one mapping. None when the router confirmed it, else the reason it did not."""
        b = self._backend_of(m)
        if b is None:
            return f"no backend {m.get('backend')}"
        try:
            b.remove(int(port), m.get("outer"))
        except MapError as e:
            return str(e)
        return None

    def cleanup_stale(self, skip=()) -> list:
        """Remove every mapping the state file names: a start after a crash, or `--cleanup`. Returns what it did. A mapping
        the router did not confirm as removed stays in the file, and in `unresolved`, until its lease has ended.
        `skip`: ports another live process holds now; they are dropped from the file and the router is not asked."""
        try:
            with open(self.state_path) as f:
                st = json.load(f)
            old = list(st.get("mappings") or []) + list(st.get("unresolved") or [])
        except (OSError, ValueError, AttributeError):
            return []
        out = []
        for m in old:
            try:
                port = int(m["port"])
            except (KeyError, TypeError, ValueError):
                out.append({"port": None, "removed": False, "why": "an entry without a port"})
                continue
            if port in skip:
                out.append({"port": port, "removed": False, "why": "another live process on this machine holds the port now", "expired": True})
                continue
            lease = m.get("lease_s") or self.lease_s
            until = m.get("until") or (m.get("t") or self.clock()) + lease
            why = self._release(port, m)
            if why is None:
                out.append({"port": port, "removed": True})
            elif self.clock() >= until:
                out.append({"port": port, "removed": False, "why": why, "expired": True})
            else:
                self.unresolved[port] = {"outer": m.get("outer") or port, "backend": m.get("backend"), "job": m.get("job"), "t": m.get("t"),
                                         "lease_s": lease, "until": until, "why": f"release failed: {why}"}
                out.append({"port": port, "removed": False, "why": why, "until": until})
        self._save()
        for o in out:
            self.log(f"[map] left by an earlier process: port {o['port']} " + ("removed" if o["removed"] else
                     f"not removed ({o.get('why')}); " + ("it is off the record" if o.get("expired") else "kept on record, tried again later")))
        return out

    def settle_unresolved(self) -> list:
        """Try again to remove what is unresolved, at most once in RETRY_S per port; forget what has outlived its lease.
        Returns the ports that left the record."""
        gone, now = [], self.clock()
        for port, m in list(self.unresolved.items()):
            if now < m.get("retry", 0):
                continue
            why = self._release(port, m)
            if why is None or now >= m["until"]:
                self.unresolved.pop(port)
                gone.append(port)
                self.log(f"[map] port {port}: " + ("removed at the router" if why is None else f"not removed ({why}); its lease has ended"))
            else:
                m["retry"] = now + RETRY_S
        if gone:
            self._save()
        return gone

    def outstanding(self, job: str | None = None) -> list:
        """The ports the router may still map for this process: held, or with a removal the router did not confirm."""
        return sorted(p for d in (self.active, self.unresolved) for p, m in d.items() if job is None or m.get("job") == job)

    # ---- the router --------------------------------------------------------------------------------------------------
    def discover(self) -> dict:
        """Find a router that maps ports and its outside address. Tried once; `add` calls it."""
        if self.backend is None and self.why is None:
            errors = []
            for b in self.backends:
                try:
                    self.router_external, self.backend = b.external(), b
                    break
                except MapError as e:
                    errors.append(str(e))
            if self.backend is None:
                self.why = "; ".join(errors) or "no backend"
        return self.info()

    def router_list(self, ports: list | None = None) -> dict:
        """The router's own table, read only: {"backend", "list": [...] | None, "status": complete | partial | unavailable,
        "why", "ours": the entries named nocturne, "held": the ports this process holds a mapping for, "unresolved": the
        ports whose removal the router did not confirm, "ports": {port: {"outer", "entry", "why"}} from one call per
        port of `ports`}. A table that does not show a mapping this process holds is partial, whatever the router said."""
        self.discover()
        out = {"backend": self.backend.name if self.backend else None, "list": None, "status": "unavailable", "why": self.why, "ours": None,
               "held": sorted(self.active), "ports": {}, "t": self.clock(),
               "unresolved": [{"port": p, "outer": m.get("outer"), "why": m.get("why"), "until": m.get("until")} for p, m in sorted(self.unresolved.items())]}
        if self.backend is None:
            return out
        try:
            r = self.backend.list()
            r = r if isinstance(r, dict) else {"list": r, "status": "complete", "why": None}
            out.update(list=r["list"], status=r["status"], why=r["why"], ours=[e for e in r["list"] if e.get("desc") == DESC])
        except MapError as e:
            out["why"] = str(e)
        if out["status"] == "complete":
            shown = {e.get("outer") for e in out["list"] if str(e.get("proto", "")).upper() == "TCP"}
            hidden = sorted(p for p, m in self.active.items() if m["outer"] not in shown)
            if hidden:
                out["status"], out["why"] = "partial", f"the table does not show the mapping of {hidden} that this process holds: it is not the whole table"
        for p in ports or []:
            outer = (self.active.get(int(p)) or self.unresolved.get(int(p)) or {}).get("outer") or int(p)
            try:
                find = getattr(self.backend, "find", None)
                if find is None:
                    raise MapError("this router interface has no call that reads one mapping")
                out["ports"][str(p)] = {"outer": outer, "entry": find(outer), "why": None}
            except MapError as e:
                out["ports"][str(p)] = {"outer": outer, "entry": None, "why": str(e)}
        return out

    def info(self) -> dict:
        return {"backend": self.backend.name if self.backend else None, "router_external": self.router_external,
                "nat": nat_guess([self.lan] if self.lan else [], self.router_external, self.observed), "why": self.why,
                "mapped": {str(p): m["public"] for p, m in self.all().items()}, "unresolved": sorted(self.unresolved)}

    def all(self) -> dict:
        out = {p: {"public": v, "backend": "manual"} for p, v in self.manual.items()}
        out.update({p: m for p, m in self.active.items()})
        return out

    def _grant(self, b, port: int) -> tuple:
        """(outside port, lifetime the router gave)."""
        grant = getattr(b, "grant", None)
        return grant(port, self.lease_s, self.lan) if grant else (b.add(port, self.lease_s, self.lan), self.lease_s)

    def _no_grant(self, port: int, b, e: MapError, earlier: dict | None) -> None:
        """A request for a mapping failed. A refusal left nothing. Without a clear answer the router may hold the mapping:
        it is removed if it is there, and stays on record when even that is not known."""
        if e.refused:
            why = None
        else:
            try:
                settle = getattr(b, "settle", None)
                if settle is None:
                    raise MapError("this router interface cannot tell")
                settle(port, port, self.lan)
                why, earlier = None, None
            except MapError as e2:
                why = f"asked, no clear answer ({e}); not known to be removed ({e2})"
        if why is not None:
            self.unresolved[port]["why"] = why
        elif earlier is not None:
            self.unresolved[port] = earlier
        else:
            self.unresolved.pop(port, None)
        self._save()

    def add(self, port: int, job: str) -> dict:
        """{"port", "public": [address, port] | None, "backend", "why"}. A mapping made by hand wins and is never touched.
        A port outside the allowed range is refused before the router is asked."""
        port = int(port)
        if port in self.manual:
            return {"port": port, "public": self.manual[port], "backend": "manual", "why": None}
        if not self.allowed(port):
            return {"port": port, "public": None, "backend": None,
                    "why": f"no mapping: port {port} is not a run port ({self.ports[0]} to {self.ports[1]}); the router was not asked"}
        if port in self.active:
            m = self.active[port]
            if m["job"] != job:
                self.log(f"[map] port {port} was mapped for {m['job']}; {job} takes the mapping over and removes it at its end")
                m["job"] = job
                self._save()
            return {"port": port, "public": m["public"], "backend": m["backend"], "why": None}
        self.discover()
        if self.backend is None:
            return {"port": port, "public": None, "backend": None, "why": f"no mapping: {self.why}"}
        guess = nat_guess([self.lan] if self.lan else [], self.router_external, self.observed)
        if guess == "cgnat":
            return {"port": port, "public": None, "backend": self.backend.name,
                    "why": f"no mapping: the router's outside address {self.router_external} is not this host's public address (carrier NAT)"}
        b, t, earlier = self.backend, self.clock(), self.unresolved.get(port)
        self.unresolved[port] = {"outer": port, "backend": b.name, "job": job, "t": t, "lease_s": self.lease_s, "until": t + self.lease_s,
                                 "why": "asked, the answer is not in yet"}
        self._save()                # on record before the router hears of it: a crash here leaves a name to remove
        try:
            outer, life = self._grant(b, port)
        except MapError as e:
            self._no_grant(port, b, e, earlier)
            return {"port": port, "public": None, "backend": b.name, "why": f"no mapping: {e}"}
        if not self.allowed(outer):
            why = self._release(port, {"backend": b.name, "outer": outer})
            if why is None:
                self.unresolved.pop(port, None)
            else:
                self.unresolved[port].update(outer=outer, until=t + life, lease_s=life, why=f"outside port {outer} is not a run port; release failed: {why}")
            self._save()
            return {"port": port, "public": None, "backend": b.name,
                    "why": f"no mapping: the router offered outside port {outer}, which is not a run port ({self.ports[0]} to {self.ports[1]}); "
                           + ("it was released" if why is None else f"its release failed ({why})")}
        self.unresolved.pop(port, None)
        self.active[port] = {"outer": outer, "backend": b.name, "job": job, "t": t, "lease_s": life, "until": t + life,
                             "public": [self.router_external, outer]}
        self._save()
        self.log(f"[map] port {port} is mapped to outside port {outer} of the router by {b.name} for {life} s; "
                 f"it accepts any peer with the job token (ADR-009)")
        return {"port": port, "public": self.active[port]["public"], "backend": b.name, "why": None}

    def renew_due(self) -> list:
        """Renew every mapping older than half the lease the router gave. A renewal that fails keeps the mapping on record:
        the old lease still runs, and an answer that was lost may have renewed it. It is tried again, and the record goes
        only with a confirmed removal or when the lease has ended."""
        self.settle_unresolved()
        out, now = [], self.clock()
        for port, m in list(self.active.items()):
            if now - m["t"] < (m.get("lease_s") or self.lease_s) / 2 or now < m.get("retry", 0):
                continue
            b = self._backend_of(m) or self.backend
            try:
                outer, life = self._grant(b, port)
                if not self.allowed(outer):
                    raise MapError(f"the router offered outside port {outer}, which is not a run port")
            except MapError as e:
                if now >= m["until"]:
                    self.active.pop(port)
                    out.append({"port": port, "renewed": False, "why": str(e), "expired": True})
                    self.log(f"[map] port {port}: the renewal failed ({e}) and its lease has ended; the mapping is gone")
                    continue
                if not e.refused:
                    m["until"] = max(m["until"], now + self.lease_s)
                m["retry"], m["why"] = now + RETRY_S, f"renewal failed: {e}"
                out.append({"port": port, "renewed": False, "why": str(e), "until": m["until"]})
                self.log(f"[map] port {port}: the renewal failed ({e}); the mapping stays on record and is tried again")
                continue
            m.update(outer=outer, t=now, lease_s=life, until=now + life, public=[self.router_external, outer])
            m.pop("retry", None), m.pop("why", None)
            out.append({"port": port, "renewed": True})
        if out:
            self._save()
        return out

    def remove(self, port: int, job: str | None = None) -> bool:
        """True when the router confirmed the removal. A removal that fails keeps the mapping on record as unresolved.
        With `job`, a mapping that belongs to another job is not touched."""
        port = int(port)
        m = self.active.get(port) or self.unresolved.get(port)
        if m is None:
            return False
        if job is not None and m.get("job") != job:
            self.log(f"[map] port {port} is mapped for {m.get('job')}, not for {job}: it is not removed")
            return False
        why = self._release(port, m)
        self.active.pop(port, None)
        if why is None:
            self.unresolved.pop(port, None)
        else:
            now = self.clock()
            self.unresolved[port] = {"outer": m.get("outer") or port, "backend": m.get("backend"), "job": m.get("job"), "t": m.get("t"),
                                     "lease_s": m.get("lease_s") or self.lease_s, "until": m.get("until") or now + self.lease_s,
                                     "why": f"release failed: {why}", "retry": now + RETRY_S}
            self.log(f"[map] port {port}: NOT removed at the router ({why}); it stays on record and is tried again, "
                     f"and ends with its lease at the latest")
        self._save()
        return why is None

    def remove_job(self, job: str) -> list:
        """The ports of the job the router confirmed as removed. What is left is in outstanding(job)."""
        return [p for p in self.outstanding(job) if self.remove(p)]

    def remove_all(self) -> list:
        return [p for p in self.outstanding() if self.remove(p)]


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="read the mapping table of this host's router; nothing is added or removed")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="the router's table now, as JSON")
    md = sub.add_parser("md", help="Markdown for VERIFY_INTERNET.md from the record of a run: the table before and after, per host")
    md.add_argument("record")
    a = ap.parse_args(argv)
    if a.cmd == "md":
        from .pathrec import router_md
        with open(a.record) as f:
            rec = json.load(f)
        print("\n".join(router_md(rec.get("network") or {}, rec.get("run_id") or "")))
        return 0
    print(json.dumps(PortMapper(log=lambda *_: None).router_list(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
