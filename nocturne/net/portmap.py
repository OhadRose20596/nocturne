"""Port mapping on the home router (docs/INTERNET.md section 8): UPnP IGD through miniupnpc, NAT-PMP (RFC 6886) with a
client of our own, and mappings made by hand. A mapping has a lease, is renewed at half of it, is removed when its job
ends or the agent stops, and is written to a state file so that the next start removes what a crash left behind.
A router that does not answer or refuses gives "no mapping" with the reason; nothing fails.
A mapping opens a port of this host to the internet: the listener behind it asks for the job token and nothing more
(security is deferred by ADR-009).
router_list() reads the router's own table of mappings (UPnP only; NAT-PMP has no such call). A run records it before it
asks for a mapping and after it removed its own, which is the proof of the cleanup on a real router.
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


class MapError(RuntimeError):
    pass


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
                    raise MapError(f"NAT-PMP: the router refused (result code {code})")
                return data
            raise MapError("NAT-PMP: the router did not answer")
        finally:
            s.close()

    def external(self) -> str:
        return socket.inet_ntoa(self._ask(struct.pack("!BB", 0, 0), 12)[8:12])

    def add(self, port: int, lease_s: int, lan: str | None = None) -> int:      # noqa: ARG002 - the router maps to the sender
        """Ask for the same outside port; the router may give another. Returns the outside port."""
        data = self._ask(struct.pack("!BBHHHI", 0, 2, 0, port, port, lease_s), 16)
        _, inner, outer, life = struct.unpack("!IHHI", data[4:16])
        if inner != port or not life:
            raise MapError("NAT-PMP: the router gave no mapping")
        return outer

    def list(self) -> list:
        raise MapError("NAT-PMP has no call that lists the router's mappings (RFC 6886)")

    def remove(self, port: int, outer: int | None = None) -> None:               # noqa: ARG002 - RFC 6886: lifetime 0, outside port 0
        self._ask(struct.pack("!BBHHHI", 0, 2, 0, port, 0, 0), 16)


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

    def list(self) -> list:
        """Every mapping in the router's table: [{"outer", "proto", "lan", "inner", "desc", "lease_s"}]."""
        u, out = self._igd(), []
        for i in range(LIST_MAX):
            try:
                e = u.getgenericportmapping(i)
            except Exception:      # noqa: BLE001 - miniupnpc raises at the end of the table on some routers
                break
            if not e:
                break
            try:
                outer, proto, (lan, inner), desc = e[0], e[1], e[2], e[3]
                out.append({"outer": int(outer), "proto": str(proto), "lan": str(lan), "inner": int(inner), "desc": str(desc),
                            "lease_s": int(e[6]) if len(e) > 6 else None})
            except (TypeError, ValueError, IndexError):
                out.append({"raw": repr(e)[:200]})
        return out

    def remove(self, port: int, outer: int | None = None) -> None:
        try:
            self._igd().deleteportmapping(outer or port, "TCP")
        except MapError:
            raise
        except Exception as e:      # noqa: BLE001
            raise MapError(f"UPnP: {e}") from e


class PortMapper:
    def __init__(self, state_path: str = "~/.nocturne/agent/mappings.json", lease_s: int = LEASE_S, manual: dict | None = None,
                 backends: list | None = None, lan: str | None = None, observed: str | None = None, log=print, clock=time.time):
        self.state_path = os.path.expanduser(state_path)
        self.lease_s, self.lan, self.observed, self.log, self.clock = lease_s, lan, observed, log, clock
        self.manual = {int(k): [str(v[0]), int(v[1])] for k, v in (manual or {}).items()}     # port -> [address, port], made by hand
        self.backends = backends if backends is not None else [Upnp(), NatPmp()]
        self.active: dict[int, dict] = {}
        self.backend = None
        self.router_external: str | None = None
        self.why: str | None = None

    # ---- the state file ----------------------------------------------------------------------------------------------
    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"mappings": [{"port": p, **{k: m[k] for k in ("outer", "backend", "job", "t")}} for p, m in self.active.items()]}, f)
        os.replace(tmp, self.state_path)

    def cleanup_stale(self) -> list:
        """Remove every mapping the state file names: a start after a crash, or `--cleanup`. Returns what it did."""
        try:
            with open(self.state_path) as f:
                old = json.load(f).get("mappings") or []
        except (OSError, ValueError):
            return []
        out = []
        for m in old:
            b = next((b for b in self.backends if b.name == m.get("backend")), None)
            try:
                if b is None:
                    raise MapError(f"no backend {m.get('backend')}")
                b.remove(int(m["port"]), m.get("outer"))
                out.append({"port": m["port"], "removed": True})
            except (MapError, KeyError, ValueError) as e:
                out.append({"port": m.get("port"), "removed": False, "why": str(e)})
        try:
            os.remove(self.state_path)
        except OSError:
            pass
        for o in out:
            self.log(f"[map] left by an earlier agent: port {o['port']} " + ("removed" if o["removed"] else f"not removed ({o.get('why')})"))
        return out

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

    def router_list(self) -> dict:
        """The router's own table, read only: {"backend", "list": [...] | None, "why", "ours": the entries named nocturne,
        "held": the ports this process holds a mapping for}. `list` is None when the router has no call for it."""
        self.discover()
        out = {"backend": self.backend.name if self.backend else None, "list": None, "why": self.why, "ours": None,
               "held": sorted(self.active), "t": self.clock()}
        if self.backend is not None:
            try:
                out["list"] = self.backend.list()
                out["ours"] = [e for e in out["list"] if e.get("desc") == DESC]
            except MapError as e:
                out["why"] = str(e)
        return out

    def info(self) -> dict:
        return {"backend": self.backend.name if self.backend else None, "router_external": self.router_external,
                "nat": nat_guess([self.lan] if self.lan else [], self.router_external, self.observed), "why": self.why,
                "mapped": {str(p): m["public"] for p, m in self.all().items()}}

    def all(self) -> dict:
        out = {p: {"public": v, "backend": "manual"} for p, v in self.manual.items()}
        out.update({p: m for p, m in self.active.items()})
        return out

    def add(self, port: int, job: str) -> dict:
        """{"port", "public": [address, port] | None, "backend", "why"}. A mapping made by hand wins and is never touched."""
        port = int(port)
        if port in self.manual:
            return {"port": port, "public": self.manual[port], "backend": "manual", "why": None}
        if port in self.active:
            self.active[port]["job"] = job
            return {"port": port, "public": self.active[port]["public"], "backend": self.active[port]["backend"], "why": None}
        self.discover()
        if self.backend is None:
            return {"port": port, "public": None, "backend": None, "why": f"no mapping: {self.why}"}
        guess = nat_guess([self.lan] if self.lan else [], self.router_external, self.observed)
        if guess == "cgnat":
            return {"port": port, "public": None, "backend": self.backend.name,
                    "why": f"no mapping: the router's outside address {self.router_external} is not this host's public address (carrier NAT)"}
        try:
            outer = self.backend.add(port, self.lease_s, self.lan)
        except MapError as e:
            return {"port": port, "public": None, "backend": self.backend.name, "why": f"no mapping: {e}"}
        self.active[port] = {"outer": outer, "backend": self.backend.name, "job": job, "t": self.clock(), "public": [self.router_external, outer]}
        self._save()
        self.log(f"[map] port {port} is mapped to {self.router_external}:{outer} by {self.backend.name} for {self.lease_s} s; "
                 f"it accepts any peer with the job token (ADR-009)")
        return {"port": port, "public": self.active[port]["public"], "backend": self.backend.name, "why": None}

    def renew_due(self) -> list:
        """Renew every mapping older than half its lease. A renewal that fails drops the mapping."""
        out = []
        for port, m in list(self.active.items()):
            if self.clock() - m["t"] < self.lease_s / 2:
                continue
            try:
                m["outer"] = self.backend.add(port, self.lease_s, self.lan)
                m["t"], m["public"] = self.clock(), [self.router_external, m["outer"]]
                out.append({"port": port, "renewed": True})
            except MapError as e:
                self.active.pop(port)
                out.append({"port": port, "renewed": False, "why": str(e)})
                self.log(f"[map] port {port}: the renewal failed ({e}); the mapping is dropped")
        if out:
            self._save()
        return out

    def remove(self, port: int) -> bool:
        m = self.active.pop(int(port), None)
        if m is None:
            return False
        try:
            self.backend.remove(int(port), m["outer"])
            ok = True
        except MapError as e:
            self.log(f"[map] port {port}: not removed at the router ({e}); it ends with its lease")
            ok = False
        self._save()
        return ok

    def remove_job(self, job: str) -> list:
        return [p for p in [p for p, m in self.active.items() if m["job"] == job] if self.remove(p) or True]

    def remove_all(self) -> list:
        return [p for p in list(self.active) if self.remove(p) or True]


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
