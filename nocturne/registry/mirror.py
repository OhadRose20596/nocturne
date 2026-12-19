"""The tracker's registry, read from another machine (ADR-011; docs/PLANNER.md section 13.11).
The registry of the tracker is the one source. An operator that does not sit on the tracker host keeps a copy of it in
a local SQLite file, behind the interface of the local store: `Mirror`. A read first pulls the rows the copy does not
hold yet (at most once in GAP_S). A profile, a device summary or a link written here goes to the tracker too.
The tracker has no way to take an inventory of an ssh host of the operator, a request probe, a run observation or a
shape: those rows stay in the copy. The copy holds the addresses the tracker saw. It is private, as the registry is.
python -m nocturne.registry mirror --tracker HOST:PORT [--upload HOST,...]"""
import hashlib
import os
import threading
import time

from . import freshness
from .store import CATALOG, Registry

GAP_S = 2.0                 # a read pulls again after this long
BACKOFF_S = 30.0            # after a tracker that did not answer
FIRST, NEXT = 500, 50       # rows of a host asked for: the first pull, a later pull (the tracker gives 500 at most)
PUSHED = ("profile", "device", "link")


def tag(tracker: tuple) -> str:
    """The name of a tracker in a file name and in the copy: no address."""
    return hashlib.sha256(f"{tracker[0]}:{int(tracker[1])}".encode()).hexdigest()[:12]


def copy_path(tracker: tuple) -> str:
    return f"~/.nocturne/registry_of_tracker_{tag(tracker)}.sqlite"


class Mirror(Registry):
    def __init__(self, path: str, tracker: tuple, client=None, gap_s: float = GAP_S, log=None, clock=time.time):
        super().__init__(path)
        self.tracker, self.gap_s, self.log, self.clock = tuple(tracker), gap_s, log or (lambda *x: None), clock
        self._tr, self._t_pull, self._t_fail, self.last_error, self.not_sent = client, None, None, None, []
        self._pulling = threading.Lock()
        self.ask: set = set()           # hosts to read beside those the tracker lists: one with link rows only is not in its list
        have = self._meta("mirror_of")
        if have is None:
            if self.count():
                raise RuntimeError(f"{self.path} is a registry of its own, not a copy of a tracker's: give another file")
            self._meta("mirror_of", tag(tracker))
        elif have != tag(tracker):
            raise RuntimeError(f"{self.path} is the copy of another tracker's registry: one file per tracker")

    def _meta(self, key: str, value: str | None = None):
        db = self._db()
        try:
            with db:
                if value is not None:
                    db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))
                row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        finally:
            db.close()
        return row[0] if row else None

    def client(self):
        if self._tr is None:
            from ..net.client import Tracker
            self._tr = Tracker(*self.tracker, timeout=10.0)
        return self._tr

    # ---- the tracker to the copy -------------------------------------------------------------------------------------
    def pull(self, force: bool = False) -> dict:
        """Every row of the tracker's registry the copy does not hold, oldest first, with its time, source and validity.
        A row older than what the copy holds for its key is left out: a newer local probe stays the newest.
        A tracker that does not answer is said (last_error) and the copy serves what it has."""
        now = self.clock()
        if not force and ((self._t_pull is not None and now - self._t_pull < self.gap_s)
                          or (self._t_fail is not None and now - self._t_fail < BACKOFF_S)):
            return {"rows": 0, "skipped": True, "error": self.last_error}
        if not self._pulling.acquire(blocking=force):       # another thread reads the tracker now: this read serves the copy as it is
            return {"rows": 0, "skipped": True, "error": self.last_error}
        try:
            return self._pull()
        finally:
            self._pulling.release()

    def _pull(self) -> dict:
        t0, added, short = time.time(), 0, []
        try:
            tr = self.client()
            names = [r["host"] for r in tr.call("GET", "/api/registry/state")["hosts"]]
            db = self._db()
            try:
                seen = {r[0] for r in db.execute("SELECT DISTINCT host FROM rows")}
                for h in sorted(set(names) | seen | self.ask | {CATALOG}):
                    limit = NEXT if h in seen else FIRST
                    while True:
                        rows = tr.call("GET", f"/api/registry/history/{h}", params={"limit": limit})["rows"]
                        new = [r for r in rows if not self._has(db, h, r)]
                        if len(new) < len(rows) or len(rows) < limit or limit >= FIRST:
                            break
                        limit = FIRST               # nothing of this page is known: the copy fell behind, read the most the tracker gives
                    if len(new) == len(rows) == FIRST:
                        short.append(h)
                    with db:
                        for r in sorted(new, key=lambda r: r["id"]):
                            newest = db.execute("SELECT MAX(t) FROM rows WHERE kind=? AND host=? AND key=? AND valid=1", (r["kind"], h, r["key"])).fetchone()[0]
                            if r["valid"] and newest is not None and newest > r["t"]:
                                continue
                            db.execute("INSERT INTO rows (t, kind, host, key, source, valid, note, body) VALUES (?,?,?,?,?,?,?,?)",
                                       (float(r["t"]), r["kind"], h, r["key"], str(r["source"]), int(bool(r["valid"])), r.get("note"),
                                        _dump(r["body"])))
                            added += 1
            finally:
                db.close()
        except Exception as e:      # noqa: BLE001 - a tracker that is off: the plan reads the copy and says so
            self._t_fail, self.last_error = self.clock(), f"{type(e).__name__}: {str(e)[-200:]}"
            self.log(f"[registry] the tracker's registry was not read ({self.last_error}); the copy of {self.age_text()} serves")
            return {"rows": 0, "error": self.last_error, "s": time.time() - t0}
        self._t_pull, self._t_fail, self.last_error = self.clock(), None, None
        self._meta("pulled_at", repr(time.time()))
        if short:
            self.log(f"[registry] {', '.join(short)}: more than {FIRST} rows at the tracker; the copy holds the newest {FIRST}")
        return {"rows": added, "hosts": names, "error": None, "s": time.time() - t0, "cut": short}

    @staticmethod
    def _has(db, host: str, r: dict) -> bool:
        return db.execute("SELECT 1 FROM rows WHERE kind=? AND host=? AND key=? AND t=? AND source=? LIMIT 1",
                          (r["kind"], host, r["key"], float(r["t"]), str(r["source"]))).fetchone() is not None

    def pulled_at(self) -> float | None:
        v = self._meta("pulled_at")
        return float(v) if v else None

    def age_text(self) -> str:
        t = self.pulled_at()
        return "never" if t is None else f"{max(0.0, time.time() - t):.0f} s ago"

    def _newest(self, kind: str, hosts=None, key_like: str | None = None) -> list:
        self.pull()
        return super()._newest(kind, hosts, key_like)

    # ---- the copy to the tracker -------------------------------------------------------------------------------------
    def _send(self, what: str, path: str, body: dict) -> None:
        try:
            self.client().call("POST", path, json=body)
        except Exception as e:      # noqa: BLE001 - the row is in the copy; the tracker did not take it, and that is said
            self.not_sent.append({"what": what, "why": f"{type(e).__name__}: {str(e)[-200:]}"})
            self.log(f"[registry] {what}: written to the copy, not to the tracker ({self.not_sent[-1]['why']})")

    def put_profile(self, host: str, shape_key: str, mode: str, profile: dict, source: str = "agent", **kw) -> int:
        rid = super().put_profile(host, shape_key, mode, profile, source, **kw)
        if kw.get("valid", True) and not freshness.contradictions(profile):      # a row written not valid stays here
            self._send(f"the profile of {host} for {shape_key} ({mode})", "/api/registry/profile",
                       {"host": host, "shape_key": shape_key, "mode": mode, "profile": _body(profile)})
        return rid

    def put_device_summary(self, host: str, summary: dict, source: str = "agent", **kw) -> int:
        rid = super().put_device_summary(host, summary, source, **kw)
        if kw.get("valid", True):
            self._send(f"the device summary of {host}", "/api/registry/device", {"host": host, "summary": _body(summary)})
        return rid

    def put_link(self, a: str, b: str, link: dict, path: str = "lan", source: str = "agent", **kw) -> int:
        rid = super().put_link(a, b, link, path, source, **kw)
        if kw.get("valid", True):
            self._send(f"the {path} link {a} -> {b}", "/api/registry/link", {"a": a, "b": b, "path": path, "link": _body(link)})
        return rid


def _dump(body: dict) -> str:
    import json
    return json.dumps(body, sort_keys=True)


def _body(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def is_copy(path: str) -> bool:
    """Is the file a copy of a tracker's registry (written by Mirror)? A missing file is not."""
    import sqlite3
    p = os.path.expanduser(path)
    if not os.path.exists(p):
        return False
    try:
        db = sqlite3.connect(p, timeout=10.0)
        try:
            return db.execute("SELECT value FROM meta WHERE key='mirror_of'").fetchone() is not None
        finally:
            db.close()
    except sqlite3.Error:
        return False


def is_own_address(addr: str) -> bool:
    """Can this machine listen on the address now (the rule of nocturne.net.netrun.is_own_address, with no engine import)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind((addr, 0))
        return True
    except OSError:
        return False
    finally:
        s.close()


def tracker_is_here(addr: str) -> bool:
    """Is the tracker on this machine (the rule of nocturne.net.netrun.tracker_is_here)."""
    from ..net.ladder import address_kind
    return address_kind(addr) == "loopback" or is_own_address(addr)


def open_registry(path: str | None = None, tracker: tuple | None = None, log=None) -> Registry:
    """The registry a plan or an enroll reads. No tracker, or a tracker on this machine: the local file, as always (the
    tracker writes that same file). A tracker on another machine: its registry through the copy. A path given names
    the file; it is opened as a copy when it is one or does not exist yet, and as a plain registry when it holds one."""
    from .store import DEFAULT_PATH
    if tracker is None:
        return Registry(path or DEFAULT_PATH)
    if path is None:
        if tracker_is_here(tracker[0]):
            return Registry(DEFAULT_PATH)
        path = copy_path(tracker)
    elif not is_copy(path) and (os.path.exists(os.path.expanduser(path)) or tracker_is_here(tracker[0])):
        return Registry(path)
    reg = Mirror(path, tracker, log=log)
    if log:
        log(f"[registry] the tracker's registry, through the copy {reg.path}")
    return reg


def observation_path(registry: str | None, tracker: str | None) -> str | None:
    """Where a run writes its observation: the file given; else, for a tracker on another machine, the copy of its
    registry when this machine holds one; else None (the local registry, as always)."""
    if registry or not tracker:
        return registry
    from ..net.client import parse
    t = parse(tracker)
    if tracker_is_here(t[0]):
        return None
    return copy_path(t) if is_copy(copy_path(t)) else None


def upload(local: Registry, copy: Mirror, hosts: list, log=print, now: float | None = None) -> dict:
    """The records of the operator's own hosts (ssh hosts and this machine, measured into the local registry) go to the
    tracker: every profile and the device summary the tracker does not hold as new. The inventory and the last probe
    go to the copy alone (the tracker takes an inventory only from an agent). Returns what was sent per host."""
    copy.pull(force=True)
    out = {}
    for h in hosts:
        sent = {"profiles": 0, "summary": False, "inventory": False, "kept": 0}
        inv = Registry._newest(local, "host", [h])
        mine = Registry._newest(copy, "host", [h])
        if inv and (not mine or mine[0]["t"] < inv[0]["t"]):
            copy._put("host", h, "", inv[0]["body"], inv[0]["source"], t=inv[0]["t"])
            sent["inventory"] = True
        have = {r["key"]: freshness.measured_at(dict(r["body"], _t=r["t"])) for r in Registry._newest(copy, "profile", [h])}
        for r in Registry._newest(local, "profile", [h]):
            t = freshness.measured_at(dict(r["body"], _t=r["t"]))
            if r["key"] in have and have[r["key"]] is not None and t is not None and have[r["key"]] >= t:
                sent["kept"] += 1
                continue
            key, _, mode = r["key"].rpartition("|")
            copy.put_profile(h, key, mode, r["body"], source=r["source"])
            sent["profiles"] += 1
        dev, there = Registry._newest(local, "device", [h]), Registry._newest(copy, "device", [h])
        if dev and (not there or (freshness.measured_at(dict(there[0]["body"], _t=there[0]["t"])) or 0) < (freshness.measured_at(dict(dev[0]["body"], _t=dev[0]["t"])) or 0)):
            copy.put_device_summary(h, dev[0]["body"], source=dev[0]["source"])
            sent["summary"] = True
        out[h] = sent
        log(f"[registry] {h}: {sent['profiles']} profiles sent, {sent['kept']} already at the tracker"
            + (", the device summary sent" if sent["summary"] else "") + (", the inventory to the copy" if sent["inventory"] else ""))
    return {"hosts": out, "not_sent": list(copy.not_sent)}
