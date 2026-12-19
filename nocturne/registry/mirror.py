"""The tracker's registry, read from another machine (ADR-011; docs/PLANNER.md section 13.11).
The registry of the tracker is the one source. An operator that does not sit on the tracker host keeps a copy of it in
a local SQLite file, behind the interface of the local store: `Mirror`. A read first pulls the rows the copy does not
hold yet (at most once in GAP_S), in the tracker's order. A profile, a device summary or a link written here goes to
the tracker too; one the tracker did not take waits in the copy, is the newest of its key here, and is sent again.
The tracker has no way to take an inventory of an ssh host of the operator, a request probe, a run observation or a
shape: those rows stay in the copy. The copy holds the addresses the tracker saw. It is private, as the registry is.
python -m nocturne.registry mirror --tracker HOST:PORT [--upload HOST,...]"""
import hashlib
import json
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
        self._tr, self._t_pull, self._t_fail, self._t_flush, self.last_error = client, None, None, None, None
        self._why: dict = {}            # row of this copy -> why the tracker did not take it, as last said
        self._taken: set = set()        # rows the tracker took in this process
        self._pulling = threading.Lock()
        self.ask: set = set()           # hosts to read beside those the tracker lists: one with link rows only is not in its list
        have = self._meta("mirror_of")
        if have is None:
            if self.count():
                raise RuntimeError(f"{self.path} is a registry of its own, not a copy of a tracker's: give another file")
            self._meta("mirror_of", tag(tracker))
        elif have != tag(tracker):
            raise RuntimeError(f"{self.path} is the copy of another tracker's registry: one file per tracker")
        db = self._db()
        try:
            with db:                    # remote: which row of the copy is which row of the tracker. waiting: written here, not yet taken there
                db.execute("CREATE TABLE IF NOT EXISTS remote (row INTEGER PRIMARY KEY, host TEXT NOT NULL, rid INTEGER NOT NULL)")
                db.execute("CREATE INDEX IF NOT EXISTS remote_host ON remote (host, rid)")
                db.execute("CREATE TABLE IF NOT EXISTS waiting (row INTEGER PRIMARY KEY, what TEXT NOT NULL, path TEXT NOT NULL, body TEXT NOT NULL)")
        finally:
            db.close()
        private(self.path)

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
        """Every row of the tracker's registry the copy does not hold, in the tracker's own order (its row ids), with its
        time, source and validity. The tracker picks the newest row of a key by its order of arrival, and so does the
        copy: the time a row carries decides nothing. The rows of a host are read in pages back to the last row the copy
        holds. When that row is gone or is another row, or the tracker names another generation, the address holds
        another registry: what was read from it before is dropped and it is read again. A host whose history could not
        be read whole (a tracker with older code gives the newest 500 rows and no page before them) stays listed in
        `cut` until a later read repairs it. A tracker that does not answer is said (last_error) and the copy serves."""
        now = self.clock()
        if not force and ((self._t_pull is not None and now - self._t_pull < self.gap_s)
                          or (self._t_fail is not None and now - self._t_fail < BACKOFF_S)):
            return {"rows": 0, "skipped": True, "error": self.last_error}
        if not self._pulling.acquire(blocking=force):       # another thread reads the tracker now: this read serves the copy as it is
            return {"rows": 0, "skipped": True, "error": self.last_error}
        try:
            return self._pull(force)
        finally:
            self._pulling.release()

    def _pull(self, force: bool = False) -> dict:
        t0, added, reset = time.time(), 0, None
        try:
            tr = self.client()
            resent = self._flush(tr, force)
            state = tr.call("GET", "/api/registry/state")
            names, gen = [r["host"] for r in state["hosts"]], state.get("generation")
            db = self._db()
            try:
                was = _get(db, "tracker_generation")
                if gen and was and gen != was:
                    reset = "the tracker names another registry"
                    self._drop(db)
                cut = set(json.loads(_get(db, "cut") or "[]")) if not reset else set()
                for attempt in (0, 1):
                    seen = {r[0] for r in db.execute("SELECT DISTINCT host FROM rows")}
                    got, again = {}, None
                    for h in sorted(set(names) | seen | self.ask | {CATALOG}):
                        if h in cut:            # a history with a hole: read whole again, in order
                            with db:
                                db.execute("DELETE FROM rows WHERE id IN (SELECT row FROM remote WHERE host=?)", (h,))
                                db.execute("DELETE FROM remote WHERE host=?", (h,))
                        rows, whole, other = self._fetch(tr, db, h)
                        if other:
                            again = f"the last row read of {h} is no longer there"
                            break
                        got[h] = rows
                        cut = (cut - {h}) if whole else (cut | {h})
                    if again is None:
                        break
                    if attempt:
                        raise RuntimeError(f"the tracker's registry changed while it was read ({again})")
                    reset = again
                    self._drop(db)
                    cut = set()
                with db:
                    for h, rows in got.items():
                        for r in rows:
                            cur = db.execute("INSERT INTO rows (t, kind, host, key, source, valid, note, body) VALUES (?,?,?,?,?,?,?,?)",
                                             (float(r["t"]), r["kind"], h, r["key"], str(r["source"]), int(bool(r["valid"])), r.get("note"), _dump(r["body"])))
                            db.execute("INSERT INTO remote VALUES (?,?,?)", (cur.lastrowid, h, int(r["id"])))
                            added += 1
                    _set(db, "cut", json.dumps(sorted(cut)))
                    if gen:
                        _set(db, "tracker_generation", gen)
                    _set(db, "pulled_at", repr(time.time()))
            finally:
                db.close()
        except Exception as e:      # noqa: BLE001 - a tracker that is off: the plan reads the copy and says so
            self._t_fail, self.last_error = self.clock(), f"{type(e).__name__}: {str(e)[-200:]}"
            self.log(f"[registry] the tracker's registry was not read ({self.last_error}); the copy of {self.age_text()} serves")
            return {"rows": 0, "error": self.last_error, "s": time.time() - t0}
        self._t_pull, self._t_fail, self.last_error = self.clock(), None, None
        if reset:
            self.log(f"[registry] the tracker at this address holds another registry than the copy was read from ({reset}): "
                     f"the rows read from it before were dropped and it was read again")
        if cut:
            self.log(f"[registry] {', '.join(sorted(cut))}: the tracker gave only the newest {FIRST} rows and no page before them (it runs older code); "
                     f"the copy does not hold the whole history of these hosts")
        return {"rows": added, "hosts": names, "error": None, "s": time.time() - t0, "cut": sorted(cut), "reset": reset, "not_sent": self.not_sent, "sent_again": resent}

    def _fetch(self, tr, db, h: str) -> tuple:
        """(the rows of host h the copy does not hold, oldest first; was the history read back to the last row held;
        is that row gone or another row). The tracker never removes a row, so a missing one means another registry."""
        top = db.execute("SELECT MAX(rid) FROM remote WHERE host=?", (h,)).fetchone()[0]
        mark = None
        if top is not None:
            mark = db.execute("SELECT r.t, r.kind, r.key, r.source, r.body FROM rows r JOIN remote m ON m.row = r.id WHERE m.host=? AND m.rid=?", (h, top)).fetchone()
        rows, before, limit = [], None, NEXT if top is not None else FIRST
        while True:
            page = tr.call("GET", f"/api/registry/history/{h}", params={"limit": limit} | ({"before": before} if before is not None else {}))["rows"]
            if before is not None and page and int(page[0]["id"]) >= before:        # the tracker does not know `before`: no page behind the newest
                return sorted(rows, key=lambda r: r["id"]), False, False
            for r in page:
                if top is not None and int(r["id"]) <= top:
                    same = int(r["id"]) == top and mark is not None and (float(r["t"]), r["kind"], r["key"], str(r["source"]), _dump(r["body"])) == tuple(mark)
                    return sorted(rows, key=lambda r: r["id"]), True, not same
                rows.append(r)
            if len(page) < limit:
                return sorted(rows, key=lambda r: r["id"]), True, top is not None
            before, limit = int(page[-1]["id"]), FIRST

    @staticmethod
    def _drop(db) -> None:
        with db:
            db.execute("DELETE FROM rows WHERE id IN (SELECT row FROM remote)")
            db.execute("DELETE FROM remote")
            db.execute("DELETE FROM meta WHERE key IN ('cut', 'tracker_generation')")

    def incomplete(self) -> list:
        """The hosts whose history the copy does not hold whole (the last read could not page behind the newest rows)."""
        return json.loads(self._meta("cut") or "[]")

    def pulled_at(self) -> float | None:
        v = self._meta("pulled_at")
        return float(v) if v else None

    def age_text(self) -> str:
        t = self.pulled_at()
        return "never" if t is None else f"{max(0.0, time.time() - t):.0f} s ago"

    def _newest(self, kind: str, hosts=None, key_like: str | None = None) -> list:
        """The newest valid row per key, as the tracker orders them; a row written here that the tracker has not taken
        yet stays the newest of its key until it takes it."""
        self.pull()
        out = super()._newest(kind, hosts, key_like)
        if kind not in PUSHED:
            return out
        ahead = self._rows("waiting", kind, hosts, key_like)
        if not ahead:
            return out
        by = {(r["host"], r["key"]): r for r in out}
        by.update({(r["host"], r["key"]): r for r in ahead})
        return [by[k] for k in sorted(by)]

    def _rows(self, table: str, kind: str, hosts=None, key_like: str | None = None) -> list:
        """The valid rows of a kind that are in `remote` (the tracker holds them) or in `waiting`, oldest first."""
        if hosts is not None and not list(hosts):
            return []
        q = f"SELECT r.id, r.t, r.host, r.key, r.source, r.body FROM rows r JOIN {table} m ON m.row = r.id WHERE r.kind=? AND r.valid=1"
        args: list = [kind]
        if hosts is not None:
            q += " AND r.host IN (%s)" % ",".join("?" * len(list(hosts)))
            args += list(hosts)
        if key_like is not None:
            q += " AND r.key LIKE ? ESCAPE '\\'"
            args.append(key_like)
        db = self._db()
        try:
            rows = db.execute(q + (" ORDER BY m.rid, r.id" if table == "remote" else " ORDER BY r.id"), args).fetchall()
        finally:
            db.close()
        return [{"id": i, "t": t, "host": h, "key": k, "source": s_, "body": json.loads(b_)} for i, t, h, k, s_, b_ in rows]

    def at_tracker(self, kind: str, hosts=None) -> dict:
        """{(host, key): the newest valid row the tracker holds}, by what was read from it. A row written here is not one of them before it came back in a read."""
        return {(r["host"], r["key"]): r for r in self._rows("remote", kind, hosts)}

    def waits(self, kind: str, hosts=None) -> dict:
        """{(host, key): the newest row written here that the tracker has not taken}."""
        return {(r["host"], r["key"]): r for r in self._rows("waiting", kind, hosts)}

    def taken(self, row: int) -> bool:
        """Did the tracker take this row, written here in this process."""
        return row in self._taken

    @property
    def not_sent(self) -> list:
        """What was written here and the tracker has not taken, with the reason of the last try."""
        db = self._db()
        try:
            rows = db.execute("SELECT row, what FROM waiting ORDER BY row").fetchall()
        finally:
            db.close()
        return [{"what": what, "why": self._why.get(row, "not sent yet")} for row, what in rows]

    # ---- the copy to the tracker -------------------------------------------------------------------------------------
    def _send(self, row: int, what: str, path: str, body: dict) -> bool:
        db = self._db()
        try:
            with db:
                db.execute("INSERT OR REPLACE INTO waiting VALUES (?,?,?,?)", (row, what, path, _dump(body)))
        finally:
            db.close()
        return self._post(self.client(), row, what, path, body)

    def _post(self, tr, row: int, what: str, path: str, body: dict) -> bool:
        try:
            tr.call("POST", path, json=body)
        except Exception as e:      # noqa: BLE001 - the row is in the copy and waits; the tracker did not take it, and that is said
            why = f"{type(e).__name__}: {str(e)[-200:]}"
            if self._why.get(row) != why:
                self.log(f"[registry] {what}: written to the copy, not to the tracker ({why}); it is sent again at a later read")
            self._why[row] = why
            self._t_flush = self.clock()
            return False
        db = self._db()
        try:
            with db:
                db.execute("DELETE FROM waiting WHERE row=?", (row,))
        finally:
            db.close()
        self._why.pop(row, None)
        self._taken.add(row)
        return True

    def _flush(self, tr, force: bool = False) -> int:
        """Send again what the tracker has not taken, oldest first, and return how many it took. One that fails does not
        hold the next. After a failure the next try waits BACKOFF_S, unless the read was asked for by name (force)."""
        now = self.clock()
        if not force and self._t_flush is not None and now - self._t_flush < BACKOFF_S:
            return 0
        db = self._db()
        try:
            rows = db.execute("SELECT row, what, path, body FROM waiting ORDER BY row").fetchall()
        finally:
            db.close()
        ok, n = True, 0
        for row, what, path, body in rows:
            if self._post(tr, row, what, path, json.loads(body)):
                n += 1
                continue
            ok = False
            if "does not answer" in self._why.get(row, ""):         # the next row fares the same
                break
        self._t_flush = None if ok else now
        return n

    def put_profile(self, host: str, shape_key: str, mode: str, profile: dict, source: str = "agent", **kw) -> int:
        rid = super().put_profile(host, shape_key, mode, profile, source, **kw)
        if kw.get("valid", True) and not freshness.contradictions(profile):      # a row written not valid stays here
            self._send(rid, f"the profile of {host} for {shape_key} ({mode})", "/api/registry/profile",
                       {"host": host, "shape_key": shape_key, "mode": mode, "profile": _body(profile)})
        return rid

    def put_device_summary(self, host: str, summary: dict, source: str = "agent", **kw) -> int:
        rid = super().put_device_summary(host, summary, source, **kw)
        if kw.get("valid", True):
            self._send(rid, f"the device summary of {host}", "/api/registry/device", {"host": host, "summary": _body(summary)})
        return rid

    def put_link(self, a: str, b: str, link: dict, path: str = "lan", source: str = "agent", **kw) -> int:
        rid = super().put_link(a, b, link, path, source, **kw)
        if kw.get("valid", True):
            self._send(rid, f"the {path} link {a} -> {b}", "/api/registry/link", {"a": a, "b": b, "path": path, "link": _body(link)})
        return rid


def _get(db, key: str):
    row = db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def _set(db, key: str, value: str) -> None:
    db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))


def private(path: str) -> None:
    """The copy holds the addresses the tracker saw: the file and SQLite's side files are for their owner alone."""
    for f in (path, path + "-wal", path + "-shm"):
        try:
            os.chmod(f, 0o600)
        except OSError:
            pass


def _dump(body: dict) -> str:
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
    tracker: every profile and the device summary that are newer than what the tracker holds. What the tracker holds is
    what was read from it, never what this copy wrote: a record the tracker did not take is counted as not sent, waits
    in the copy, and is sent again by the next read (it is not written a second time). The inventory and the last probe
    go to the copy alone (the tracker takes an inventory only from an agent). Returns what was sent per host."""
    again = copy.pull(force=True).get("sent_again") or 0
    out = {}
    when = lambda r: freshness.measured_at(dict(r["body"], _t=r["t"]))     # noqa: E731
    for h in hosts:
        sent = {"profiles": 0, "summary": False, "inventory": False, "kept": 0, "not_sent": 0}
        inv = Registry._newest(local, "host", [h])
        mine = Registry._newest(copy, "host", [h])
        if inv and (not mine or mine[0]["t"] < inv[0]["t"]):
            copy._put("host", h, "", inv[0]["body"], inv[0]["source"], t=inv[0]["t"])
            sent["inventory"] = True
        for kind in ("profile", "device"):
            have = {k[1]: when(r) for k, r in copy.at_tracker(kind, [h]).items()}
            waits = {k[1]: when(r) for k, r in copy.waits(kind, [h]).items()}
            for r in Registry._newest(local, kind, [h]):
                t = when(r)
                if r["key"] in have and (have[r["key"]] or 0) >= (t or 0) and (kind == "device" or (have[r["key"]] is not None and t is not None)):
                    sent["kept"] += kind == "profile"
                    continue
                if r["key"] in waits and (waits[r["key"]] or 0) >= (t or 0):       # written here before, the tracker did not take it: the read above tried again
                    sent["not_sent"] += 1
                    continue
                if kind == "profile":
                    key, _, mode = r["key"].rpartition("|")
                    row = copy.put_profile(h, key, mode, r["body"], source=r["source"])
                else:
                    row = copy.put_device_summary(h, r["body"], source=r["source"])
                if not copy.taken(row):
                    sent["not_sent"] += 1
                elif kind == "profile":
                    sent["profiles"] += 1
                else:
                    sent["summary"] = True
        out[h] = sent
        log(f"[registry] {h}: {sent['profiles']} profiles sent, {sent['kept']} already at the tracker"
            + (", the device summary sent" if sent["summary"] else "") + (", the inventory to the copy" if sent["inventory"] else "")
            + (f", {sent['not_sent']} not taken by the tracker" if sent["not_sent"] else ""))
    return {"hosts": out, "not_sent": copy.not_sent, "sent_again": again}
