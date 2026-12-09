"""The registry store (experiments/session14_trust/01_BUILD.md A2, built in part 0; docs/INTERNET.md section 3).
One SQLite file. Every write appends a row with its time and source; nothing is updated or deleted. A read returns the
newest valid row of a key. One write is one transaction; two processes may write at once (WAL, 10 s busy wait).
Pure Python and sqlite3. The stale rules of part 1 (freshness.py) are not here yet: stale_reasons knows only the age."""
import json
import os
import sqlite3
import time

SCHEMA = 1
MAX_AGE_S = 30 * 86400
PATHS = ("lan", "mapped", "reverse", "punch", "relay")
KINDS = ("host", "profile", "device", "link")
DEFAULT_PATH = "~/.nocturne/registry.sqlite"


def pair_key(a: str, b: str) -> str:
    return f"{a} -> {b}"


class Registry:
    def __init__(self, path: str = DEFAULT_PATH):
        self.path = os.path.expanduser(path)
        if os.path.dirname(self.path):
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
            db.execute("CREATE TABLE IF NOT EXISTS rows (id INTEGER PRIMARY KEY AUTOINCREMENT, t REAL NOT NULL, kind TEXT NOT NULL, "
                       "host TEXT NOT NULL, key TEXT NOT NULL, source TEXT NOT NULL, valid INTEGER NOT NULL, note TEXT, body TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS rows_key ON rows (kind, host, key, id)")
            db.execute("INSERT OR IGNORE INTO meta VALUES ('schema', ?)", (str(SCHEMA),))
            have = int(db.execute("SELECT value FROM meta WHERE key='schema'").fetchone()[0])
        if have != SCHEMA:
            raise RuntimeError(f"{self.path}: registry schema {have}, this code reads schema {SCHEMA}")

    def _db(self):
        db = sqlite3.connect(self.path, timeout=10.0)
        db.execute("PRAGMA busy_timeout=10000")
        return db

    # ---- writes: always a new row ------------------------------------------------------------------------------------
    def _put(self, kind: str, host: str, key: str, body: dict, source: str, valid: bool = True, note: str | None = None,
             t: float | None = None) -> int:
        if kind not in KINDS or not host or not isinstance(body, dict):
            raise ValueError(f"registry: bad row ({kind!r}, {host!r})")
        db = self._db()
        try:
            with db:
                cur = db.execute("INSERT INTO rows (t, kind, host, key, source, valid, note, body) VALUES (?,?,?,?,?,?,?,?)",
                                 (time.time() if t is None else float(t), kind, str(host), str(key), str(source), int(bool(valid)), note,
                                  json.dumps(body, sort_keys=True)))
                return cur.lastrowid
        finally:
            db.close()

    def put_host(self, inventory: dict, source: str = "agent", **kw) -> int:
        return self._put("host", inventory["host"], "", inventory, source, **kw)

    def put_profile(self, host: str, shape_key: str, mode: str, profile: dict, source: str = "agent", **kw) -> int:
        return self._put("profile", host, f"{shape_key}|{mode}", profile, source, **kw)

    def put_device_summary(self, host: str, summary: dict, source: str = "agent", **kw) -> int:
        return self._put("device", host, "", summary, source, **kw)

    def put_link(self, a: str, b: str, link: dict, path: str = "lan", source: str = "agent", **kw) -> int:
        """The link from a to b as measured on one path type. A pair has one newest row per path type."""
        if path not in PATHS:
            raise ValueError(f"registry: unknown path type {path!r}")
        return self._put("link", a, f"{b}|{path}", link, source, **kw)

    # ---- reads: the newest valid row ---------------------------------------------------------------------------------
    def _newest(self, kind: str, hosts=None, key_like: str | None = None) -> list:
        q = ("SELECT r.id, r.t, r.host, r.key, r.source, r.body FROM rows r JOIN (SELECT MAX(id) AS id FROM rows WHERE kind=? AND valid=1 "
             "GROUP BY host, key) m ON r.id = m.id")
        args: list = [kind]
        cond = []
        if hosts is not None:
            hosts = list(hosts)
            if not hosts:
                return []
            cond.append("r.host IN (%s)" % ",".join("?" * len(hosts)))
            args += hosts
        if key_like is not None:
            cond.append("r.key LIKE ? ESCAPE '\\'")
            args.append(key_like)
        db = self._db()
        try:
            rows = db.execute(q + (" WHERE " + " AND ".join(cond) if cond else "") + " ORDER BY r.host, r.key", args).fetchall()
        finally:
            db.close()
        return [{"id": i, "t": t, "host": h, "key": k, "source": s, "body": json.loads(b)} for i, t, h, k, s, b in rows]

    @staticmethod
    def _like(text: str) -> str:
        return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    def hosts(self) -> dict:
        return {r["host"]: dict(r["body"], _t=r["t"], _source=r["source"]) for r in self._newest("host")}

    def get_profiles(self, hosts, shape_key: str, modes=None) -> dict:
        """{host: {mode: profile}} for one shape. Each profile carries _t and _source."""
        out: dict = {}
        for r in self._newest("profile", hosts, self._like(shape_key) + "|%"):
            mode = r["key"].split("|", 1)[1]
            if modes is None or mode in modes:
                out.setdefault(r["host"], {})[mode] = dict(r["body"], _t=r["t"], _source=r["source"])
        return out

    def get_links(self, hosts, by_path: bool = False) -> dict:
        """{"a -> b": link} for every ordered pair inside `hosts`. With by_path, {"a -> b": {path: link}}.
        Without it, the link of the path type the ladder would use (the first in ladder order), with its "path"."""
        hosts = list(hosts)
        all_: dict = {}
        for r in self._newest("link", hosts):
            b, path = r["key"].rsplit("|", 1)
            if b in hosts:
                all_.setdefault(pair_key(r["host"], b), {})[path] = dict(r["body"], path=path, _t=r["t"], _source=r["source"])
        if by_path:
            return all_
        return {k: v[next(p for p in PATHS if p in v)] for k, v in all_.items()}

    def device_summary(self, host: str) -> dict | None:
        rows = self._newest("device", [host])
        return dict(rows[0]["body"], _t=rows[0]["t"], _source=rows[0]["source"]) if rows else None

    def host_state(self, host: str, now: float | None = None) -> dict | None:
        """What the registry holds for one host, with the stale reasons of each record."""
        inv = self._newest("host", [host])
        if not inv:
            return None
        now = now or time.time()
        prof = self._newest("profile", [host])
        links = self._newest("link", [host])
        dev = self._newest("device", [host])
        return {"host": host, "inventory": inv[0]["body"], "t": inv[0]["t"], "source": inv[0]["source"],
                "profiles": [{"key": r["key"], "t": r["t"], "stale": self.stale_reasons(r["t"], now)} for r in prof],
                "links": [{"key": r["key"], "t": r["t"], "stale": self.stale_reasons(r["t"], now)} for r in links],
                "device_summary": bool(dev), "device_summary_t": dev[0]["t"] if dev else None}

    @staticmethod
    def stale_reasons(t: float, now: float | None = None, max_age_s: float = MAX_AGE_S) -> list:
        """Part 0 knows one rule: age. Part 1 adds the compute code hash, torch and the device (freshness.py)."""
        age = (now or time.time()) - t
        return [f"older than {max_age_s / 86400:.0f} days"] if age > max_age_s else []

    def history(self, host: str, limit: int = 500) -> list:
        """Every row of a host, valid or not, newest first. A link row is listed under its first host."""
        db = self._db()
        try:
            rows = db.execute("SELECT id, t, kind, key, source, valid, note, body FROM rows WHERE host=? ORDER BY id DESC LIMIT ?",
                              (host, int(limit))).fetchall()
        finally:
            db.close()
        return [{"id": i, "t": t, "kind": k, "key": key, "source": s, "valid": bool(v), "note": n, "body": json.loads(b)}
                for i, t, k, key, s, v, n, b in rows]

    def count(self) -> int:
        db = self._db()
        try:
            return db.execute("SELECT COUNT(*) FROM rows").fetchone()[0]
        finally:
            db.close()
