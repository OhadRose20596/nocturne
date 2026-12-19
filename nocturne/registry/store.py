"""The registry store (docs/PLANNER.md section 13, docs/INTERNET.md section 3).
One SQLite file. Every write appends a row with its time and source; nothing is updated or deleted. A read returns the
newest valid row of a key. One write is one transaction; two processes may write at once (WAL, 10 s busy wait).
Pure Python and sqlite3. The stale rules are in freshness.py."""
import json
import os
import secrets
import sqlite3
import time

from . import freshness

SCHEMA = 1
MAX_AGE_S = 30 * 86400
PATHS = ("lan", "mapped", "reverse", "punch", "relay")
KINDS = ("host", "profile", "device", "link", "shape", "observation", "probe")
CATALOG = "catalog"                 # the host name the shapes of the fixed test are stored under
DEFAULT_PATH = "~/.nocturne/registry.sqlite"


NOT_VALID = "not valid, the profile contradicts itself: "


class AliasConflict(ValueError):
    """A name of the registry belongs to one machine. A row of another machine under that name is refused."""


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
            db.execute("INSERT OR IGNORE INTO meta VALUES ('generation', ?)", (secrets.token_hex(8),))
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

    def machine_of(self, host: str) -> str | None:
        """The machine a name belongs to: the hostname of its newest inventory. None: no inventory, or released."""
        return (self.hosts().get(host) or {}).get("hostname") or None

    def check_machine(self, host: str, machine, what: str = "inventory") -> None:
        """One name, one machine, whichever way it enrolled (over ssh or through an agent). AliasConflict when the
        registry holds the name for another machine. A value that is missing on either side makes no claim."""
        have = self.machine_of(host)
        if have and machine and str(have).lower() != str(machine).lower():
            raise AliasConflict(f"the name {host} is the machine {have} in the registry; this {what} is of the machine {machine}. Enroll it under "
                                f"another name, or release the name first (python -m nocturne.registry release {host})")

    def put_host(self, inventory: dict, source: str = "agent", new_machine: bool = False, **kw) -> int:
        if not new_machine and kw.get("valid", True):
            self.check_machine(inventory["host"], inventory.get("hostname"))
        return self._put("host", inventory["host"], "", inventory, source, **kw)

    def release(self, host: str, source: str = "operator") -> int:
        """The operator gives a name away: the next inventory under it may be of another machine. The records of the old
        machine stay as rows; no plan reads them once the new inventory names another machine (freshness.identity)."""
        return self._put("host", host, "", {"host": host, "released": True, "was": self.machine_of(host)}, source)

    def put_profile(self, host: str, shape_key: str, mode: str, profile: dict, source: str = "agent", **kw) -> int:
        if kw.get("valid", True):
            self.check_machine(host, profile.get("host"), "profile")
            why = freshness.contradictions(profile)
            if why:                 # kept as a row, never read: the fixed test still owes this shape
                kw = dict(kw, valid=False, note=NOT_VALID + "; ".join(why))
        return self._put("profile", host, f"{shape_key}|{mode}", profile, source, **kw)

    def put_device_summary(self, host: str, summary: dict, source: str = "agent", **kw) -> int:
        if kw.get("valid", True):
            self.check_machine(host, summary.get("host"), "device summary")
        return self._put("device", host, "", summary, source, **kw)

    def put_probe(self, host: str, probe: dict, source: str = "agent", **kw) -> int:
        """The light probe of a join (hostprobe.light): the RAM that was free then, the CPU, the power state. A note for
        the operator. A plan reads the memory again at request time (regplan.request_checks)."""
        return self._put("probe", host, "", probe, source, **kw)

    def put_link(self, a: str, b: str, link: dict, path: str = "lan", source: str = "agent", **kw) -> int:
        """The link from a to b as measured on one path type. A pair has one newest row per path type. A probe that
        gave no link on a path writes {"failed": why, "time"}: the older record of that path is then no longer read."""
        if path not in PATHS:
            raise ValueError(f"registry: unknown path type {path!r}")
        return self._put("link", a, f"{b}|{path}", link, source, **kw)

    def put_shape(self, shape_key: str, shape: dict, models=(), source: str = "catalog", **kw) -> int:
        """A shape of the fixed test: every host is asked for its profile. Written again only when it changed."""
        body = {"shape": shape, "models": sorted(set(models) | set((self.shapes(raw=True).get(shape_key) or {}).get("models") or []))}
        old = self.shapes(raw=True).get(shape_key)
        if old is not None and {k: old[k] for k in ("shape", "models")} == body:
            return old["_id"]
        return self._put("shape", CATALOG, shape_key, body, source, **kw)

    def put_observation(self, host: str, shape_key: str, run_id: str, body: dict, source: str = "run", **kw) -> int:
        """What a run with --timeline measured on a host. The planner does not read it (docs/PLANNER.md 13.2)."""
        return self._put("observation", host, f"{shape_key}|{run_id}", body, source, **kw)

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
        """{host: {mode: profile}} for one shape. Each profile carries _t and _source. A row that contradicts itself
        (freshness.contradictions; written before that check existed) is not read."""
        out: dict = {}
        for r in self._newest("profile", hosts, self._like(shape_key) + "|%"):
            mode = r["key"].split("|", 1)[1]
            if (modes is None or mode in modes) and not freshness.contradictions(r["body"]):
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
        out = {}
        for k, v in all_.items():           # a record of a failed probe says the path gave no link: it is not a link
            p = next((p for p in PATHS if p in v and not v[p].get("failed")), None)
            if p is not None:
                out[k] = v[p]
        return out

    def shapes(self, raw: bool = False) -> dict:
        """{shape key: shape} of the catalog. With raw: {shape key: {"shape", "models", "_t", "_id"}}."""
        rows = self._newest("shape", [CATALOG])
        if raw:
            return {r["key"]: dict(r["body"], _t=r["t"], _id=r["id"]) for r in rows}
        return {r["key"]: r["body"]["shape"] for r in rows}

    def observations(self, host: str, shape_key: str | None = None) -> list:
        like = (self._like(shape_key) + "|%") if shape_key else None
        return [dict(r["body"], _t=r["t"], _key=r["key"]) for r in self._newest("observation", [host], like)]

    def host_profiles(self, host: str) -> dict:
        """{(shape key, mode): profile} of everything the host has a valid profile for. A row that contradicts itself
        is not one: the planner does not read it, an estimate does not rest on it, and the fixed test owes it."""
        out = {}
        for r in self._newest("profile", [host]):
            key, _, mode = r["key"].rpartition("|")
            if not freshness.contradictions(r["body"]):
                out[(key, mode)] = dict(r["body"], _t=r["t"], _source=r["source"])
        return out

    def wanted(self, host: str, compute_sha256: str | None = None, now: float | None = None, only=None, device: str | None = None,
               threads: int | None = None) -> dict:
        """What the fixed test of a host still owes: {"items": [{"shape_key", "mode", "shape"}], "skipped": [...],
        "summary": bool, "device"}. An item is owed when its record is missing, stale, or not a record of this device
        and thread count. `only`: shape keys to look at. device: the device the host is configured to run on (its
        peers.yaml entry); without it the default device of the inventory. threads: the `threads` of a cpu entry."""
        from ..placement.budget import machine_budget
        from . import catalog
        inv = self.hosts().get(host) or {}
        device = str(device or inv.get("device") or "cpu")
        kind = device.split(":")[0]
        threads = int(threads) if threads and kind == "cpu" else None
        mem = inv.get("gpu_gb") if kind == "cuda" else inv.get("ram_gb")
        budget = machine_budget({"backend": {"mps": "metal"}.get(kind, kind), "mem_gb": mem})[0] if mem else None
        shapes = {k: v for k, v in self.shapes().items() if only is None or k in only}
        items, skipped = catalog.items_for(shapes, device, budget, threads=threads)
        have, now = self.host_profiles(host), now or time.time()
        runs_with = threads or (inv.get("torch_threads") if kind == "cpu" else None)

        def bad(rec):
            return freshness.identity(rec, device, None, inv, runs_with)[0] or freshness.record_stale(rec, now, compute_sha256, inv)

        owed = [i for i in items if (i["shape_key"], i["mode"]) not in have or bad(have[(i["shape_key"], i["mode"])])]
        dev = self.device_summary(host)
        return {"items": owed, "skipped": skipped, "device": device,
                "summary": dev is None or bool(freshness.identity(dev, device, None, inv)[0] or freshness.record_stale(dev, now, compute_sha256, inv))}

    def device_summary(self, host: str) -> dict | None:
        rows = self._newest("device", [host])
        return dict(rows[0]["body"], _t=rows[0]["t"], _source=rows[0]["source"]) if rows else None

    def probe(self, host: str) -> dict | None:
        rows = self._newest("probe", [host])
        return dict(rows[0]["body"], _t=rows[0]["t"], _source=rows[0]["source"]) if rows else None

    def host_state(self, host: str, now: float | None = None, compute_sha256: str | None = None) -> dict | None:
        """What the registry holds for one host, with the stale reasons of each record (freshness.py). With the
        compute code hash of the coordinator the first rule is checked too."""
        inv = self._newest("host", [host])
        prof = self._newest("profile", [host])
        links = self._newest("link", [host])
        dev = self._newest("device", [host])
        if not (inv or prof or links or dev):
            return None
        now = now or time.time()
        if not inv:             # records without an inventory (imported): the host has not enrolled yet
            inv = [{"body": {}, "t": None, "source": None}]
        body = inv[0]["body"]

        def rec(r):
            return dict(r["body"], _t=r["t"])

        return {"host": host, "inventory": body, "t": inv[0]["t"], "source": inv[0]["source"],
                "profiles": [{"key": r["key"], "t": r["t"], "source": r["source"], "measured": freshness.measured_at(rec(r)),
                              "stale": [NOT_VALID + "; ".join(w) for w in [freshness.contradictions(r["body"])] if w]
                              + self.stale_reasons(rec(r), now, compute_sha256=compute_sha256, inventory=body)} for r in prof],
                "links": [{"key": r["key"], "t": r["t"], "source": r["source"], "measured": freshness.measured_at(rec(r)), "rtt_ms": r["body"].get("rtt_ms"), "mb_per_s": r["body"].get("mb_per_s"), "failed": r["body"].get("failed"),
                           "stale": freshness.link_stale(rec(r), now)} for r in links],
                "probe": self.probe(host),
                "device_summary": bool(dev), "device_summary_t": dev[0]["t"] if dev else None,
                "device_summary_stale": self.stale_reasons(rec(dev[0]), now, compute_sha256=compute_sha256, inventory=body) if dev else None}

    @staticmethod
    def stale_reasons(rec, now: float | None = None, max_age_s: float = MAX_AGE_S, compute_sha256: str | None = None,
                      inventory: dict | None = None) -> list:
        """The stale rules a profile or a device summary breaks (freshness.record_stale). A bare time is checked for age alone."""
        now = now or time.time()
        if isinstance(rec, (int, float)):
            return [f"older than {max_age_s / 86400:.0f} days"] if now - rec > max_age_s else []
        return freshness.record_stale(rec, now, compute_sha256, inventory, max_age_s)

    def names(self) -> list:
        """Every host with a row of any kind (the catalog is not a host)."""
        db = self._db()
        try:
            rows = db.execute("SELECT DISTINCT host FROM rows WHERE valid=1 AND kind IN ('host','profile','device') AND host != ?", (CATALOG,)).fetchall()
        finally:
            db.close()
        return sorted(r[0] for r in rows)

    def generation(self) -> str:
        """The name this file got when it was made. A copy of the registry on another machine (mirror.py) sees by it
        that the file it was read from was replaced by another one."""
        db = self._db()
        try:
            return db.execute("SELECT value FROM meta WHERE key='generation'").fetchone()[0]
        finally:
            db.close()

    def history(self, host: str, limit: int = 500, before: int | None = None) -> list:
        """Every row of a host, valid or not, newest first. A link row is listed under its first host.
        before: only the rows older than this row id, so a reader can page back through a long history."""
        db = self._db()
        try:
            rows = db.execute("SELECT id, t, kind, key, source, valid, note, body FROM rows WHERE host=? AND id < ? ORDER BY id DESC LIMIT ?",
                              (host, int(before) if before is not None else 1 << 62, int(limit))).fetchall()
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
