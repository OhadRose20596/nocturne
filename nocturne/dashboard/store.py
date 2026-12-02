"""SQLite state of the dashboard on the operator machine: the probe history of every peer and the runs it started.
Default file ~/.nocturne/dashboard/state.sqlite. One connection per call, so any thread may use it."""
import json
import sqlite3
import time
from pathlib import Path

HOME = Path.home() / ".nocturne" / "dashboard"
KEEP_DAYS = 90

SCHEMA = """
create table if not exists probe (ts real not null, peer text not null, ok integer not null, ms real, detail text);
create index if not exists probe_peer_ts on probe (peer, ts);
create table if not exists job (run_id text primary key, session text not null, placement text, pid integer,
                                started real not null, params text, log text);
"""


class Store:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else HOME / "state.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.executescript(SCHEMA)
            db.execute("delete from probe where ts < ?", (time.time() - KEEP_DAYS * 86400,))

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def add_probes(self, rows: list[dict]) -> None:
        with self._db() as db:
            db.executemany("insert into probe (ts, peer, ok, ms, detail) values (?, ?, ?, ?, ?)",
                           [(r["ts"], r["peer"], int(bool(r["ok"])), r.get("ms"), r.get("detail")) for r in rows])

    def latest(self) -> dict:
        with self._db() as db:
            rows = db.execute("select p.* from probe p join (select peer, max(ts) ts from probe group by peer) m "
                              "on p.peer = m.peer and p.ts = m.ts").fetchall()
        return {r["peer"]: dict(r) for r in rows}

    def seen(self) -> dict:
        """Per peer: the first probe, the last probe that answered, and the number of probes."""
        with self._db() as db:
            rows = db.execute("select peer, min(ts) first, max(case when ok then ts end) last_ok, count(*) n, "
                              "sum(ok) n_ok from probe group by peer").fetchall()
        return {r["peer"]: dict(r) for r in rows}

    def series(self, peer: str, since: float) -> list[tuple[float, int]]:
        with self._db() as db:
            return [(r["ts"], r["ok"]) for r in
                    db.execute("select ts, ok from probe where peer = ? and ts >= ? order by ts", (peer, since))]

    def add_job(self, run_id: str, session: str, placement: str, pid: int, params: dict, log: str) -> None:
        with self._db() as db:
            db.execute("insert or replace into job (run_id, session, placement, pid, started, params, log) values (?,?,?,?,?,?,?)",
                       (run_id, session, placement, pid, time.time(), json.dumps(params), log))

    def jobs(self, limit: int = 50) -> list[dict]:
        with self._db() as db:
            rows = db.execute("select * from job order by started desc limit ?", (limit,)).fetchall()
        return [dict(r, params=json.loads(r["params"] or "{}")) for r in rows]

    def job(self, run_id: str) -> dict | None:
        with self._db() as db:
            r = db.execute("select * from job where run_id = ?", (run_id,)).fetchone()
        return dict(r, params=json.loads(r["params"] or "{}")) if r else None


def buckets(series: list[tuple[float, int]], since: float, until: float, n: int) -> list[float | None]:
    """Share of probes that answered in each of n equal windows; None where no probe ran."""
    width = (until - since) / n
    tot, ok = [0] * n, [0] * n
    for ts, good in series:
        i = min(int((ts - since) / width), n - 1)
        if 0 <= i:
            tot[i] += 1
            ok[i] += good
    return [(ok[i] / tot[i]) if tot[i] else None for i in range(n)]
