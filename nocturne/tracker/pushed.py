"""What the operator of a run pushes to the tracker so that a guest can watch (docs/INTERNET.md section 14): the live
line of a run in flight, and the two pages of a finished run. The operator sits on another machine (ADR-011) and sends
these with its key; the tracker keeps the line in memory and the pages in a folder with a size cap.
Nothing here is run or parsed as code. The pages hold the model, the placement, the host names and the times of a run, and anyone who
reaches the tracker's port can read them: no sign in, security is deferred by ADR-009."""
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

PLAIN = re.compile(r"[A-Za-z0-9._-]{1,128}")
RANK = re.compile(r"[A-Za-z0-9._/-]{1,64}")
RUN_PAGES = ("run_card.html", "timeline.html")
LIVE_KEEP_S = 10.0          # the operator sends a line every 2 s; one that is older than this is not shown
MAX_LIVE = 8                # runs in flight shown at once
MAX_PAGE = 16 << 20
MAX_SHIP = 32
RUN_TEXT = {"date": 40, "outcome": 40, "model": 120, "mode": 20}
RUN_NUM = ("ts", "n_ranks", "ms_per_step", "tok_per_s", "tokens_out")
LIVE_NUM = ("elapsed_s", "prompts_total", "prompts_done", "tokens_done", "tokens_per_s")
SHIP_NUM = ("sent", "need", "total", "mb_per_s", "left_s")


def _name(v, what: str) -> str:
    if not isinstance(v, str) or PLAIN.fullmatch(v) is None or v.startswith("."):
        raise ValueError(f"{what}: a plain name is needed")
    return v


def _num(v, what: str):
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v < 0 or v > 1e15:
        raise ValueError(f"{what}: a number that is not negative is needed")
    return v


def _text(v, what: str, limit: int):
    if v is None:
        return None
    if not isinstance(v, str) or len(v) > limit or any(ord(c) < 32 for c in v):
        raise ValueError(f"{what}: a text of at most {limit} characters on one line is needed")
    return v


def clean_live(body: dict) -> dict:
    """The live line of a run, with nothing but its fixed fields: names, a phase, counts, the shipping bytes per rank.
    No log line and no free text beside the phase. ValueError says what is wrong."""
    out = {"run_id": _name(body.get("run_id"), "run_id"), "session": _name(body.get("session"), "session"), "phase": _text(body.get("phase"), "phase", 60)}
    out.update({k: _num(body.get(k), k) for k in LIVE_NUM})
    ship = body.get("ship") or []
    if not isinstance(ship, list) or len(ship) > MAX_SHIP or not all(isinstance(s, dict) for s in ship):
        raise ValueError(f"ship: a list of at most {MAX_SHIP} ranks is needed")
    if not all(isinstance(s.get("rank"), str) and RANK.fullmatch(s["rank"]) for s in ship):
        raise ValueError("ship rank: a rank name is needed")
    out["ship"] = [dict({"rank": s["rank"], "done": bool(s.get("done"))}, **{k: _num(s.get(k), "ship " + k) for k in SHIP_NUM}) for s in ship]
    return out


def clean_run(body: dict, session: str, run_id: str) -> dict:
    """The line of a finished run in the list: the fields of the public page (tracker.pages.PUBLIC_RUN) and nothing else."""
    out = {"run_id": _name(run_id, "run_id"), "session": _name(session, "session")}
    out.update({k: _text(body.get(k), k, n) for k, n in RUN_TEXT.items()})
    out.update({k: _num(body.get(k), k) for k in RUN_NUM})
    hosts = body.get("hosts") or []
    if not isinstance(hosts, list) or len(hosts) > 64:
        raise ValueError("hosts: a list of names is needed")
    out["hosts"] = [_name(h, "host") for h in hosts]
    return out


class Pushed:
    def __init__(self, folder: str | Path, cap_bytes: int = 1 << 30, now=time.time):
        self.dir, self.cap, self.now = Path(os.path.expanduser(str(folder))), int(cap_bytes), now
        self._live: dict = {}
        self._lock = threading.Lock()

    # ---- the run in flight -------------------------------------------------------------------------------------------
    def set_live(self, body: dict) -> dict:
        line = clean_live(body)
        key = (line["session"], line["run_id"])
        with self._lock:
            if body.get("ended"):
                self._live.pop(key, None)
                return {"ok": True, "shown": False}
            self._sweep()
            if key not in self._live and len(self._live) >= MAX_LIVE:
                raise ValueError(f"{MAX_LIVE} runs in flight are shown already")
            self._live[key] = dict(line, t=self.now())
        return {"ok": True, "shown": True}

    def _sweep(self) -> None:
        t = self.now()
        for k in [k for k, v in self._live.items() if t - v["t"] > LIVE_KEEP_S]:
            del self._live[k]

    def live(self) -> list:
        """The lines not older than LIVE_KEEP_S, with their age in seconds."""
        with self._lock:
            self._sweep()
            t = self.now()
            return [dict({k: v for k, v in line.items() if k != "t"}, age_s=round(t - line["t"], 1), pushed=True) for line in self._live.values()]

    # ---- finished runs -----------------------------------------------------------------------------------------------
    def _real(self, d: Path) -> bool:
        """No link on the way to the folder of a run: the pages folder, the session folder and the run folder."""
        return not any(p.is_symlink() for p in (self.dir, d.parent, d))

    def _run_dir(self, session: str, run_id: str, make: bool = False) -> Path:
        """The folder of a run, reached through real folders only. make: create what is missing, for the owner alone."""
        d = self.dir / _name(session, "session") / _name(run_id, "run_id")
        if not self._real(d):
            raise ValueError("a link in the folder of the pages is not followed")
        if make:
            self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            for p in (d.parent, d):
                p.mkdir(exist_ok=True, mode=0o700)
        return d

    def put_run(self, session: str, run_id: str, body: dict) -> dict:
        meta = clean_run(body, session, run_id)
        with self._lock:
            d = self._run_dir(session, run_id)
            data = json.dumps(dict(meta, pushed_at=self.now())).encode()
            removed = self._room(d, "meta.json", len(data))
            self._write(self._run_dir(session, run_id, make=True) / "meta.json", data)
        return {"ok": True, "removed": removed}

    def put_page(self, session: str, run_id: str, name: str, data: bytes) -> dict:
        if name not in RUN_PAGES:
            raise ValueError("only run_card.html and timeline.html are kept")
        if len(data) > MAX_PAGE or len(data) > self.cap:
            raise ValueError("the page is too large")
        with self._lock:
            d = self._run_dir(session, run_id)
            if (d / "meta.json").is_symlink() or not (d / "meta.json").is_file():
                raise ValueError("send the line of the run before its pages")
            removed = self._room(d, name, len(data))
            self._write(d / name, data)
        return {"ok": True, "bytes": len(data), "removed": removed}

    @staticmethod
    def _write(path: Path, data: bytes) -> None:
        """Through a new file of its own beside the target, never through a link, then in place of the target."""
        tmp = path.with_name(path.name + ".part")
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()                # what an interrupted write left; a link is removed, not followed
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)           # a link at the target is replaced, not written through

    @staticmethod
    def _size(d: Path, but: str | None = None) -> int:
        return sum(p.lstat().st_size for p in d.iterdir() if p.name != but and not p.is_symlink() and p.is_file()) if d.is_dir() else 0

    def _metas(self) -> list:
        out = []
        if self.dir.is_symlink() or not self.dir.is_dir():
            return out
        for f in self.dir.glob("*/*/meta.json"):
            if f.is_symlink() or not self._real(f.parent):
                continue
            try:
                m = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(m, dict) and m.get("session") == f.parent.parent.name and m.get("run_id") == f.parent.name:
                out.append((m, f.parent))
        return out

    def _room(self, d: Path, name: str, size: int) -> list:
        """Make room before `size` bytes are written to d/name, so that the folder never passes the cap: the line and the
        pages of every run count. A run that does not fit alone is refused before anything is removed. Else the runs
        pushed first go first, the run being written stays, and a folder that could not be removed frees nothing.
        The names removed. ValueError when the write cannot fit."""
        own = self._size(d, but=name) + size
        if own > self.cap:
            raise ValueError(f"the run does not fit under the cap of the pages: {own} bytes, the cap is {self.cap}")
        others = sorted(((m.get("pushed_at") or 0, o, self._size(o)) for m, o in self._metas() if o != d), key=lambda r: r[0])
        total, removed = own + sum(r[2] for r in others), []
        for _, o, n in others:
            if total <= self.cap:
                break
            shutil.rmtree(o, ignore_errors=True)
            if o.exists():
                continue
            total -= n
            removed.append(f"{o.parent.name}/{o.name}")
        if total > self.cap:
            raise ValueError("the folder of the pages is over its cap and older runs could not be removed")
        return removed

    def runs(self) -> list:
        """The pushed runs, newest first, each with the names of its pages."""
        out = []
        with self._lock:
            for m, d in self._metas():
                row = {k: m.get(k) for k in ("run_id", "session", "hosts", *RUN_TEXT, *RUN_NUM)}
                out.append(dict(row, pages=[n for n in RUN_PAGES if (d / n).is_file() and not (d / n).is_symlink()], pushed=True))
        return sorted(out, key=lambda r: r.get("ts") or 0, reverse=True)

    def page(self, session: str, run_id: str, name: str) -> bytes | None:
        if name not in RUN_PAGES or PLAIN.fullmatch(session) is None or PLAIN.fullmatch(run_id) is None:
            return None
        d = self.dir / session / run_id
        f = d / name
        if not self._real(d) or f.is_symlink() or not f.is_file() or f.resolve().parent != d.resolve() or self.dir.resolve() not in d.resolve().parents:
            return None
        return f.read_bytes()

    def remove(self, session: str, run_id: str) -> bool:
        d = self.dir / _name(session, "session") / _name(run_id, "run_id")
        with self._lock:
            self._live.pop((session, run_id), None)
            if not self._real(d) or not d.is_dir():
                return False
            shutil.rmtree(d, ignore_errors=True)
        return True
