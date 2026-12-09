"""What the tracker serves besides its API (docs/INTERNET.md section 10): the join script, the source archive a guest
installs, and the read only pages (workers, runs, the live run). The run data comes from the dashboard's own index
(nocturne.dashboard.runs, jobs); a tracker host without the experiments folder serves the workers alone.
Nothing here starts or changes anything. No sign in: security is deferred by ADR-009."""
import io
import re
import tarfile
import time
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, Response

from ..net.shipview import ship_progress

PKG = Path(__file__).resolve().parents[1]           # the nocturne package folder
HERE = Path(__file__).resolve().parent
HOSTPORT = re.compile(r"(\[[0-9A-Fa-f:]+\]|[A-Za-z0-9.-]{1,253}):\d{1,5}")
PLAIN = re.compile(r"[A-Za-z0-9._-]{1,128}")
RUN_PAGES = ("run_card.html", "timeline.html")       # the pages this code generates; nothing else of a run folder is served
SKIP_DIRS = ("__pycache__", "results", "static", "live", "prompts", "schema")
EXTRA_FILES = ("placement/fit.json",)
_dist: dict = {"key": None, "data": b""}
_index: dict = {}


def source_files() -> list:
    """The files a worker needs: every .py of the package (the engine files among them, so its engine hash is the
    tracker's), and the planner's fit. No run results, no pages."""
    out = [p for p in sorted(PKG.rglob("*.py")) if not any(part in SKIP_DIRS for part in p.relative_to(PKG).parts[:-1])]
    return out + [PKG / f for f in EXTRA_FILES if (PKG / f).is_file()]


def dist() -> bytes:
    files = source_files()
    key = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files)
    if _dist["key"] != key:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for p in files:
                info = tarfile.TarInfo("nocturne/" + p.relative_to(PKG).as_posix())
                data = p.read_bytes()
                info.size, info.mtime, info.mode = len(data), int(p.stat().st_mtime), 0o644
                tf.addfile(info, io.BytesIO(data))
        _dist.update(key=key, data=buf.getvalue())
    return _dist["data"]


TORCH_VERSION = re.compile(r"\d+\.\d+(\.\d+)?((a|b|rc|\.post|\.dev)\d+)?")


def torch_pin(version) -> str:
    """The torch version join.sh installs: the coordinator's, without the build tag (2.14.1+cu121 gives 2.14.1). Empty when unknown."""
    v = str(version or "").strip().split("+", 1)[0]
    if v and TORCH_VERSION.fullmatch(v) is None:
        raise ValueError(f"not a torch version: {version!r}")
    return v


def join_script(tracker: str, torch=None) -> str:
    """join.sh for this tracker. Without a torch version the script still leaves, and refuses to install."""
    if HOSTPORT.fullmatch(tracker) is None:
        raise ValueError("the tracker address must be HOST:PORT")
    return (HERE / "join.sh").read_text().replace("__TRACKER__", tracker).replace("__TORCH__", torch_pin(torch))


def _runs():
    """The dashboard's run index and live view, or None on a host that has no dashboard code or no experiments folder."""
    if "v" not in _index:
        try:
            from ..dashboard import jobs
            from ..dashboard.runs import RunIndex, brief
            _index["v"] = (RunIndex(), brief, jobs)
        except Exception:      # noqa: BLE001 - the pages then show the workers alone
            _index["v"] = None
    return _index["v"]


PUBLIC_RUN = ("run_id", "session", "date", "ts", "outcome", "model", "mode", "hosts", "n_ranks", "ms_per_step", "tok_per_s", "tokens_out")


def public_run(b: dict) -> dict:
    """What the public page shows of one run: a fixed list of fields and the names of its pages. No path, no error text, no log."""
    out = {k: b.get(k) for k in PUBLIC_RUN}
    out["pages"] = [n for n, has in zip(RUN_PAGES, (b.get("has_card"), b.get("has_timeline"))) if has]
    return out


def add_routes(app, st) -> None:
    @app.get("/", response_class=HTMLResponse)
    async def page():
        from ..engines.torch_tp import palette          # every color of a page lives there; pure, no torch
        return (HERE / "page.html").read_text().replace("/*PALETTE*/", palette.page_css())

    @app.get("/join", response_class=PlainTextResponse)
    async def join(request: Request):
        tracker = st.public or request.headers.get("host") or ""
        try:
            return join_script(tracker, st.torch)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/dist/nocturne.tar.gz")
    async def dist_file():
        return Response(dist(), media_type="application/gzip")

    @app.get("/api/view/active")
    async def active():
        r = _runs()
        if r is None:
            return {"active": [], "note": "no run data on this tracker host"}
        out = []
        for a in r[2].live(None):
            log = a.get("log") or []
            full = []
            try:
                full = (r[2].ROOT / a["session_dir"] / "runs" / str(a["run_id"]) / "coordinator.log").read_text(errors="replace").splitlines()
            except OSError:
                pass
            out.append({"run_id": a.get("run_id"), "session": a.get("session"), "elapsed_s": a.get("elapsed_s"), "prompts_total": a.get("prompts_total"),
                        "prompts_done": a.get("prompts_done"), "tokens_done": a.get("tokens_done"), "ship": ship_progress(full),
                        "log": log[-14:]})
        return {"active": out, "time": time.time()}

    @app.get("/api/view/runs")
    async def runs(limit: int = 40):
        r = _runs()
        if r is None:
            return {"runs": [], "note": "no run data on this tracker host"}
        return {"runs": [public_run(r[1](s)) for s in r[0].all()[:min(max(limit, 1), 200)]]}

    @app.get("/view/files/{session}/{run_id}/{name}")
    async def run_file(session: str, run_id: str, name: str):
        r = _runs()
        if r is None or not all(PLAIN.fullmatch(x) for x in (session, run_id)) or name not in RUN_PAGES:
            raise HTTPException(404, "no such page")
        d = r[0].run_dir(session, run_id)
        f = d / name if d else None
        if f is None or f.is_symlink() or not f.is_file() or f.resolve().parent != Path(d).resolve():
            raise HTTPException(404, "no such page")
        return HTMLResponse(f.read_text(errors="replace"))
