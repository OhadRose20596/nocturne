"""HTTP layer of the dashboard: static pages, a JSON API over runs, peers, placements and the join tool, run files.
Standard library only. Every request must carry the Host the server was started on; a POST also needs the header
X-Nocturne-Dashboard, which a page of another site cannot send. No authentication (ADR-009): bind it on purpose.
Session 11: /palette.css (every color of the page, from palette.py; session 14: the page colors too), /lanes.js and
GET /api/runs/<session>/<run>/lanes (session 14: two lanes per device), POST /api/compare (the report tool over the ticked runs, written
under experiments/dashboard/compare/<id>/) and /compare/<id>/<file>."""
import hashlib
import http.server
import json
import mimetypes
import os
import re
import socketserver
import sys
import threading
import urllib.parse
from pathlib import Path

from ..engines.torch_tp import palette, report, timeline
from . import autoplace, jobs, join, peers, planner, push, regview
from .runs import RunIndex, brief
from .runs import lanes as lanes_of
from .store import Store

STATIC = Path(__file__).with_name("static")
LANES_JS = Path(palette.__file__).with_name("lanes.js")      # one renderer for the timeline page, this page and the explorer export
FILE_TYPES = {".html": "text/html; charset=utf-8", ".json": "application/json", ".log": "text/plain; charset=utf-8",
              ".csv": "text/csv; charset=utf-8", ".yaml": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8"}
COMPARE_FILES = {"compare.html": "text/html; charset=utf-8", "report.json": "application/json", "report.csv": "text/csv; charset=utf-8",
                 "compare_timeline.png": "image/png", "compare_states.png": "image/png"}
COMPARE_ID = re.compile(r"^[0-9a-f]{12}$")
MAX_COMPARE = 60


def code_id() -> str:
    """A hash of the Python files this server is made of, to tell a copy started before an update from a current one."""
    h = hashlib.sha256()
    for d in (Path(__file__).parent, Path(__file__).parents[1] / "placement"):
        for f in sorted(d.glob("*.py")):
            h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def settings_of(tracker: str | None, publish: str) -> dict:
    """The settings of a dashboard that a second start must not change in silence: its tracker and what it publishes there. Pure."""
    return {"tracker": tracker or None, "publish": publish if tracker else "off"}


def differences(have: dict | None, want: dict) -> list:
    """What a running copy does that a new start command did not ask for, as text. Pure."""
    if not isinstance(have, dict):
        return ["it does not say what it was started with"]
    out = []
    if have.get("tracker") != want["tracker"]:
        out.append(f"its tracker is {have.get('tracker') or 'none'} and this command asks for {want['tracker'] or 'none'}")
    if have.get("publish") != want["publish"]:
        out.append(f"its guest view is --publish {have.get('publish')} and this command asks for --publish {want['publish']}")
    return out


CODE = code_id()          # read once, when the server starts: the code it runs, not what is on disk later


class App:
    """The state one server shares between its request threads."""

    def __init__(self, store: Store, peers_path: str = peers.PEERS_PATH, probe_interval: float = 60.0, placement_v1: bool = False,
                 registry: str | None = None, background_enroll: bool = True, tracker: tuple | None = None, view=None, publish: str = "pages"):
        self.store, self.peers_path = store, peers_path
        if tracker is not None and view is None:       # tracker mode (docs/DASHBOARD.md section 13): one list of hosts, one registry
            from .trackerview import TrackerView
            view = TrackerView(tracker, peers_path, registry)
        self.view = view
        self.registry = registry if view is None else None      # the file the page was started with; in tracker mode the view names the registry
        self.enroller = regview.Enroller(peers_path, registry, background=background_enroll and bool(probe_interval), view=view)
        self.planner = "v1" if placement_v1 else "v2"       # v2: the partition planner (docs/PLANNER.md); v1: placement/auto.py
        models = peers.load_peers(peers_path).get("models") or {}
        self.index = RunIndex(aliases={k: (m.get("torch_model") or m.get("path")) for k, m in models.items()
                                       if isinstance(m, dict) and (m.get("torch_model") or m.get("path"))})
        self.listener = join.Listener()
        # the guest view (section 16): the run in flight and the pages of finished runs go to the tracker's page. Started by __main__
        self.pusher = push.Pusher(view, self.index, store, mode=publish) if view is not None else None
        self._lanes, self._lanes_lock = [], threading.Lock()
        self.prober = peers.Prober(store, peers_path, probe_interval or 60.0, after=self.enroller.tick, view=view)
        self.probing = bool(probe_interval)
        if self.probing:
            self.prober.start()

    def settings(self) -> dict:
        """What this copy was started with and still does: a second start command compares it with what it asks for."""
        return settings_of(self.view.text if self.view else None, self.pusher.mode if self.pusher else "off")

    # ---- GET -------------------------------------------------------------------------------------------------------------
    def get(self, path: str, q: dict):
        if path == "/api/version":
            return {"pid": os.getpid(), "code": CODE, "settings": self.settings()}
        if path == "/api/runs":
            return {"runs": [brief(s) for s in self.index.all()], "jobs": self.store.jobs()}
        if path.startswith("/api/runs/"):
            parts = path.split("/")
            if len(parts) == 6 and parts[5] == "lanes":
                return self.lanes(parts[3], parts[4], q.get("req"))
            s = self.index.get(parts[3], parts[4]) if len(parts) == 5 else None
            return s or (404, {"error": "no such run"})
        if path == "/api/tracker":
            return {"tracker": self.view.status(), "push": self.pusher.status()} if self.view else {"tracker": None}
        if path == "/api/published":
            if not self.pusher:
                return {"tracker": None, "published": {}, "can": False}
            can, why = self.pusher.can_publish()
            return {"tracker": self.view.text, "published": self.pusher.published(), "can": can, "why": why, "can_remove": self.view.can_order(),
                    "mode": self.pusher.mode}
        if path == "/api/peers":
            hours = min(max(float(q.get("hours", 24)), 1.0), 24.0 * 30)
            data = self.view.peers() if self.view else None
            rows = peers.overview(self.store, self.index.all(), self.peers_path, hours=hours, data=data)
            out = {"peers": rows, "models": sorted((peers.load_peers(self.peers_path).get("models") or {}).keys()),
                   "probing": self.probing, "interval_s": self.prober.interval, "hours": hours, "tracker": None, "pairs": []}
            if self.view:
                tv = self.view.rows(data)
                for r in rows:
                    r["tracker"] = tv["hosts"].get(r["name"])
                    if r["agent"] and r["tracker"]:          # a host behind an agent: its state is the tracker's, now, not the last probe round
                        r["status"] = self.view.agent_probe(r["name"])
                    if r["operator"] and r["tracker"] and r["tracker"].get("address"):
                        r["bind"] = r["tracker"]["address"]   # the address this machine has now, not the one written in peers.yaml
                out.update(tracker=self.view.status(), pairs=tv["pairs"])
            return out
        if path == "/api/placements":
            return {"placements": jobs.placements()}
        if path == "/api/models":
            latest = self.store.latest()
            if self.view:
                data = self.view.peers()
                latest = dict(latest, **{n: self.view.agent_probe(n) for n, p in data["peers"].items() if p.get("agent")})
                return {"models": autoplace.local_models(), "machines": autoplace.machines(self.peers_path, latest, data),
                        "contexts": autoplace.CONTEXTS, "planner": self.planner, "k_max": planner.K_MAX, "tracker": self.view.status(), "push": self.pusher.status()}
            return {"models": autoplace.local_models(), "machines": autoplace.machines(self.peers_path, latest),
                    "contexts": autoplace.CONTEXTS, "planner": self.planner, "k_max": planner.K_MAX, "tracker": None}
        if path == "/api/registry":
            return dict(regview.state(self.peers_path, self.enroller.registry, view=self.view), enroll=self.enroller.status())
        if path == "/api/active":
            return {"active": jobs.live(self.store)}
        if path == "/api/join":
            return {"invite": join.invite() if q.get("invite") else None, "listener": self.listener.status(),
                    "inbox": join.inbox(self.peers_path), "peers": sorted(peers.load_peers(self.peers_path)["peers"]),
                    "tracker": dict(self.view.join(), **self.view.status()) if self.view else None}
        return 404, {"error": "not found"}

    def lanes(self, session: str, run_id: str, req: str | None):
        """The timeline of one run for the run page. Reading a long run takes seconds, so the last three answers are kept."""
        d = self.index.run_dir(session, run_id)
        rec = self.index.record_file(d) if d else None
        if not rec or not timeline.contained(rec, rec.parent):
            return 404, {"error": "no such run"}
        if req is not None and not req.isdigit():
            return 400, {"error": "req must be a request number"}
        key = (str(d), rec.stat().st_mtime_ns, req)
        with self._lanes_lock:
            hit = next((v for k, v in self._lanes if k == key), None)
        if hit is None:
            hit = lanes_of(d, int(req) if req is not None else None, rec)
            with self._lanes_lock:
                self._lanes = ([(key, hit)] + [x for x in self._lanes if x[0] != key])[:3]
        return hit

    # ---- POST ------------------------------------------------------------------------------------------------------------
    def post(self, path: str, body: dict):
        try:
            if path == "/api/peers/probe":
                return {"probes": self.prober.once()}
            if path == "/api/peers/check":
                data = (self.view.peers() if self.view else peers.load_peers(self.peers_path))["peers"]
                if body.get("peer") not in data:
                    return 404, {"error": "no such peer"}
                if data[body["peer"]].get("agent"):        # no login: the three hashes its agent announced, against this machine's
                    code = (self.view.rows({"peers": {body["peer"]: data[body["peer"]]}})["hosts"][body["peer"]].get("code") if self.view else None)
                    if not code or code.get("text") == "not announced":
                        return {"peer": body["peer"], "ok": False, "agent": True, "seconds": 0.0,
                                "error": "behind an agent: its code hashes come from the tracker" + ("" if self.view else "; start the dashboard with --tracker HOST:PORT")
                                + (", and its agent announced none" if self.view else "")}
                    return {"peer": body["peer"], "ok": True, "agent": True, "seconds": 0.0, "code": code,
                            "engine_matches": code.get("engine") is True, "all_match": all(code.get(k) is True for k in ("engine", "net", "compute"))}
                return peers.deep_check(body["peer"], data[body["peer"]])
            if path == "/api/placements/auto":
                return autoplace.decide(body, self.index.all(), self.peers_path, self.store.latest())
            if path == "/api/placements/plan":
                if self.enroller.running():
                    raise jobs.JobError(f"an enroll is running ({self.enroller.what['text']}); it times the machines. Plan when it has ended, or stop it on the Workers page")
                latest = self.store.latest()
                if self.view:
                    latest = dict(latest, **{n: self.view.agent_probe(n) for n, p in self.view.peers()["peers"].items() if p.get("agent")})
                return planner.decide(body, self.peers_path, latest, view=self.view, registry=self.registry)
            if path == "/api/registry/enroll":
                if body.get("stop"):
                    return self.enroller.stop()
                return self.enroller.start(None if body.get("links") else str(body.get("peer")), links=bool(body.get("links")), bench=bool(body.get("bench")))
            if path == "/api/estimate":
                info = body.get("placement_info")
                if isinstance(info, dict) and all(k in info for k in ("sha256", "model", "mode", "hosts")):
                    return jobs.estimate(info, body, self.index.all())
                pl = next((p for p in jobs.placements() if p["file"] == body.get("placement")), None)
                return jobs.estimate(pl, body, self.index.all()) if pl else (404, {"error": "unknown placement"})
            if path == "/api/runs/launch":
                if self.enroller.running():
                    raise jobs.JobError(f"an enroll is running ({self.enroller.what['text']}); it times the machines. Start the run when it has ended, or stop it on the Workers page")
                return jobs.launch(body, self.store, self.index.all(), self.peers_path, view=self.view, registry=self.registry)
            if path == "/api/runs/stop":
                if not self.store.job(str(body.get("run_id"))):
                    return 400, {"error": "this page stops only the runs it started"}
                return jobs.stop(str(body.get("run_id")))
            if path in ("/api/runs/publish", "/api/runs/unpublish"):
                if not self.pusher:
                    return 400, {"error": "the page runs without a tracker: start the dashboard with --tracker HOST:PORT"}
                act = self.pusher.publish_run if path.endswith("/publish") else self.pusher.remove_run
                return act(str(body.get("session")), str(body.get("run_id")))
            if path == "/api/placements/save":
                return jobs.save_placement(str(body.get("name")), str(body.get("yaml") or ""), self.peers_path,
                                           known=set(self.view.peers()["peers"]) if self.view else None)
            if path == "/api/join/listen":
                return self.listener.start() if body.get("on") else self.listener.stop()
            if path == "/api/compare":
                return self.compare(body.get("runs"))
            if path == "/api/join/apply":
                res = join.apply(str(body.get("report")), str(body.get("peer")), dry_run=bool(body.get("dry_run", True)),
                                 force=bool(body.get("force")))
                if res["ok"] and not res["dry_run"]:        # the cold join of the new host, with its progress on the page
                    try:
                        res["enroll"] = self.enroller.start(str(body.get("peer")), why="the host joined")
                    except jobs.JobError as e:
                        res["enroll"] = {"running": False, "error": str(e)}
                return res
        except (jobs.JobError, join.JoinError, report.ReportError) as e:
            return 400, {"error": str(e)}
        return 404, {"error": "not found"}

    def compare(self, ids):
        """The report tool over the ticked runs. Runs that are the same experiment form one config; the config of the
        oldest run is the baseline. Nothing is written into a run folder."""
        if not isinstance(ids, list) or not all(isinstance(i, str) and i.count("/") == 1 for i in ids) or not 2 <= len(set(ids)) <= MAX_COMPARE:
            return 400, {"error": f"tick 2 to {MAX_COMPARE} runs"}
        rows = []
        for i in sorted(set(ids)):
            s, d = self.index.get(*i.split("/")), self.index.run_dir(*i.split("/"))
            if not s or not d:
                return 404, {"error": f"no such run: {i}"}
            if s.get("record_from") == "masked copy":
                return 400, {"error": f"{i} keeps no record.json in its folder (its record is the masked copy), and the report tool "
                                      "reads run folders: compare it on the machine that holds the record"}
            rows.append((s["ts"] or 0, i, d))
        rows.sort()
        left_out: list = []             # a run that did not complete has nothing to compare: named, not grouped
        groups = report.group_runs([d for _, _, d in rows], left_out)
        if not groups:
            return 400, {"error": "none of the ticked runs completed: " + ", ".join(report.left_words(x) for x in left_out)}
        cid = hashlib.sha256("\n".join(i for _, i, _ in rows).encode()).hexdigest()[:12]
        try:
            rep = report.build(groups, self.index.experiments / "dashboard" / "compare" / cid, baseline=groups[0][0] if len(groups) > 1 else None,
                               left_out=left_out)
        except ImportError as e:
            return 400, {"error": f"the figures need matplotlib: {e}. Start the console with the repo's .venv"}
        return {"id": cid, "url": f"/compare/{cid}/compare.html", "baseline": rep["baseline"], "left_out": left_out,
                "configs": [{"name": n, "runs": c["runs"], "notes": c["notes"]} for n, c in rep["configs"].items()]}

    def compare_file(self, cid: str, name: str) -> Path | None:
        f = self.index.experiments / "dashboard" / "compare" / cid / name
        return f if COMPARE_ID.match(cid) and name in COMPARE_FILES and f.is_file() else None

    def run_file(self, session: str, run_id: str, name: str) -> Path | None:
        d = self.index.run_dir(session, run_id)
        f = d / name if d else None
        return f if f and Path(name).name == name and f.suffix in FILE_TYPES and f.is_file() and timeline.contained(f, d) else None


class Handler(http.server.BaseHTTPRequestHandler):
    app: App = None
    hosts: set = set()

    def log_message(self, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, result):
        code, data = result if isinstance(result, tuple) else (200, result)
        self._send(code, json.dumps(data, default=str).encode(), "application/json")

    def _host_ok(self) -> bool:
        if self.headers.get("Host") in self.hosts:
            return True
        self._json((403, {"error": "this server answers only on the address it was started on"}))
        return False

    def do_GET(self):
        if not self._host_ok():
            return
        url = urllib.parse.urlsplit(self.path)
        path = urllib.parse.unquote(url.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
        try:
            if path.startswith("/api/"):
                return self._json(self.app.get(path, q))
            if path.startswith("/files/"):
                parts = path.split("/")
                f = self.app.run_file(*parts[2:5]) if len(parts) == 5 else None
                if not f:
                    return self._json((404, {"error": "no such file"}))
                return self._send(200, f.read_bytes(), FILE_TYPES[f.suffix])
            if path.startswith("/compare/"):
                parts = path.split("/")
                f = self.app.compare_file(*parts[2:4]) if len(parts) == 4 else None
                if not f:
                    return self._json((404, {"error": "no such file"}))
                return self._send(200, f.read_bytes(), COMPARE_FILES[f.name])
            if path == "/palette.css":
                return self._send(200, palette.page_css().encode(), "text/css; charset=utf-8")
            if path == "/lanes.js":
                return self._send(200, LANES_JS.read_bytes(), "text/javascript; charset=utf-8")
            name = "index.html" if path == "/" else path.lstrip("/")
            f = (STATIC / name).resolve()
            if f.parent != STATIC.resolve() or not f.is_file():
                return self._json((404, {"error": "not found"}))
            self._send(200, f.read_bytes(), (mimetypes.guess_type(f.name)[0] or "application/octet-stream")
                       + ("; charset=utf-8" if f.suffix in (".html", ".js", ".css") else ""))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:      # noqa: BLE001 - one bad record must not take the page down
            self._json((500, {"error": f"{type(e).__name__}: {e}"}))

    def do_POST(self):
        if not self._host_ok():
            return
        if self.headers.get("X-Nocturne-Dashboard") != "1":
            return self._json((403, {"error": "missing X-Nocturne-Dashboard header"}))
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if 0 < n <= 2_000_000 else {}
            if not isinstance(body, dict):
                raise ValueError("the body must be a JSON object")
        except ValueError as e:
            return self._json((400, {"error": f"bad request body: {e}"}))
        try:
            self._json(self.app.post(urllib.parse.urlsplit(self.path).path, body))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:      # noqa: BLE001
            self._json((500, {"error": f"{type(e).__name__}: {e}"}))


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError)):
            return
        super().handle_error(request, client_address)


def serve(app: App, host: str = "127.0.0.1", port: int = 8095) -> tuple[Server, str]:
    srv = Server((host, port), type("BoundHandler", (Handler,), {"app": app}))
    port = srv.server_address[1]
    names = {host} | ({"localhost", "127.0.0.1"} if host in ("127.0.0.1", "localhost") else set())
    srv.RequestHandlerClass.hosts = {f"{n}:{port}" for n in names}
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://{host}:{port}/"
