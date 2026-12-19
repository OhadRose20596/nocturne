"""The tracker's HTTP application and its state (docs/INTERNET.md section 3).
No sign in: any peer may announce, poll and post results; security is deferred by ADR-009. Giving orders, opening a job
and reading a collected file are possible only from the tracker host itself (a loopback peer, or the bind address)."""
import asyncio
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from ..net import orders as order_rules
from ..net.ladder import address_kind
from ..registry import compute_hash
from ..registry.store import PATHS, AliasConflict, Registry
from .pushed import Pushed

POLL_S, GONE_S = 25.0, 90.0
ORDER_KEEP_S = 3600.0
REDELIVER_S = 5.0
MAX_BODY = 4 << 20
MAX_BLOB = 512 << 20
TRACKER_VERSION = 1


class State:
    def __init__(self, reg: Registry, relay, front=None, poll_s: float = POLL_S, gone_s: float = GONE_S, blob_dir: str = "~/.nocturne/tracker/blobs",
                 catalog: list | None = None, own_addrs=(), public: str | None = None, runs_dirs=(), log=print,
                 torch: str | None = None, keys_path: str | None = None, bench_at_join: bool = False, operator_key: str | None = None,
                 pages_dir: str = "~/.nocturne/tracker/pages", pages_cap: int = 1 << 30):
        self.reg, self.relay, self.front, self.log = reg, relay, front, log
        self.poll_s, self.gone_s = float(poll_s), float(gone_s)
        self.blob_dir = Path(os.path.expanduser(blob_dir))
        self.catalog = list(catalog or [])          # fixed test items every host is asked for: [{"shape_key", "mode", "shape"}]
        self.bench_at_join = bool(bench_at_join)    # off: a join is cold, the announce asks for no benchmark (docs/PLANNER.md 13.2)
        self.own_addrs = set(own_addrs)
        self.operator_key = operator_key or None    # ADR-011: a request that carries it counts as one from the tracker host. None: off
        self.public = public                        # HOST:PORT guests reach the tracker at, for the join line
        self.torch = torch                          # the coordinator's torch version; the join script installs exactly it
        self.runs_dirs = [Path(os.path.expanduser(str(d))) for d in runs_dirs]
        self.pushed = Pushed(pages_dir, pages_cap)  # what the operator of a run sends for the read only page (docs/INTERNET.md section 14)
        self.live: dict[str, dict] = {}
        self.orders: dict[str, dict] = {}
        self.wake: dict[str, asyncio.Event] = {}
        self.poll_gen: dict[str, int] = {}
        self.done: dict[str, asyncio.Event] = {}
        self.t0 = time.time()
        self.keys_path = Path(os.path.expanduser(keys_path)) if keys_path else None
        self.keys: dict[str, str] = self._load_keys()       # host name -> sha256 of the key of the worker that holds the name

    # ---- which worker is asking --------------------------------------------------------------------------------------
    def _load_keys(self) -> dict:
        try:
            v = json.loads(self.keys_path.read_text()) if self.keys_path else {}
        except (OSError, ValueError):
            v = {}
        return {str(k): str(h) for k, h in v.items()} if isinstance(v, dict) else {}

    def _save_keys(self) -> None:
        if self.keys_path is None:
            return
        self.keys_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.keys_path.with_name(self.keys_path.name + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(self.keys, f)
        os.replace(tmp, self.keys_path)

    def need_worker(self, request: Request, host: str, enroll: bool = False) -> None:
        """A host name belongs to the first worker key that announced it. Orders, results, heartbeats and uploads of
        that name are open to that key alone. The key travels in clear text: this is not a sign in (ADR-009), it keeps
        a stranger who only knows a name away from the name's orders and from the job token inside them."""
        key = str(request.headers.get("x-nocturne-worker") or "")
        if order_rules.TOKEN.fullmatch(key) is None:
            raise HTTPException(403, "a worker key is needed (header X-Nocturne-Worker, 64 hex digits)")
        digest = hashlib.sha256(key.encode()).hexdigest()
        have = self.keys.get(host)
        if have is None:
            if not enroll:
                raise HTTPException(403, f"no worker is enrolled under the name {host}: announce first")
            self.keys[host] = digest
            self._save_keys()
            self.log(f"[tracker] the name {host} now belongs to one worker key")
        elif not hmac.compare_digest(have, digest):
            raise HTTPException(403, f"the name {host} belongs to another worker: join under another name (--name), or have the operator "
                                     f"release it on the tracker host")

    def forget(self, host: str) -> bool:
        had = self.keys.pop(host, None) is not None
        if had:
            self._save_keys()
        self.live.pop(host, None)
        return had

    # ---- who is asking -----------------------------------------------------------------------------------------------
    def peer(self, request: Request) -> str:
        """The address of the real client. A request that came through the front carries the front's loopback address;
        the front keeps the real one by the local port of that connection."""
        c = request.client
        if c is None:
            return "unknown"
        if self.front is not None:      # every request comes through the front; one it has no record of is nobody's, never local
            if address_kind(c.host) == "loopback" and c.port in self.front.peers:
                return self.front.peers[c.port][0]
            return "unknown"
        return c.host

    def is_local(self, request: Request) -> bool:
        p = self.peer(request)
        return address_kind(p) == "loopback" or p in self.own_addrs or self.is_operator(request)

    def is_operator(self, request: Request) -> bool:
        """ADR-011: the operator of a run may sit on another machine than the tracker. Its requests carry the operator
        key of this tracker and are then treated as the tracker host's own. The key travels in clear text like the job
        token and the worker key (ADR-009): it is not a sign in. Without --operator-key no key is accepted."""
        if not self.operator_key:
            return False
        got = str((getattr(request, "headers", None) or {}).get("x-nocturne-operator") or "")
        return hmac.compare_digest(got.encode(), self.operator_key.encode())

    def need_local(self, request: Request) -> None:
        if not self.is_local(request):
            raise HTTPException(403, "this is possible only from the tracker host itself")

    # ---- hosts -------------------------------------------------------------------------------------------------------
    def seen(self, host: str) -> None:
        if host in self.live:
            self.live[host]["t_seen"] = time.time()

    def host_list(self) -> list:
        now = time.time()
        out = []
        known = self.reg.hosts()
        for name in sorted(set(known) | set(self.live)):
            inv, lv = known.get(name) or {}, self.live.get(name)
            t_seen = lv["t_seen"] if lv else None
            online = t_seen is not None and now - t_seen <= self.gone_s
            out.append({"host": name, "state": "online" if online else "gone", "last_seen": t_seen if t_seen else inv.get("_t"),
                        "silent_s": now - t_seen if t_seen else None, "observed": (lv or inv).get("observed"),
                        "agent_version": (lv or inv).get("agent_version"), "addrs": (lv or inv).get("addrs") or {},
                        "inventory": {k: v for k, v in inv.items() if not k.startswith("_") and k not in ("addrs", "observed")},
                        "agent_state": (lv or {}).get("state") or {}})
        return out

    def wanted(self, host: str) -> tuple:
        """(fixed test items this host has no fresh record for, whether its device summary is owed). The items are the
        shapes of the registry's catalog in every mode of the host, and the items of --catalog (docs/PLANNER.md 13.6)."""
        comp = compute_hash()
        from ..registry.enroll import cheapest_first
        owed = self.reg.wanted(host, comp)
        out, inv = cheapest_first(owed["items"], self.reg.device_summary(host)), self.reg.hosts().get(host)
        have = {(i["shape_key"], i["mode"]) for i in out}
        for item in self.catalog:
            mode = item.get("mode") or "default"
            got = self.reg.get_profiles([host], item["shape_key"], [mode]).get(host)
            rec = (got or {}).get(mode)
            if (item["shape_key"], mode) not in have and (rec is None or self.reg.stale_reasons(rec, compute_sha256=comp, inventory=inv)):
                out.append(item)
        return out, owed["summary"] and bool(self.reg.shapes() or self.catalog)

    # ---- orders ------------------------------------------------------------------------------------------------------
    def give(self, host: str, op: str, args: dict, ttl_s: float = 120.0) -> dict:
        o = {"id": secrets.token_hex(8), "host": host, "op": op, "args": order_rules.check(op, args), "state": "queued",
             "t": time.time(), "ttl": float(ttl_s), "result": None, "t_sent": None, "t_done": None}
        self.orders[o["id"]] = o
        self.done[o["id"]] = asyncio.Event()
        self.wake.setdefault(host, asyncio.Event()).set()
        return o

    def queued(self, host: str) -> list:
        return [o for o in self.orders.values() if o["host"] == host and o["state"] == "queued"]

    def sweep(self) -> None:
        now = time.time()
        for o in list(self.orders.values()):
            if o["state"] == "queued" and now - o["t"] > o["ttl"]:
                o["state"], o["t_done"], o["result"] = "expired", now, f"the agent on {o['host']} did not take the order in {o['ttl']:.0f} s"
                self.done[o["id"]].set()
            elif o["t_done"] and now - o["t_done"] > ORDER_KEEP_S:
                self.orders.pop(o["id"], None)
                self.done.pop(o["id"], None)
        self.relay.prune(now)

    @staticmethod
    def public_order(o: dict, with_args: bool = False) -> dict:
        out = {k: o[k] for k in ("id", "host", "op", "state", "t", "t_sent", "t_done", "result")}
        if with_args:
            out["args"] = o["args"]
        return out


async def _body(request: Request, limit: int) -> bytes:
    """The request body, read with a limit: a body larger than `limit` is refused before it is held in memory."""
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > limit:
        raise HTTPException(413, "body too large")
    chunks, n = [], 0
    async for c in request.stream():
        n += len(c)
        if n > limit:
            raise HTTPException(413, "body too large")
        chunks.append(c)
    return b"".join(chunks)


async def _json(request: Request, limit: int = MAX_BODY) -> dict:
    body = await _body(request, limit)
    try:
        v = json.loads(body or b"{}")
    except ValueError as e:
        raise HTTPException(400, f"not JSON: {e}") from e
    if not isinstance(v, dict):
        raise HTTPException(400, "a JSON object is needed")
    return v


def _host(v) -> str:
    if not isinstance(v, str) or order_rules.HOSTNAME.fullmatch(v) is None:
        raise HTTPException(400, "host: a plain name is needed")
    return v


def build_app(st: State) -> FastAPI:
    app = FastAPI(title="Nocturne tracker", docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(order_rules.OrderError)
    async def _bad_order(request, exc):         # noqa: ARG001
        return JSONResponse({"detail": f"order refused: {exc}"}, 400)

    @app.exception_handler(AliasConflict)
    async def _other_machine(request, exc):     # noqa: ARG001 - the machine names stay on the tracker host (its log)
        st.log(f"[tracker] refused: {exc}")
        return JSONResponse({"detail": "this name belongs to another machine in the registry of the tracker: join under another name (--name), "
                                       "or have the operator release it on the tracker host"}, 409)

    # ---- agents ------------------------------------------------------------------------------------------------------
    @app.get("/api/whoami")
    async def whoami(request: Request):
        out = {"observed": st.peer(request), "local": st.is_local(request), "tracker_time": time.time(), "version": TRACKER_VERSION}
        if out["local"]:
            out["bind"] = sorted(st.own_addrs)
        return out

    @app.post("/api/announce")
    async def announce(request: Request):
        b = await _json(request)
        host, observed, now = _host(b.get("host")), st.peer(request), time.time()
        addrs = b.get("addrs") if isinstance(b.get("addrs"), dict) else {}
        inv = dict(b.get("inventory") if isinstance(b.get("inventory"), dict) else {}, host=host, agent_version=b.get("agent_version"),
                   addrs=addrs, observed=observed)
        st.reg.check_machine(host, inv.get("hostname"))         # a name enrolled over ssh is that machine's: before the name gets a key
        st.need_worker(request, host, enroll=True)
        old = st.reg.hosts().get(host)
        if old is None or {k: v for k, v in old.items() if not k.startswith("_")} != inv:
            st.reg.put_host(inv, source="agent")
        first = host not in st.live
        st.live[host] = {"t_seen": now, "t_announce": now, "observed": observed, "agent_version": b.get("agent_version"), "addrs": addrs,
                         "state": b.get("state") if isinstance(b.get("state"), dict) else {}}
        if first:
            st.log(f"[tracker] {host} announced from {observed}")
        want, want_summary = st.wanted(host) if st.bench_at_join else ([], False)
        return {"ok": True, "observed": observed, "poll_s": st.poll_s, "gone_s": st.gone_s, "want": want, "want_summary": want_summary,
                "tracker_time": now}

    @app.post("/api/heartbeat")
    async def heartbeat(request: Request):
        b = await _json(request)
        host = _host(b.get("host"))
        if host not in st.live:
            return {"ok": False, "announce": True}
        st.need_worker(request, host)
        st.seen(host)
        if isinstance(b.get("state"), dict):
            st.live[host]["state"] = b["state"]
        return {"ok": True}

    @app.post("/api/orders/poll")
    async def poll(request: Request):
        """The order channel: a long poll that is also the heartbeat. Returns at once when an order waits."""
        b = await _json(request)
        host = _host(b.get("host"))
        if host not in st.live:
            return {"announce": True, "orders": []}
        st.need_worker(request, host)
        st.seen(host)
        if isinstance(b.get("state"), dict):
            st.live[host]["state"] = b["state"]
        wait = min(max(float(b.get("wait") or 0), 0.0), 60.0)
        # Only the newest poll of a host may take orders: an older one may belong to a connection that is gone (an agent
        # that restarted), and an order handed to it would be lost.
        gen = st.poll_gen[host] = st.poll_gen.get(host, 0) + 1
        # An order that was sent and that the agent does not hold was lost on the way: it is queued again. The agent
        # ignores an order id it has already taken, so an order never runs twice.
        running, now = set(b.get("running") or []), time.time()
        for o in st.orders.values():
            if o["host"] == host and o["state"] == "sent" and o["id"] not in running and now - o["t_sent"] > REDELIVER_S:
                o["state"] = "queued"
        ev = st.wake.setdefault(host, asyncio.Event())
        if not st.queued(host) and wait:
            ev.clear()
            try:
                await asyncio.wait_for(ev.wait(), wait)
            except asyncio.TimeoutError:
                pass
        if st.poll_gen.get(host) != gen:
            return {"orders": [], "superseded": True}
        st.seen(host)
        out = st.queued(host)
        for o in out:
            o["state"], o["t_sent"] = "sent", time.time()
        return {"orders": [{"id": o["id"], "op": o["op"], "args": o["args"]} for o in out]}

    @app.post("/api/orders/{oid}/result")
    async def order_result(oid: str, request: Request):
        b = await _json(request, 32 << 20)
        o = st.orders.get(oid)
        if o is None or o["state"] != "sent":
            raise HTTPException(404, "no such order waiting for a result")
        st.need_worker(request, o["host"])
        o["state"], o["result"], o["t_done"] = ("done" if b.get("ok") else "failed"), b.get("result"), time.time()
        st.seen(o["host"])
        st.done[oid].set()
        return {"ok": True}

    @app.post("/api/leave")
    async def leave(request: Request):
        """A worker gives its name back (the leave half of the join script)."""
        b = await _json(request)
        host = _host(b.get("host"))
        if host not in st.keys:
            return {"ok": True, "released": False}
        st.need_worker(request, host)
        if st.reg.machine_of(host):             # the worker gives the name back: another machine may take it
            st.reg.release(host, source="leave")
        return {"ok": True, "released": st.forget(host)}

    @app.delete("/api/hosts/{host}/key")
    async def release_name(host: str, request: Request):
        st.need_local(request)
        host = _host(host)
        if st.reg.machine_of(host):             # the name may go to another machine: its next inventory is not a conflict
            st.reg.release(host, source="tracker")
        return {"ok": True, "released": st.forget(host)}

    @app.get("/api/hosts")
    async def hosts():
        return {"hosts": st.host_list(), "poll_s": st.poll_s, "gone_s": st.gone_s, "tracker_time": time.time(), "public": st.public}

    # ---- the operator: the tracker host only -------------------------------------------------------------------------
    @app.post("/api/orders")
    async def give_order(request: Request):
        st.need_local(request)
        b = await _json(request)
        host = _host(b.get("host"))
        if host not in st.live or time.time() - st.live[host]["t_seen"] > st.gone_s:
            raise HTTPException(409, f"host {host} has no agent online")
        o = st.give(host, str(b.get("op")), b.get("args") or {}, float(b.get("ttl") or 120.0))
        return {"id": o["id"]}

    @app.get("/api/orders/{oid}")
    async def order_state(oid: str, request: Request, wait: float = 0.0):
        st.need_local(request)
        o = st.orders.get(oid)
        if o is None:
            raise HTTPException(404, "no such order")
        if o["state"] in ("queued", "sent") and wait > 0:
            st.sweep()
            hold = min(wait, 60.0)
            if o["state"] == "queued":
                hold = min(hold, max(0.0, o["t"] + o["ttl"] - time.time()) + 0.05)     # an order nobody takes ends at its ttl, not at the caller's wait
            try:
                await asyncio.wait_for(st.done[oid].wait(), hold)
            except asyncio.TimeoutError:
                pass
            st.sweep()
        return st.public_order(o)

    @app.post("/api/jobs")
    async def add_job(request: Request):
        st.need_local(request)
        b = await _json(request)
        job = order_rules.tag(b.get("job"), "job")
        if not isinstance(b.get("token"), str) or order_rules.TOKEN.fullmatch(b["token"]) is None:
            raise HTTPException(400, "token: 64 hex digits")
        if job in st.relay.jobs and not st.relay.jobs[job]["closed"]:
            raise HTTPException(409, f"job {job} is open")
        st.relay.add_job(job, b["token"], int(b["cap_bytes"]) if b.get("cap_bytes") else None)
        return {"ok": True, "cap_bytes": st.relay.jobs[job]["cap"]}

    @app.get("/api/jobs/{job}")
    async def job_stats(job: str, request: Request):
        st.need_local(request)
        s = st.relay.stats(job)
        if s is None:
            raise HTTPException(404, "no such job")
        return s

    @app.delete("/api/jobs/{job}")
    async def close_job(job: str, request: Request):
        st.need_local(request)
        if st.relay.stats(job) is None:
            raise HTTPException(404, "no such job")
        st.relay.close_job(job)
        return st.relay.stats(job)

    # ---- collected run files: an agent uploads with its job's token, the tracker host reads --------------------------
    @app.put("/api/blobs/{job}/{host}")
    async def put_blob(job: str, host: str, request: Request):
        order_rules.tag(job, "job"), _host(host)
        j = st.relay.jobs.get(job)
        if j is None or not hmac.compare_digest(str(request.headers.get("x-nocturne-token") or "").encode(), j["token"].encode()):
            raise HTTPException(403, "no such job, or the wrong token")
        if j["closed"]:
            raise HTTPException(403, "the job is closed")
        st.need_worker(request, host)
        data = await _body(request, MAX_BLOB)
        if st.relay.jobs.get(job) is not j or j["closed"]:      # closed while the upload was on its way
            raise HTTPException(403, "the job is closed")
        d = st.blob_dir / job
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{host}.tar").write_bytes(data)
        return {"ok": True, "bytes": len(data)}

    @app.get("/api/blobs/{job}/{host}")
    async def get_blob(job: str, host: str, request: Request):
        st.need_local(request)
        order_rules.tag(job, "job"), _host(host)
        p = st.blob_dir / job / f"{host}.tar"
        if not p.is_file():
            raise HTTPException(404, "nothing collected")
        return Response(p.read_bytes(), media_type="application/x-tar")

    # ---- the registry ------------------------------------------------------------------------------------------------
    @app.post("/api/registry/profile")
    async def reg_profile(request: Request):
        b = await _json(request)
        if not isinstance(b.get("profile"), dict):
            raise HTTPException(400, "profile: a dict is needed")
        if not st.is_local(request):            # the tracker host itself may import (the operator); the machine check holds for it too
            st.need_worker(request, _host(b.get("host")))
        rid = st.reg.put_profile(_host(b.get("host")), order_rules.tag(b.get("shape_key"), "shape key"), str(b.get("mode") or "default")[:64],
                                 b["profile"], source=f"agent@{st.peer(request)}")
        return {"ok": True, "id": rid}

    @app.post("/api/registry/device")
    async def reg_device(request: Request):
        b = await _json(request)
        if not isinstance(b.get("summary"), dict):
            raise HTTPException(400, "summary: a dict is needed")
        if not st.is_local(request):
            st.need_worker(request, _host(b.get("host")))
        return {"ok": True, "id": st.reg.put_device_summary(_host(b.get("host")), b["summary"], source=f"agent@{st.peer(request)}")}

    @app.post("/api/registry/link")
    async def reg_link(request: Request):
        b = await _json(request)
        if b.get("path") not in PATHS or not isinstance(b.get("link"), dict):
            raise HTTPException(400, f"path: one of {PATHS}; link: a dict")
        st.need_local(request)          # links are measured by the operator's prober
        return {"ok": True, "id": st.reg.put_link(_host(b.get("a")), _host(b.get("b")), b["link"], path=b["path"], source=f"agent@{st.peer(request)}")}

    @app.get("/api/registry/profiles")
    async def reg_profiles(hosts: str, shape_key: str, modes: str | None = None):
        return st.reg.get_profiles([h for h in hosts.split(",") if h], shape_key, modes.split(",") if modes else None)

    @app.get("/api/registry/links")
    async def reg_links(hosts: str, by_path: int = 0):
        return st.reg.get_links([h for h in hosts.split(",") if h], by_path=bool(by_path))

    @app.get("/api/registry/host/{host}")
    async def reg_host(host: str):
        s = st.reg.host_state(host)
        if s is None:
            raise HTTPException(404, "no such host")
        return s

    @app.get("/api/registry/state")
    async def reg_state(host: str | None = None):
        """Every host of the registry with the state of its records: fresh, stale with the rule, or missing."""
        from ..registry.__main__ import badge, state_rows
        return {"hosts": [dict(r, badge=badge(r)) for r in state_rows(st.reg, [_host(host)] if host else None)], "tracker_time": time.time(),
                "generation": st.reg.generation()}

    @app.get("/api/registry/history/{host}")
    async def reg_history(host: str, limit: int = 100, before: int | None = None):
        return {"host": host, "rows": st.reg.history(host, min(max(limit, 1), 500), before)}

    @app.get("/healthz")
    async def healthz():
        return PlainTextResponse("ok\n")

    from . import pages
    pages.add_routes(app, st)
    return app
