"""The HTTP client of the tracker (docs/INTERNET.md section 3), for the worker agent and for the operator. httpx only.
Outbound connections only. The tracker has no sign in: security is deferred by ADR-009."""
import json
import os
import re
import time
from pathlib import Path

import httpx

OPERATOR_KEYS = "~/.nocturne/operator_keys.json"


class TrackerError(RuntimeError):
    pass


def parse(addr: str) -> tuple:
    """HOST:PORT or http://HOST:PORT -> (host, port)."""
    a = addr.strip().rstrip("/")
    for p in ("http://", "https://"):
        if a.startswith(p):
            a = a[len(p):]
    host, _, port = a.rpartition(":")
    if not host or not port.isdigit():
        raise ValueError(f"tracker address {addr!r}: HOST:PORT is needed")
    return host.strip("[]"), int(port)


def operator_key(host: str, port: int, path: str | None = None) -> str | None:
    """The operator key this machine holds for the tracker at host:port (ADR-011), or None. The file is
    {"HOST:PORT": "64 hex digits"}, readable by its user only; a key is sent to the tracker it is written for and to
    no other. NOCTURNE_OPERATOR_KEYS names another file."""
    try:
        v = json.loads(Path(os.path.expanduser(path or os.environ.get("NOCTURNE_OPERATOR_KEYS") or OPERATOR_KEYS)).read_text())
        k = v.get(f"{host}:{int(port)}")
        return k if isinstance(k, str) and re.fullmatch(r"[0-9a-f]{64}", k) else None
    except (OSError, ValueError, AttributeError):
        return None


class Tracker:
    def __init__(self, host: str, port: int, timeout: float = 20.0, key: str | None = None):
        """`key`: the worker key of an agent; it rides on every request and binds the agent's name to it at the tracker.
        Without one, the operator key this machine holds for that tracker rides instead, when it holds one (ADR-011)."""
        self.host, self.port = host, int(port)
        self.base = f"http://{'[' + host + ']' if ':' in host else host}:{self.port}"
        op = None if key else operator_key(host, self.port)
        self.http = httpx.Client(base_url=self.base, timeout=timeout, trust_env=False,
                                 headers={"X-Nocturne-Worker": key} if key else {"X-Nocturne-Operator": op} if op else None)

    def call(self, method: str, path: str, timeout: float | None = None, **kw):
        try:
            r = self.http.request(method, path, **({"timeout": timeout} if timeout else {}), **kw)
        except httpx.HTTPError as e:
            raise TrackerError(f"the tracker at {self.base} does not answer ({type(e).__name__}: {e})") from e
        if r.status_code >= 400:
            raise TrackerError(f"{method} {path}: {r.status_code} {r.text[:300]}")
        return r.json() if r.headers.get("content-type", "").startswith("application/json") else r.content

    # ---- agent side --------------------------------------------------------------------------------------------------
    def announce(self, body: dict) -> dict:
        return self.call("POST", "/api/announce", json=body)

    def poll(self, host: str, wait_s: float, state: dict | None = None, running=()) -> dict:
        return self.call("POST", "/api/orders/poll", timeout=wait_s + 15.0,
                         json={"host": host, "wait": wait_s, "state": state or {}, "running": sorted(running)})

    def result(self, order_id: str, ok: bool, result) -> dict:
        return self.call("POST", f"/api/orders/{order_id}/result", json={"ok": ok, "result": result})

    def leave(self, host: str) -> dict:
        return self.call("POST", "/api/leave", json={"host": host})

    def put_blob(self, job: str, host: str, token: str, data: bytes) -> dict:
        return self.call("PUT", f"/api/blobs/{job}/{host}", timeout=600.0, content=data, headers={"X-Nocturne-Token": token})

    # ---- operator side (the tracker host only) -----------------------------------------------------------------------
    def hosts(self) -> dict:
        return self.call("GET", "/api/hosts")

    def whoami(self) -> dict:
        return self.call("GET", "/api/whoami")

    def order(self, host: str, op: str, args: dict, ttl_s: float = 120.0) -> str:
        return self.call("POST", "/api/orders", json={"host": host, "op": op, "args": args, "ttl": ttl_s})["id"]

    def wait(self, order_id: str, timeout_s: float = 600.0) -> dict:
        """The finished order: {"state": "done" | "failed" | "expired", "result": ...}. Raises when it does not finish in time."""
        end = time.time() + timeout_s
        while True:
            left = end - time.time()
            o = self.call("GET", f"/api/orders/{order_id}", timeout=40.0, params={"wait": max(0.0, min(25.0, left))})
            if o["state"] in ("done", "failed", "expired"):
                return o
            if left <= 0:
                raise TrackerError(f"order {o['op']} on {o['host']} did not finish in {timeout_s:.0f} s (state {o['state']})")

    def run(self, host: str, op: str, args: dict, timeout_s: float = 600.0, ttl_s: float = 120.0):
        """Give one order and wait for it. Returns its result; raises TrackerError with the agent's text when it failed."""
        o = self.wait(self.order(host, op, args, ttl_s), timeout_s)
        if o["state"] != "done":
            raise TrackerError(f"order {op} on {host}: {o['state']}: {str(o.get('result'))[:400]}")
        return o["result"]

    def release_name(self, host: str) -> dict:
        """Tracker host only: free a worker name, so that another worker key may announce under it."""
        return self.call("DELETE", f"/api/hosts/{host}/key")

    def add_job(self, job: str, token: str, cap_bytes: int | None = None) -> dict:
        return self.call("POST", "/api/jobs", json={"job": job, "token": token, "cap_bytes": cap_bytes})

    def job(self, job: str) -> dict:
        return self.call("GET", f"/api/jobs/{job}")

    def close_job(self, job: str) -> dict:
        return self.call("DELETE", f"/api/jobs/{job}")

    def get_blob(self, job: str, host: str) -> bytes:
        return self.call("GET", f"/api/blobs/{job}/{host}", timeout=600.0)

    def close(self) -> None:
        self.http.close()
