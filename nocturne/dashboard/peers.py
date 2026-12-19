"""Peers of the operator: peers.yaml, a cheap reachability probe (TCP connect to the ssh port, no login), the last join
report of each peer, and an on-demand check over ssh (torch, device, engine files against this machine)."""
import hashlib
import importlib.util
import json
import os
import shlex
import socket
import subprocess
import threading
import time
from pathlib import Path

import yaml

from .store import Store, buckets

ROOT = Path(__file__).resolve().parents[2]
PEERS_PATH = "~/.nocturne/peers.yaml"
ENGINE = ROOT / "nocturne" / "engines" / "torch_tp"
JOIN_SCRIPT = ROOT / "scripts" / "16_join_apply.py"

CHECK_CODE = ("import hashlib, json, pathlib, platform, nocturne.engines.torch_tp as m; d = pathlib.Path(m.__file__).parent; "
              "h = hashlib.sha256(); [h.update(f.name.encode() + f.read_bytes()) for f in sorted(d.glob('*.py'))]; import torch; "
              "dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else "
              "('xpu' if getattr(torch, 'xpu', None) is not None and torch.xpu.is_available() else 'cpu')); "
              "print('NOCTURNE_CHECK ' + json.dumps({'engine': h.hexdigest(), 'torch': torch.__version__, 'device': dev, "
              "'host': platform.node()}))")

_join_mod = None
_endpoints: dict[str, tuple[float, dict]] = {}


def join_module():
    """scripts/16_join_apply.py as a module (its name starts with a digit, so it is loaded by path)."""
    global _join_mod
    if _join_mod is None:
        spec = importlib.util.spec_from_file_location("nocturne_join_apply", JOIN_SCRIPT)
        _join_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_join_mod)
    return _join_mod


def load_peers(path: str = PEERS_PATH) -> dict:
    p = Path(os.path.expanduser(path))
    if not p.exists():
        return {"peers": {}, "models": {}}
    data = yaml.safe_load(p.read_text()) or {}
    data.setdefault("peers", {})
    data.setdefault("models", {})
    return data


def is_operator(peer: dict) -> bool:
    """The entry of this machine: no ssh target, and not a host behind an agent (`agent: true`)."""
    return not peer.get("ssh") and not peer.get("agent")


def ssh_endpoint(target: str) -> dict:
    """Host name and port that `ssh <target>` would connect to, from the ssh configuration. Opens no connection."""
    hit = _endpoints.get(target)
    if hit and time.time() - hit[0] < 300:
        return hit[1]
    out = {"hostname": target.rsplit("@", 1)[-1], "port": 22}
    try:
        r = subprocess.run(["ssh", "-G", target], capture_output=True, text=True, timeout=10)
        for line in r.stdout.splitlines():
            k, _, v = line.partition(" ")
            if k == "hostname":
                out["hostname"] = v.strip()
            elif k == "port":
                out["port"] = int(v)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    _endpoints[target] = (time.time(), out)
    return out


def probe_one(name: str, peer: dict, timeout: float = 2.5, agent=None) -> dict:
    """agent(name): the row of a host behind an agent, from the tracker (trackerview.TrackerView.agent_probe)."""
    now = time.time()
    if peer.get("agent"):
        return agent(name) if agent else {"ts": now, "peer": name, "ok": False, "ms": None,
                                          "detail": "behind an agent: start the dashboard with --tracker HOST:PORT"}
    if not peer.get("ssh"):
        return {"ts": now, "peer": name, "ok": True, "ms": 0.0, "detail": "this machine"}
    ep = ssh_endpoint(str(peer["ssh"]))
    err = None
    for attempt in range(2):        # one retry: a single refused connect right after start or on a Wi-Fi blip is not "down"
        t0 = time.perf_counter()
        try:
            with socket.create_connection((ep["hostname"], ep["port"]), timeout=timeout):
                ms = (time.perf_counter() - t0) * 1000.0
            return {"ts": now, "peer": name, "ok": True, "ms": ms, "detail": f"ssh port {ep['port']} at {ep['hostname']} answers"}
        except OSError as e:
            err = e
            if attempt == 0:
                time.sleep(0.6)
    return {"ts": now, "peer": name, "ok": False, "ms": None, "detail": f"{ep['hostname']}:{ep['port']}: {err.strerror or err}"}


def probe_all(peers: dict, agent=None) -> list[dict]:
    rows: list[dict] = []
    threads = [threading.Thread(target=lambda n=n, p=p: rows.append(probe_one(n, p, agent=agent))) for n, p in peers.get("peers", {}).items()]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return sorted(rows, key=lambda r: r["peer"])


class Prober(threading.Thread):
    """Probes every peer every `interval` seconds and stores the answers."""

    def __init__(self, store: Store, peers_path: str = PEERS_PATH, interval: float = 60.0, after=None, view=None):
        super().__init__(daemon=True)
        self.store, self.peers_path, self.interval = store, peers_path, interval
        self.view = view                # tracker mode (trackerview.TrackerView): the list is peers.yaml and the tracker's hosts
        self.after = after              # called with the rows of every round (the background enroll, regview.Enroller.tick)
        self.wake = threading.Event()

    def once(self) -> list[dict]:
        rows = probe_all(self.view.peers(), self.view.agent_probe) if self.view else probe_all(load_peers(self.peers_path))
        if rows:
            self.store.add_probes(rows)
        return rows

    def round(self) -> list[dict]:
        """One round of the loop: the probes, then what follows them. A probe asked on the page is `once` alone."""
        rows = self.once()
        if self.after is not None:
            self.after(rows)
        return rows

    def run(self):
        while True:
            try:
                self.round()
            except Exception as e:      # noqa: BLE001 - a broken peers file must not end the probe loop
                print(f"[dashboard] probe: {type(e).__name__}: {e}", flush=True)
            self.wake.wait(self.interval)
            self.wake.clear()


def join_reports() -> list[dict]:
    """Every report in the inbox of the join tool, newest first."""
    mod = join_module()
    out = []
    for f in sorted(mod.INBOX.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            facts, checks = mod.parse_report(f)
        except OSError:
            continue
        out.append({"file": f.name, "mtime": f.stat().st_mtime, "facts": facts,
                    "checks": [{"name": n, "status": s, "message": m} for n, s, m in checks]})
    return out


BACKEND_OF = {"mps": "metal", "metal": "metal", "cuda": "cuda", "cpu": "cpu", "xpu": "xpu"}


def owner_of(report: dict, peers: dict) -> str | None:
    """The peer a join report belongs to. The peer that holds the report's address, always. The host name decides only
    when no peer holds that address, and then only for one peer: two machines of one name (two Windows hosts named
    alike) are told apart by the device kind, and a report that fits both belongs to neither."""
    f = report.get("facts") or {}
    ip, host = str(f.get("ip") or ""), str(f.get("host") or "").lower()
    if ip:
        for name, p in peers.items():
            if ip in {str(p.get("bind"))} | {str(v) for v in (p.get("networks") or {}).values()}:
                return name
    named = [n for n, p in peers.items() if host and str(p.get("host") or "").lower() == host]
    if len(named) > 1:
        kind = BACKEND_OF.get(str(f.get("device") or "").split(":")[0].split(" ")[0].lower())
        named = [n for n in named if kind and peers[n].get("backend") == kind]
    return named[0] if len(named) == 1 else None


def report_for(name: str, peers: dict, reports: list[dict]) -> dict | None:
    """The newest report (the list is newest first) that belongs to the peer `name`."""
    return next((r for r in reports if owner_of(r, peers) == name), None)


def engine_hash_local() -> str:
    h = hashlib.sha256()
    for f in sorted(ENGINE.glob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()


def deep_check(name: str, peer: dict, timeout: float = 90.0) -> dict:
    """Log in to the peer and ask its engine python for torch, the device and a hash of the engine files."""
    py = peer.get("python") or "python3"
    cmd = f"{shlex.quote(py)} -c {shlex.quote(CHECK_CODE)}"
    argv = (["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", str(peer["ssh"]), cmd] if peer.get("ssh")
            else ["bash", "-lc", cmd])
    t0 = time.time()
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"peer": name, "ok": False, "error": f"no answer in {timeout:.0f} s", "seconds": time.time() - t0}
    for line in r.stdout.splitlines():
        if line.startswith("NOCTURNE_CHECK "):
            info = json.loads(line[len("NOCTURNE_CHECK "):])
            local = engine_hash_local()
            return {"peer": name, "ok": True, "seconds": time.time() - t0, **info, "engine_matches": info["engine"] == local,
                    "engine_local": local}
    return {"peer": name, "ok": False, "error": (r.stderr or r.stdout or f"rc {r.returncode}").strip()[-400:],
            "seconds": time.time() - t0}


def overview(store: Store, runs: list[dict], peers_path: str = PEERS_PATH, hours: float = 24.0, n: int = 96, data: dict | None = None) -> list[dict]:
    """One row per peer of peers.yaml: its entry, its last probe, its availability history, its join report, its runs.
    data: the list to show in place of peers.yaml alone (tracker mode: peers.yaml and the tracker's hosts)."""
    data = data or load_peers(peers_path)
    latest, seen, reports = store.latest(), store.seen(), join_reports()
    now = time.time()
    out = []
    for name, p in data["peers"].items():
        mine = [r for r in runs if name in (r.get("hosts") or [])]
        rep = report_for(name, data["peers"], reports)
        series = store.series(name, now - hours * 3600)
        ok = [s for s in series if s[1]]
        out.append({
            "name": name, "host": p.get("host"), "operator": is_operator(p), "agent": bool(p.get("agent")), "ssh": p.get("ssh"), "backend": p.get("backend"),
            "os": p.get("os"), "mem_gb": p.get("mem_gb"), "bind": p.get("bind"), "networks": p.get("networks") or {},
            "python": p.get("python"), "status": latest.get(name), "seen": seen.get(name),
            "uptime": (len(ok) / len(series)) if series else None, "probes": len(series),
            "strip": buckets(series, now - hours * 3600, now, n),
            "join": rep and {"file": rep["file"], "date": rep["facts"].get("date"), "facts": rep["facts"], "checks": rep["checks"]},
            "runs": {"count": len(mine), "completed": sum(1 for r in mine if r["outcome"] == "completed"),
                     "last": mine[0]["date"] if mine else None, "last_id": mine[0]["id"] if mine else None},
        })
    return out
