"""The tracker for the page (docs/DASHBOARD.md section 13, ADR-011): the hosts the tracker knows beside those of
peers.yaml, the tracker's registry as the one registry of the page, and what a plan, a run, a join and a benchmark of
the page need so they go through the tracker. This module reads: /api/hosts, /api/whoami and the registry. An order is
given by `python -m nocturne.registry` and by the operator of a run, in the engine Python. No engine import.
The page never shows the address the tracker saw a host at: a home is named by the hosts that share it.
The tracker has no sign in: security is deferred by ADR-009."""
import os
import socket
import threading
import time

from ..net import code_hashes
from ..net.client import Tracker, operator_key
from ..placement import paths as plan_paths
from ..registry import compute_hash, freshness, mirror
from ..registry.store import Registry
from .peers import is_operator, load_peers

SNAP_S = 2.0                # the tracker is asked for its hosts at most this often
OS_OF = {"Darwin": "macos", "Linux": "linux"}
PARTS = ("engine", "net", "compute")


def entry_of(name: str, th: dict, entry: dict | None = None) -> dict:
    """The peers entry of a host the tracker knows, as nocturne.net.netrun.merged_peers builds it for a run."""
    inv, lan = th.get("inventory") or {}, (th.get("addrs") or {}).get("lan") or []
    e = dict(entry or {})
    e.setdefault("agent", True)
    e.setdefault("host", inv.get("hostname") or name)
    e.setdefault("bind", lan[0] if lan else "127.0.0.1")
    e.setdefault("backend", inv.get("backend") or "cpu")
    e.setdefault("os", OS_OF.get(inv.get("os"), "linux"))
    e.setdefault("python", "python3")
    mem = inv.get("gpu_gb") if e["backend"] == "cuda" else inv.get("ram_gb")
    if mem:
        e.setdefault("mem_gb", mem)
    e.pop("ssh", None)
    return e


def merged(peers: dict, tracker_hosts: list) -> dict:
    """peers.yaml and every host of the tracker in one list. A host of peers.yaml stays as it is written, unless its
    entry says `agent: true`; a host known only to the tracker gets an entry from what its agent announced."""
    out = dict(peers, peers=dict(peers.get("peers") or {}))
    for th in tracker_hosts:
        entry = out["peers"].get(th["host"])
        if entry is None or entry.get("agent"):
            out["peers"][th["host"]] = entry_of(th["host"], th, entry)
    return out


def reach_of(p: dict) -> str:
    return "agent" if p.get("agent") else "ssh on the LAN" if p.get("ssh") else "this machine"


def code_state(mine: dict, theirs: dict | None) -> dict:
    """The three code hashes a host announced against the operator's: {"engine": True | False | None, ..., "text"}."""
    if not isinstance(theirs, dict) or not any(theirs.get(k) for k in PARTS):
        return dict({k: None for k in PARTS}, text="not announced")
    out = {k: (None if not theirs.get(k) else theirs[k] == mine.get(k)) for k in PARTS}
    off, unknown = [k for k in PARTS if out[k] is False], [k for k in PARTS if out[k] is None]
    out["text"] = ("differs: " + ", ".join(off) if off else "equal") + (f" ({', '.join(unknown)} not announced)" if unknown else "")
    return out


def home_labels(home: dict, operator: str | None) -> dict:
    """{host: {"label", "with": the other hosts of that home, "known"}} from {host: home key}. No address in it."""
    by: dict = {}
    for h, k in home.items():
        by.setdefault(k, []).append(h)
    out, n = {}, 0
    for k, names in by.items():
        if k is None:
            label = "not known"
        elif operator in names:
            label = "the operator's home"
        elif k == "tracker-lan":
            label = "the tracker's home"
        else:
            n += 1
            label = f"another home ({n})"
        for h in names:
            out[h] = {"label": label, "with": [] if k is None else [x for x in names if x != h], "known": k is not None}
    return out


def pair_rows(names: list, by_path: dict, lan_ok, now: float) -> list:
    """One row per pair of hosts that has a link record: the path a run takes now, its numbers both ways, its age, and
    the other paths that were measured. When the two directions were read from different paths, `path` is "mixed" and
    `paths`, `ages` and the two rates say each direction by itself (as placement/paths.pair_table)."""
    picked = plan_paths.pick_links(by_path, plan_paths.LADDER, lan_ok)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out, back = picked.get(f"{a} -> {b}"), picked.get(f"{b} -> {a}")
            seen = sorted({p for k in (f"{a} -> {b}", f"{b} -> {a}") for p, rec in (by_path.get(k) or {}).items()}, key=plan_paths.LADDER.index)
            if not seen:
                continue
            failed = sorted({p for k in (f"{a} -> {b}", f"{b} -> {a}") for p, rec in (by_path.get(k) or {}).items() if rec.get("failed")}, key=plan_paths.LADDER.index)
            rec = out or back
            age = lambda r: None if not r or freshness.measured_at(r) is None else max(0.0, now - freshness.measured_at(r))      # noqa: E731
            each = [out.get("path") if out else None, back.get("path") if back else None]
            mixed = out is not None and back is not None and each[0] != each[1]
            ages = [x for x in (age(out), age(back)) if x is not None]
            stale = [w for r in (out, back) if r for w in freshness.link_stale(r, now)]
            rows.append({"a": a, "b": b, "path": "mixed" if mixed else (rec.get("path") if rec else None), "paths": each, "rtt_ms": rec.get("rtt_ms") if rec else None,
                         "out_mb_per_s": (out or {}).get("mb_per_s"), "back_mb_per_s": (back or {}).get("mb_per_s"),
                         "age_s": max(ages) if ages else None, "ages": [age(out), age(back)], "stale": list(dict.fromkeys(stale)),
                         "measured": seen, "failed": failed, "one_home": bool(lan_ok(a, b))})
    return rows


def local_address(addr: tuple) -> str | None:
    """The address of this machine on the route to the tracker. Opens no connection (a UDP socket is only bound)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((addr[0], int(addr[1])))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


class TrackerView:
    def __init__(self, addr: tuple, peers_path: str, registry: str | None = None, client=None, own_code: dict | None = None):
        self.addr, self.peers_path = (addr[0], int(addr[1])), peers_path
        self.text = f"{addr[0]}:{int(addr[1])}"
        self.has_key = operator_key(*self.addr) is not None
        self._tr, self._snap, self._lock = client, None, threading.Lock()
        path = os.path.expanduser(registry or mirror.copy_path(self.addr))
        # a file that already holds a registry of its own is the tracker's file itself (the page runs on the tracker host)
        if os.path.exists(path) and not mirror.is_copy(path) and not mirror.tracker_is_here(self.addr[0]):
            raise RuntimeError(f"{path} holds a registry of its own, and the tracker {self.text} is on another machine: the page reads the tracker's "
                               f"registry through a copy, and this file is not one. Give another file with --registry, or none")
        self.reg = Registry(path) if os.path.exists(path) and not mirror.is_copy(path) else mirror.Mirror(path, self.addr, client=client, gap_s=5.0)
        self.registry = self.reg.path
        self.own_code = own_code or dict(code_hashes(), compute=compute_hash())

    def client(self):
        if self._tr is None:
            self._tr = Tracker(*self.addr, timeout=8.0)
        return self._tr

    # ---- the tracker's hosts -----------------------------------------------------------------------------------------
    def snapshot(self, force: bool = False) -> dict:
        """{"ok", "error", "hosts", "who", "public", "gone_s", "at"}. A tracker that does not answer keeps the last
        list, marked with the error and its age."""
        with self._lock:
            now = time.time()
            if not force and self._snap and now - self._snap["asked"] < SNAP_S:
                return self._snap
            try:
                tr = self.client()
                d, who = tr.call("GET", "/api/hosts"), tr.call("GET", "/api/whoami")
                self._snap = {"ok": True, "error": None, "hosts": d["hosts"], "who": who, "public": d.get("public"), "gone_s": d.get("gone_s"),
                              "at": now, "asked": now}
            except Exception as e:      # noqa: BLE001 - a tracker that is off is a state of the page, not an error of it
                last = self._snap or {"hosts": [], "who": None, "public": None, "gone_s": None, "at": None}
                self._snap = dict(last, ok=False, error=f"{type(e).__name__}: {str(e)[-200:]}", asked=now)
            return self._snap

    def can_order(self) -> bool:
        """May this page give orders through the tracker: the tracker counts this machine as its operator (it is the
        tracker host, or it holds the operator key, ADR-011)."""
        s = self.snapshot()
        return bool(s["ok"] and (s.get("who") or {}).get("local"))      # a tracker that does not answer takes no order

    def status(self) -> dict:
        s = self.snapshot()
        return {"tracker": self.text, "ok": s["ok"], "error": s["error"], "age_s": None if s["at"] is None else time.time() - s["at"],
                "read_only": not self.can_order(), "has_key": self.has_key, "registry": self.registry,
                "why_read_only": None if self.can_order() else ("the tracker does not answer" if not s["ok"] else
                                                               "this machine holds no operator key for this tracker (~/.nocturne/operator_keys.json)"
                                                               if not self.has_key else "the tracker did not accept the operator key of this machine")}

    def peers(self) -> dict:
        out = merged(load_peers(self.peers_path), self.snapshot()["hosts"])
        ask = getattr(self.reg, "ask", None)
        if ask is not None and not set(out["peers"]) <= ask:      # a host new to the list: its rows at the tracker are read now
            ask.update(out["peers"])
            self.reg.pull(force=True)
        return out

    def agent_probe(self, name: str) -> dict:
        """The reachability row of a host behind an agent: the state the tracker gives it."""
        s = self.snapshot()
        th = next((h for h in s["hosts"] if h["host"] == name), None)
        if not s["ok"]:
            return {"ts": time.time(), "peer": name, "ok": False, "ms": None, "detail": "the tracker does not answer"}
        if th is None:
            return {"ts": time.time(), "peer": name, "ok": False, "ms": None, "detail": "no agent of that name has announced to the tracker"}
        silent = th.get("silent_s")
        return {"ts": time.time(), "peer": name, "ok": th["state"] == "online", "ms": None,
                "detail": f"agent {th['state']}" + (f", last sign {silent:.0f} s ago" if silent is not None else ", no sign since the tracker started")}

    # ---- the registry ------------------------------------------------------------------------------------------------
    def refresh(self) -> dict:
        """Read what is new in the tracker's registry now (before a plan, a run, a join)."""
        return self.reg.pull(force=True) if isinstance(self.reg, mirror.Mirror) else {"rows": 0, "error": None}

    def upload_own(self, local_path: str | None = None, log=lambda *x: None, hosts=None) -> dict:
        """The records of the operator's own hosts (this machine and its ssh hosts) from the local registry to the
        tracker, so that the tracker's registry is the one source. hosts: only these of them (the hosts of a plan); None: all.
        Nothing without the right to give orders."""
        from ..registry.store import DEFAULT_PATH
        local = os.path.expanduser(local_path or DEFAULT_PATH)
        if not isinstance(self.reg, mirror.Mirror) or not self.can_order() or not os.path.exists(local) or os.path.samefile(local, self.reg.path):
            return {"hosts": {}, "not_sent": []}
        own = [n for n, p in load_peers(self.peers_path)["peers"].items() if not p.get("agent") and (hosts is None or n in hosts)]
        return mirror.upload(Registry(local), self.reg, own, log)

    # ---- what the Workers page adds per host -------------------------------------------------------------------------
    def homes(self, data: dict) -> dict:
        s = self.snapshot()
        known = data["peers"]
        inventory = {h["host"]: {"observed": h.get("observed")} for h in s["hosts"]}
        mine = local_address(self.addr)
        own = [a for a in [mine] + [p.get("bind") for p in known.values() if is_operator(p) and p.get("bind")] if a and mirror.is_own_address(a)]
        return plan_paths.homes(list(known), known, inventory, s.get("who"), own) if s.get("who") else {h: None for h in known}

    def rows(self, data: dict, now: float | None = None) -> dict:
        """{"hosts": {name: what the tracker and its registry say}, "pairs": [...]} for the hosts of the merged list."""
        now, s = now or time.time(), self.snapshot()
        known = data["peers"]
        by_name = {h["host"]: h for h in s["hosts"]}
        operator = next((n for n, p in known.items() if is_operator(p)), None)
        home = self.homes(data)
        labels = home_labels(home, operator)
        out = {}
        for name, p in known.items():
            th, probe = by_name.get(name), None
            try:
                probe = self.reg.probe(name)
            except Exception:      # noqa: BLE001 - a registry that cannot be read leaves the memory out
                pass
            inv = (th or {}).get("inventory") or {}
            ram = (probe or {}).get("ram") or {}
            out[name] = {
                "reach": reach_of(p), "on_tracker": th is not None, "state": th["state"] if th else None,
                "silent_s": th.get("silent_s") if th else None, "last_seen": th.get("last_seen") if th else None,
                "home": labels.get(name), "code": code_state(self.own_code, inv.get("code")) if th else (
                    dict({k: True for k in PARTS}, text="this machine") if is_operator(p) else None),
                "power": ((probe or {}).get("state") or {}).get("power") or inv.get("power"),
                "memory": None if ram.get("available_bytes") is None else {"available_bytes": ram.get("available_bytes"), "total_bytes": ram.get("total_bytes"),
                                                                             "age_s": now - probe["_t"]},
                "inventory": {k: inv.get(k) for k in ("os", "os_release", "chip", "gpu", "ram_gb", "gpu_gb", "torch", "device", "hardware", "wsl") if inv.get(k) is not None},
                "address": local_address(self.addr) if is_operator(p) else None}
        ok = lambda a, b: a != b and home.get(a) is not None and home.get(a) == home.get(b)  # noqa: E731
        try:
            pairs = pair_rows(sorted(known), self.reg.get_links(sorted(known), by_path=True), ok, now)
        except Exception:      # noqa: BLE001
            pairs = []
        return {"hosts": out, "pairs": pairs}

    # ---- the join line -----------------------------------------------------------------------------------------------
    def join(self) -> dict:
        s = self.snapshot()
        at = s.get("public") or self.text
        return {"line": f"curl -fsSL http://{at}/join | bash", "leave": f"curl -fsSL http://{at}/join | bash -s -- --leave",
                "address": "the public address the tracker was started with" if s.get("public") else "the address this page reaches the tracker at",
                "hosts": [{"host": h["host"], "state": h["state"], "silent_s": h.get("silent_s"),
                           "machine": ", ".join(str(x) for x in ((h.get("inventory") or {}).get("os"), (h.get("inventory") or {}).get("backend")) if x)}
                          for h in s["hosts"]], "ok": s["ok"], "error": s["error"]}

    def args(self) -> list:
        """What a plan, a run, a join or a benchmark of the page adds to go through the tracker."""
        return ["--tracker", self.text, "--registry", self.registry]
