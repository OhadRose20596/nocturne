"""The worker agent: announce, poll the tracker for orders, run them, post the results (docs/INTERNET.md section 4).
It makes outbound connections only and opens no port of its own; a rank it starts listens on the addresses its order
names, behind the job token (security is deferred by ADR-009). It runs only the orders of nocturne/net/orders.py, each
checked again here, with the engine Python of this host. No order carries a shell command or a path."""
import io
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

from ..net import orders
from ..net.client import Tracker, TrackerError, parse
from ..net.ladder import address_kind
from ..net.portmap import PortMapper
from . import AGENT_VERSION

ROOT = Path(os.path.expanduser("~/.nocturne"))
BACKOFF_MAX_S = 60.0
START_WAIT_S = 60.0
PORT_RANGE = (50070, 50078)
MAP_GRACE_S = 1800.0
CLOSED_S = 600.0
NAME_OK = re.compile(r"[^A-Za-z0-9._-]")


TUNNELS = ("lo", "utun", "tun", "tap", "awdl", "llw", "gif", "stf", "ipsec", "ppp", "docker", "br-", "veth", "bridge", "anpi", "ap")


def own_addresses(tracker: tuple) -> list:
    """The addresses of this host other hosts of its LAN can reach. With psutil: the IPv4 addresses of its interfaces
    that are up and are not a loopback or a tunnel (a VPN tunnel is not a LAN). Without it: the address it uses toward
    the tracker, and toward the internet. No packet is sent (a UDP connect only picks the route)."""
    out = []
    try:
        import psutil
        up = {n for n, s in psutil.net_if_stats().items() if s.isup}
        for name, addrs in sorted(psutil.net_if_addrs().items()):
            if name in up and not name.lower().startswith(TUNNELS):
                out += [a.address for a in addrs if a.family == socket.AF_INET and address_kind(a.address) in ("private", "cgnat", "public")]
        if out:
            return out[:4]
    except Exception:      # noqa: BLE001 - psutil is not there, or the OS refuses: the routes below still answer
        pass
    for target in ((tracker[0], tracker[1]), ("192.0.2.1", 9)):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(target)
            a = s.getsockname()[0]
            if address_kind(a) in ("private", "cgnat", "public") and a not in out:
                out.append(a)
        except OSError:
            pass
        finally:
            s.close()
    return out


def read_config(path: Path) -> dict:
    try:
        v = json.loads(path.read_text())
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def write_config(path: Path, **changes) -> dict:
    """Change keys of the agent's config and keep every other one. The file is replaced in one step."""
    cfg = dict(read_config(path), **changes)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return cfg


def config_tracker(path: Path) -> tuple | None:
    """The tracker address of the config, (host, port), or None when it names none or the text is not HOST:PORT."""
    t = read_config(path).get("tracker")
    try:
        return parse(t) if isinstance(t, str) else None
    except ValueError:
        return None


def marked(text: str, mark: str):
    for line in reversed(text.splitlines()):
        if line.startswith(mark):
            return json.loads(line[len(mark):])
    return None


def tail(path: Path, n: int) -> list:
    try:
        return path.read_text(errors="replace").splitlines()[-n:] if n else []
    except OSError:
        return []


def worker_key(folder: Path, name: str | None = None) -> str:
    """The key that binds this worker's name at the tracker: made once, kept in a file only its user can read."""
    f = Path(folder) / "worker.json"
    try:
        v = json.loads(f.read_text())
        if isinstance(v.get("key"), str) and re.fullmatch(r"[0-9a-f]{64}", v["key"]):
            if name and v.get("name") != name:
                _write_private(f, json.dumps(dict(v, name=name)))
            return v["key"]
    except (OSError, ValueError, AttributeError):
        pass
    key = secrets.token_hex(32)
    _write_private(f, json.dumps({"key": key, "name": name}))
    return key


def _write_private(f: Path, text: str) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(f, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "w") as out:
        out.write(text)


class Agent:
    def __init__(self, tracker: tuple, name: str | None = None, engine_python: str | None = None, root: Path = ROOT, log=print,
                 mapper: PortMapper | None = None, src: str | None = None, map_ports: bool = True):
        self.root, self.dir = Path(root), Path(root) / "agent"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = read_config(self.dir / "config.json")
        self.tracker_addr = tracker
        self.name = NAME_OK.sub("-", name or self.cfg.get("name") or socket.gethostname().split(".")[0])[:64]
        self.tracker = Tracker(*tracker, key=worker_key(self.dir, self.name))
        self.python = engine_python or self.cfg.get("engine_python") or sys.executable
        self.src = src or str(Path(__file__).resolve().parents[2])         # the folder that holds the nocturne package
        self.log = log
        self.lan = own_addresses(tracker)
        self.observed: str | None = None
        self.mapper = mapper or PortMapper(str(self.dir / "mappings.json"), manual=self.cfg.get("mapped"), lan=(self.lan or [None])[0], log=log,
                                           ports=self.port_range())
        self.closed: dict[str, float] = {}          # job -> when its mappings were removed here: a late mapping order of it is refused
        self.map_ports = bool(map_ports and self.cfg.get("map_ports", True))     # --no-map: this host never asks its router for a mapping
        self.ranks: dict[str, dict] = {}            # tag -> {name: {"proc", "log", "net"}}
        self.bench: subprocess.Popen | None = None
        self.busy: str | None = None
        self.inventory: dict = {}
        self.poll_s = 25.0
        self.stopping = threading.Event()
        self.lock = threading.Lock()
        self.running: set = set()           # ids of the orders in flight here; the tracker sends again what is not among them
        self.taken: set = set()             # every id ever taken: an order never runs twice
        self.held: tuple | None = None      # a tracker the config names that the agent has not moved to yet

    # ---- helpers -----------------------------------------------------------------------------------------------------
    def env(self) -> dict:
        e = dict(os.environ)
        e["PYTHONPATH"] = self.src + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
        return e

    def engine(self, module: str, args: list, timeout: float = 600.0, hold: bool = False) -> subprocess.CompletedProcess:
        """Run one module of the package under the engine Python. `hold`: keep the process so a starting run can end it."""
        p = subprocess.Popen([self.python, "-u", "-m", module, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=self.env(),
                             start_new_session=True)
        if hold:
            self.bench = p
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            out, err = p.communicate()
            err += f"\n(ended after {timeout:.0f} s)"
        finally:
            if hold:
                self.bench = None
        return subprocess.CompletedProcess(p.args, p.returncode, out, err)

    def run_dir(self, tag: str) -> Path:
        return self.root / "runs" / tag

    def alive(self, tag: str | None = None) -> dict:
        return {t: sorted(n for n, r in rs.items() if r["proc"].poll() is None) for t, rs in self.ranks.items() if tag in (None, t)}

    def state(self) -> dict:
        return {"runs": {t: v for t, v in self.alive().items() if v}, "mapped": self.mapper.info()["mapped"], "busy": self.busy}

    def listen_ok(self, addrs: list) -> None:
        """A rank may listen on loopback and on this host's own addresses, nothing else."""
        own = set(self.lan)
        for a in addrs:
            if address_kind(a) != "loopback" and a not in own:
                raise orders.OrderError(f"listen address {a} is not an address of this host ({sorted(own)})")

    # ---- orders ------------------------------------------------------------------------------------------------------
    def execute(self, op: str, args: dict):
        a = orders.check(op, args)
        return getattr(self, "do_" + op)(a)

    def retarget(self) -> bool:
        """Follow the tracker address of the config (--retarget writes it; docs/INTERNET.md section 4). Not while a rank
        runs here or an order is in flight: their job belongs to the tracker that gave it. The name is not given back
        at the old tracker, and the slice cache is not touched."""
        new = config_tracker(self.dir / "config.json")
        if new is None or new == self.tracker_addr:
            self.held = None
            return False
        why = ("a rank of a run is alive here" if any(self.alive().values()) else "an order is in flight" if self.running
               else f"{self.busy} runs" if self.busy else None)
        if why:
            if self.held != new:
                self.log(f"[agent] the config names the tracker {new[0]}:{new[1]}; the move waits: {why}")
            self.held = new
            return False
        with self.lock:
            gone = self.mapper.remove_all()
        if gone:
            self.log(f"[agent] removed the port mappings of {gone} before the move")
        old = self.tracker
        self.tracker_addr, self.tracker = new, Tracker(*new, key=worker_key(self.dir, self.name))
        self.lan = own_addresses(new) or self.lan
        self.observed, self.held = None, None
        self.log(f"[agent] the tracker is now {self.tracker.base} (it was {old.base}); announcing there")
        old.close()
        return True

    def do_fixed_test(self, a: dict) -> dict:
        """The compute benchmark of every asked shape and, when asked, the device summary, posted to the registry one
        by one (docs/PLANNER.md section 13). Not while a rank runs here."""
        device = a.get("device") or self.inventory.get("device") or "cpu"
        done, t0, summary = [], time.time(), None
        self.busy = "fixed_test"
        try:
            for item in a["items"]:
                if any(self.alive().values()):
                    done.append({"shape_key": item["shape_key"], "mode": item["mode"], "ok": False, "why": "a run is active on this host"})
                    continue
                t1 = time.time()
                r = self.engine("nocturne.engines.torch_tp.profile", ["bench", "--shape", json.dumps(item["shape"]), "--device", device]
                                + ([] if a["contend"] else ["--no-contend"]), timeout=900.0, hold=True)
                prof = marked(r.stdout, "PROFILE_JSON ")
                if prof is None:
                    done.append({"shape_key": item["shape_key"], "mode": item["mode"], "ok": False, "why": (r.stderr or r.stdout)[-300:]})
                    continue
                self.tracker.call("POST", "/api/registry/profile", json={"host": self.name, "shape_key": item["shape_key"], "mode": item["mode"],
                                                                        "profile": prof})
                done.append({"shape_key": item["shape_key"], "mode": item["mode"], "ok": True, "s": time.time() - t1})
            if a.get("summary") and not any(self.alive().values()):
                t1 = time.time()
                r = self.engine("nocturne.engines.torch_tp.profile", ["summary", "--device", device], timeout=900.0, hold=True)
                got = marked(r.stdout, "SUMMARY_JSON ")
                if got is None:
                    summary = {"ok": False, "why": (r.stderr or r.stdout)[-300:]}
                else:
                    self.tracker.call("POST", "/api/registry/device", json={"host": self.name, "summary": got})
                    summary = {"ok": True, "s": time.time() - t1}
        finally:
            self.busy = None
        return {"device": device, "items": done, "summary": summary, "s": time.time() - t0}

    def _net_file(self, net: dict, name: str) -> Path:
        d = self.root / "net"
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o700)
        p = d / f"{name}.json"
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(net, f)
        return p

    def do_probe_link(self, a: dict) -> dict:
        self.listen_ok(a["listen"])
        f = self._net_file(dict(a["net"], tracker=list(self.tracker_addr)), f"probe_{a['link']}")       # the agent's own tracker, always
        try:
            r = self.engine("nocturne.net.linkprobe", ["--net", str(f), "--link", a["link"], "--mib", str(a["mib"]), "--listen", ",".join(a["listen"])]
                            + (["--dial"] if a["dial"] else []), timeout=300.0)
        finally:
            f.unlink(missing_ok=True)
        res = marked(r.stdout, "LINK_JSON ")
        if res is None:
            raise RuntimeError(f"the link probe gave no result: {(r.stderr or r.stdout)[-300:]}")
        return res

    def do_preflight(self, a: dict) -> dict:
        r = self.engine("nocturne.net.hostside", ["preflight"] + (["--timeline"] if a["timeline"] else []) + (["--cuda"] if a["cuda"] else []), 180.0)
        res = marked(r.stdout, "HOSTSIDE_JSON ")
        if res is None:
            raise RuntimeError(f"the preflight gave no result: {(r.stderr or r.stdout)[-300:]}")
        return res

    def do_host_probe(self, a: dict) -> dict:
        args = ["--light"] if a["light"] else (["--device", a["device"]] + (["--shape", json.dumps(a["shape"])] if a.get("shape") else [])
                                               + (["--threads", str(a["threads"])] if a.get("threads") else []))
        r = self.engine("nocturne.engines.torch_tp.hostprobe", args, 300.0)
        res = marked(r.stdout, "HOSTPROBE_JSON ")
        if res is None:
            raise RuntimeError(f"the host probe gave no result: {(r.stderr or r.stdout)[-300:]}")
        return res

    def do_map_ports(self, a: dict) -> dict:
        if not self.map_ports:
            man = self.mapper.manual
            return dict(self.mapper.info(), why="port mapping is off on this host", asked=False,
                        ports={str(p): {"port": p, "public": man.get(p), "backend": "manual" if p in man else None,
                                        "why": None if p in man else "no mapping: port mapping is off on this host (--no-map)"} for p in a["ports"]})
        lo, hi = self.port_range()
        other = [p for p in a["ports"] if not lo <= int(p) <= hi]
        if other:               # run ports only: the router is never asked for another port of this host
            raise RuntimeError(f"map_ports: {other} are not run ports of this host ({lo} to {hi}); nothing was mapped")
        with self.lock:         # the same lock as stop(): an order that waited here while the agent stopped maps nothing
            if self.stopping.is_set():
                raise RuntimeError("map_ports: the agent is stopping; nothing was mapped")
            ago = time.time() - self.closed.get(a["job"], -CLOSED_S)
            if ago < CLOSED_S:
                raise RuntimeError(f"map_ports: the mappings of {a['job']} were removed here {ago:.0f} s ago, so this order came late; nothing was mapped")
            old = self.ranks.get(a["job"]) or {}
            if old and all(r["proc"].poll() is not None for r in old.values()):
                self.ranks.pop(a["job"])            # a run of the same name ended here before: its ranks do not end this one's mappings
            self.mapper.observed = self.observed
            got = [self.mapper.add(p, a["job"]) for p in a["ports"]]
            return dict(self.mapper.info(), ports={str(g["port"]): g for g in got}, router=self.mapper.router_list(a["ports"]))

    def port_range(self) -> tuple:
        lo, hi = self.cfg.get("port_range") or PORT_RANGE
        return int(lo), int(hi)

    def sweep_mappings(self) -> list:
        """A mapping lives only as long as its run on this host. It is removed when every rank of its job here has ended,
        or when no rank of its job started within MAP_GRACE_S (the operator stopped before the ranks, or died)."""
        gone = []
        with self.lock:
            for port, m in list(self.mapper.active.items()):
                rs = self.ranks.get(m["job"]) or {}
                if rs:
                    over, why = all(r["proc"].poll() is not None for r in rs.values()), "every rank of its run here has ended"
                else:
                    over, why = self.mapper.clock() - m["t"] > MAP_GRACE_S, f"no rank of its run started within {MAP_GRACE_S:.0f} s"
                if over:
                    ok = self.mapper.remove(port)
                    gone += [port] if ok else []
                    self.log(f"[map] port {port} of {m['job']}: {why}; the mapping is " + ("removed" if ok else "NOT removed, and is tried again"))
        return gone

    def do_list_ports(self, a: dict) -> dict:      # reads the router's table, changes nothing
        if not self.map_ports:
            return {"backend": None, "list": None, "status": "unavailable", "ours": None, "held": [], "unresolved": [], "ports": {}, "asked": False,
                    "why": "port mapping is off on this host (--no-map): the router is not asked"}
        lo, hi = self.port_range()
        with self.lock:
            return self.mapper.router_list([int(p) for p in a.get("ports") or [] if lo <= int(p) <= hi])

    def _close_job(self, job: str) -> None:
        now = time.time()
        self.closed = {j: t for j, t in self.closed.items() if now - t < CLOSED_S}
        self.closed[job] = now

    def do_unmap_ports(self, a: dict) -> dict:
        """Remove the mappings of one job. A port that is mapped for another job is not touched."""
        with self.lock:
            job = a.get("job")
            removed = [p for p in a["ports"] if self.mapper.remove(p, job)]
            if job:
                self._close_job(job)
            return {"removed": removed, "outstanding": self.mapper.outstanding(job) if job else self.mapper.outstanding()}

    def do_start_rank(self, a: dict) -> dict:
        self.listen_ok(a["listen"])
        if self.bench is not None:              # a run comes first: the benchmark is ended and asked for again later
            self.log("[agent] a run starts: ending the benchmark in flight")
            try:
                os.killpg(self.bench.pid, signal.SIGTERM)
            except OSError:
                pass
        lo, hi = self.port_range()
        if not lo <= int(a["port"]) <= hi or int(((a.get("net") or {}).get("me") or {}).get("port", -1)) != int(a["port"]):
            raise RuntimeError(f"start_rank: port {a['port']} is not a run port of this host ({lo} to {hi}), or is not the port the rank's "
                               f"own candidate names; no rank was started")
        d = self.run_dir(a["tag"])
        d.mkdir(parents=True, exist_ok=True)
        net = dict(a["net"], tracker=list(self.tracker_addr))       # the agent's own tracker, whatever the order names
        f = self._net_file(net, f"{a['tag']}.{net['gid']}")
        argv = [self.python, "-u", "-m", "nocturne.engines.torch_tp", "rank", "--listen", ",".join(a["listen"]), "--port", str(a["port"]),
                "--device", a["device"], "--name", a["name"], "--tag", a["tag"], "--run-dir", str(d), "--net", str(f)]
        argv += ["--cache-dir", str(self.root / "cache_cold" / a["cold"]) if a.get("cold") else str(self.root / "cache")]
        logp = d / f"rank_{a['name'].replace('/', '_')}.log"
        with self.lock:         # the same lock as stop(): a rank is on the list before stop() reads it, or it is not started
            if self.stopping.is_set():
                f.unlink(missing_ok=True)
                raise RuntimeError("start_rank: the agent is stopping; no rank was started")
            out = open(logp, "ab")
            p = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT, env=self.env(), start_new_session=True)
            out.close()
            self.ranks.setdefault(a["tag"], {})[a["name"]] = {"proc": p, "log": logp, "net": f}
        t0 = time.time()
        while time.time() - t0 < START_WAIT_S:
            if p.poll() is not None:
                raise RuntimeError(f"rank {a['name']} exited rc={p.returncode} at start: {' | '.join(tail(logp, 6))}")
            if "listening on" in "\n".join(tail(logp, 20)):
                break
            time.sleep(0.2)
        self.log(f"[agent] started rank {a['name']} of run {a['tag']} (pid {p.pid})")
        return {"pid": p.pid, "log": tail(logp, 5)}

    def do_status(self, a: dict) -> dict:
        rs = self.ranks.get(a["tag"]) or {}
        return {"ranks": {n: {"pid": r["proc"].pid, "alive": r["proc"].poll() is None, "rc": r["proc"].poll(), "tail": tail(r["log"], a["tail"])}
                          for n, r in rs.items()}}

    def _end_run(self, tag: str, wait_s: float = 5.0) -> list:
        rs = self.ranks.get(tag) or {}
        for sig in (signal.SIGTERM, signal.SIGKILL):
            live = [r for r in rs.values() if r["proc"].poll() is None]
            for r in live:
                try:
                    os.killpg(r["proc"].pid, sig)
                except OSError:
                    pass
            t0 = time.time()
            while time.time() - t0 < wait_s and any(r["proc"].poll() is None for r in live):
                time.sleep(0.1)
        for r in rs.values():
            r["net"].unlink(missing_ok=True)
        return sorted(rs)

    def do_stop_run(self, a: dict) -> dict:
        ended = self._end_run(a["tag"])
        with self.lock:
            unmapped = self.mapper.remove_job(a["tag"])
            self._close_job(a["tag"])
            return {"ended": ended, "unmapped": unmapped, "outstanding": self.mapper.outstanding(a["tag"])}

    def do_collect(self, a: dict) -> dict:
        """The plain files of the run folder as one tar, sent to the tracker with the job token."""
        d = self.run_dir(a["tag"])
        buf = io.BytesIO()
        names = []
        with tarfile.open(fileobj=buf, mode="w") as tf:
            for p in sorted(d.iterdir()) if d.is_dir() else []:
                if p.is_file() and not p.is_symlink() and not p.name.startswith("."):
                    tf.add(p, arcname=p.name)
                    names.append(p.name)
        r = self.tracker.put_blob(a["tag"], self.name, a["token"], buf.getvalue())
        return {"files": names, "bytes": r.get("bytes")}

    def do_remove_cache(self, a: dict) -> dict:
        d = self.root / "cache_cold" / a["cold"]
        if not d.is_dir():
            return {"bytes": None, "removed": not d.exists()}
        size = sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
        shutil.rmtree(d)
        return {"bytes": size, "removed": not d.exists()}

    # ---- the loop ----------------------------------------------------------------------------------------------------
    def read_inventory(self) -> dict:
        r = self.engine("nocturne.net.hostside", ["inventory"], 120.0)
        inv = marked(r.stdout, "HOSTSIDE_JSON ")
        if inv is None:
            self.log(f"[agent] no inventory from the engine Python {self.python}: {(r.stderr or r.stdout)[-300:]}")
            inv = {"error": "the engine Python did not answer"}
        inv["engine_python"] = self.python
        try:                # the code this host runs, by hash: the operator refuses a host whose code differs before it maps a port
            from ..net import code_hashes
            from ..registry import compute_hash
            inv["code"] = dict(code_hashes(Path(self.src) / "nocturne"), compute=compute_hash(Path(self.src) / "nocturne" / "engines" / "torch_tp"))
        except OSError as e:
            inv["code"] = {"error": str(e)}
        return inv

    def announce(self) -> dict:
        if not self.inventory:
            self.inventory = self.read_inventory()
        info = self.mapper.info()
        r = self.tracker.announce({"host": self.name, "agent_version": AGENT_VERSION, "inventory": self.inventory, "state": self.state(),
                                   "addrs": {"lan": self.lan, "mapped": {str(p): v for p, v in self.mapper.manual.items()}, "nat": info["nat"],
                                             "router_external": info["router_external"], "ports": list(self.cfg.get("port_range") or PORT_RANGE)}})
        self.observed, self.poll_s = r.get("observed"), float(r.get("poll_s") or 25.0)
        self.mapper.observed = self.observed
        return r

    def _order(self, o: dict) -> None:
        t0 = time.time()
        try:
            if self.stopping.is_set():
                raise RuntimeError("the agent is stopping; the order was not run")
            res, ok = self.execute(o["op"], o.get("args") or {}), True
        except Exception as e:      # noqa: BLE001 - whatever fails is the order's answer
            res, ok = f"{type(e).__name__}: {e}", False
        self.log(f"[agent] order {o['op']}: {'done' if ok else 'failed: ' + str(res)[:200]} in {time.time() - t0:.1f} s")
        try:
            for _ in range(5 if o["id"] else 0):     # the result must arrive even when the tracker blinks
                try:
                    self.tracker.result(o["id"], ok, res)
                    return
                except TrackerError as e:
                    self.log(f"[agent] posting the result of {o['op']} failed: {e}")
                    time.sleep(2.0)
        finally:
            self.running.discard(o["id"])

    def serve(self) -> None:
        """Until stopped. Reconnects by itself: 1, 2, 4 ... 60 s between tries, and announces again after every gap.
        It never gives up, and every failed try is one log line."""
        backoff, announced, tries = 1.0, False, 0
        while not self.stopping.is_set():
            try:
                if self.retarget():
                    backoff, announced, tries = 1.0, False, 0
                self.sweep_mappings()
                if not announced:
                    r = self.announce()
                    announced = True
                    self.log(f"[agent] announced as {self.name} to {self.tracker.base}; the tracker sees {self.observed}")
                    if r.get("want") or r.get("want_summary"):
                        threading.Thread(target=self._order, args=({"id": "", "op": "fixed_test", "args": {"items": (r.get("want") or [])[:orders.MAX_SHAPES],
                                                                                                           "summary": bool(r.get("want_summary"))}},), daemon=True).start()
                r = self.tracker.poll(self.name, self.poll_s, self.state(), self.running)
                if r.get("announce"):
                    announced = False
                    continue
                for o in r.get("orders") or []:
                    if o["id"] in self.taken:
                        continue
                    self.taken.add(o["id"])
                    self.running.add(o["id"])
                    threading.Thread(target=self._order, args=(o,), daemon=True).start()
                backoff, tries = 1.0, 0
                with self.lock:
                    self.mapper.renew_due()
            except TrackerError as e:
                announced, tries = False, tries + 1
                self.log(f"[agent] {e}; try {tries} failed, trying again in {backoff:.0f} s")
                self.stopping.wait(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX_S)
            except Exception as e:      # noqa: BLE001 - the agent must not die of one bad answer
                tries += 1
                self.log(f"[agent] {type(e).__name__}: {e}; try {tries} failed, trying again in {backoff:.0f} s")
                self.stopping.wait(backoff)
                backoff = min(backoff * 2, BACKOFF_MAX_S)

    def stop(self) -> None:
        """End every rank this agent started and remove every mapping it made."""
        self.stopping.set()
        with self.lock:             # an order that holds the lock finishes first; one that takes it later sees the flag
            tags = list(self.ranks)
        for tag in tags:
            self._end_run(tag, 3.0)
        with self.lock:
            gone, left = self.mapper.remove_all(), self.mapper.outstanding()
        if gone:
            self.log(f"[agent] removed the port mappings of {gone}")
        if left:
            self.log(f"[agent] the router did not confirm the removal of {left}: they are on record in {self.mapper.state_path} "
                     f"and the next start tries again; they end with their lease at the latest")
