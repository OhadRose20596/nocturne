"""The operator of a run in net mode (docs/INTERNET.md): hybrid_run --tracker HOST:PORT. Hosts with a worker agent are
reached by orders through the tracker, the others over a shell as before; every link of the run walks the ladder.
The operator must run on the tracker host (only that host may give orders), and the coordinator on a host the operator
reaches over a shell. Weights are shipped: a host behind an agent holds no model file.
The job token travels to every rank in clear text (an order over HTTP, a file over ssh): security is deferred by ADR-009."""
import ipaddress
import json
import os
import re
import secrets
import subprocess
import threading
import time
from pathlib import Path

import yaml

from ..engines.torch_tp.launch import load_peers
from ..engines.torch_tp.operate import COLD_ROOT, Operator, rank_files, safe_extract, shell_path, valid_tag
from .client import Tracker, TrackerError
from .ladder import STEPS, address_kind
from .pathrec import cleanup_check, finality, pair_paths, paths_text      # noqa: F401 - the names callers know
from .portmap import RUN_PORTS, PortMapper

NET_DIR = "~/.nocturne/net"
OPERATOR_STATE = "~/.nocturne/agent"
DEFAULT_STEPS = ("lan", "mapped", "reverse", "relay")
OS_OF = {"Darwin": "macos", "Linux": "linux"}
COLLECT_BYTES = 1 << 30         # what one agent host's run files may unpack to; the tracker takes at most 512 MiB packed


def parse_steps(text: str | None) -> list:
    """--paths lan,mapped,reverse,relay: the ladder steps that are on, in ladder order."""
    want = [s.strip() for s in (text or ",".join(DEFAULT_STEPS)).split(",") if s.strip()]
    bad = [s for s in want if s not in STEPS or s == "punch"]
    if bad or not want:
        raise ValueError(f"--paths: {bad or 'nothing'}; the steps are lan, mapped, reverse, relay")
    return [s for s in STEPS if s in want]


def same_subnet24(a: str, b: str) -> bool:
    try:
        return ipaddress.ip_network(f"{a}/24", strict=False) == ipaddress.ip_network(f"{b}/24", strict=False)
    except ValueError:
        return False


def is_own_address(addr: str) -> bool:
    """Can this machine listen on the address now? (A bind address in peers.yaml may be of another network.)"""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind((addr, 0))
        return True
    except OSError:
        return False
    finally:
        s.close()


def tracker_is_here(addr: str) -> bool:
    """Is the tracker on this machine? Not so for an operator that holds the operator key of a tracker elsewhere (ADR-011)."""
    return address_kind(addr) == "loopback" or is_own_address(addr)


def merged_peers(peers: dict, placement_hosts: set, tracker_hosts: dict) -> dict:
    """peers.yaml with an entry for every placement host that is known only to the tracker, marked `agent: true`. A host
    of peers.yaml is reached through its agent only when its own entry says `agent: true`."""
    out = dict(peers, peers=dict(peers.get("peers") or {}))
    for h in sorted(placement_hosts):
        entry, th = out["peers"].get(h), tracker_hosts.get(h)
        if entry is None and th is None:
            raise ValueError(f"host {h} is not in peers.yaml and has not announced to the tracker")
        if entry is not None and not entry.get("agent"):
            continue
        if th is None or th["state"] != "online":
            raise ValueError(f"host {h} is reached through its worker agent, and no agent of that name is online at the tracker")
        inv, lan = th.get("inventory") or {}, (th.get("addrs") or {}).get("lan") or []
        e = dict(entry or {})
        e.setdefault("agent", True)
        e.setdefault("host", inv.get("hostname") or h)
        e.setdefault("bind", lan[0] if lan else "127.0.0.1")
        e.setdefault("backend", inv.get("backend") or "cpu")
        e.setdefault("os", OS_OF.get(inv.get("os"), "linux"))
        e.setdefault("python", "python3")
        mem = inv.get("gpu_gb") if e["backend"] == "cuda" else inv.get("ram_gb")
        if mem:
            e.setdefault("mem_gb", mem)     # the planner's memory budget of the host (placement/budget.py)
        e.pop("ssh", None)                  # an agent host is never reached over ssh
        out["peers"][h] = e
    return out


def private_file(name: str, text: str) -> str:
    """A file of this operator under ~/.nocturne/net, readable by this user only. The peer list is private: it never goes into a run folder."""
    import os
    d = Path(os.path.expanduser(NET_DIR))
    d.mkdir(parents=True, exist_ok=True)
    os.chmod(d, 0o700)
    p = d / "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)        # a file that was there with wider permissions is narrowed, not only a new one
    with os.fdopen(fd, "w") as f:
        f.write(text)
    return str(p)


def net_peers_file(peers_path: str, hosts: list, tracker: tuple, out_path=None, name: str = "peers_plan.yaml") -> tuple:
    """Write peers.yaml merged with the tracker's hosts for `hosts` (to out_path, or to a private file under ~/.nocturne/net).
    Returns (the path, the hosts reached through an agent)."""
    tr = Tracker(*tracker)
    merged = merged_peers(load_peers(peers_path), set(hosts), {h["host"]: h for h in tr.hosts()["hosts"]})
    text = yaml.safe_dump(merged, sort_keys=False)
    if out_path is None:
        out_path = private_file(name, text)
    else:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(text)
    return str(out_path), sorted(h for h in hosts if merged["peers"][h].get("agent"))


def router_list(tr, host: str, ports: list | None = None) -> dict:
    """The mapping table of an agent host's router (order list_ports), or the reason there is none."""
    try:
        return tr.run(host, "list_ports", {"ports": list(ports or [])}, 60.0)
    except Exception as e:      # noqa: BLE001 - a table that was not read is a result, with its reason
        return {"backend": None, "list": None, "status": "unavailable", "ours": None, "held": [], "unresolved": [], "ports": {},
                "why": f"the agent did not answer: {e}"}


def check_run_ports(by_host: dict, tracker_hosts: dict | None = None, allowed: tuple = RUN_PORTS) -> None:
    """Before any router is asked: every port of every host that asks its router is a run port (RUN_PORTS), and a run port
    of that host (the range its agent announced). `by_host`: {host: ports}. One port out of range refuses the whole run."""
    bad = []
    for host, ports in sorted(by_host.items()):
        lo, hi = allowed
        own = (((tracker_hosts or {}).get(host) or {}).get("addrs") or {}).get("ports")
        if own and len(own) == 2:
            lo, hi = max(lo, int(own[0])), min(hi, int(own[1]))
        bad += [f"{host}:{p}" for p in ports if not lo <= int(p) <= hi]
    if bad:
        raise ValueError(f"ports {', '.join(bad)} are not run ports ({allowed[0]} to {allowed[1]}, and the range the host announced): "
                         f"no router was asked for anything; give the ranks ports of that range, or run without the steps mapped and reverse")


def check_code(agent_hosts, tracker_hosts: dict, own: dict | None = None) -> None:
    """Before any router is asked: every agent host runs the operator's engine and the operator's networking code (the
    hashes its agent announced). A host with other code is refused here, not after the ports are mapped."""
    from . import code_hashes
    own = own or code_hashes()
    bad = []
    for h in sorted(agent_hosts):
        theirs = ((tracker_hosts.get(h) or {}).get("inventory") or {}).get("code") or {}
        bad += [f"{h}: {k} {str(theirs.get(k))[:12]} (the operator has {own[k][:12]})" for k in ("engine", "net") if theirs.get(k) != own[k]]
    if bad:
        raise RuntimeError("code on a worker differs from the operator's: " + "; ".join(bad) + ". The host installs it again with the join "
                           "line. No router was asked for anything")


def process_reused(pid: int, since: float) -> bool:
    """Does `pid` belong to a process that started after `since`? Then it is not the process that wrote a file at that time."""
    try:
        text = subprocess.run(["ps", "-o", "etime=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout.strip()
        days, _, clock = text.rpartition("-")
        parts = [int(x) for x in clock.split(":")]
        up = int(days or 0) * 86400 + sum(v * 60 ** i for i, v in enumerate(reversed(parts)))
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return time.time() - up > since + 5.0


def journal_ports(f: Path) -> set:
    try:
        st = json.loads(f.read_text())
        return {int(m["port"]) for k in ("mappings", "unresolved") for m in st.get(k) or []}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return set()


def operator_leftovers(log=print, folder: str = OPERATOR_STATE, backends: list | None = None, own: tuple = ()) -> list:
    """The mappings an operator process that was killed left at the router: the state files of operator processes that
    are gone (or whose pid went to a younger process). Each mapping is removed at the router; what the router does not
    confirm stays in the file for the next try. A port that a live process on this machine holds now (the agent, another
    operator) is theirs and is not touched. `own`: the files of this process, read whatever its pid says."""
    d = Path(os.path.expanduser(folder))
    stale, live = [], set()
    for f in sorted(d.glob("mappings*.json")):
        m = re.search(r"^mappings_operator_.*\.(\d+)\.json$", f.name)
        if f.name.startswith("mappings_operator_") and (m is None or str(f) in own):
            stale.append(f)             # this process's own, or a file of before the pid was in the name
        elif m:
            try:
                os.kill(int(m.group(1)), 0)
                alive = not process_reused(int(m.group(1)), f.stat().st_mtime)
            except ProcessLookupError:
                alive = False
            except OSError:
                alive = True
            if alive:
                live |= journal_ports(f)        # that operator is alive: the mappings are its own
            else:
                stale.append(f)
        elif f.name == "mappings.json":
            live |= journal_ports(f)            # the worker agent of this machine: it removes its own
    out = []
    for f in stale:
        out += PortMapper(str(f), backends=backends, log=log).cleanup_stale(skip=live)
    return out


def unmap_agents(mapping: dict, agent_hosts, tr, tag: str, log=print) -> None:
    """Every way out of a run removes the mappings its agent hosts made, also one that never reached stop(), and one whose
    mapping order got no answer. Asked a second time, an agent removes nothing. What the agent answered is in the note."""
    for h, note in sorted(mapping.items()):
        if h in agent_hosts and note.get("run_ports"):
            try:
                note["unmap"] = tr.run(h, "unmap_ports", {"ports": note["run_ports"], "job": tag}, 60.0)
            except Exception as e:      # noqa: BLE001 - one host that fails must not keep the others mapped
                note["unmap"] = {"error": str(e)}
                log(f"[net] removing the port mappings of {h} failed: {e}; its agent removes them when no rank of the run is left")


def routers_after(mapping: dict, mappers: dict, tr) -> None:
    """After a run removed its own mappings: every router's table again, next to the ones from before and during, and the check."""
    for h, note in mapping.items():
        if "router_before" in note:
            try:
                note["router_after"] = mappers[h].router_list(note.get("run_ports")) if h in mappers else router_list(tr, h, note.get("run_ports"))
            except Exception as e:      # noqa: BLE001
                note["router_after"] = {"backend": None, "list": None, "status": "unavailable", "ours": None, "why": f"{type(e).__name__}: {e}",
                                        "held": mappers[h].outstanding() if h in mappers else [], "unresolved": [], "ports": {}}
            note["cleanup"] = cleanup_check(note)


def mapping_line(note: dict) -> str:
    """One line for the log. The log of a run is on the tracker's page: the router's table and its outside address stay in
    record.json and are not printed."""
    if "router_before" not in note:
        return note.get("note") or note.get("error") or "no mapping asked"
    ports = "; ".join(f"{p} {'mapped' if isinstance(v, (list, tuple)) else v}" for p, v in sorted((note.get("ports") or {}).items()))
    before = note["router_before"]
    return (f"{note.get('backend') or 'no router answered'}, {note.get('nat') or 'unknown'}; "
            + (ports or f"the outcome is not known ({note.get('error')})")
            + f"; the router's table before: " + (f"{len(before['list'])} entries" if before.get("list") is not None else f"not read ({before.get('why')})"))


def host_candidate(host: str, ports: list, peer: dict, th: dict | None, who: dict, own_lan: list, agent: bool, local: bool, want_map: bool,
                   tr, tag: str, log=print) -> tuple:
    """({"host", "lan", "observed", "mapped": {port: [address, port]}}, the mapping note or None, the PortMapper of a local host or None).
    An agent host asks its own router (order map_ports). A local host asks through a PortMapper here. A host reached over
    ssh has only the mappings made by hand in peers.yaml. The note names the run ports and holds the router's table from
    before the request is sent: a request that gets no answer still leaves the duty to remove and to look again."""
    mapped = {str(k): list(v) for k, v in (peer.get("mapped") or {}).items()}        # made by hand, in peers.yaml
    note, mapper = None, None
    if agent:
        lan, observed = (th.get("addrs") or {}).get("lan") or [], th.get("observed")
        mapped.update((th.get("addrs") or {}).get("mapped") or {})
        if want_map:
            note = {"run_ports": list(ports), "router_before": router_list(tr, host, ports)}
            try:
                r = tr.run(host, "map_ports", {"ports": ports, "job": tag}, 90.0)
                mapped.update({p: v["public"] for p, v in r["ports"].items() if v.get("public")})
                note.update(backend=r.get("backend"), nat=r.get("nat"), router_external=r.get("router_external"),
                            ports={p: (v["public"] or v.get("why")) for p, v in r["ports"].items()})
                if r.get("router"):
                    note["router_during"] = r["router"]
            except Exception as e:      # noqa: BLE001 - the order may have run: the outcome is unknown, the duty stays
                note["error"] = f"map_ports: {e}"
    else:
        bind = peer["bind"]
        lan = [] if address_kind(bind) == "loopback" else [bind]
        if local and lan and not is_own_address(bind):
            log(f"[net] peers.yaml gives {host} the bind address {bind}, which is not an address of this machine now: "
                f"its ranks listen on loopback only")
            lan = []
        observed = who["observed"] if local or any(same_subnet24(bind, a) for a in own_lan) else None
        if want_map and local and lan and not all(str(p) in mapped for p in ports):
            mapper = PortMapper(f"{OPERATOR_STATE}/mappings_operator_{tag}.{host}.{os.getpid()}.json", lan=lan[0], log=log)
            note = {"run_ports": list(ports)}
            try:
                note["router_before"] = mapper.router_list(ports)
                got = {str(p): mapper.add(p, tag) for p in ports if str(p) not in mapped}
                mapped.update({p: v["public"] for p, v in got.items() if v.get("public")})
                note.update({k: mapper.info()[k] for k in ("backend", "nat", "router_external")}, ports={p: (v["public"] or v.get("why")) for p, v in got.items()})
                note["router_during"] = mapper.router_list(ports)
            except Exception as e:      # noqa: BLE001 - the mapper keeps what it asked for: the end of the run removes it
                note["error"] = f"{type(e).__name__}: {e}"
                note.setdefault("router_before", {"backend": None, "list": None, "status": "unavailable", "why": note["error"]})
        elif want_map and not local:
            note = {"note": "no agent on this host: only a mapping made by hand in peers.yaml (mapped: {port: [address, port]}) is used"}
    return {"host": host, "lan": lan, "observed": observed, "mapped": mapped}, note, mapper


class NetOperator(Operator):
    def __init__(self, placement_path: str, peers_path: str, run_dir, tracker: tuple, steps=DEFAULT_STEPS, tag: str | None = None, log=print,
                 ship_weights: bool = True, cache_dir: str | None = None, cold_cache: bool = False, cap_bytes: int | None = None):
        self.tr = Tracker(*tracker)
        who = self.tr.whoami()
        if not who.get("local"):
            raise RuntimeError(f"the operator must run on the tracker host, or hold its operator key (docs/INTERNET.md section 3): "
                               f"{self.tr.base} sees this machine as {who.get('observed')}")
        self.who, self.tracker_addr, self.steps, self.cap_bytes = who, (tracker[0], int(tracker[1])), list(steps), cap_bytes
        self.tracker_hosts = {h["host"]: h for h in self.tr.hosts()["hosts"]}
        y = yaml.safe_load(Path(placement_path).read_text())
        names = {r["host"] for st in y.get("stages") or [] for r in st.get("ranks") or []}
        merged = merged_peers(load_peers(peers_path), names, self.tracker_hosts)
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.peers_file = private_file(f"peers_{tag if tag and valid_tag(tag) else secrets.token_hex(4)}.yaml", yaml.safe_dump(merged, sort_keys=False))
        try:
            super().__init__(placement_path, self.peers_file, run_dir, tag=tag, log=log, ship_weights=ship_weights,
                             cache_dir=cache_dir, cold_cache=cold_cache)
            self.agent_hosts = {h for h in names if self.peers["peers"][h].get("agent")}
            if self.coord in self.agent_hosts:
                raise RuntimeError(f"the coordinator host {self.coord} is reached only through its agent; the coordinator must be on a host "
                                   f"the operator reaches over a shell (this machine, or ssh)")
            if self.agent_hosts and not ship_weights:
                raise RuntimeError(f"hosts behind an agent hold no model file ({sorted(self.agent_hosts)}): the run must ship weights")
        except BaseException:       # a placement that is rejected leaves no private peer list behind
            Path(self.peers_file).unlink(missing_ok=True)
            raise
        self.token = secrets.token_hex(32)
        self.cands: dict = {}
        self.mapping: dict = {}
        self.mappers: dict = {}
        self.orders: dict = {}
        self.job_open = False
        self.released = False
        self.relay_note = None
        self.map_lock = threading.Lock()
        self.renew_stop = threading.Event()

    # ---- candidates --------------------------------------------------------------------------------------------------
    def is_local(self, host: str) -> bool:
        return host not in self.agent_hosts and not self.peer(host).get("ssh")

    def tracker_for(self, host: str) -> list:
        """The tracker's address as a process on `host` reaches it. An agent uses its own and ignores this."""
        if not tracker_is_here(self.tracker_addr[0]):       # ADR-011: the tracker is elsewhere; a shell host dials it as the operator does
            return [self.tracker_addr[0], self.tracker_addr[1]]
        if self.is_local(host):
            return ["127.0.0.1", self.tracker_addr[1]]
        outside = [a for a in self.who.get("bind") or [] if address_kind(a) != "loopback"]
        if not outside and host not in self.agent_hosts:
            raise RuntimeError(f"the tracker listens on loopback only, and host {host} is another machine: start the tracker with --bind <LAN address>")
        return [outside[0] if outside else "127.0.0.1", self.tracker_addr[1]]

    def open_job(self) -> None:
        """Open the job at the tracker (the relay accepts its token), ask for port mappings, build every host's candidates."""
        want_map = "mapped" in self.steps or "reverse" in self.steps
        by_host = {h: sorted({s.port for s in self.slots if s.host == h}) for h in sorted({s.host for s in self.slots})}
        check_code(self.agent_hosts, self.tracker_hosts)
        if want_map:                # run ports only, checked for the whole placement before any router hears of the run
            check_run_ports({h: p for h, p in by_host.items() if h in self.agent_hosts or self.is_local(h)}, self.tracker_hosts)
        self.tr.add_job(self.tag, self.token, self.cap_bytes)
        self.job_open = True
        if want_map:
            operator_leftovers(self.log)
        own_lan = [self.peer(h)["bind"] for h in self.shell_hosts() if self.is_local(h) and address_kind(self.peer(h)["bind"]) != "loopback"
                   and is_own_address(self.peer(h)["bind"])]
        for host, ports in by_host.items():
            self.cands[host], note, mapper = host_candidate(host, ports, self.peer(host), self.tracker_hosts.get(host), self.who, own_lan,
                                                            host in self.agent_hosts, self.is_local(host), want_map, self.tr, self.tag, self.log)
            if note:
                self.mapping[host] = note
            if mapper is not None:
                self.mappers[host] = mapper
        for h, m in sorted(self.mapping.items()):
            self.log(f"[net] port mapping on {h}: {mapping_line(m)}")
        if self.mappers:            # a run longer than half a lease: the operator's own mappings are renewed like an agent's
            threading.Thread(target=self._renew, daemon=True).start()

    def _renew(self) -> None:
        while not self.renew_stop.wait(60.0):
            for h, m in list(self.mappers.items()):
                try:
                    with self.map_lock:
                        m.renew_due()
                except Exception as e:      # noqa: BLE001
                    self.log(f"[net] renewing the port mappings of {h} failed: {type(e).__name__}: {e}")

    def cand(self, s) -> dict:
        c = self.cands[s.host]
        return {"host": s.host, "lan": c["lan"], "port": s.port, "observed": c["observed"], "mapped": c["mapped"].get(str(s.port))}

    def net_listen(self, s) -> list:
        return ["127.0.0.1"] + [a for a in self.cands[s.host]["lan"] if a != "127.0.0.1"]

    def net_file(self, s) -> str:
        return f"{NET_DIR}/{self.tag}.{s.gid}.json"

    def rank_net(self, s) -> dict:
        return {"gid": s.gid, "job": self.tag, "token": self.token, "tracker": self.tracker_for(s.host), "steps": self.steps, "me": self.cand(s)}

    def job_net(self) -> dict:
        """The `net` block of the job file. The token itself is in a private file beside it, not in the run folder."""
        me = self.slots[0]
        return {"job": self.tag, "token_file": f"{NET_DIR}/{self.tag}.token", "tracker": self.tracker_for(me.host), "steps": self.steps,
                "me": self.cand(me), "cands": self.cands, "listen": self.net_listen(me)}

    def _write(self, host: str, path: str, text: str) -> None:
        r = self.sh(host, f"umask 077 && mkdir -p {shell_path(NET_DIR)} && cat > {shell_path(path)} && chmod 600 {shell_path(path)}", 60, text.encode())
        if r.returncode:
            raise RuntimeError(f"writing {path} on {host} failed: {r.stderr.decode(errors='replace')[-200:]}")

    def push_job(self, job: dict) -> None:
        super().push_job(job)
        self._write(self.coord, f"{NET_DIR}/{self.tag}.token", self.token)

    # ---- hosts: a shell, or orders ----------------------------------------------------------------------------------
    def shell_slots(self) -> list:
        return [s for s in self.slots[1:] if s.host not in self.agent_hosts]

    def shell_hosts(self) -> list:
        return sorted({s.host for s in self.slots if s.host not in self.agent_hosts})

    def collected_hosts(self) -> list:
        return [h for h in super().collected_hosts() if h not in self.agent_hosts]

    def host_dir(self, host: str) -> str:
        return f"~/.nocturne/runs/{self.tag}" if host in self.agent_hosts else super().host_dir(host)

    def hostname(self, host: str) -> str | None:
        return self.peer(host).get("host") if host in self.agent_hosts else super().hostname(host)

    def rank_argv(self, s) -> list:
        argv = super().rank_argv(s)
        i = argv.index("--listen")
        argv[i + 1] = ",".join(self.net_listen(s))
        return argv + ["--net", self.net_file(s)]

    def agent_preflight(self, host: str, local_hash: str, timeline: bool, has_cuda: bool) -> dict:
        info = self.tr.run(host, "preflight", {"timeline": timeline, "cuda": has_cuda}, 240.0)
        if info.get("engine_sha256") != local_hash:
            raise RuntimeError(f"engine files on {host} differ from the operator's ({str(info.get('engine_sha256'))[:12]} vs {local_hash[:12]}); "
                               f"the host installs them again with the join line")
        info["agent"] = True
        return info

    def agent_host_probe(self, host: str, args: list) -> dict:
        a = {"light": "--light" in args}
        for flag, key, conv in (("--device", "device", str), ("--shape", "shape", json.loads), ("--threads", "threads", int)):
            if flag in args:
                a[key] = conv(args[args.index(flag) + 1])
        return self.tr.run(host, "host_probe", a, 400.0)

    def start_ranks(self, wait_s: float = 180.0) -> None:
        for s in self.shell_slots():
            self._write(s.host, self.net_file(s), json.dumps(self.rank_net(s)))
        cold = (self.cold_dir or "").rsplit("/", 1)[-1] or None
        ids = [(s, self.tr.order(s.host, "start_rank", {"tag": self.tag, "name": s.name, "port": s.port, "device": s.device,
                                                        "listen": self.net_listen(s), "net": self.rank_net(s), "cold": cold}))
               for s in self.slots[1:] if s.host in self.agent_hosts]
        super().start_ranks(wait_s)
        for s, oid in ids:
            o = self.tr.wait(oid, wait_s)
            if o["state"] != "done":
                raise RuntimeError(f"rank {s.name} on {s.host} did not start: {o['state']}: {str(o.get('result'))[:300]}")
            self.orders[s.name] = o["result"]

    def agent_status(self, tail: int = 0) -> dict:
        out = {}
        for h in sorted(self.agent_hosts):
            try:
                out[h] = self.tr.run(h, "status", {"tag": self.tag, "tail": tail}, 60.0)["ranks"]
            except TrackerError as e:
                out[h] = {"error": str(e)}
        return out

    def wait_ranks(self, timeout_s: float = 60.0) -> list:
        t0 = time.time()
        late = super().wait_ranks(timeout_s)
        while True:
            st = self.agent_status()
            alive = [n for rs in st.values() for n, r in rs.items() if isinstance(r, dict) and r.get("alive")]
            if not alive or time.time() - t0 > timeout_s:
                return late + alive
            time.sleep(1.0)

    def collect(self) -> dict:
        """A host behind an agent is a volunteer's machine: only the files of its own ranks go into the run folder, a file
        that is there is never replaced, and whatever else it sent goes into from_<host>/, which no page serves."""
        got = super().collect()
        for h in sorted(self.agent_hosts):
            try:
                r = self.tr.run(h, "collect", {"tag": self.tag, "token": self.token}, 600.0)
                refused: list = []
                got[h] = safe_extract(self.tr.get_blob(self.tag, h), self.run_dir, allow=rank_files([s.name for s in self.slots if s.host == h]),
                                      overwrite=False, extras=self.run_dir / f"from_{h}", max_bytes=COLLECT_BYTES, refused=refused)
                self.log(f"[net] {len(got[h])} run files from {h} through the tracker ({r.get('bytes')} bytes)"
                         + (f"; not taken: {', '.join(f'{n} ({why})' for n, why in refused[:8])}" + (" ..." if len(refused) > 8 else "") if refused else ""))
            except Exception as e:      # noqa: BLE001 - a host that fails here must not lose the others
                self.log(f"[run] collecting the run files of {h} failed: {type(e).__name__}: {e}")
                got[h] = []
        return got

    def remove_cold_cache(self, measure: bool = True) -> dict:
        out = super().remove_cold_cache(measure)
        name = (self.cold_dir or "").rsplit("/", 1)[-1]
        if valid_tag(name) and self.cold_dir == f"{COLD_ROOT}/{name}":
            for h in sorted(self.agent_hosts):
                try:
                    out[h] = self.tr.run(h, "remove_cache", {"tag": self.tag, "cold": name}, 300.0)
                except TrackerError as e:
                    out[h] = {"bytes": None, "removed": False, "error": str(e)}
        return out

    def stop(self) -> None:
        super().stop()
        for h in sorted(self.agent_hosts):
            try:
                self.tr.run(h, "stop_run", {"tag": self.tag}, 60.0)
            except TrackerError as e:
                self.log(f"[run] stopping the ranks on {h} through its agent failed: {e}")

    # ---- the end -----------------------------------------------------------------------------------------------------
    def _step(self, what: str, fn) -> None:
        try:
            fn()
        except Exception as e:      # noqa: BLE001 - one step of the end that fails must not stop the others
            self.log(f"[net] {what} failed: {type(e).__name__}: {e}")

    def release(self) -> dict | None:
        """Every way out of a run, once: close the job, remove the token files, remove the mappings of this run here and on
        its agent hosts, and read every router again. Each step stands alone. Returns what the tracker said of the relay."""
        if self.released:
            return self.relay_note
        self.released = True
        self.renew_stop.set()

        def close():
            if self.job_open:
                self.job_open = False
                self.relay_note = self.tr.close_job(self.tag)

        def tokens():
            names = [f"{self.tag}.token"] + [f"{self.tag}.{s.gid}.json" for s in self.slots]
            def rm(h):
                r = self.sh(h, "rm -f " + " ".join(f"{shell_path(NET_DIR)}/{n}" for n in names), 30)
                if r is not None and r.returncode:
                    raise RuntimeError(f"rc {r.returncode}: {r.stderr.decode(errors='replace')[-200:]}; the job token file may still be there")

            for h in self.shell_hosts():
                self._step(f"removing the token files on {h}", lambda h=h: rm(h))

        def own():
            for h, m in self.mappers.items():
                with self.map_lock:
                    removed = m.remove_all()
                    self.mapping.setdefault(h, {})["unmap"] = {"removed": removed, "outstanding": m.outstanding()}
            mine = [str(f) for f in Path(os.path.expanduser(OPERATOR_STATE)).glob(f"mappings_operator_{self.tag}.*.{os.getpid()}.json")]
            known = {m.state_path for m in self.mappers.values()}
            operator_leftovers(self.log, own=tuple(f for f in mine if f not in known))     # a mapper an interrupt left without a name here

        self._step("closing the job at the tracker", close)
        self._step("removing the token files", tokens)
        self._step("removing the operator's own port mappings", own)
        self._step("removing the port mappings of the agent hosts", lambda: unmap_agents(self.mapping, self.agent_hosts, self.tr, self.tag, self.log))
        self._step("reading the routers after the run", lambda: routers_after(self.mapping, self.mappers, self.tr))
        self._step("removing the private peer list", lambda: Path(self.peers_file).unlink(missing_ok=True))
        return self.relay_note

    def finish(self, paths: dict | None = None, planned: list | None = None, counters: dict | None = None, clock: dict | None = None,
               requests: list | None = None) -> dict:
        """release(), then record.json `network`. Safe to call on every way out and more than once."""
        relay = self.release()
        net = {"tracker": f"{self.tracker_addr[0]}:{self.tracker_addr[1]}", "steps": self.steps, "agent_hosts": sorted(self.agent_hosts),
               "candidates": self.cands, "mapping": self.mapping, "paths": [],
               "relay": {k: relay[k] for k in ("bytes", "cap_bytes", "closed")} if relay else None}
        try:
            net["paths"] = pair_paths(paths, planned, counters, relay, clock)
            net["final"] = finality(net["paths"], requests)
        except Exception as e:      # noqa: BLE001 - the mapping and its cleanup are recorded whatever the paths are
            net["error"] = f"{type(e).__name__}: {e}"
        relayed = [p for p in net["paths"] if p["path"] == "relay"]
        net["relayed_links"] = len(relayed)
        if relayed:
            net["warning"] = ("relayed links carry their bytes through the tracker host: the rate of such a pair is the tracker host's, "
                              "not the pair's own")
        return net
