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
import time
from pathlib import Path

import yaml

from ..engines.torch_tp.launch import load_peers
from ..engines.torch_tp.operate import COLD_ROOT, Operator, safe_extract, shell_path, valid_tag
from .client import Tracker, TrackerError
from .ladder import STEPS, address_kind
from .pathrec import cleanup_check, finality, pair_paths, paths_text      # noqa: F401 - the names callers know
from .portmap import PortMapper

NET_DIR = "~/.nocturne/net"
OPERATOR_STATE = "~/.nocturne/agent"
DEFAULT_STEPS = ("lan", "mapped", "reverse", "relay")
OS_OF = {"Darwin": "macos", "Linux": "linux"}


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


def router_list(tr, host: str) -> dict:
    """The mapping table of an agent host's router (order list_ports), or the reason there is none."""
    try:
        return tr.run(host, "list_ports", {}, 60.0)
    except TrackerError as e:
        return {"backend": None, "list": None, "ours": None, "held": [], "why": str(e)}


def operator_leftovers(log=print, folder: str = OPERATOR_STATE, backends: list | None = None) -> list:
    """The mappings an operator process that was killed left at the router: the state files of operator processes that
    are gone. Each mapping is removed at the router, then the file. Called before a run asks for mappings of its own."""
    out = []
    for f in sorted(Path(os.path.expanduser(folder)).glob("mappings_operator_*.json")):
        m = re.search(r"\.(\d+)\.json$", f.name)
        if m:
            try:
                os.kill(int(m.group(1)), 0)
                continue                    # that operator is alive: the mappings are its own
            except ProcessLookupError:
                pass
            except OSError:
                continue
        out += PortMapper(str(f), backends=backends, log=log).cleanup_stale()
        f.unlink(missing_ok=True)
    return out


def unmap_agents(mapping: dict, agent_hosts, tr, tag: str, log=print) -> None:
    """Every way out of a run removes the mappings its agent hosts made, also one that never reached stop(). Asked a
    second time, an agent removes nothing."""
    for h, note in sorted(mapping.items()):
        if h in agent_hosts and note.get("run_ports"):
            try:
                tr.run(h, "unmap_ports", {"ports": note["run_ports"], "job": tag}, 60.0)
            except TrackerError as e:
                log(f"[net] removing the port mappings of {h} failed: {e}; its agent removes them when no rank of the run is left")


def routers_after(mapping: dict, mappers: dict, tr) -> None:
    """After a run removed its own mappings: every router's table again, next to the one from before, and the check."""
    for h, note in mapping.items():
        if "router_before" in note:
            note["router_after"] = mappers[h].router_list() if h in mappers else router_list(tr, h)
            note["cleanup"] = cleanup_check(note)


def host_candidate(host: str, ports: list, peer: dict, th: dict | None, who: dict, own_lan: list, agent: bool, local: bool, want_map: bool,
                   tr, tag: str, log=print) -> tuple:
    """({"host", "lan", "observed", "mapped": {port: [address, port]}}, the mapping note or None, the PortMapper of a local host or None).
    An agent host asks its own router (order map_ports). A local host asks through a PortMapper here. A host reached over
    ssh has only the mappings made by hand in peers.yaml."""
    mapped = {str(k): list(v) for k, v in (peer.get("mapped") or {}).items()}        # made by hand, in peers.yaml
    note, mapper = None, None
    if agent:
        lan, observed = (th.get("addrs") or {}).get("lan") or [], th.get("observed")
        mapped.update((th.get("addrs") or {}).get("mapped") or {})
        if want_map:
            try:
                before = router_list(tr, host)
                r = tr.run(host, "map_ports", {"ports": ports, "job": tag}, 90.0)
                mapped.update({p: v["public"] for p, v in r["ports"].items() if v.get("public")})
                note = {"backend": r.get("backend"), "nat": r.get("nat"), "router_external": r.get("router_external"),
                        "ports": {p: (v["public"] or v.get("why")) for p, v in r["ports"].items()}, "run_ports": list(ports),
                        "router_before": before}
            except TrackerError as e:
                note = {"error": str(e)}
    else:
        bind = peer["bind"]
        lan = [] if address_kind(bind) == "loopback" else [bind]
        if local and lan and not is_own_address(bind):
            log(f"[net] peers.yaml gives {host} the bind address {bind}, which is not an address of this machine now: "
                f"its ranks listen on loopback only")
            lan = []
        observed = who["observed"] if local or any(same_subnet24(bind, a) for a in own_lan) else None
        if want_map and local and lan and not all(str(p) in mapped for p in ports):
            mapper = PortMapper(f"{OPERATOR_STATE}/mappings_operator_{tag}.{os.getpid()}.json", lan=lan[0], log=log)
            before = mapper.router_list()
            got = {str(p): mapper.add(p, tag) for p in ports if str(p) not in mapped}
            mapped.update({p: v["public"] for p, v in got.items() if v.get("public")})
            note = dict({k: mapper.info()[k] for k in ("backend", "nat", "router_external")}, ports={p: (v["public"] or v.get("why")) for p, v in got.items()},
                        run_ports=list(ports), router_before=before)
        elif want_map and not local:
            note = {"note": "no agent on this host: only a mapping made by hand in peers.yaml (mapped: {port: [address, port]}) is used"}
    return {"host": host, "lan": lan, "observed": observed, "mapped": mapped}, note, mapper


class NetOperator(Operator):
    def __init__(self, placement_path: str, peers_path: str, run_dir, tracker: tuple, steps=DEFAULT_STEPS, tag: str | None = None, log=print,
                 ship_weights: bool = True, cache_dir: str | None = None, cold_cache: bool = False, cap_bytes: int | None = None):
        self.tr = Tracker(*tracker)
        who = self.tr.whoami()
        if not who.get("local"):
            raise RuntimeError(f"the operator must run on the tracker host: {self.tr.base} sees this machine as {who.get('observed')}")
        self.who, self.tracker_addr, self.steps, self.cap_bytes = who, (tracker[0], int(tracker[1])), list(steps), cap_bytes
        self.tracker_hosts = {h["host"]: h for h in self.tr.hosts()["hosts"]}
        y = yaml.safe_load(Path(placement_path).read_text())
        names = {r["host"] for st in y.get("stages") or [] for r in st.get("ranks") or []}
        merged = merged_peers(load_peers(peers_path), names, self.tracker_hosts)
        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.peers_file = private_file(f"peers_{tag if tag and valid_tag(tag) else secrets.token_hex(4)}.yaml", yaml.safe_dump(merged, sort_keys=False))
        super().__init__(placement_path, self.peers_file, run_dir, tag=tag, log=log, ship_weights=ship_weights,
                         cache_dir=cache_dir, cold_cache=cold_cache)
        self.agent_hosts = {h for h in names if self.peers["peers"][h].get("agent")}
        if self.coord in self.agent_hosts:
            raise RuntimeError(f"the coordinator host {self.coord} is reached only through its agent; the coordinator must be on a host "
                               f"the operator reaches over a shell (this machine, or ssh)")
        if self.agent_hosts and not ship_weights:
            raise RuntimeError(f"hosts behind an agent hold no model file ({sorted(self.agent_hosts)}): the run must ship weights")
        self.token = secrets.token_hex(32)
        self.cands: dict = {}
        self.mapping: dict = {}
        self.mappers: dict = {}
        self.orders: dict = {}
        self.job_open = False

    # ---- candidates --------------------------------------------------------------------------------------------------
    def is_local(self, host: str) -> bool:
        return host not in self.agent_hosts and not self.peer(host).get("ssh")

    def tracker_for(self, host: str) -> list:
        """The tracker's address as a process on `host` reaches it. An agent uses its own and ignores this."""
        if self.is_local(host):
            return ["127.0.0.1", self.tracker_addr[1]]
        outside = [a for a in self.who.get("bind") or [] if address_kind(a) != "loopback"]
        if not outside and host not in self.agent_hosts:
            raise RuntimeError(f"the tracker listens on loopback only, and host {host} is another machine: start the tracker with --bind <LAN address>")
        return [outside[0] if outside else "127.0.0.1", self.tracker_addr[1]]

    def open_job(self) -> None:
        """Open the job at the tracker (the relay accepts its token), ask for port mappings, build every host's candidates."""
        self.tr.add_job(self.tag, self.token, self.cap_bytes)
        self.job_open = True
        want_map = "mapped" in self.steps or "reverse" in self.steps
        if want_map:
            operator_leftovers(self.log)
        own_lan = [self.peer(h)["bind"] for h in self.shell_hosts() if self.is_local(h) and address_kind(self.peer(h)["bind"]) != "loopback"
                   and is_own_address(self.peer(h)["bind"])]
        for host in sorted({s.host for s in self.slots}):
            ports = sorted({s.port for s in self.slots if s.host == host})
            self.cands[host], note, mapper = host_candidate(host, ports, self.peer(host), self.tracker_hosts.get(host), self.who, own_lan,
                                                            host in self.agent_hosts, self.is_local(host), want_map, self.tr, self.tag, self.log)
            if note:
                self.mapping[host] = note
            if mapper is not None:
                self.mappers[host] = mapper
        for h, m in sorted(self.mapping.items()):
            self.log(f"[net] port mapping on {h}: {json.dumps(m)}")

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
        r = self.sh(host, f"umask 077 && mkdir -p {shell_path(NET_DIR)} && cat > {shell_path(path)}", 60, text.encode())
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
        got = super().collect()
        for h in sorted(self.agent_hosts):
            try:
                r = self.tr.run(h, "collect", {"tag": self.tag, "token": self.token}, 600.0)
                got[h] = safe_extract(self.tr.get_blob(self.tag, h), self.run_dir)
                self.log(f"[net] {len(got[h])} run files from {h} through the tracker ({r.get('bytes')} bytes)")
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
    def finish(self, paths: dict | None = None, planned: list | None = None, counters: dict | None = None, clock: dict | None = None,
               requests: list | None = None) -> dict:
        """Close the job, remove the token files and the operator's own mappings, and return record.json `network`."""
        relay = None
        if self.job_open:
            try:
                relay = self.tr.close_job(self.tag)
            except TrackerError as e:
                self.log(f"[net] closing the job at the tracker failed: {e}")
            self.job_open = False
        for h in self.shell_hosts():
            try:
                self.sh(h, f"rm -f {shell_path(NET_DIR)}/{self.tag}.token {shell_path(NET_DIR)}/{self.tag}.*.json", 30)
            except (OSError, subprocess.SubprocessError):
                pass
        for m in self.mappers.values():
            m.remove_all()
        unmap_agents(self.mapping, self.agent_hosts, self.tr, self.tag, self.log)
        routers_after(self.mapping, self.mappers, self.tr)
        Path(self.peers_file).unlink(missing_ok=True)
        net = {"tracker": f"{self.tracker_addr[0]}:{self.tracker_addr[1]}", "steps": self.steps, "agent_hosts": sorted(self.agent_hosts),
               "candidates": self.cands, "mapping": self.mapping, "paths": pair_paths(paths, planned, counters, relay, clock),
               "relay": {k: relay[k] for k in ("bytes", "cap_bytes", "closed")} if relay else None}
        net["final"] = finality(net["paths"], requests)
        relayed = [p for p in net["paths"] if p["path"] == "relay"]
        net["relayed_links"] = len(relayed)
        if relayed:
            net["warning"] = ("relayed links carry their bytes through the tracker host: the rate of such a pair is the tracker host's, "
                              "not the pair's own")
        return net
