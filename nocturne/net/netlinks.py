"""The link profile of every pair of hosts on every path type (docs/INTERNET.md section 9), for the planner. For each
pair and each ladder step asked, both ends run linkprobe with only that step on; the result goes to the tracker's
registry, and --out writes the file `plan --auto --links FILE` reads, with the path a run would take for each pair.
Run it on the tracker host. Agent hosts get the order probe_link; the others are reached over a shell as before.
With the step `mapped` or `reverse` on, every host asks its router for a port mapping for the time of the probe, as a
run does (ADR-009). The probe removes it, reads the router again and reports the check; a mapping that is left gives exit code 2.
Usage: python -m nocturne.net.netlinks --tracker HOST:PORT --hosts a,b[,c] [--paths lan,mapped,reverse,relay] [--mib 2] [--peers FILE] [--out FILE]"""
import argparse
import json
import re
import secrets
import subprocess
import sys
import threading
import time

from .ladder import STEPS
from .pathrec import cleanup_text

PORTS = (50077, 50078)      # inside the run port range of an agent (worker_agent.PORT_RANGE): an agent maps no other port
MARK = "LINK_JSON "


def all_pairs(hosts: list) -> list:
    return [(a, b) for i, a in enumerate(hosts) for b in hosts[i + 1:]]


def chosen(by_path: dict, steps=STEPS) -> dict:
    """{"a -> b": {path: link}} -> {"a -> b": link}: for each direction the link of the first path in ladder order,
    which is the path a run takes when every step is on."""
    out = {}
    for key, paths in by_path.items():
        p = next((s for s in steps if s in paths), None)
        if p is not None:
            out[key] = dict(paths[p], path=p)
    return out


def links_file(by_path: dict, steps, note: str) -> dict:
    """The file of --links: the planner reads `links`; `by_path` is kept beside it for the reader."""
    return {"links": chosen(by_path, steps), "by_path": by_path, "source": note}


def table_text(by_path: dict, failed: dict | None = None) -> list:
    """One line per direction and path type: round trip and rate; then the pairs and steps that gave no link."""
    out = []
    for key in sorted(by_path):
        first = next((s for s in STEPS if s in by_path[key]), None)
        for p in [s for s in STEPS if s in by_path[key]]:
            v = by_path[key][p]
            out.append(f"{key:<24} {p:<8} round trip {v['rtt_ms']:.2f} ms, {v['mb_per_s']:.2f} MB/s"
                       + (" (tracker on one end's host)" if p == "relay" and v.get("relay_local") else "") + ("   <- a run takes this path" if p == first else ""))
    for (a, b, step), why in sorted((failed or {}).items()):
        out.append(f"{a + ' - ' + b:<24} {step:<8} no link: {why}")
    return out


def why_text(error: str, step: str) -> str:
    """The reason of the one step that was on, out of the ladder's error text."""
    last = error.strip().splitlines()[-1] if error.strip() else ""
    m = re.search(rf"\b{step}: (.*?)(?:; (?:lan|mapped|reverse|punch|relay): |$)", last)
    return (m.group(1) if m else last)[:200]


class Prober:
    """The I/O half: the hosts come from peers.yaml and from the tracker, as in a run."""

    def __init__(self, tracker: tuple, peers_path: str, hosts: list, log=print):
        from ..engines.torch_tp.launch import load_peers
        from .client import Tracker
        from .netrun import merged_peers
        self.tr, self.log, self.hosts = Tracker(*tracker), log, list(hosts)
        self.cleanup: list = []     # per probe that asked a router: host, job, ports, the router before, during and after, the check
        self.who = self.tr.whoami()
        if not self.who.get("local"):
            raise RuntimeError(f"run this on the tracker host: {self.tr.base} sees this machine as {self.who.get('observed')}")
        self.tracker_addr = (tracker[0], int(tracker[1]))
        self.tracker_hosts = {h["host"]: h for h in self.tr.hosts()["hosts"]}
        self.peers = merged_peers(load_peers(peers_path), set(hosts), self.tracker_hosts)["peers"]

    def agent(self, host: str) -> bool:
        return bool(self.peers[host].get("agent"))

    def local(self, host: str) -> bool:
        return not self.agent(host) and not self.peers[host].get("ssh")

    def candidate(self, host: str, port: int, job: str, want_map: bool) -> tuple:
        """(candidate, note about the mapping). The same rules as a run (netrun.host_candidate)."""
        from .ladder import address_kind
        from .netrun import host_candidate, is_own_address
        own_lan = [self.peers[h]["bind"] for h in self.hosts if self.local(h) and address_kind(self.peers[h]["bind"]) != "loopback"
                   and is_own_address(self.peers[h]["bind"])]
        c, note, mapper = host_candidate(host, [port], self.peers[host], self.tracker_hosts.get(host), self.who, own_lan, self.agent(host),
                                         self.local(host), want_map, self.tr, job, self.log)
        return {"host": host, "lan": c["lan"], "port": port, "observed": c["observed"], "mapped": c["mapped"].get(str(port))}, note, mapper

    def tracker_for(self, host: str) -> list:
        from .ladder import address_kind
        from .netrun import tracker_is_here
        if not tracker_is_here(self.tracker_addr[0]):       # ADR-011: the tracker is elsewhere; a shell host dials it as the operator does
            return [self.tracker_addr[0], self.tracker_addr[1]]
        if self.local(host):
            return ["127.0.0.1", self.tracker_addr[1]]
        outside = [a for a in self.who.get("bind") or [] if address_kind(a) != "loopback"]
        if not outside and not self.agent(host):
            raise RuntimeError(f"the tracker listens on loopback only, and host {host} is another machine: start the tracker with --bind <LAN address>")
        return [outside[0] if outside else "127.0.0.1", self.tracker_addr[1]]

    def end(self, host: str, net: dict, link: str, dial: bool, mib: int) -> dict:
        """Run one end of the probe on its host and return what it printed."""
        listen = ["127.0.0.1"] + [a for a in net["me"]["lan"] if a != "127.0.0.1"]
        if self.agent(host):
            return self.tr.run(host, "probe_link", {"net": net, "link": link, "dial": dial, "mib": mib, "listen": listen}, 360.0)
        from ..engines.torch_tp.operate import shell_argv, shell_path
        peer = self.peers[host]
        path = f"~/.nocturne/net/{net['job']}.{'a' if dial else 'b'}.json"
        cmd = (f"umask 077 && mkdir -p ~/.nocturne/net && cat > {shell_path(path)} && "
               f"{shell_path(peer.get('python') or 'python3')} -u -m nocturne.net.linkprobe --net {shell_path(path)} --link {link} --mib {mib} "
               f"--listen {','.join(listen)}" + (" --dial" if dial else "") + f"; rc=$?; rm -f {shell_path(path)}; exit $rc")
        r = subprocess.run(shell_argv(peer, cmd), input=json.dumps(net), capture_output=True, text=True, timeout=360)
        for ln in r.stdout.splitlines():
            if ln.startswith(MARK):
                return json.loads(ln[len(MARK):])
        raise RuntimeError(f"the link probe on {host} gave no result: {(r.stderr or r.stdout).strip()[-300:]}")

    def pair(self, a: str, b: str, step: str, mib: int) -> dict:
        """One pair on one path type: a dials, b accepts. Returns the dialing end's result; raises when the step gives no link.
        A probe that asked a router for a mapping removes it, reads the router again and records the check in self.cleanup,
        whatever the probe itself gave."""
        from .netrun import mapping_line, operator_leftovers, routers_after, unmap_agents
        job, token, link = f"lp-{secrets.token_hex(4)}", secrets.token_hex(32), f"p{secrets.token_hex(4)}"
        want_map = step in ("mapped", "reverse")        # the steps for which a run asks its routers (netrun.open_job)
        if want_map:
            operator_leftovers(self.log)
        self.tr.add_job(job, token)
        mappers, mapping = {}, {}
        try:
            nets = {}
            for host, port in ((a, PORTS[0]), (b, PORTS[1])):
                me, note, mapper = self.candidate(host, port, job, want_map)
                if mapper is not None:
                    mappers[host] = mapper
                if note:
                    mapping[host] = note
                    self.log(f"[links] port mapping on {host}: {mapping_line(note)}")
                nets[host] = {"job": job, "token": token, "tracker": self.tracker_for(host), "steps": [step], "me": me, "wait_s": 60.0}
            got: dict = {}

            def accept():
                try:
                    got["b"] = self.end(b, nets[b], link, False, mib)
                except Exception as e:      # noqa: BLE001 - the dialing end reports the failure
                    got["b_error"] = f"{type(e).__name__}: {e}"

            t = threading.Thread(target=accept, daemon=True)
            t.start()
            time.sleep(0.5)
            try:
                res = self.end(a, nets[a], link, True, mib)
            finally:
                t.join(120)
            return res
        finally:
            for fn in (lambda: [mapping[h].update(unmap={"removed": m.remove_all(), "outstanding": m.outstanding()}) for h, m in mappers.items()],
                       lambda: unmap_agents(mapping, {h for h in mapping if self.agent(h)}, self.tr, job, self.log),
                       lambda: routers_after(mapping, mappers, self.tr),
                       lambda: self.tr.close_job(job)):
                try:
                    fn()
                except Exception as e:      # noqa: BLE001 - every step of the end runs
                    self.log(f"[links] the end of the probe {job}: {type(e).__name__}: {e}")
            for host, note in sorted(mapping.items()):
                if "router_before" in note:
                    c = note.get("cleanup") or {"clean": None, "why": "the router was not read after the probe"}
                    self.cleanup.append({"host": host, "job": job, "pair": [a, b], "step": step, "ports": note.get("run_ports"), "unmap": note.get("unmap"),
                                         "error": note.get("error"), "router_before": note.get("router_before"), "router_during": note.get("router_during"),
                                         "router_after": note.get("router_after"), "cleanup": c})
                    line = cleanup_text(host, c)
                    self.log(f"[links] {job}: {line}")

    def gave_no_link(self, a: str, b: str, step: str, why: str) -> None:
        """The registry keeps that this path gave no link now, in both directions: a plan no longer reads its older record."""
        for x, y in ((a, b), (b, a)):
            try:
                self.tr.call("POST", "/api/registry/link", json={"a": x, "b": y, "path": step, "link": {"failed": why[:200], "time": time.time()}})
            except Exception as e:      # noqa: BLE001 - the answer of the probe still says it
                self.log(f"[links] {x} -> {y} on {step}: the failed probe was not written ({type(e).__name__})")

    def run(self, steps: list, mib: int = 2) -> dict:
        from .linkprobe import directed
        by_path: dict = {}
        failed: dict = {}
        t0 = time.time()
        for a, b in all_pairs(self.hosts):
            for step in steps:
                try:
                    res = self.pair(a, b, step, mib)
                except Exception as e:      # noqa: BLE001 - a step that gives no link is a result, not an error
                    failed[(a, b, step)] = why_text(str(e), step) or type(e).__name__
                    self.log(f"[links] {a} - {b} on {step}: no link ({failed[(a, b, step)]})")
                    self.gave_no_link(a, b, step, failed[(a, b, step)])
                    continue
                if res["path"] != step:
                    failed[(a, b, step)] = f"the ladder gave {res['path']}"
                    self.gave_no_link(a, b, step, failed[(a, b, step)])
                    continue
                for key, v in directed(a, b, res).items():
                    by_path.setdefault(key, {})[step] = v
                    x, y = (s.strip() for s in key.split("->"))
                    self.tr.call("POST", "/api/registry/link", json={"a": x, "b": y, "path": step, "link": v})
                p = res["probe"]
                self.log(f"[links] {a} - {b} on {step}: round trip {p['rtt_median_ns'] / 1e6:.2f} ms, {p['out']['mb_per_s']:.2f} MB/s out, "
                         f"{p['back']['mb_per_s']:.2f} MB/s back")
        return {"by_path": by_path, "failed": failed, "s": time.time() - t0, "time": time.time(), "mib": mib, "steps": steps,
                "cleanup": self.cleanup, "left": [c for c in self.cleanup if c["cleanup"].get("clean") is False]}


def main(argv=None) -> int:
    from ..engines.torch_tp.launch import PEERS
    from .client import parse
    from .netrun import parse_steps
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tracker", required=True, help="HOST:PORT of the tracker; run this on the tracker host")
    ap.add_argument("--hosts", required=True, help="host names, comma separated")
    ap.add_argument("--paths", default=None, help="the path types to measure (default lan,mapped,reverse,relay)")
    ap.add_argument("--mib", type=int, default=2)
    ap.add_argument("--peers", default=str(PEERS))
    ap.add_argument("--out", default=None, help="write the links file for plan --auto --links")
    ap.add_argument("--cleanup-out", default=None, help="write what every probe that asked a router left: the router's table before, during "
                                                        "and after, and the check (private: it holds the router's table)")
    ap.add_argument("--peers-out", default=None, help="write peers.yaml merged with the tracker's hosts, for plan --auto --peers")
    ap.add_argument("--profiles-out", default=None, help="write the compute profiles the registry holds, for plan --auto --profiles")
    ap.add_argument("--shape-key", default=None, help="with --profiles-out: the model shape key of the profiles (profile.shape_key)")
    a = ap.parse_args(argv)
    steps = parse_steps(a.paths)
    hosts = [h for h in a.hosts.split(",") if h]
    pr = Prober(parse(a.tracker), a.peers, hosts, log=lambda *x: print(*x, flush=True))
    if a.peers_out:
        from .netrun import net_peers_file
        _, agents = net_peers_file(a.peers, hosts, parse(a.tracker), a.peers_out)
        print(f"wrote {a.peers_out} (through an agent: {', '.join(agents) or 'none'})")
    if a.profiles_out:
        if not a.shape_key:
            ap.error("--profiles-out needs --shape-key")
        got = pr.tr.call("GET", "/api/registry/profiles", params={"hosts": ",".join(hosts), "shape_key": a.shape_key})
        have = {h: v.get("default") or next(iter(v.values())) for h, v in got.items() if v}
        with open(a.profiles_out, "w") as f:
            json.dump({"hosts": have, "source": f"tracker registry at {pr.tr.base}, shape {a.shape_key}, {time.strftime('%Y-%m-%d %H:%M')}"}, f, indent=1)
        print(f"wrote {a.profiles_out}: {', '.join(sorted(have)) or 'no host'}" + (f"; no profile for {', '.join(h for h in hosts if h not in have)}"
                                                                                  if len(have) < len(hosts) else ""))
    res = pr.run(steps, a.mib)
    for line in table_text(res["by_path"], res["failed"]):
        print(line)
    if a.out:
        note = (f"nocturne.net.netlinks on {time.strftime('%Y-%m-%d %H:%M')}, {a.mib} MiB each way, steps {','.join(steps)}; "
                f"a relayed link is the tracker host's link, not the pair's own")
        with open(a.out, "w") as f:
            json.dump(dict(links_file(res["by_path"], steps, note),
                           cleanup=[{k: c[k] for k in ("host", "job", "pair", "step", "ports", "cleanup")} for c in res["cleanup"]]), f, indent=1)
        print(f"wrote {a.out}")
    if a.cleanup_out:
        with open(a.cleanup_out, "w") as f:
            json.dump(res["cleanup"], f, indent=1)
        print(f"wrote {a.cleanup_out}")
    for c in res["left"]:
        print(f"warning: the probe {c['job']} ({c['pair'][0]} - {c['pair'][1]} on {c['step']}) left a port mapping on the router of {c['host']} "
              f"(ports {c['ports']}): remove it by hand; it ends with its lease")
    return 2 if res["left"] else 0 if res["by_path"] else 1


if __name__ == "__main__":
    sys.exit(main())
