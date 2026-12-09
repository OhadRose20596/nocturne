"""The operator of a run (session 10, part B): the machine that holds peers.yaml and has ssh to every host. It is not a
role in the engine. It starts one rank process per rank on its host, starts the coordinator process on the host the
placement names (coordinate.py), streams its log, and collects every host's run files. It never loads the model.
The coordinator process prints a sign of life every 20 s (coordinate.ALIVE_MARK). When none arrives for `stall_s` the
operator ends it, records why, and still collects and cleans up. That is a liveness check, not a time limit on the run.
A host is reached over ssh when its peers.yaml entry has `ssh`, else with a local shell. Each host writes its run files
under ~/.nocturne/runs/<tag> (or peers.<host>.run_root/<tag>); a host without ssh writes straight into the run folder.
Ports accept any peer: security is deferred by ADR-009. Listen addresses come from peers.yaml, never 0.0.0.0."""
import io
import json
import os
import re
import shlex
import signal
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import yaml

from ...bench.runner import SSH_OPTS, Runner
from .coordinate import ALIVE_MARK, PLAN_MARK
from .devices import BACKEND_DEVICE, shared_ram
from .launch import PEERS, host_addrs, load_peers, model_dir_of
from .plan import coordinator_host, listen_addrs, placement_from_dict, slots

TAG_OK = re.compile(r"[A-Za-z0-9._-]+")
STALL_S = 300.0
COLD_ROOT = "~/.nocturne/cache_cold"


def valid_tag(tag) -> bool:
    """A run tag names a folder on every host and is part of shell commands: a plain name, the whole string, and not
    a directory reference."""
    return isinstance(tag, str) and TAG_OK.fullmatch(tag) is not None and tag not in (".", "..")


def fill_devices(y: dict, peers: dict) -> dict:
    """A rank without `device` gets the device of its host's `backend` in peers.yaml (the planner's own default is mps,
    which is wrong on a CUDA host). A cpu rank without `threads` takes the `threads` of its host's entry, when the
    entry has one (session 13). Returns the same dict."""
    for st in y.get("stages") or []:
        for r in st.get("ranks") or []:
            peer = (peers.get("peers") or {}).get(r.get("host")) or {}
            if not r.get("device"):
                be = str(peer.get("backend") or "").lower()
                if be not in BACKEND_DEVICE:
                    raise ValueError(f"rank on {r.get('host')} has no device, and peers.yaml gives the host no backend (metal, cuda, xpu, cpu)")
                r["device"] = BACKEND_DEVICE[be]
            if peer.get("threads") and r.get("threads") is None and str(r["device"]).split(":")[0] == "cpu":
                r["threads"] = int(peer["threads"])
    return y


def shell_path(p: str) -> str:
    """Quote a path for a remote shell, keeping a leading ~/ expandable."""
    return "~/" + shlex.quote(p[2:]) if p.startswith("~/") else shlex.quote(p)


def shell_argv(peer: dict, cmd: str) -> list[str]:
    if peer.get("ssh"):
        return ["ssh", *SSH_OPTS, peer["ssh"], cmd]
    return ["bash", "-lc", cmd]


def kill_argv(tag: str, force: bool = False) -> list[str]:
    """pkill for every process of one run. `--` ends pkill's own options (the pattern starts with two dashes), and the
    pattern ends at a space or at the end, so tag X_r1 does not match the processes of X_r13. `force` sends SIGKILL:
    a stopped process, or one inside a long C call, does not act on SIGTERM."""
    return ["pkill"] + (["-9"] if force else []) + ["-f", "--", f"--tag {re.escape(tag)}( |$)"]


EXTRACT_MEMBERS = 4096
EXTRACT_BYTES = 2 << 30


def rank_files(names: list) -> set:
    """The files a rank writes into its run folder: its log, its timeline, its sampler rows."""
    safe = [n.replace("/", "_") for n in names]
    return {f for n in safe for f in (f"rank_{n}.log", f"timeline_{n}.jsonl.gz", f"samples_rank_{n}.jsonl.gz")}


def safe_extract(data: bytes, dest: Path, allow: set | None = None, overwrite: bool = True, extras: Path | None = None,
                 max_members: int = EXTRACT_MEMBERS, max_bytes: int = EXTRACT_BYTES, refused: list | None = None) -> list[str]:
    """Unpack a plain tar stream of plain files into dest. Names with a path, links, devices and sparse files are skipped;
    a compressed stream is not read. The whole archive is checked before a byte is written: more members than max_members,
    or more bytes after unpacking than max_bytes, and nothing is written (ValueError).
    `allow`: the only names that go into dest (the files of one host's ranks); every other plain file goes into `extras`
    (a folder of that host alone) or is skipped. `overwrite` False: a file that exists is kept, in dest and in extras.
    `refused`: gets (name, reason) for what was not written. Returns the names written into dest."""
    out, refused = [], refused if refused is not None else []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        members = tf.getmembers()
        if len(members) > max_members:
            raise ValueError(f"the archive holds {len(members)} members, more than {max_members}: nothing was unpacked")
        plain = []
        for m in members:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if not m.isfile() or m.type == tarfile.GNUTYPE_SPARSE or getattr(m, "sparse", None) or not name or "/" in name or name.startswith("."):
                if name not in ("", "."):
                    refused.append((m.name, "not a plain file with a plain name"))
                continue
            plain.append((m, name))
        total = sum(m.size for m, _ in plain)
        if total > max_bytes:
            raise ValueError(f"the archive unpacks to {total} bytes, more than {max_bytes}: nothing was unpacked")
        for m, name in plain:
            where = dest if allow is None or name in allow else extras
            if where is None:
                refused.append((name, "not a file of this host's ranks"))
                continue
            f = where / name
            if not overwrite and (f.exists() or f.is_symlink()):
                refused.append((name, "a file of that name exists and is kept"))
                continue
            body = tf.extractfile(m).read(m.size + 1)
            if len(body) != m.size:
                refused.append((name, "its size is not the size its header names"))
                continue
            where.mkdir(parents=True, exist_ok=True)
            f.write_bytes(body)
            if where is dest:
                out.append(name)
    return sorted(out)


class Operator:
    def __init__(self, placement_path: str, peers_path: str = PEERS, run_dir: str | Path = ".", tag: str | None = None, log=print,
                 ship_weights: bool = False, cache_dir: str | None = None, runner: Runner | None = None,
                 cold_cache: bool = False):
        self.log = log
        self.placement_path = placement_path
        self.peers = load_peers(peers_path)
        self.yaml = fill_devices(yaml.safe_load(Path(placement_path).read_text()), self.peers)
        self.placement = placement_from_dict(self.yaml)
        self.slots = slots(self.placement)
        self.coord = coordinator_host(self.placement)
        self.hosts = host_addrs(self.peers, sorted({s.host for s in self.slots}))
        self.listen = listen_addrs(self.slots, self.hosts)
        self.model_dir = model_dir_of(self.placement.model, self.peers, self.coord)
        self.tag = tag or f"hyb{int(time.time())}"
        if not valid_tag(self.tag):
            raise ValueError(f"run tag {self.tag!r}: letters, digits, dot, underscore and dash only (it names folders on every host)")
        self.run_dir = Path(run_dir)
        self.ship_weights, self.cache_dir = ship_weights, cache_dir
        # --cold-cache: every rank process gets a cache folder of its own run, removed afterwards. The coordinator keeps
        # its usual folder: it holds only the hashes of the model file, not slices.
        # a cold cache folder is owned by this invocation: two runs with one run id (two sessions, two operators) never share it
        self.cold_dir = f"{COLD_ROOT}/{self.tag}.{os.urandom(4).hex()}" if cold_cache else None
        self.rank_cache_dir = self.cold_dir if cold_cache else cache_dir
        self.cold_cache = cold_cache
        self.runner = runner or Runner(echo=False)
        self.procs: list = []
        self.coord_proc = None
        self.stalled: str | None = None

    # ---- hosts ----------------------------------------------------------------------------------------------------------
    def shell_slots(self) -> list:
        """The rank slots this operator starts over a shell: all of them. In net mode (nocturne/net/netrun.py) the ranks
        of a host that is reached through its worker agent are left out."""
        return self.slots[1:]

    def shell_hosts(self) -> list:
        return sorted({s.host for s in self.slots})

    def peer(self, host: str) -> dict:
        return dict(self.peers["peers"][host], name=host)

    _peer = peer

    def python(self, host: str) -> str:
        return self.peer(host).get("python") or "python3"

    def host_dir(self, host: str) -> str:
        """Where a host writes its run files."""
        p = self.peer(host)
        if p.get("run_root"):
            return f"{str(p['run_root']).rstrip('/')}/{self.tag}"
        return f"~/.nocturne/runs/{self.tag}" if p.get("ssh") else str(self.run_dir)

    def collected_hosts(self) -> list[str]:
        return sorted({s.host for s in self.slots if self.host_dir(s.host) != str(self.run_dir)})

    def sh(self, host: str, cmd: str, timeout: float = 120, stdin: bytes | None = None) -> subprocess.CompletedProcess:
        """One shell command on a host; stdout and stderr as bytes. Logged like every other command."""
        peer = self.peer(host)
        full = shell_argv(peer, cmd)
        self.runner._record(peer, full)
        if self.runner.dry_run:
            return subprocess.CompletedProcess(full, 0, b"", b"")
        return subprocess.run(full, input=stdin, capture_output=True, timeout=timeout)

    def hostname(self, host: str) -> str | None:
        """The name the host gives itself now (a Mac's changes with the network); the peers.yaml entry when it does not answer."""
        try:
            r = self.sh(host, "hostname", 20)
        except (OSError, subprocess.SubprocessError):
            return self.peer(host).get("host")
        name = r.stdout.decode(errors="replace").strip().splitlines()[-1:] if r.returncode == 0 and r.stdout else []
        return name[0] if name else self.peer(host).get("host")

    # ---- shared RAM hosts (session 13) --------------------------------------------------------------------------------
    def shared_ram_hosts(self) -> dict:
        """{host: device} of every host with a cpu or xpu rank: its ranks live in the system RAM."""
        return {s.host: s.device for s in self.slots if shared_ram(s.device)}

    def apply(self, host_budget_gb: dict | None = None, compute_dtype: dict | None = None) -> None:
        """Write what the preflight of the shared RAM hosts found into the placement of this run: a host budget for a
        host the placement gives none, and a compute dtype for the cpu and xpu ranks of a host that name none."""
        if host_budget_gb:
            hb = dict(self.yaml.get("host_budget_gb") or {})
            for h, gb in host_budget_gb.items():
                hb.setdefault(h, gb)
            self.yaml["host_budget_gb"] = hb
        for st in self.yaml.get("stages") or []:
            for r in st.get("ranks") or []:
                cd = (compute_dtype or {}).get(r.get("host"))
                if cd and not r.get("compute_dtype") and shared_ram(r["device"]):
                    r["compute_dtype"] = cd
        self.placement = placement_from_dict(self.yaml)

    # ---- job and plan ---------------------------------------------------------------------------------------------------
    def job(self, prompts: list[dict], **opts) -> dict:
        return {"run_id": self.tag, "tag": self.tag, "coordinator": self.coord, "coordinator_hostname": self.hostname(self.coord),
                "placement": self.yaml, "model_dir": self.model_dir, "hosts": self.hosts, "prompts": prompts,
                "ship_weights": self.ship_weights, "cache_dir": self.cache_dir, **opts}

    def job_path(self) -> str:
        return f"{self.host_dir(self.coord)}/job.json"

    def push_job(self, job: dict) -> None:
        d = shell_path(self.host_dir(self.coord))
        r = self.sh(self.coord, f"mkdir -p {d} && cat > {d}/job.json", 60, json.dumps(job, indent=1).encode())
        if r.returncode:
            raise RuntimeError(f"writing the job file on {self.coord} failed: {r.stderr.decode(errors='replace')[-300:]}")

    def coordinate_argv(self, plan_only: bool = False) -> list[str]:
        return [self.python(self.coord), "-u", "-m", "nocturne.engines.torch_tp.coordinate", "--job", self.job_path(), "--tag", self.tag] + \
               (["--plan-only"] if plan_only else [])

    def plan(self) -> dict:
        """Ask the coordinator host for the plan (it has the model). {"ok": bool, "specs" | "error", ...}."""
        r = self.runner.run(self.peer(self.coord), self.coordinate_argv(plan_only=True), timeout=600)
        if self.runner.dry_run:
            return {"ok": True, "specs": [], "frames_predicted": {}}
        for line in reversed((r.stdout or "").splitlines()):
            if line.startswith(PLAN_MARK):
                return json.loads(line[len(PLAN_MARK):])
        return {"ok": False, "fatal": True, "error": f"no plan from {self.coord} (rc {r.returncode}): {(r.stderr or r.stdout or '')[-400:]}"}

    # ---- processes ------------------------------------------------------------------------------------------------------
    def rank_argv(self, s) -> list[str]:
        argv = [self.python(s.host), "-u", "-m", "nocturne.engines.torch_tp", "rank", "--listen", ",".join(self.listen[s.gid]),
                "--port", str(s.port), "--device", s.device, "--name", s.name, "--tag", self.tag, "--run-dir", self.host_dir(s.host)]
        if not self.ship_weights:
            argv += ["--model", model_dir_of(self.placement.model, self.peers, s.host)]
        if self.rank_cache_dir:
            argv += ["--cache-dir", self.rank_cache_dir]
        return argv

    def remove_cold_cache(self, measure: bool = True) -> dict:
        """Delete the cold cache folder of this invocation on every host that ran a rank process. Only the folder this
        operator made up: COLD_ROOT/<tag>.<8 hex digits>, a plain name. Returns per host the bytes it held and whether it is gone."""
        name = (self.cold_dir or "").rsplit("/", 1)[-1]
        if not valid_tag(self.tag) or not valid_tag(name) or not name.startswith(self.tag + ".") or self.cold_dir != f"{COLD_ROOT}/{name}":
            return {}
        d = shell_path(self.cold_dir)
        out = {}
        for host in sorted({s.host for s in self.shell_slots()}):
            try:
                r = self.sh(host, f"if [ -d {d} ]; then du -sk {d} | cut -f1; rm -rf -- {d}; fi; [ ! -e {d} ] && echo GONE", 300)
                lines = r.stdout.decode(errors="replace").split()
                kb = int(lines[0]) if measure and lines and lines[0].isdigit() else None
                out[host] = {"bytes": kb * 1024 if kb is not None else None, "removed": "GONE" in lines}
            except (OSError, subprocess.SubprocessError) as e:
                out[host] = {"bytes": None, "removed": False, "error": f"{type(e).__name__}: {e}"}
        return out

    @staticmethod
    def _stamp(pipe, path: Path, echo=None) -> None:
        with path.open("a") as f:
            for line in pipe:
                f.write(f"{time.strftime('%H:%M:%S')} {line}")
                f.flush()
                if echo:
                    echo(line.rstrip("\n"))

    def rank_log(self, s) -> Path:
        return self.run_dir / f"rank_{s.name.replace('/', '_')}.log"

    def start_ranks(self, wait_s: float = 180.0) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for s in self.shell_slots():
            p = self.runner.spawn(self.peer(s.host), self.rank_argv(s), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if p is None:
                continue
            self.procs.append((s, p))
            threading.Thread(target=self._stamp, args=(p.stdout, self.rank_log(s)), daemon=True).start()
        t0 = time.time()
        for s, p in self.procs:       # every rank prints "listening on" once its sockets are open
            path = self.rank_log(s)
            while True:
                if p.poll() is not None:
                    raise RuntimeError(f"rank {s.name} exited rc={p.returncode} at start; see {path}")
                if path.exists() and "listening on" in path.read_text(errors="replace"):
                    break
                if time.time() - t0 > wait_s:
                    raise RuntimeError(f"rank {s.name} on {s.host} did not open its port in {wait_s:.0f} s; see {path}")
                time.sleep(0.3)

    def run_coordinator(self, stall_s: float | None = STALL_S) -> int | None:
        """Start the coordinator process on its host and wait for it. Its output goes to the operator's log.
        The process is watched apart from its output: when it gives no sign of life (no line, no ALIVE mark) for
        `stall_s`, it is ended, `self.stalled` says why, and None is returned. 0 or None for `stall_s` waits for ever."""
        p = self.runner.spawn(self.peer(self.coord), self.coordinate_argv(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if p is None:
            return 0
        self.coord_proc = p
        last = [time.time()]

        def reader():
            for line in p.stdout:
                last[0] = time.time()
                if not line.startswith(ALIVE_MARK):
                    self.log(line.rstrip("\n"))

        t = threading.Thread(target=reader, daemon=True)
        t.start()
        while p.poll() is None:
            if stall_s and time.time() - last[0] > stall_s:
                self.stalled = (f"no sign of life from the coordinator process on {self.coord} for {stall_s:.0f} s "
                                f"(no output and no heartbeat): it hangs, was stopped, or its host left the network")
                self.log(f"[run] {self.stalled}; ending it")
                Runner._signal_group(p, signal.SIGKILL)
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                return None
            time.sleep(0.25)
        t.join(timeout=5)
        return p.returncode

    def wait_ranks(self, timeout_s: float = 60.0) -> list[str]:
        """Wait until every rank process has ended (each writes its timeline files as it exits). Returns the names of
        the ranks still running at the timeout."""
        t0 = time.time()
        while time.time() - t0 < timeout_s and any(p.poll() is None for _, p in self.procs):
            time.sleep(0.2)
        return [s.name for s, p in self.procs if p.poll() is None]

    def collect(self) -> dict[str, list[str]]:
        """Copy every other host's run files into the run folder (a tar stream over the same shell). Call it after
        wait_ranks: tar reports a file that changes while it is read."""
        got = {}
        for host in self.collected_hosts():
            d = shell_path(self.host_dir(host))
            try:
                r = self.sh(host, f"cd {d} 2>/dev/null && tar -cf - .", 600)
                if not r.stdout:
                    self.log(f"[run] no run files from {host} ({self.host_dir(host)}): {r.stderr.decode(errors='replace')[-200:]}")
                    got[host] = []
                    continue
                if r.returncode:      # GNU tar ends with 1 when a file changed while it was read; keep what arrived and say so
                    self.log(f"[run] tar on {host} ended with rc {r.returncode}: {r.stderr.decode(errors='replace').strip()[-200:]}")
                got[host] = safe_extract(r.stdout, self.run_dir)
            except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as e:      # a host that fails here must not lose the others
                self.log(f"[run] collecting the run files of {host} failed: {type(e).__name__}: {e}")
                got[host] = []
        return got

    def commands(self) -> list[dict]:
        return self.runner.as_records()

    def stop(self) -> None:
        t0 = time.time()
        for s, p in self.procs:
            while p.poll() is None and time.time() - t0 < 15:
                time.sleep(0.2)
        self.runner.stop_all()
        found = []
        for h in self.shell_hosts():
            try:
                r = self.runner.run(self.peer(h), kill_argv(self.tag), timeout=30)
            except (OSError, subprocess.SubprocessError) as e:      # one host that does not answer must not skip the others
                self.log(f"[run] pkill on {h} did not run: {type(e).__name__}: {e}")
                continue
            if r.returncode not in (0, 1):
                self.log(f"[run] pkill on {h} failed (rc {r.returncode}): {(r.stderr or '').strip()[-200:]}")
            elif r.returncode == 0 and not self.runner.dry_run:
                found.append(h)
        if found:           # something was still alive: give it a moment to exit cleanly, then SIGKILL what ignores SIGTERM
            time.sleep(2.0)
            for h in found:
                try:
                    self.runner.run(self.peer(h), kill_argv(self.tag, force=True), timeout=30)
                except (OSError, subprocess.SubprocessError):
                    pass
