"""The join flow for the page: a thin wrapper around scripts/16_join_apply.py (invite, listen, apply). docs/JOIN.md.
The receiver is that script's own: it binds the LAN address on port 50079, no authentication (ADR-009)."""
import atexit
import re
import subprocess
import sys
from pathlib import Path

from .peers import JOIN_SCRIPT, PEERS_PATH, join_module, join_reports, load_peers, report_for
from .store import HOME

ROOT = Path(__file__).resolve().parents[2]
PEER_OK = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
LISTEN_LOG = HOME / "join_listen.log"


class JoinError(Exception):
    pass


def invite() -> dict:
    """The commands to paste on the new machine, as the join tool prints them."""
    r = subprocess.run([sys.executable, str(JOIN_SCRIPT), "invite"], capture_output=True, text=True, timeout=30, cwd=ROOT)
    text = (r.stdout + r.stderr).strip()
    cmds = [l.strip() for l in text.splitlines() if l.startswith("  ")]
    unix = next((c for c in cmds if c.startswith("curl ")), None)
    win = next((c for c in cmds if c.startswith("iwr ")), None)
    m = re.search(r"listens on (\S+):(\d+)", text)
    return {"ok": r.returncode == 0 and bool(unix), "unix": unix, "windows": win, "address": m.group(1) if m else None,
            "port": int(m.group(2)) if m else None, "text": text}


class Listener:
    """The report receiver of the join tool, as a child process of the dashboard."""

    def __init__(self):
        self.proc = None
        atexit.register(self.stop)

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> dict:
        if not self.running():
            LISTEN_LOG.parent.mkdir(parents=True, exist_ok=True)
            with LISTEN_LOG.open("w") as f:
                self.proc = subprocess.Popen([sys.executable, "-u", str(JOIN_SCRIPT), "listen"], cwd=ROOT, stdout=f,
                                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        return self.status()

    def stop(self) -> dict:
        if self.running():
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        return self.status()

    def status(self) -> dict:
        tail = LISTEN_LOG.read_text(errors="replace").splitlines()[-12:] if LISTEN_LOG.exists() else []
        return {"running": self.running(), "rc": None if self.proc is None else self.proc.poll(), "log": tail}


def inbox(peers_path: str = PEERS_PATH, limit: int = 30) -> list[dict]:
    """The received reports, newest first, each with the peer of peers.yaml it belongs to, if any."""
    peers = load_peers(peers_path)["peers"]
    out = []
    for rep in join_reports()[:limit]:
        owner = next((n for n, p in peers.items() if report_for(p, [rep])), None)
        host = re.sub(r"[^a-z0-9_-]", "", str(rep["facts"].get("host", "")).lower())[:32]
        out.append({**rep, "peer": owner, "suggest": owner or host or "peer"})
    return out


def apply(report: str, peer: str, dry_run: bool = True, force: bool = False) -> dict:
    """Apply one report to ~/.ssh/config and peers.yaml through the join tool. `report` is a file name of its inbox."""
    if not PEER_OK.fullmatch(peer or ""):
        raise JoinError("the peer name takes letters, digits, underscore and dash only")
    path = (join_module().INBOX / Path(report).name)
    if Path(report).name != report or not path.is_file():
        raise JoinError("no such report in the inbox")
    argv = [sys.executable, str(JOIN_SCRIPT), "apply", str(path), "--peer", peer, "--no-hash", "--no-enroll"]      # the page enrolls, with progress
    argv += ["--dry-run"] if dry_run else []
    argv += ["--force"] if force else []
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=300, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return {"ok": False, "rc": 124, "dry_run": dry_run, "output": "the join tool gave no answer in 300 s"}
    return {"ok": r.returncode == 0, "rc": r.returncode, "dry_run": dry_run, "output": (r.stdout + r.stderr).strip()}
