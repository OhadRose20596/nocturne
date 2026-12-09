"""Connectivity for runs over the internet (session 14, docs/INTERNET.md): the ladder, the job token handshake, the
relay, port mapping, the tracker client. Standard library only, no torch. Security is deferred by ADR-009."""
import hashlib
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]


def code_hashes(package: Path = PACKAGE) -> dict:
    """sha256 of the code a host runs, per part: `engine` over engines/torch_tp/*.py (the hash a run's preflight compares)
    and `net` over net/*.py and worker_agent/*.py (the handshake, the order rules, the agent, the port mapper). An agent
    announces both; the operator compares them with its own before it asks any router for a mapping."""
    out = {}
    for key, folders in (("engine", ("engines/torch_tp",)), ("net", ("net", "worker_agent"))):
        h = hashlib.sha256()
        for d in folders:
            for f in sorted((Path(package) / d).glob("*.py")):
                h.update(f.name.encode() + f.read_bytes())
        out[key] = h.hexdigest()
    return out
