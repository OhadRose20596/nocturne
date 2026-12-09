"""The registry of hosts, profiles and links (docs/PLANNER.md section 13). Pure Python and sqlite3, no torch."""
import hashlib
from pathlib import Path

from .freshness import COMPUTE_FILES

ENGINE_DIR = Path(__file__).resolve().parents[1] / "engines" / "torch_tp"


def compute_hash(engine_dir: Path = ENGINE_DIR) -> str:
    """sha256 over the engine files that set the time of a layer (freshness.COMPUTE_FILES): what a profile is tied to."""
    h = hashlib.sha256()
    for name in sorted(COMPUTE_FILES):
        h.update(name.encode() + (Path(engine_dir) / name).read_bytes())
    return h.hexdigest()
