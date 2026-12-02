"""Start one recorded run for the dashboard: the operator (hybrid_run) with, optionally, a prompt list of its own.
Usage: <engine python> -m nocturne.dashboard.launch_run [--prompts-file FILE.json] <hybrid_run arguments>
The prompt list replaces hybrid_run.load_prompts in this operator process only. No engine file changes, so the engine
hash that preflight compares on every host stays the same. Such a run is compared with no reference."""
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    prompts = None
    if "--prompts-file" in argv:
        i = argv.index("--prompts-file")
        prompts = json.loads(Path(argv[i + 1]).read_text())
        del argv[i:i + 2]
    from nocturne.engines.torch_tp import hybrid_run
    if prompts is not None:
        hybrid_run.load_prompts = lambda *a, **k: prompts
        argv += ["--reference"]
    return hybrid_run.main(argv)


if __name__ == "__main__":
    sys.exit(main())
