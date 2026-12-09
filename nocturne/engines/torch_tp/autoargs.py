"""The options of the partition planner (docs/PLANNER.md), shared by `plan --auto` and `hybrid_run --auto`.
No engine import: the command line can print its help where torch is not installed."""


def add_arguments(ap) -> None:
    """The planner's options, shared by `plan --auto` and `hybrid_run --auto`."""
    ap.add_argument("--hosts", default=None, help="--auto: the hosts to plan over, comma separated (names of peers.yaml)")
    ap.add_argument("--model", default=None, help="--auto: a model key of peers.yaml, or a path on the requester")
    ap.add_argument("--k", type=int, default=1, help="--auto: requests in flight to plan for (the run then uses --slots K)")
    ap.add_argument("--k-max", type=int, default=4, help="--auto: the table shows R(K) up to this K")
    ap.add_argument("--requester", default=None, help="--auto: the host with the prompt; it coordinates and holds the first stage "
                    "(default: the operator's own entry in peers.yaml)")
    ap.add_argument("--budget", default=None, help="--auto: memory budgets in GB, host=GB comma separated (default: the machine policy)")
    ap.add_argument("--allow-extra-hosts", action="store_true", help="--auto, experiments only: a group larger than the smallest "
                    "one that holds the model may be chosen for speed. The record says when it was used")
    ap.add_argument("--reprofile", action="store_true", help="--auto: measure the compute profile of every host again")
    ap.add_argument("--workload-tokens", default=None, help="--auto: a JSON file {\"requests\": [[prompt tokens, generated tokens], ...]} "
                    "in place of counting the workload's tokens")
    ap.add_argument("--profiles", default=None, help="--auto: a JSON file of host profiles in place of the benchmark")
    ap.add_argument("--links", default=None, help="--auto: a JSON file of link profiles in place of the measurement")
    ap.add_argument("--max-seq-len", type=int, default=4096, help="--auto: context length of the placement")
    ap.add_argument("--fresh", action="store_true", help="--auto: profile every host and probe every link now, as before session 14, "
                    "in place of the registry (docs/PLANNER.md section 13)")
    ap.add_argument("--no-checks", action="store_true", help="--auto: plan from the registry alone, without the checks at request time "
                    "(hosts that are off, a backtest)")
    ap.add_argument("--registry", default=None, help="--auto: the registry file (default ~/.nocturne/registry.sqlite)")
    ap.add_argument("--no-modes", action="store_true", help="--auto: a cpu or xpu host is planned in the run's dtype with chunked "
                    "weights only; without it the planner also profiles float32 and dense weights and takes the best (docs/PLANNER.md)")
