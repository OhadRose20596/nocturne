"""CLI. worker: rank >= 1 service bound to a chosen address (never 0.0.0.0). serve: rank 0 with HTTP on 127.0.0.1.
compare: greedy output against transformers generate (stage 1 and 2 of the B1t plan).
  python -m nocturne.engines.torch_tp worker --bind <addr> --port 50053 --model <dir> --rank 1 --world 2
  python -m nocturne.engines.torch_tp serve --model <dir> --world 2 --peer <addr>:50053 --port 8092 --max-seq-len 4096
  python -m nocturne.engines.torch_tp compare --model <dir> --world 1 --n 20
  python -m nocturne.engines.torch_tp.microbench listen|run ...   (transport exchange benchmark, no model)
Session 6, hybrid placement (stages of TP groups; README "Placement file"):
  python -m nocturne.engines.torch_tp plan --placement <yaml> [--force]          planner table and frame formula
  python -m nocturne.engines.torch_tp plan --auto --hosts m5,air,gtx --model <key> --k 3 [--out DIR]   the partition planner (docs/PLANNER.md)
  python -m nocturne.engines.torch_tp launch --placement <yaml> --port 8092       start every rank, serve HTTP
  python -m nocturne.engines.torch_tp rank --listen <addr[,addr]> --port N [--model <dir>] --device mps   (started by the operator)
  python -m nocturne.engines.torch_tp.coordinate --job <job.json>   (the coordinator of a recorded run, started by hybrid_run)"""
import argparse
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--bind", required=True); w.add_argument("--port", type=int, default=50053)
    w.add_argument("--model", required=True); w.add_argument("--rank", type=int, default=1); w.add_argument("--world", type=int, default=2)
    w.add_argument("--device")
    s = sub.add_parser("serve")
    s.add_argument("--model", required=True); s.add_argument("--world", type=int, default=1); s.add_argument("--peer")
    s.add_argument("--host", default="127.0.0.1"); s.add_argument("--port", type=int, default=8092)
    s.add_argument("--max-seq-len", type=int, default=4096); s.add_argument("--device")
    s.add_argument("--trace-allreduce", action="store_true", help="per stage timing of every all-reduce, summary in /metrics")
    s.add_argument("--reduce-dtype", choices=["bfloat16", "float32"], default="bfloat16",
                   help="where the two partials are summed: bf16 add, or fp32 add rounded once (both ranks follow)")
    s.add_argument("--progress-every", type=int, default=16, help="a decode log line every N tokens (0: none)")
    c = sub.add_parser("compare")
    c.add_argument("--model", required=True); c.add_argument("--world", type=int, default=1); c.add_argument("--peer")
    c.add_argument("--n", type=int, default=20); c.add_argument("--max-tokens", type=int, default=64)
    c.add_argument("--max-seq-len", type=int, default=4096); c.add_argument("--device")
    r = sub.add_parser("rank")
    r.add_argument("--listen", required=True, help="comma separated addresses chosen on purpose (never 0.0.0.0)")
    r.add_argument("--port", type=int, required=True); r.add_argument("--device")
    r.add_argument("--model", default=None, help="local weights; leave out when the coordinator ships them")
    r.add_argument("--name", default=""); r.add_argument("--tag", default="", help="run tag, lets the launcher find the process")
    r.add_argument("--run-dir", default=None, help="where this rank writes its timeline files")
    r.add_argument("--cache-dir", default=None, help="slice cache for shipped weights (default ~/.nocturne/cache)")
    r.add_argument("--net", default=None, help="net mode (docs/INTERNET.md): a JSON file with the job, the tracker and this rank's "
                   "ladder candidates; the links then come through the ladder. Security is deferred by ADR-009")
    pl = sub.add_parser("plan")
    pl.add_argument("--placement", default=None); pl.add_argument("--peers", default="~/.nocturne/peers.yaml")
    pl.add_argument("--force", action="store_true", help="print the plan even when a rank is over its budget")
    pl.add_argument("--auto", action="store_true", help="the partition planner (docs/PLANNER.md): profile the hosts, build the "
                    "candidate table and choose a placement; needs --hosts and --model")
    pl.add_argument("--out", default=None, help="--auto: where plan_table.json, .csv, .md and placement_auto.yaml go (default: here)")
    pl.add_argument("--workload", default=None, help="--auto: the workload file the rate is predicted for")
    pl.add_argument("--tracker", default=None, help="--auto: HOST:PORT of the tracker on this machine, for hosts with a worker agent "
                    "(docs/INTERNET.md). Security is deferred by ADR-009")
    pl.add_argument("--paths", default=None, help="--auto with --tracker: the ladder steps a run would have on (default lan,mapped,reverse,relay)")
    from .autoargs import add_arguments
    add_arguments(pl)
    la = sub.add_parser("launch")
    la.add_argument("--placement", required=True); la.add_argument("--peers", default="~/.nocturne/peers.yaml")
    la.add_argument("--port", type=int, default=8092); la.add_argument("--log-dir")
    la.add_argument("--force", action="store_true", help="skip the planner's budget check (the ranks still enforce it)")
    a = ap.parse_args(argv)
    if a.cmd == "rank":
        import os
        from .coordinate import exit_on_sigterm
        from .hybrid import rank_main
        exit_on_sigterm()
        extra = {}
        if a.net:
            import json
            with open(os.path.expanduser(a.net)) as f:
                extra["net"] = json.load(f)
        return rank_main(a.listen.split(","), a.port, os.path.expanduser(a.model) if a.model else None, a.device,
                         run_dir=os.path.expanduser(a.run_dir) if a.run_dir else None,
                         cache_dir=os.path.expanduser(a.cache_dir) if a.cache_dir else None, **extra)
    if a.cmd == "plan" and a.auto:
        from .autoplan import plan_main
        return plan_main(a)
    if a.cmd == "plan":
        if not a.placement:
            ap.error("plan needs --placement, or --auto with --hosts and --model")
        import os
        from .config import load_config
        from .launch import load_peers, model_dir_of
        from .plan import Dims, PlanError, format_plan, placement_from_dict, plan
        import yaml
        p = placement_from_dict(yaml.safe_load(open(a.placement)))
        import socket
        peers = load_peers(a.peers)
        me = socket.gethostname().split(".")[0].lower()
        here = next((n for n, v in (peers.get("peers") or {}).items() if str(v.get("host", "")).split(".")[0].lower() == me), None)
        path = os.path.expanduser(model_dir_of(p.model, peers, here))
        cfg = load_config(path)
        from .gguf_source import weight_meta
        cfg = Dims.of(cfg, weight_meta(path))
        try:
            specs = plan(cfg, p)
        except PlanError as e:
            print(f"rejected: {e}")
            if not a.force:
                return 2
            specs = plan(cfg, p, check_budget=False)
        print(format_plan(specs, cfg, p.host_budget_gb))
        return 0
    if a.cmd == "launch":
        from .gguf_source import load_tokenizer
        from .launch import Launch
        from .server import serve
        L = Launch(a.placement, a.peers, a.log_dir, force=a.force)
        eng = L.start()
        tok = load_tokenizer(L.local_model_dir)
        srv = serve(eng, tok, "127.0.0.1", a.port, model_name=L.placement.model)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            L.stop()
        return 0
    if a.cmd == "worker":
        from .engine import serve_rank
        serve_rank(a.model, a.rank, a.world, a.bind, a.port, a.device)
        return 0
    if a.cmd == "serve":
        from .gguf_source import load_tokenizer
        from .engine import Rank0
        from .server import serve
        eng = Rank0(a.model, a.world, a.max_seq_len, a.device, a.peer, trace_allreduce=a.trace_allreduce,
                    reduce_dtype=a.reduce_dtype, progress_every=a.progress_every)
        tok = load_tokenizer(a.model)
        srv = serve(eng, tok, a.host, a.port, model_name=a.model.rstrip("/").rsplit("/", 1)[-1])
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            eng.shutdown()
        return 0
    if a.cmd == "compare":
        from .compare import run
        return run(a.model, a.world, a.peer, a.n, a.max_tokens, a.device, a.max_seq_len)


if __name__ == "__main__":
    sys.exit(main())
