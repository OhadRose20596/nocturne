"""The coordinator side of one recorded run (session 10, part B). Runs on the host the placement names, on macOS or Linux.
Usage: python -m nocturne.engines.torch_tp.coordinate --job <dir>/job.json [--plan-only] [--tag T]
It reads a job file written by the operator (hybrid_run on any machine), plans with the model file of this host, links to
the rank processes the operator started, runs the prompts, and writes coordinator_record.json and first_logits.npz next
to the job file. Only this process needs the model file and the tokenizer. docs/ENGINE_DESIGN.md has the whole flow.
Session 11: `warmup` in the job is a list of short requests that run before the counted ones (marked in `requests`,
outside every counter difference); `link_probe` asks for the link probe (probe.py). Both are absent by default."""
import argparse
import json
import os
import socket
import sys
import time
import traceback
from pathlib import Path

PLAN_MARK = "PLAN_JSON "
ALIVE_MARK = "ALIVE "
ALIVE_S = 20.0


def start_heartbeat(interval_s: float = ALIVE_S, out=None):
    """A thread that prints one ALIVE line per interval, whatever the main thread does. The operator reads it as the
    sign that this process and the way to it are alive; it says nothing about progress and is not a time limit."""
    import threading
    stop = threading.Event()

    def beat():
        while not stop.wait(interval_s):
            print(f"{ALIVE_MARK}{time.time():.0f}", file=out, flush=True)

    threading.Thread(target=beat, daemon=True).start()
    return stop


def short_hostname() -> str:
    return socket.gethostname().split(".")[0]


def check_host(job: dict, hostname: str | None = None) -> None:
    """The coordinator must run on the host the placement names (peers.<host>.host is its hostname)."""
    want = job.get("coordinator_hostname")
    me = hostname or short_hostname()
    if want and want.split(".")[0].lower() != me.lower():
        raise RuntimeError(f"the coordinator host is {job.get('coordinator')} ({want}); this machine is {me}")


def model_info(job: dict):
    """(placement, model path on this host, config, dims). Needs the model file."""
    from .config import load_config
    from .gguf_source import weight_meta
    from .plan import Dims, Placement, placement_from_dict
    p = placement_from_dict(job["placement"])
    if job.get("reduce_dtype"):
        p = Placement(**{**p.__dict__, "reduce_dtype": job["reduce_dtype"]})
    if job.get("resident"):             # hybrid_run --resident: for every rank that names none (session 13)
        p = Placement(**{**p.__dict__, "resident": job["resident"]})
    path = os.path.expanduser(job["model_dir"])
    cfg = load_config(path)
    return p, path, cfg, Dims.of(cfg, weight_meta(path))


def plan_job(job: dict) -> dict:
    """The planner's answer for a job: the rank specs and the predicted frames, or the rejection text."""
    from .plan import PlanError, format_plan, frames_per_step, host_totals, plan
    p, path, cfg, dims = model_info(job)
    try:
        ov = overlap_options(job)
        specs = plan(dims, p, check_budget=not job.get("force"), kv_slots=ov["slots"], pair=ov["tp_interleave"] == 2)
    except PlanError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "specs": [s.to_json() for s in specs], "frames_predicted": frames_per_step(specs), "model_dir": path,
            "reduce_dtype": p.reduce_dtype, "table": format_plan(specs, dims, p.host_budget_gb), "planner_host": short_hostname(),
            "hosts": host_totals(specs, p.host_budget_gb)}


def run_job(job: dict, run_dir: str | Path, log=print) -> dict:
    """Plan, link, run the prompts, measure. Returns the coordinator record (also written to coordinator_record.json)."""
    import numpy as np
    import torch
    from .engine import chat_ids
    from .gguf_source import load_tokenizer
    from .hybrid import Coordinator, RankFailed, data_frames, decode_frames
    from .plan import PlanError, chunk_ranges, frames_per_step, frames_prefill, host_totals, listen_addrs, plan
    from .recorder import phase_span
    from . import clock
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    rec = {"outcome": None, "host": short_hostname(), "torch_coordinator": torch.__version__, "pid": os.getpid(),
           "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}

    def save():
        (run_dir / "coordinator_record.json").write_text(json.dumps(rec, indent=1, default=str))

    co = None
    try:
        check_host(job)
        p, path, cfg, dims = model_info(job)
        ov = overlap_options(job)
        specs = plan(dims, p, check_budget=not job.get("force"), kv_slots=ov["slots"], pair=ov["tp_interleave"] == 2)
        rec["planned"] = [s.to_json() for s in specs]
        rec["planned_hosts"] = host_totals(specs, p.host_budget_gb)
        rec["overlap"] = ov
        rec["reduce_dtype"] = p.reduce_dtype
        pred = frames_per_step(specs)
        rec["frames"] = {"predicted": pred}
        t0 = time.time()
        net = net_args(job)
        co = Coordinator(specs, path, job["hosts"], net.pop("listen", None) or listen_addrs(specs, job["hosts"])[0], p.max_seq_len,
                         p.reduce_dtype, p.prefill_max,
                         device=specs[0].device, log=log, enforce_budget=True, mps_fraction_cap=bool(job.get("mps_fraction_cap")),
                         dtype=job.get("dtype") or "bfloat16", timeline=bool(job.get("timeline")), run_dir=str(run_dir),
                         run_tag=job.get("tag"), slots=ov["slots"], async_send=ov["async_send"],
                         link_probe_mib=link_probe_mib(job), **shipping_args(job), **net)
        rec["load_s"] = time.time() - t0
        if co.paths:
            rec["paths"] = co.paths
        if co.ship_only:                    # --ship-only ends here: the slices are in every rank's cache
            rec["outcome"] = "shipped"
            return rec
        if co.link_probe is not None:
            rec["link_probe"] = co.link_probe
        warm = list(job.get("warmup") or [])
        tok = None
        if any("prompt" in q for q in job["prompts"] + warm):
            with phase_span(co.rank.rec, "tokenizer"):
                tok = load_tokenizer(os.path.expanduser(job["tokenizer_dir"]) if job.get("tokenizer_dir") else path)
        ids_of = lambda q: [int(x) for x in q["ids"]] if "ids" in q else chat_ids(tok, [{"role": "user", "content": q["prompt"]}])
        if warm:            # before the first counter snapshot: no frame, step or token of it is in any number below
            rec["warmup"] = run_warmup(co, warm, [ids_of(q) for q in warm], ov, phase_span)
            log(f"[run] warm-up: {rec['warmup']['n']} requests, {rec['warmup']['tokens']} tokens, {rec['warmup']['s']:.1f} s (not counted)")
        m0 = co.metrics()
        out, logits = [], {}
        all_ids = [ids_of(q) for q in job["prompts"]]
        chunks_of = [len(chunk_ranges(len(ids), ov["prefill_chunk"])) for ids in all_ids]
        t_gen = time.time()
        if ov["on"]:        # several requests in flight, chunks or pairs: the scheduler takes all prompts at once
            many = co.generate_many([{"ids": ids, "max_tokens": int(q["n"]), "ignore_eos": bool(q.get("ignore_eos")), "rid": q["id"],
                                      "first_logits": True} for q, ids in zip(job["prompts"], all_ids)],
                                    prefill_chunk=ov["prefill_chunk"], tp_interleave=ov["tp_interleave"])
        for k, (q, ids) in enumerate(zip(job["prompts"], all_ids)):
            res = many[k] if ov["on"] else co.generate(ids, int(q["n"]), ignore_eos=bool(q.get("ignore_eos")), rid=q["id"], first_logits=True)
            logits[q["id"]] = res["first_logits"].numpy().astype(np.float32)
            item = {"id": q["id"], "kind": q.get("kind", "eval"), "prompt_n": len(ids), "tokens": res["tokens"],
                    "finish": res["finish_reason"], "ms_per_step": res["timings"]["predicted_per_token_ms"], "text": None}
            if ov["on"]:
                item.update({"slot": res["slot"], "chunks": res["chunks"], "t0": res["t0"], "t1": res["t1"]})
            if tok is not None:
                keep = res["tokens"] if q.get("ignore_eos") else [t for t in res["tokens"][:int(q.get("cap") or q["n"])] if t not in cfg.eos_token_ids]
                item["text"] = tok.decode(keep, skip_special_tokens=True)
            out.append(item)
            log(f"[run] {q['id']}: {len(res['tokens'])} tokens")
        wall = time.time() - t_gen
        t_res = clock.now_ns() if co.rank.rec else 0          # after the last token: the counters, the frame checks and the logits file
        m1 = co.metrics()
        if ov["on"]:        # how the scheduler really ran: steps in pairs, steps alone, the most units in flight at once
            rec["overlap"] = dict(ov, **co.schedule)
        if warm:            # what the counted requests did and the warm-up did not
            rec["warmup"]["not_exercised"] = warmup_gaps(rec["warmup"], co.schedule if ov["on"] else {}, max(chunks_of))
            for note in rec["warmup"]["not_exercised"]:
                log(f"[run] warm-up note: {note}")
        n_tok = sum(len(o["tokens"]) for o in out)
        rec["throughput"] = {"wall_s": wall, "tokens": n_tok, "tokens_per_s": n_tok / wall if wall > 0 else None,
                             "note": "all prompts, prefill included; background (T1)"}
        chunks = chunks_of
        pre_pred = sum(frames_prefill(specs, c) for c in chunks)
        pre_meas = (data_frames(m1) - data_frames(m0)) - (decode_frames(m1)["sent_frames"] - decode_frames(m0)["sent_frames"])
        rec["frames"].update({"prefill_predicted": pre_pred, "prefill_measured": pre_meas, "prefill_holds": pre_pred == pre_meas,
                              "prefill_chunks": chunks})
        steps = m1["decode_steps"] - m0["decode_steps"]
        f0, f1 = decode_frames(m0), decode_frames(m1)
        rec["frames"].update({"decode_steps": steps, "measured_per_step": (f1["sent_frames"] - f0["sent_frames"]) / steps if steps else None,
                              "bytes_per_step": (f1["sent_bytes"] - f0["sent_bytes"]) / steps if steps else None,
                              "per_link_per_step": {k: {kk: (v[kk] - f0["per_link"].get(k, {}).get(kk, 0)) / steps for kk in v}
                                                    for k, v in f1["per_link"].items()} if steps else None})
        rec["frames"]["formula_holds"] = rec["frames"]["measured_per_step"] == pred["total"]
        rec["link_counters"] = {k: v["links"] for k, v in m1["ranks"].items()}
        rec["ranks"] = [{k: v for k, v in r.items() if k != "links"} for r in m1["ranks"].values()]
        rec["prompts"] = out
        rec["requests"] = co.requests
        rec["eos_token_ids"] = list(cfg.eos_token_ids)
        np.savez_compressed(run_dir / "first_logits.npz", **logits)
        if co.rank.rec:
            co.rank.rec.phase("results", t_res, clock.now_ns())
        rec["outcome"] = "completed"
        try:        # the results are stored; a link that drops now costs only the end clock measurement
            co.clock_sync()
        except (OSError, RuntimeError) as e:
            co.clock["end"] = {}
            rec["clock_end_error"] = f"{type(e).__name__}: {e}"
            log(f"[run] end clock measurement failed: {e}")
    except PlanError as e:
        rec["outcome"], rec["error"] = "plan_rejected", str(e)
        log(f"[run] planner rejected the placement: {e}")
    except RankFailed as e:
        rec["outcome"], rec["error"] = "rank_failed", str(e)
        log(f"[run] a rank failed: {e}")
    except (ConnectionError, OSError) as e:
        rec["outcome"], rec["error"] = "rpc_disconnect", f"{type(e).__name__}: {e}"
        log(f"[run] link lost: {e}")
    except Exception as e:      # noqa: BLE001 - the record names every failure
        rec["outcome"], rec["error"] = "error", f"{type(e).__name__}: {e}"
        log(traceback.format_exc())
    finally:
        if co is not None:
            try:
                co.shutdown()
            except Exception as e:      # noqa: BLE001
                log(f"[run] shutdown: {e}")
            rec["clock"] = co.clock_record()
            rec["shipping"] = getattr(co, "shipping", None)
        save()
    return rec


def exit_on_sigterm() -> None:
    """SIGTERM becomes a normal exit, so `finally` blocks and atexit handlers run (the sampler stops its nvidia-smi)."""
    import signal
    signal.signal(signal.SIGTERM, lambda *a: sys.exit(143))


def run_warmup(co, warm: list[dict], ids: list[list[int]], ov: dict, phase_span) -> dict:
    """Run the warm-up requests on the path the counted requests will take (the first step returns its logits, as
    theirs does), and mark them in co.requests. With the scheduler it keeps how the warm-up ran (`schedule`) and the most
    prefill chunks of one warm-up prompt (`max_chunks`), for warmup_gaps after the counted requests."""
    from .plan import chunk_ranges
    t0 = time.time()
    with phase_span(co.rank.rec, "warmup", n=len(warm)):
        if ov["on"]:
            res = co.generate_many([{"ids": i, "max_tokens": int(q["n"]), "ignore_eos": True, "rid": q["id"], "first_logits": True}
                                    for q, i in zip(warm, ids)], prefill_chunk=ov["prefill_chunk"], tp_interleave=ov["tp_interleave"])
        else:
            res = [co.generate(i, int(q["n"]), ignore_eos=True, rid=q["id"], first_logits=True) for q, i in zip(warm, ids)]
    for r in co.requests:               # only warm-up requests exist so far
        r["warmup"] = True
    out = {"n": len(warm), "s": time.time() - t0, "tokens": sum(len(r["tokens"]) for r in res), "requests": [q["id"] for q in warm],
           "max_chunks": max(len(chunk_ranges(len(i), ov["prefill_chunk"])) for i in ids)}
    if ov["on"]:
        out["schedule"] = dict(co.schedule)
    return out


def warmup_gaps(warmup: dict, counted: dict, counted_chunks: int) -> list[str]:
    """What the counted requests did and the warm-up did not: more requests in flight at once, steps as pairs, a prefill
    in chunks. `counted`: the scheduler's numbers of the counted requests ({} without the scheduler)."""
    w = warmup.get("schedule") or {}
    gaps = []
    if counted.get("max_in_flight", 0) > w.get("max_in_flight", 0):
        gaps.append(f"at most {w.get('max_in_flight', 0)} requests were in flight in the warm-up, {counted['max_in_flight']} in the counted requests")
    if counted.get("pair_steps") and not w.get("pair_steps"):
        gaps.append("no warm-up step ran as a pair, the counted requests ran steps as pairs")
    if counted_chunks > 1 and warmup.get("max_chunks", 1) <= 1:
        gaps.append(f"no warm-up prefill was in chunks, a counted prefill had {counted_chunks}")
    return gaps


def link_probe_mib(job: dict) -> int | None:
    """MiB of the bulk part of the link probe, or None when the job asks for no probe (the default)."""
    if not job.get("link_probe"):
        return None
    return int(job.get("link_probe_mib") if job.get("link_probe_mib") is not None else 8)


def net_args(job: dict) -> dict:
    """Net mode and --ship-only (docs/INTERNET.md): named only when the job asks, so a job without them builds the
    coordinator of before. `listen`: the coordinator's own listen addresses in net mode."""
    out = {}
    if job.get("net"):
        out["net"] = job["net"]
        out["listen"] = list(job["net"].get("listen") or ["127.0.0.1"])
    if job.get("ship_only"):
        out["ship_only"] = True
    return out


def shipping_args(job: dict) -> dict:
    return {"ship_weights": bool(job.get("ship_weights")), "cache_dir": job.get("cache_dir"), "verify_cache": bool(job.get("verify_cache"))}


def overlap_options(job: dict) -> dict:
    """The overlap options of a job (docs/ENGINE_DESIGN.md section 11) with their off values. Raises PlanError for a
    value that cannot run, so the planner's answer carries it before any rank starts."""
    from .plan import check_overlap
    o = {"slots": int(job.get("slots") or 1), "prefill_chunk": int(job.get("prefill_chunk") or 0),
         "tp_interleave": int(job.get("tp_interleave") or 1), "async_send": bool(job.get("async_send"))}
    check_overlap(o["slots"], o["prefill_chunk"], o["tp_interleave"])
    o["on"] = o["slots"] > 1 or o["prefill_chunk"] > 0 or o["tp_interleave"] > 1
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--job", required=True)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--tag", default="", help="run tag, lets the operator find the process")
    a = ap.parse_args(argv)
    exit_on_sigterm()
    job_path = Path(os.path.expanduser(a.job))
    job = json.loads(job_path.read_text())

    def log(*x):
        print(" ".join(str(v) for v in x), flush=True)

    if a.plan_only:
        try:
            check_host(job)
            res = plan_job(job)
        except Exception as e:      # noqa: BLE001
            res = {"ok": False, "error": f"{type(e).__name__}: {e}", "fatal": True}
        (job_path.parent / "plan.json").write_text(json.dumps(res, indent=1))
        print(PLAN_MARK + json.dumps(res), flush=True)
        return 0 if res["ok"] else 3
    start_heartbeat()
    rec = run_job(job, job_path.parent, log)
    return {"completed": 0, "plan_rejected": 3}.get(rec["outcome"], 1)


if __name__ == "__main__":
    sys.exit(main())
