"""What a run is, in one block (session 11, M5), and the workload file (M4). No torch: the card and the report read it.
config_of(record, job) gives the `config` block of record.json: model, split kind, hosts and devices in stage order,
layers per rank, options, workload, cache, network label, link probe summary, git SHA. Records from before session 11
have no such block; the same function derives what their other keys tell and leaves the rest None.
guard_key(config) is what two runs must share before their numbers may be averaged (report.py).
The workload of a run is named by what was executed (workload_id): the prompts in order, the tokens asked of each and
its EOS policy. Whatever gave the prompts (a workload file, --subset, a prompt list of the dashboard), the same work
has the same id and other work another id. The sha256 of a workload file is kept beside it, as the origin.
A workload file is JSON: {"schema": "nocturne_workload/1", "name", "prompts": [{"id", "kind": "eval"|"long", "prompt",
"n", "ignore_eos", and for eval "cap", "category", "expected"}], "warmup": {"prompt", "n"}}.
docs/MEASUREMENT.md section 12."""
import hashlib
import json
from pathlib import Path

SPLIT_WORDS = {"single": "one machine, no split", "pp": "PP: pipeline, one stage after another",
               "pp_interleaved": "PP with interleaved stages: a device holds stages that are not neighbours",
               "tp": "TP: every layer split over the group", "hybrid": "hybrid: pipeline stages, at least one of them a TP group",
               "unknown": "unknown split"}
WORKLOAD_SCHEMA = "nocturne_workload/1"
DEFAULT_WARMUP = {"prompt": "Say hello in one short sentence.", "n": 8}


def canon_device(device) -> str | None:
    """One spelling per device: torch reads "cuda" as the first CUDA device, so it is "cuda:0". The same for "xpu"."""
    return f"{device}:0" if device in ("cuda", "xpu") else device


def device_key(host: str, device: str) -> str:
    """One name per physical device, for every table and figure (timeline.overlap, timeline.partition, the card)."""
    return f"{host} {canon_device(device)}"


def split_kind(planned: list[dict]) -> str:
    """single, pp, pp_interleaved, tp or hybrid, from the planned ranks (stage, group_size, host, device).
    Interleaved: every stage is one rank and some device holds two stages with a stage of another device between them."""
    if not planned:
        return "unknown"
    stages: dict[int, list[dict]] = {}
    for s in planned:
        stages.setdefault(int(s.get("stage") or 0), []).append(s)
    sizes = [len(v) for _, v in sorted(stages.items())]
    if sum(sizes) == 1:
        return "single"
    if any(n > 1 for n in sizes):
        return "tp" if len(sizes) == 1 else "hybrid"
    order = [device_key(v[0].get("host"), v[0].get("device")) for _, v in sorted(stages.items())]
    runs = [d for i, d in enumerate(order) if i == 0 or d != order[i - 1]]
    return "pp_interleaved" if len(runs) != len(set(runs)) else "pp"


def model_id(sums) -> str | None:
    """One id from {file name: sha256} (shipping.model_id, repeated here without torch)."""
    if not isinstance(sums, dict) or not sums:
        return sums if isinstance(sums, str) else None
    if len(sums) == 1:
        return next(iter(sums.values()))
    return hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(sums.items())).encode()).hexdigest()


def workload_id(prompts: list[dict]) -> str:
    """sha256 of the work a job asks for: per prompt, in order, its text (or its token ids), the tokens asked and the
    EOS policy. Ids, kinds and grading fields are labels and are left out."""
    items = [[[int(x) for x in q["ids"]] if "ids" in q else q.get("prompt"), int(q["n"]), bool(q.get("ignore_eos"))] for q in prompts]
    return hashlib.sha256(json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


WORKLOAD_UNKNOWN = "not established (no workload id, job file or workload file hash)"


def workload_of(rec: dict, job: dict | None = None) -> dict:
    """{"id", "name", "file", "file_sha256", "prompts", "source"} of a run. The id: the one the operator stored, else
    workload_id of the job file's prompts (a run folder from before the id was stored), else the hash of the workload
    file the record names. A record with none of the three does not say what was executed: prompt labels and lengths
    do not tell two texts apart. Its id is its own (run id and date), so it is the same workload as no other run.
    `source` says which."""
    w = rec.get("workload") if isinstance(rec.get("workload"), dict) else {}
    a = rec.get("args") or {}
    prompts = (job or {}).get("prompts")
    out = {"id": None, "name": w.get("name"), "file": w.get("file"), "file_sha256": w.get("sha256"),
           "prompts": w.get("prompts") or (len(prompts) if prompts else None), "source": None}
    if w.get("id"):
        out.update(id=w["id"], source="record")
    elif prompts:
        out.update(id=workload_id(prompts), source="job file")
    elif w.get("sha256"):
        out.update(id="file:" + w["sha256"], source="workload file hash")
    else:
        out.update(id=f"not established:{rec.get('run_id')}:{rec.get('date')}", source=WORKLOAD_UNKNOWN,
                   prompts=out["prompts"] or len(rec.get("prompts") or []) or None)
    if not out["name"] and out["prompts"]:
        asked = w.get("tokens_asked") or (sum(int(q["n"]) for q in prompts) if prompts else None)
        out["name"] = f"{out['prompts']} prompt{'s' if out['prompts'] != 1 else ''}" + (f", {asked} tokens asked" if asked else "")
    return out


def probe_summary(probe: dict | None) -> dict | None:
    if not probe or not probe.get("links"):
        return None
    rates = [x["mb_per_s"] for l in probe["links"] for x in (l.get("out"), l.get("back")) if x and x.get("mb_per_s")]
    return {"links": len(probe["links"]), "mib": probe.get("mib"), "mb_per_s_min": min(rates) if rates else None,
            "mb_per_s_max": max(rates) if rates else None, "rtt_min_ns_max": max(l["rtt_min_ns"] for l in probe["links"])}


def load_run(run_dir: str | Path) -> tuple[dict, dict]:
    """(record, config) of a run folder: the record, and its config block with the job file of the folder at hand."""
    d = Path(run_dir)
    rec = json.loads((d / "record.json").read_text())
    try:
        job = json.loads((d / "job.json").read_text())
    except (OSError, ValueError):
        job = None
    return rec, config_of(rec, job if isinstance(job, dict) else None)


def config_of(rec: dict, job: dict | None = None) -> dict:
    """The config block of a record, derived from its other keys, so a record of any session gets the same block.
    `job`: the job file of the run, for the workload id of a record that does not store one.
    The stored block is used only for a record that has no planned ranks."""
    if not rec.get("planned") and isinstance(rec.get("config"), dict) and rec["config"].get("split"):
        return rec["config"]
    planned = rec.get("planned") or []
    a, ov = rec.get("args") or {}, rec.get("overlap") or {}
    ship = bool(a.get("ship_weights")) and len(planned) > 1
    sent = ((rec.get("shipping") or {}).get("ranks") or {}).values()
    shipped = sum(int(v.get("shipped_bytes") or 0) for v in sent)
    if not ship:
        cache = "not shipped"
    elif a.get("cold_cache"):       # cold only when every rank was sent its whole manifest
        full = bool(sent) and all(v.get("manifest_bytes") and v.get("shipped_bytes") == v["manifest_bytes"] for v in sent)
        cache = "cold" if full or not rec.get("shipping") else "cold asked, not all sent"
    else:           # no flag: the cache was warm when nothing had to be sent
        cache = "warm" if rec.get("shipping") and shipped == 0 else ("partly or fully sent" if rec.get("shipping") else None)
    rows = lambda v: [int(v[0]), int(v[1])] if v is not None else None
    probe_mib = (rec.get("link_probe") or {}).get("mib")
    if probe_mib is None and a.get("link_probe"):
        probe_mib = a.get("link_probe_mib")
    return {
        "model": {"key": (rec.get("model") or {}).get("key"), "sha256": model_id((rec.get("model") or {}).get("sha256"))},
        "split": split_kind(planned),
        "stages": [{"rank": s.get("name"), "stage": s.get("stage_name"), "host": s.get("host"), "device": s.get("device"),
                    "layers": list(s["layers"]) if s.get("layers") else None, "group_size": s.get("group_size"),
                    "group_rank": s.get("group_rank"), "head": s.get("head_rows") is not None, "embed": s.get("embed_rows") is not None,
                    "head_rows": rows(s.get("head_rows")), "embed_rows": rows(s.get("embed_rows")),
                    "heads": [s["q0"], s["q1"]] if s.get("q1") is not None else None,
                    "mlp_rows": [s["m0"], s["m1"]] if s.get("m1") is not None else None}
                   for s in planned],
        "options": {"slots": int(ov.get("slots") or a.get("slots") or 1), "prefill_chunk": int(ov.get("prefill_chunk") or a.get("prefill_chunk") or 0),
                    "tp_interleave": int(ov.get("tp_interleave") or a.get("tp_interleave") or 1),
                    "async_send": bool(ov.get("async_send") if "async_send" in ov else a.get("async_send"))},
        "dtype": {"reduce": rec.get("reduce_dtype"), "activation": a.get("dtype") or "bfloat16"},
        "workload": workload_of(rec, job),
        "warmup": int((rec.get("warmup") or {}).get("n") or a.get("warmup") or 0),
        "probe_mib": int(probe_mib) if probe_mib is not None else None,
        "cache": cache,
        "network": a.get("network"),
        "link_probe": probe_summary(rec.get("link_probe")),
        "git": (rec.get("git") or {}).get("sha"),
        "git_dirty": (rec.get("git") or {}).get("dirty"),
        "engine_sha256": sorted({h.get("engine_sha256") for h in ((rec.get("preflight") or {}).get("hosts") or {}).values()
                                 if isinstance(h, dict) and h.get("engine_sha256")}),
        "coordinator": (rec.get("coordinator") or {}).get("host") or (planned[0].get("host") if planned else None),
    }


def guard_key(cfg: dict) -> tuple:
    """Runs may be averaged only when this is equal: the model, the workload (what was executed), the split (kind, and
    in stage order the hosts, devices, layers and the share of the heads, MLP rows, output head rows and embedding rows
    of every rank), the options, the cache state, the dtypes of the activations and of the all-reduce, and what ran
    before the counted requests (the link probe with its size, the number of warm-up requests)."""
    tup = lambda v: tuple(v) if v else None
    layout = tuple((s.get("host"), canon_device(s.get("device")), tup(s.get("layers")), s.get("group_size"), tup(s.get("heads")),
                    tup(s.get("mlp_rows")), tup(s.get("head_rows")), tup(s.get("embed_rows"))) for s in cfg.get("stages") or [])
    o, dt = cfg.get("options") or {}, cfg.get("dtype") or {}
    return ((cfg.get("model") or {}).get("sha256") or (cfg.get("model") or {}).get("key"), (cfg.get("workload") or {}).get("id"),
            cfg.get("split"), layout, (o.get("slots"), o.get("prefill_chunk"), o.get("tp_interleave"), o.get("async_send")),
            cfg.get("cache"), (dt.get("activation"), dt.get("reduce")), (cfg.get("probe_mib"), cfg.get("warmup") or 0))


GUARD_NAMES = ("model", "workload", "split", "hosts, devices, layers and shares", "options", "cache", "dtypes", "link probe and warm-up")


def guard_diff(a: dict, b: dict) -> list[str]:
    """Names of the guarded parts in which two configs differ."""
    return [n for n, x, y in zip(GUARD_NAMES, guard_key(a), guard_key(b)) if x != y]


def workload_words(w: dict) -> str:
    """The workload of a config in words: its name and what its id was made from."""
    src = w.get("source")
    how = {"record": f"id {str(w.get('id'))[:16]}, stored by the run", "job file": f"id {str(w.get('id'))[:16]}, from the job file",
           "workload file hash": f"sha256 of the workload file {str(w.get('file_sha256'))[:16]}",
           WORKLOAD_UNKNOWN: "which prompts were executed is not recorded"}.get(src, "not recorded")
    return f"{w.get('name') or 'no name'} ({how})"


def options_words(o: dict) -> str:
    parts = []
    if (o.get("slots") or 1) > 1:
        parts.append(f"{o['slots']} requests in flight")
    if o.get("prefill_chunk"):
        parts.append(f"prefill in chunks of {o['prefill_chunk']}")
    if (o.get("tp_interleave") or 1) > 1:
        parts.append("two requests in lockstep in a TP group")
    if o.get("async_send"):
        parts.append("sends in the background")
    return ", ".join(parts) or "overlap options off"


# ---- workload file ---------------------------------------------------------------------------------------------------------
def load_workload(path: str | Path) -> dict:
    """{"sha256", "name", "prompts": [...], "warmup": {...}} of a workload file, checked."""
    raw = Path(path).read_bytes()
    w = json.loads(raw)
    if not isinstance(w, dict) or w.get("schema") != WORKLOAD_SCHEMA:
        raise ValueError(f"{path}: schema must be {WORKLOAD_SCHEMA}")
    prompts = w.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError(f"{path}: no prompts")
    seen = set()
    out = []
    for q in prompts:
        if not isinstance(q, dict) or not q.get("id") or not isinstance(q.get("prompt"), str) or q["id"] in seen:
            raise ValueError(f"{path}: every prompt needs its own id and a prompt text")
        seen.add(q["id"])
        if q.get("kind") not in ("eval", "long") or not isinstance(q.get("n"), int) or q["n"] < 1:
            raise ValueError(f"{path}: prompt {q['id']} needs kind eval or long and n of at least 1")
        item = {"id": q["id"], "kind": q["kind"], "prompt": q["prompt"], "n": q["n"], "ignore_eos": bool(q.get("ignore_eos"))}
        if q["kind"] == "eval":
            if "category" not in q or "expected" not in q:
                raise ValueError(f"{path}: eval prompt {q['id']} needs category and expected (the grader reads them)")
            item.update({"cap": int(q.get("cap") or q["n"]), "category": q["category"], "expected": q["expected"]})
        out.append(item)
    wu = w.get("warmup") or DEFAULT_WARMUP
    if not isinstance(wu, dict) or not isinstance(wu.get("prompt"), str) or not isinstance(wu.get("n"), int) or wu["n"] < 1:
        raise ValueError(f"{path}: warmup needs a prompt and n of at least 1")
    return {"sha256": hashlib.sha256(raw).hexdigest(), "name": w.get("name"), "prompts": out,
            "warmup": {"prompt": wu["prompt"], "n": wu["n"]}}


def warmup_requests(n: int, warmup: dict | None = None) -> list[dict]:
    """The job's warm-up list: n copies of the warm-up prompt, each a fixed number of tokens."""
    wu = warmup or DEFAULT_WARMUP
    return [{"id": f"warmup_{i + 1}", "kind": "warmup", "prompt": wu["prompt"], "n": int(wu["n"]), "ignore_eos": True} for i in range(n)]


def lengths_sha256(pairs: list) -> str:
    """A hash of the ordered (prompt tokens, generated tokens) of the requests of a workload: what the planner's
    simulation was given, and what the run card compares a run with when the prediction came from token counts."""
    return hashlib.sha256(json.dumps([[int(n), int(g)] for n, g in pairs]).encode()).hexdigest()
