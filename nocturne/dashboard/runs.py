"""Index of the recorded runs of our engine: every experiments/*/runs/*/record.json, reduced to what the pages show.
`summarize` is a pure function of one record; `RunIndex` scans the folders and caches by file time and size.
A run through a public tracker address keeps no record.json in the repo (it holds public addresses): its record is the
masked copy experiments/<session>/away/records/<run>.record.json, read in its place (docs/DASHBOARD.md section 13).
The record.json and job.json of a run started from the dashboard are ignored by git; `keep_masked` writes the copy (section 17)."""
import json
import re
import statistics
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

from ..engines.torch_tp import timeline

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
PROMPT_SETS = ROOT / "nocturne" / "bench" / "prompts"
PARTS = ("compute", "host_copy", "send", "allreduce_wait", "recv_wait", "other")
LOG_TIME = re.compile(r"^(\d\d):(\d\d):(\d\d) ")
MASKED = ("away", "records")            # under a session folder: <run>.record.json, the record with its public addresses masked
ADDRESS = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b(?::\d+)?")
_H = r"[0-9A-Fa-f]{1,4}"
# an IPv6 address written in full or with "::", and a hardware address: what a page that leaves this machine must not hold
ADDRESS6 = re.compile(rf"(?<![0-9A-Za-z:.])(?:(?:{_H}:){{4,7}}{_H}|(?:{_H}:){{1,7}}:(?:{_H}(?::{_H}){{0,6}})?|::{_H}(?::{_H}){{0,6}})(?![0-9A-Za-z:])")
PUBLIC4 = re.compile(r"(?<!\d)(?<!\d\.)(?:\d{1,3}\.){3}\d{1,3}(?!\d)(?!\.\d)")      # four numbers with dots, also at the end of a sentence
OWN_SESSION = "dashboard"               # the session of the runs started from the page (jobs.SESSION)
PATH_WORDS = {"lan": "direct, same home", "mapped": "direct, through a mapped port", "reverse": "direct, dialed from the other side",
              "punch": "direct, hole punched", "relay": "through the relay", "loopback": "same machine"}


def model_name(key: str) -> str:
    name = str(key or "").rstrip("/").rsplit("/", 1)[-1]
    return name[:-5] if name.endswith(".gguf") else name


def mode_of(planned: list[dict]) -> str:
    """single, PP (one rank per stage), TP (one group), or hybrid (a group and more stages)."""
    sizes = {}
    for s in planned or []:
        sizes[s.get("stage", 0)] = max(sizes.get(s.get("stage", 0), 0), int(s.get("group_size") or 1))
    if not sizes:
        return "unknown"
    if sum(sizes.values()) == 1:
        return "single"
    if all(v == 1 for v in sizes.values()):
        return "PP"
    return "TP" if len(sizes) == 1 else "hybrid"


def parse_date(text: str) -> float | None:
    try:
        return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S%z").timestamp()
    except (TypeError, ValueError):
        return None


def _seconds(hms: tuple) -> int:
    return hms[0] * 3600 + hms[1] * 60 + hms[2]


def log_end(log_text: str, start_ts: float) -> float | None:
    """Wall time of the last stamped line of coordinator.log. The log holds HH:MM:SS only, so days are counted from
    the start: every time the clock goes back by more than half a day between two lines, one day is added. A small
    step back is not midnight: the lines of the plan are written a second before the start the record names."""
    start = datetime.fromtimestamp(start_ts)
    day, prev, last = 0, (start.hour, start.minute, start.second), None
    for line in log_text.splitlines():
        m = LOG_TIME.match(line)
        if not m:
            continue
        cur = tuple(int(x) for x in m.groups())
        back = _seconds(prev) - _seconds(cur)
        if abs(back) > 12 * 3600:           # across midnight: forward in time, or a plan line of the evening before
            day += 1 if back > 0 else -1
        prev, last = cur, cur
    if last is None:
        return None
    end = start.replace(hour=last[0], minute=last[1], second=last[2], microsecond=0) + timedelta(days=day)
    return end.timestamp()


def pooled_ms_per_step(prompts: list[dict]) -> tuple[float | None, int]:
    """ms per decode step pooled over prompts. A prompt of n tokens has n - 1 decode steps (the first token is prefill)."""
    steps = ms = 0.0
    for p in prompts or []:
        n = max(len(p.get("tokens") or []) - 1, 0)
        if n and p.get("ms_per_step") is not None:
            steps += n
            ms += n * float(p["ms_per_step"])
    return (ms / steps if steps else None), int(steps)


def summarize(rec: dict, session: str = "", prompt_text: dict | None = None, end_ts: float | None = None,
              files: list[str] | None = None) -> dict:
    """One record reduced for the pages. `prompt_text` maps prompt id to its text, `end_ts` is the wall time the run
    ended, `files` the names in the run folder. All three are optional; nothing here reads a file."""
    prompt_text = prompt_text or {}
    planned = rec.get("planned") or []
    ranks = {r.get("name"): r for r in rec.get("ranks") or []}
    tl = rec.get("timeline") if isinstance(rec.get("timeline"), dict) else {}
    per_rank_ms = tl.get("per_rank_ms_per_step") or {}
    ship = (rec.get("shipping") or {}).get("ranks") or {}
    ts = parse_date(rec.get("date"))
    prompts = rec.get("prompts") or []
    ms_step, steps = pooled_ms_per_step(prompts)
    requests = {r.get("rid"): r for r in rec.get("requests") or []}

    out_ranks = []
    for s in planned:
        name = s.get("name")
        r, t, sh, pl = ranks.get(name) or {}, per_rank_ms.get(name) or {}, ship.get(name) or {}, s.get("planned") or {}
        row = {"name": name, "host": s.get("host"), "device": s.get("device"), "stage": s.get("stage_name") or s.get("stage"),
               "group_size": s.get("group_size"), "layers": s.get("layers"), "heads": [s.get("q0"), s.get("q1")],
               "planned_bytes": pl.get("total"), "weight_bytes": pl.get("weights"), "loaded_bytes": r.get("loaded_tensor_bytes"),
               "peak_bytes": r.get("lifetime_max_phys_footprint_bytes") or r.get("driver_allocated_bytes"),
               "load_s": r.get("load_s"), "shipped_bytes": sh.get("shipped_bytes"), "cache_bytes": sh.get("cache_bytes"),
               "ship_s": sh.get("ship_s")}
        if t:
            row["ms"] = {k: t.get(k) for k in PARTS + ("total_ms",)}
        out_ranks.append(row)

    out_prompts, gen_s, ttft = [], 0.0, []
    for p in prompts:
        n = len(p.get("tokens") or [])
        q = requests.get(p.get("id"))
        item = {"id": p.get("id"), "kind": p.get("kind"), "prompt": prompt_text.get(p.get("id")), "text": p.get("text"),
                "prompt_tokens": p.get("prompt_n"), "tokens": n, "finish": p.get("finish"), "ms_per_step": p.get("ms_per_step"),
                "score": p.get("score")}
        if q and q.get("t1_mono_ns") and q.get("t0_mono_ns"):
            item["total_s"] = (q["t1_mono_ns"] - q["t0_mono_ns"]) / 1e9
            if q.get("first_token_mono_ns"):
                item["first_token_s"] = (q["first_token_mono_ns"] - q["t0_mono_ns"]) / 1e9
                ttft.append(item["first_token_s"])
            gen_s += item["total_s"]
        elif p.get("ms_per_step") is not None:
            gen_s += max(n - 1, 0) * float(p["ms_per_step"]) / 1000.0
        out_prompts.append(item)

    scores = [p["score"] for p in prompts if p.get("score") is not None]
    corr = None
    for ref, c in (rec.get("correctness") or {}).items():
        if isinstance(c, dict) and "identical" in c:
            corr = {"reference": c.get("reference") or ref, "identical": c.get("identical"), "of": c.get("of"),
                    "criterion_met": c.get("criterion_met")}
            break
    frames = rec.get("frames") or {}
    hosts = []
    for s in planned:
        if s.get("host") not in hosts:
            hosts.append(s.get("host"))
    wall_s = end_ts - ts if (end_ts and ts and end_ts >= ts) else None
    model_key = (rec.get("model") or {}).get("key") or ""
    return {
        "id": f"{session}/{rec.get('run_id')}", "session": session, "run_id": rec.get("run_id"), "date": rec.get("date"), "ts": ts,
        "outcome": rec.get("outcome") or "unfinished", "error": rec.get("error"),
        "model": model_name(model_key), "model_path": model_key, "mode": mode_of(planned),
        "coordinator": (rec.get("coordinator") or {}).get("host") or (planned[0].get("host") if planned else None),
        "hosts": hosts, "n_ranks": len(planned), "placement_file": (rec.get("placement") or {}).get("file"),
        "placement_sha": (rec.get("placement") or {}).get("sha256"),
        "prompts_n": len(prompts), "tokens_out": sum(len(p.get("tokens") or []) for p in prompts), "decode_steps": steps,
        "ms_per_step": ms_step, "tok_per_s": (1000.0 / ms_step) if ms_step else None,
        "wall_s": wall_s, "load_s": rec.get("load_s"), "gen_s": gen_s or None,
        "first_token_s": statistics.median(ttft) if ttft else None,
        "bytes_per_step": frames.get("bytes_per_step"), "frames_per_step": frames.get("measured_per_step"),
        "frames_predicted": (frames.get("predicted") or {}).get("total"), "formula_holds": frames.get("formula_holds"),
        "shipped_bytes": sum(int(v.get("shipped_bytes") or 0) for v in ship.values()) if ship else None,
        "ship_s": (rec.get("shipping") or {}).get("ship_s"),
        "accuracy": (sum(scores) / len(scores)) if scores else None, "correctness": corr,
        "has_timeline": bool(per_rank_ms), "timeline_error": tl.get("error"),
        "has_card": "run_card.html" in (files or []), "states": device_states(tl.get("partition")),
        "git": (rec.get("git") or {}).get("sha", "")[:7], "args": {k: (rec.get("args") or {}).get(k) for k in
                                                                  ("subset", "tokens", "long", "fixed", "timeline", "ship_weights")},
        "ranks": out_ranks, "prompts": out_prompts, "files": files or [],
        "net": isinstance(rec.get("network"), dict), "network": network_of(rec),
    }


def no_address(text) -> str | None:
    """A text of a record with every address taken out: the pages never show one."""
    return ADDRESS.sub("(address)", str(text)) if text is not None else None


def mask_public(text: str) -> tuple:
    """(the text of a record with every public address replaced by "(public address N)", how many addresses). Pure.
    One address keeps one N, so two hosts of one home still read as one home. A private or loopback address stays."""
    import ipaddress
    from ..net.ladder import address_kind
    names: dict = {}

    def v4(m):
        a = m.group(0)
        return names.setdefault(a, f"(public address {len(names) + 1})") if address_kind(a) == "public" else a

    def v6(m):
        a = m.group(0)
        try:
            return names.setdefault(a, f"(public address {len(names) + 1})") if ipaddress.ip_address(a).is_global else a
        except ValueError:
            return a
    out = ADDRESS6.sub(v6, PUBLIC4.sub(v4, text))
    return out, len(names)


def keep_masked(experiments: Path, session: str = OWN_SESSION) -> list:
    """Write the masked copy of every record of a session that has none or an older one, and return the run ids written.
    The run folder is not written. A record that cannot be read now is left for the next call."""
    done, out = [], Path(experiments).joinpath(session, *MASKED)
    for rec in sorted(Path(experiments).glob(f"{session}/runs/*/record.json")):
        copy = out / (rec.parent.name + ".record.json")
        try:
            if rec.is_symlink() or (copy.exists() and copy.stat().st_mtime >= rec.stat().st_mtime):
                continue
            text = mask_public(rec.read_text())[0]
            out.mkdir(parents=True, exist_ok=True)
            tmp = copy.with_name(copy.name + ".tmp")
            tmp.write_text(text)
            tmp.replace(copy)
            done.append(rec.parent.name)
        except OSError:
            continue
    return done


def source_kind(source):
    """The writer of a registry row as a page may show it: its kind. The tracker writes "agent@<the address it saw the
    writer at>"; the page gets "agent". An address left in the text is masked."""
    if not isinstance(source, str):
        return source
    return ADDRESS6.sub("(address)", ADDRESS.sub("(address)", source.split("@", 1)[0]))


def no_writer_address(obj):
    """A copy of an answer for the page in which every writer of a registry row (the keys source, row, _source) is its kind."""
    if isinstance(obj, dict):
        return {k: source_kind(v) if k in ("source", "row", "_source") and isinstance(v, str) else no_writer_address(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [no_writer_address(v) for v in obj]
    return obj


def router_answer(a: dict | None) -> dict | None:
    """What one router said when asked for its port mappings: which protocol answered, whether the list was whole, how
    many entries are ours, and the ports the process of the run held a mapping for at that moment."""
    if not isinstance(a, dict):
        return None
    ours, entries = a.get("ours"), a.get("list")
    return {"backend": a.get("backend"), "status": a.get("status"), "why": no_address(a.get("why")),
            "entries": len(entries) if isinstance(entries, list) else None,
            "ours": len(ours) if isinstance(ours, list) else None,
            "held": [h.get("outer") if isinstance(h, dict) else h for h in a.get("held") or []]}


def network_of(rec: dict) -> dict | None:
    """The network part of a net mode record for the run page: the path of each pair, what each router answered before,
    during and after the run, what was left on it, the relay, and whether every link was on its final path before the
    first request. None for a run that was not a net mode run. No address of any host is passed on."""
    n = rec.get("network")
    if not isinstance(n, dict):
        return None
    paths = []
    for p in n.get("paths") or []:
        steps = [{"step": s.get("step"), "ok": bool(s.get("ok")), "why": no_address(s.get("why")), "s": s.get("s")}
                 for s in p.get("steps") or [] if isinstance(s, dict)]
        paths.append({"link": p.get("link"), "kind": p.get("kind"), "hosts": p.get("hosts"), "ranks": p.get("ranks"),
                      "path": p.get("path"), "path_words": PATH_WORDS.get(p.get("path"), p.get("path")),
                      "dialed_by": p.get("dialed_by"), "total_s": p.get("total_s"), "bootstrap_s": p.get("bootstrap_s"),
                      "relay_bytes": p.get("relay_bytes"), "moved": p.get("moved"), "on_relay_s": p.get("on_relay_s"), "ends": p.get("ends"),
                      "steps": steps})
    routers = []
    for host, m in sorted((n.get("mapping") or {}).items()):
        if not isinstance(m, dict):
            continue
        ports = {}
        for port, v in (m.get("ports") or {}).items():
            ports[str(port)] = no_address(v) if isinstance(v, str) else "mapped"
        c = m.get("cleanup") if isinstance(m.get("cleanup"), dict) else {}
        routers.append({"host": host, "backend": m.get("backend"), "nat": m.get("nat"), "run_ports": m.get("run_ports") or [],
                        "ports": ports, "before": router_answer(m.get("router_before")),
                        "during": router_answer(m.get("router_during")), "after": router_answer(m.get("router_after")),
                        "removed": (m.get("unmap") or {}).get("removed") or [],
                        "outstanding": (m.get("unmap") or {}).get("outstanding") or [],
                        "clean": c.get("clean"), "left": c.get("left") or [], "mapped": c.get("mapped") or [],
                        "cleanup_why": no_address(c.get("why"))})
    f = n.get("final") if isinstance(n.get("final"), dict) else {}
    relay = n.get("relay") if isinstance(n.get("relay"), dict) else {}
    kinds = {}
    for p in paths:
        kinds[p["path"]] = kinds.get(p["path"], 0) + 1
    return {"agent_hosts": n.get("agent_hosts") or [], "steps": n.get("steps") or [], "paths": paths, "path_counts": kinds,
            "routers": routers,
            "final": {"before_first_request": f.get("before_first_request"), "gap_s": f.get("gap_s"), "last_link": f.get("last_link"),
                      "without_moment": f.get("links_without_moment") or [], "one_end": f.get("links_with_one_end") or [],
                      "rule": f.get("rule")} if f else None,
            "relay": {"bytes": relay.get("bytes"), "cap_bytes": relay.get("cap_bytes"), "closed": relay.get("closed"),
                      "links": n.get("relayed_links")} if relay else None}


def device_states(part: dict | None) -> list[dict]:
    """Per device, the five states of the inference window in ms (timeline.partition, session 11). Empty for older runs.
    `split_reliable` false: the two waits cannot be told apart (timeline.split_reliable), so `ms` has one `wait` in their place."""
    out = []
    for name, row in ((part or {}).get("per_device") or {}).items():
        w = row.get("window") or {}
        if not w.get("window_ns"):
            continue
        ns = w.get("ns") or {}
        wait, share = (ns.get("net_wait") or 0) + (ns.get("peer_wait") or 0), w.get("near_split_share_of_wait")
        if share is None and wait and w.get("near_split_ns") is not None:       # a record from before the share was stored
            share = w["near_split_ns"] / wait
        ok = (share is not None or not wait) and timeline.split_reliable({"near_split_share_of_wait": share})
        ms = {k: v / 1e6 for k, v in ns.items() if ok or k not in ("net_wait", "peer_wait")}
        out.append({"device": name, "ranks": row.get("ranks"), "window_ms": w["window_ns"] / 1e6, "exact": w.get("exact"),
                    "ms": ms if ok else dict(ms, wait=wait / 1e6), "near_split_share_of_wait": share, "split_reliable": ok,
                    "bound_ms": timeline.pair_bound_ns(part, name) / 1e6 if row.get("ranks") else 0.0,
                    "no_clock_ms": (w.get("no_clock_wait_ns") or 0) / 1e6})          # wait with a rank whose clock was not measured at one end
    return out


LANES_LIMIT = 150000        # spans the run page draws at once; a longer run is shown one request at a time


def lanes(run_dir: Path, req: int | None = None, record: Path | None = None) -> dict:
    """The two lanes per device of one run and the table under them (timeline.lanes_data, timeline.table_page): the
    whole inference window when the run has at most LANES_LIMIT spans, else one request, by default the one with the
    longest decode. The table is always the whole run. `record` is the masked copy of a run that keeps no record.json."""
    record = record or run_dir / "record.json"
    if not timeline.contained(record, record.parent):
        return {"error": "The record of this run leads outside its folder: not read."}
    rec = json.loads(record.read_text())
    clocks, requests = rec.get("clock"), rec.get("requests")
    try:
        run = timeline.load(run_dir, clocks)
    except ValueError as e:                 # a file that leads outside the run folder, or a row of the wrong types
        return {"error": f"The timeline of this run was not read: {e}."}
    if not run["ranks"]:
        return {"error": "This run was recorded without a timeline."}
    asyn = bool((rec.get("overlap") or {}).get("async_send") or (rec.get("args") or {}).get("async_send"))
    part = timeline.partition(run, requests, clocks, intervals=True, async_send=asyn)
    if not part:
        return {"error": "The run has no inference window."}
    tab = timeline.device_table(part, timeline.critical_compute(run, requests), timeline.frame_check(run))
    spans = sum(len(rk["events"]) for rk in run["ranks"])
    iv, warm = timeline.request_intervals(run, requests), timeline.warmup_reqs(requests)
    reqs = sorted(q for q in iv if q not in warm)
    if req is None and spans <= LANES_LIMIT:
        data, scope = timeline.lanes_data(run, part, requests), "the inference window of the run"
    else:
        if req is None:
            req = max(reqs, key=lambda q: (iv[q]["decode"][1] - iv[q]["decode"][0]) if iv[q].get("decode") else 0, default=None)
        sc = timeline.lanes_scope(run, requests, req, 10 ** 12)
        if not sc:
            return {"error": f"No request {req} in this run."}
        data, scope = timeline.lanes_data(run, part, requests, sc[:2], sc[2]), f"request {req}"
    return {"lanes": data, "table": timeline.table_page(tab), "scope": scope, "requests": reqs, "req": req, "spans": spans, "limit": LANES_LIMIT}


def brief(s: dict) -> dict:
    """The list row: the summary without prompt texts, file names and the network part (its path counts stay)."""
    out = {k: v for k, v in s.items() if k not in ("prompts", "files", "args", "network")}
    out["path_counts"] = (s.get("network") or {}).get("path_counts")
    return out


def load_prompt_sets() -> dict:
    out = {}
    for f in sorted(PROMPT_SETS.glob("*.jsonl")):
        for line in f.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("id") and row.get("prompt"):
                out[row["id"]] = row["prompt"]
    return out


class RunIndex:
    def __init__(self, experiments: Path = EXPERIMENTS, aliases: dict | None = None):
        """`aliases` maps a model key of peers.yaml to its path, so a run that named the key and a run that named the
        file count as the same model."""
        self.experiments = Path(experiments)
        self.aliases = aliases or {}
        self._cache: dict[str, tuple[tuple, dict]] = {}
        self._lock = threading.Lock()
        self._sets = None
        self._listed: tuple[float, list[dict]] = (0.0, [])

    def _prompt_text(self, run_dir: Path) -> dict:
        if self._sets is None:
            self._sets = load_prompt_sets()
        text = dict(self._sets)
        job = run_dir / "job.json"
        if job.exists() and timeline.contained(job, run_dir):
            try:
                text.update({q["id"]: q["prompt"] for q in json.loads(job.read_text()).get("prompts") or [] if q.get("prompt")})
            except (ValueError, KeyError, OSError):
                pass
        return text

    def record_file(self, run_dir: Path) -> Path | None:
        """The record of a run folder: its record.json, else the masked copy of the session. None when it has neither."""
        own = run_dir / "record.json"
        if own.is_file():
            return own
        copy = run_dir.parent.parent.joinpath(*MASKED, run_dir.name + ".record.json")
        return copy if copy.is_file() else None

    def _load(self, path: Path, run_dir: Path | None = None) -> dict | None:
        try:
            if not timeline.contained(path, path.parent):       # a record that leads outside its run folder is not a run
                return None
            st = path.stat()
            key = (st.st_mtime_ns, st.st_size)
            hit = self._cache.get(str(path))
            if hit and hit[0] == key:
                return hit[1]
            rec = json.loads(path.read_text())
            mkey = (rec.get("model") or {}).get("key")
            if mkey in self.aliases:
                rec["model"] = {**rec["model"], "key": self.aliases[mkey]}
            masked = run_dir is not None
            run_dir = run_dir or path.parent
            if masked and rec.get("run_id") != run_dir.name:    # a copy that belongs to another run
                return None
            ts = parse_date(rec.get("date"))
            end = None
            log = run_dir / "coordinator.log"
            if ts and log.exists() and timeline.contained(log, run_dir):
                end = log_end(log.read_text(errors="replace"), ts)
            s = summarize(rec, session=run_dir.parent.parent.name, prompt_text=self._prompt_text(run_dir), end_ts=end,
                          files=sorted(f.name for f in run_dir.iterdir() if f.is_file()))
            s["record_from"] = "masked copy" if masked else "run folder"
            s["has_log"] = log.exists()
            self._cache[str(path)] = (key, s)
            return s
        except (OSError, ValueError):       # a file still in the cloud, or half written by a run in flight
            return None

    def all(self, max_age: float = 5.0) -> list[dict]:
        with self._lock:
            if time.time() - self._listed[0] < max_age:
                return self._listed[1]
            keep_masked(self.experiments)
            rows = [s for s in (self._load(p) for p in self.experiments.glob("*/runs/*/record.json")) if s]
            for copy in self.experiments.glob("*/" + "/".join(MASKED) + "/*.record.json"):
                d = copy.parents[2] / "runs" / copy.name[:-len(".record.json")]
                if d.is_dir() and not (d / "record.json").exists():
                    s = self._load(copy, d)
                    if s:
                        rows.append(s)
            rows.sort(key=lambda s: s["ts"] or 0, reverse=True)
            self._listed = (time.time(), rows)
            return rows

    def get(self, session: str, run_id: str) -> dict | None:
        for s in self.all():
            if s["session"] == session and s["run_id"] == run_id:
                return s
        return None

    def run_dir(self, session: str, run_id: str) -> Path | None:
        d = (self.experiments / session / "runs" / run_id).resolve()
        ok = d.is_dir() and d.parent.name == "runs" and d.parent.parent.parent == self.experiments.resolve()
        return d if ok else None
