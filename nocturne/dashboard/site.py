"""The run explorer as a static site, from one command (docs/DASHBOARD.md section 15): index.html, lanes.js, index.json
with the work and latency numbers per run, and the data of each run as JSON text in parts of at most 15 MB.
Usage: python -m nocturne.dashboard.site --site DIR RUN_DIR [RUN_DIR ...] [--presets FILE] [--unchecked-inputs]
A site is public: the build fails, and writes nothing, when an address, a home folder path, a prompt text or an
output text would go into it. Host names, device names, timings, bytes, the model name and run ids do go in.
The texts of all runs (prompts, warm-up prompts, outputs) are looked for in every file of the site. A run whose prompt
text is not known on this machine (no job.json, no prompt set with its id) stops the build, unless --unchecked-inputs.
A text under 16 characters is matched as a whole value, and one with a letter also as a whole phrase in the texts of the page.
The run data comes from the engine's explorer.export; this module is outside the engine folder and its hash."""
import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

from ..engines.torch_tp import explorer, runconfig, timeline
from . import runs as run_index

HERE = Path(__file__).resolve().parent
ROOT = run_index.ROOT               # a workload file a record names is read under it
PAGE = HERE / "site_page.html"
PRESETS = HERE / "site_presets.json"
LANES_JS = Path(timeline.__file__).with_name("lanes.js")
PART_BYTES = 15 * 1000 * 1000       # artifact hosting serves no gzip; GitHub refuses a file over 100 MB
WHOLE = 10 ** 12                    # spans: the site always holds the whole inference window of a run
MIN_TEXT = 16                       # a prompt or output text this long is looked for anywhere; a shorter one as a whole string
IPV4 = run_index.PUBLIC4          # four numbers with dots; a full stop after it or before it does not hide it
IPV6 = run_index.ADDRESS6           # in full or with "::", and a hardware address
HOME = re.compile(r"/(?:Users|home)/[^/\s\"]+")
SPLIT = {"single": "single", "PP": "pp", "TP": "tp", "hybrid": "hybrid", "unknown": "unknown"}
LINK_WORDS = {"lan": "LAN", "mapped": "internet, mapped port", "reverse": "internet, dialed back", "punch": "internet, hole punched", "relay": "relay",
              "loopback": "loopback"}


class SiteError(Exception):
    pass


def record_file(run_dir: Path) -> Path | None:
    """The record of a run folder: its record.json, else the masked copy its session keeps (runs.MASKED)."""
    own = run_dir / "record.json"
    if own.is_file():
        return own
    copy = run_dir.parent.parent.joinpath(*run_index.MASKED, run_dir.name + ".record.json")
    return copy if copy.is_file() else None


@contextmanager
def staged(run_dir: Path, record: Path):
    """The folder explorer.export reads: the run folder itself, or for a run whose record is the masked copy a
    temporary folder with that record and copies of its timeline files. The run folder is never written."""
    if record.parent == run_dir:
        yield run_dir
        return
    with tempfile.TemporaryDirectory(prefix="nocturne_site_") as tmp:
        d = Path(tmp) / run_dir.name
        d.mkdir()
        shutil.copyfile(record, d / "record.json")
        for f in timeline.run_files(run_dir, "timeline_*.jsonl*"):
            shutil.copyfile(f, d / f.name)
        yield d


def addresses(text: str) -> list:
    """Every address in a text: IPv4 with four parts of at most 255, IPv6 or a hardware address, a home folder path."""
    out = [m for m in IPV4.findall(text) if all(int(x) <= 255 for x in m.split("."))]
    return out + IPV6.findall(text) + HOME.findall(text)


def strings(obj) -> set:
    """Every string value and key inside a JSON value, stripped."""
    out, todo = set(), [obj]
    while todo:
        x = todo.pop()
        if isinstance(x, str):
            out.add(x.strip())
        elif isinstance(x, dict):
            todo.extend(x.keys())
            todo.extend(x.values())
        elif isinstance(x, (list, tuple)):
            todo.extend(x)
    return out


def job_prompts(run_dir: Path) -> dict | None:
    """{request id: its prompt text} of the job of a run, the counted requests and the warm-up ones. None: no job here, or not readable."""
    job = run_dir / "job.json"
    try:
        if not job.is_file() or not timeline.contained(job, run_dir):
            return None
        d = json.loads(job.read_text())
        return {str(q.get("id")): q["prompt"] for k in ("prompts", "warmup") for q in d.get(k) or [] if isinstance(q.get("prompt"), str)}
    except (ValueError, OSError, AttributeError, TypeError):
        return None


def workload_prompts(rec: dict) -> dict:
    """{request id: its prompt text} from the workload file the record names, the warm-up requests of the record too.
    Only when this checkout holds that file with the sha256 the record wrote: then its texts are the texts of the run."""
    w = rec.get("workload")
    try:
        f = (ROOT / str(w["file"])).resolve()
        if not f.is_relative_to(ROOT.resolve()) or not f.is_file():
            return {}
        got = runconfig.load_workload(f)
    except (KeyError, OSError, ValueError, TypeError):
        return {}
    if got["sha256"] != w.get("sha256"):
        return {}
    out = {str(q["id"]): q["prompt"] for q in got["prompts"]}
    out.update({str(i): got["warmup"]["prompt"] for i in (rec.get("warmup") or {}).get("requests") or []})
    return out


def run_texts(run_dir: Path, rec: dict, sets: dict | None = None) -> set:
    """The prompt texts, the warm-up prompt texts and the output texts of a run: what must never be in a site."""
    out = {p["text"] for p in rec.get("prompts") or [] if isinstance(p.get("text"), str)}
    sets = run_index.load_prompt_sets() if sets is None else sets
    ids = [p.get("id") for p in rec.get("prompts") or []] + list((rec.get("warmup") or {}).get("requests") or [])
    out |= {sets[i] for i in ids if i in sets}
    known = workload_prompts(rec)
    out |= {known[str(i)] for i in ids if str(i) in known}
    out |= set((job_prompts(run_dir) or {}).values())
    return {t for t in out if t.strip()}


def unknown_inputs(run_dir: Path, rec: dict, sets: dict | None = None) -> list:
    """The request ids of a run, warm-up ones too, whose prompt text is not known here: not in its job.json (missing or
    not readable), not in a prompt set and not in the workload file its record names. The site cannot be checked for a
    text this machine does not hold."""
    sets = run_index.load_prompt_sets() if sets is None else sets
    job, known = job_prompts(run_dir) or {}, workload_prompts(rec)
    ids = [p.get("id") for p in rec.get("prompts") or []] + list((rec.get("warmup") or {}).get("requests") or [])
    return [str(i) for i in ids if str(i) not in job and i not in sets and str(i) not in known]


def short_id(text: str) -> str:
    """The name of a short text in a message and in the reviewed list of the presets file: never the text itself."""
    return hashlib.sha256(text.strip().encode()).hexdigest()[:12]


def leaks(what: str, text: str, obj, secret: set, phrases: bool = False, reviewed=()) -> list:
    """Why a piece of the site must not be published: a list of reasons, empty when it may. The reasons name no secret.
    A long text (MIN_TEXT characters and more) is looked for inside every string value as it was before it was written
    (decoded), and in the written text as it is and as JSON writes it. A short text is looked for as a whole value;
    with `phrases` (the texts of the page, written by a person) also as a whole phrase inside a longer value, unless
    its short_id is in `reviewed` (the presets file says a person looked at it: a common word, not a quote of the run).
    A short text with no letter (the answer "12" of an arithmetic prompt) is a whole value only: a number inside a date
    or a count is not a quote of a run."""
    why = [f"{what}: an address or a home folder path ({len(found)} found)" for found in [addresses(text)] if found]
    held = strings(obj) if obj is not None else set()
    long_ = [t.strip() for t in secret if len(t.strip()) >= MIN_TEXT]
    n_long = sum(1 for t in long_ if t in text or json.dumps(t)[1:-1] in text or any(t in h for h in held))
    short = {t.strip() for t in secret if len(t.strip()) < MIN_TEXT}
    n_short = sum(1 for t in short if t in held)
    if n_long or n_short:
        why.append(f"{what}: {n_long + n_short} prompt or output text(s) of the runs")
    inside = sorted(short_id(t) for t in short if phrases and t not in held and short_id(t) not in reviewed and any(c.isalpha() for c in t)
                    and any(re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", h) for h in held))
    if inside:
        why.append(f"{what}: {len(inside)} short prompt or output text(s) of the runs inside a longer text ({', '.join(inside)}). When such a text is "
                   "a common word and not a quote of a run, list its name under reviewed_short_texts in the presets file")
    return why


def link_of(rec: dict, hosts: list, n_ranks: int) -> str:
    """A default name of the link of a run, from its record. The presets file gives a better one."""
    paths = sorted({p.get("path") for p in ((rec.get("network") or {}).get("paths") or []) if p.get("path")})
    if paths:
        return "; ".join(LINK_WORDS.get(p, p) for p in paths)
    return "none" if n_ranks <= 1 else "loopback" if len(hosts) <= 1 else "LAN"


def device_compute_s(lanes: dict) -> float:
    """Compute summed over the devices, in seconds: per device the time in which any of its ranks computes. Two ranks
    of one GPU take turns on it, so their blocks are counted once; with one rank per device this is the plain sum."""
    of_rank = {lanes["ranks"].index(r): i for i, d in enumerate(lanes["devices"]) for r in d.get("ranks") or [] if r in lanes["ranks"]}
    by = {}
    for c in lanes["compute"]:
        by.setdefault(of_rank.get(c[0], ("rank", c[0])), []).append((c[1], c[2]))
    return sum(timeline.length(timeline.union(iv)) for iv in by.values()) / 1000.0


def workload_tag(rec: dict, job: dict | None = None) -> str | None:
    """A short name of the work a run executed, equal for two runs only when their workload ids are equal (the prompt
    texts in order, the tokens asked, the EOS policy: runconfig.workload_of). None when the record does not establish
    it: equal request labels and token counts do not tell two texts apart. Pure."""
    try:
        w = runconfig.workload_of(rec, job)
    except (KeyError, TypeError, ValueError):       # a job file that does not say what it asked for
        return None
    return None if w["source"] == runconfig.WORKLOAD_UNKNOWN else hashlib.sha256(str(w["id"]).encode()).hexdigest()[:12]


def numbers(rec: dict, data: dict, crit: dict | None, job: dict | None = None) -> dict:
    """The work and latency numbers of one run for index.json, from its record, its exported lanes and the critical
    compute of its timeline. Pure. Work is the device compute time per token, the overlapping ranks of one device
    counted once; a piece is one compute block of one rank.
    Tokens per second is the number of the record (the requester's wall time), else tokens over the window."""
    crit, lanes = crit or {}, data["lanes"]
    planned = rec.get("planned") or []
    hosts = []
    for s in planned:
        if s.get("host") not in hosts:
            hosts.append(s.get("host"))
    tokens = sum(len(p.get("tokens") or []) for p in rec.get("prompts") or [])
    window = crit.get("window_s") or lanes["domain"][1] / 1000.0
    devices = len(lanes["devices"])
    csum, cpath = device_compute_s(lanes) if lanes["compute"] else None, crit.get("critical_compute_s")
    rate = (rec.get("throughput") or {}).get("tokens_per_s") or (tokens / window if window else None)
    per = lambda s: None if s is None or not tokens else 1000.0 * s / tokens  # noqa: E731
    step = crit.get("critical_compute_s_per_token")
    return {"id": data["id"], "model": run_index.model_name((rec.get("model") or {}).get("key")), "split": SPLIT[run_index.mode_of(planned)],
            "k": int((rec.get("args") or {}).get("slots") or 1), "hosts": ", ".join(str(h) for h in hosts), "link": link_of(rec, hosts, len(planned)),
            "tokens": tokens, "window_s": round(window, 3), "tokens_per_s": round(rate, 3) if rate else None, "devices": devices,
            "compute_sum_s": None if csum is None else round(csum, 3), "critical_s": None if cpath is None else round(cpath, 3),
            "critical_ms_per_decode_token": None if step is None else round(1000.0 * step, 2),
            "compute_ms_per_token": None if per(csum) is None else round(per(csum), 1),
            "device_ms_per_token": None if not tokens else round(1000.0 * devices * window / tokens, 1),
            "pieces_per_device_per_token": round(len(lanes["compute"]) / devices / tokens, 1) if devices and tokens else None,
            "prompts_id": workload_tag(rec, job), "date": rec.get("date")}


def about_of(row: dict, rec: dict) -> str:
    """The line under a run's name. Built here from fields that are safe to publish, in place of the one of the export."""
    parts = [row["model"], row["split"], rec.get("date"), f"{row['tokens_per_s']:.2f} tokens per second" if row.get("tokens_per_s") else None, rec.get("outcome")]
    return " \u00b7 ".join(str(x) for x in parts if x)


def rounded(x, digits: int = 3):
    """A JSON value with every float rounded: the times of the lanes are milliseconds, three digits keep a microsecond."""
    if isinstance(x, float):
        return round(x, digits)
    if isinstance(x, list):
        return [rounded(v, digits) for v in x]
    if isinstance(x, dict):
        return {k: rounded(v, digits) for k, v in x.items()}
    return x


README = """# {title}, static site

The explorer of recorded Nocturne runs as a static site: `index.html`, the renderer `lanes.js`, the list `index.json`,
and the data of {n} run(s) in `runs/` (plain JSON text in parts of at most {part} MB, {mb} MB in all).
No server code and no build step. It runs on GitHub Pages or any static host.

Written by `python -m nocturne.dashboard.site` (docs/DASHBOARD.md section 15). Do not edit it by hand: build it again.

What is public once it is on a public host: host names, device names, timings, bytes, the model name and run ids.
The build checked that no address, no home folder path, no prompt text and no output text is in any file of the site.

## Open it on your own machine

The page loads its data with `fetch`, which a browser does not allow from a file opened by double click. Serve the folder:

```bash
python3 -m http.server 8000 --bind localhost
```

Then open `http://localhost:8000/`. A preset has its own link, for example `http://localhost:8000/#{preset}`.

Presets: {presets}.
"""


def split_text(text: str, size: int = PART_BYTES) -> list:
    """An ASCII text in parts of at most `size` bytes; the parts joined give the text back."""
    return [text[i:i + size] for i in range(0, len(text), size)] or [""]


def one_run(run_dir: Path, sets: dict | None = None) -> dict:
    """{"row": the index row, "text": the run data as ASCII JSON, "obj", "secret": its prompt and output texts}."""
    record = record_file(run_dir)
    if record is None:
        raise SiteError(f"{run_dir}: no record.json, and no masked copy of it under {'/'.join(run_index.MASKED)} of its session")
    rec = json.loads(record.read_text())
    with staged(run_dir, record) as d:
        try:
            data = explorer.export(d, None, WHOLE)
            crit = timeline.critical_compute(timeline.load(d, rec.get("clock")), rec.get("requests"))
        except (OSError, ValueError) as e:
            raise SiteError(str(e).replace(str(d), str(run_dir))) from e
    try:
        job = json.loads((run_dir / "job.json").read_text()) if job_prompts(run_dir) is not None else None
    except (OSError, ValueError):
        job = None
    row = numbers(rec, data, crit, job if isinstance(job, dict) else None)
    for k in ("tokens_per_s", "compute_ms_per_token", "critical_ms_per_decode_token", "device_ms_per_token", "pieces_per_device_per_token"):
        if row[k] is None:
            raise SiteError(f"{run_dir}: the run has no {k.replace('_', ' ')} (no token, or a timeline with no critical compute)")
    data = dict(data, about=about_of(row, rec), lanes=rounded(data["lanes"]))
    return {"row": row, "obj": data, "text": json.dumps(data, separators=(",", ":")), "secret": run_texts(run_dir, rec, sets),
            "unknown": unknown_inputs(run_dir, rec, sets)}


def load_presets(path: str | Path | None) -> dict:
    p = Path(path) if path else PRESETS
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError) as e:
        raise SiteError(f"the presets file {p} was not read: {e}") from e
    if not isinstance(d, dict):
        raise SiteError(f"the presets file {p}: a JSON object is needed")
    return d


def page_data(presets: dict, rows: list, log=print) -> dict:
    """What the page gets from the presets file: the title, the texts, and the presets whose runs are in the site."""
    have, keep = {r["id"] for r in rows}, []
    for p in presets.get("presets") or []:
        if p.get("a") in have and (not p.get("b") or p["b"] in have):
            keep.append({k: p.get(k) for k in ("key", "title", "a", "b", "text")})
        else:
            log(f"[site] preset {p.get('key')} left out: its runs are not in this site")
    return {"title": presets.get("title") or "Nocturne Run Explorer", "presets": keep, "sections": presets.get("sections") or [],
            "how_to_read": presets.get("how_to_read")}


def build(site: str | Path, run_dirs: list, presets: str | Path | None = None, log=print, sets: dict | None = None, part_bytes: int = PART_BYTES,
          unchecked_inputs: bool = False) -> dict:
    """Write the site. Every piece is checked before the first file is written; SiteError names what stopped it.
    Every piece is checked for the texts of all the runs of the site, not of its own run alone."""
    site, pre = Path(site), load_presets(presets)
    names = pre.get("runs") or {}
    reviewed = {str(x) for x in pre.get("reviewed_short_texts") or []}
    rows, texts, why, secret, seen, pieces, unknown = [], {}, [], set(), set(), [], []
    for d in run_dirs:
        d = Path(d).resolve()
        one = one_run(d, sets)
        row = one["row"]
        if row["id"] in seen:
            raise SiteError(f"{d}: run id {row['id']} is given twice")
        seen.add(row["id"])
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", row["id"]):
            raise SiteError(f"{d}: run id {row['id']!r} cannot name a file of the site")
        over = names.get(row["id"]) or {}
        row.update({"label": over.get("label") or row["id"], "hosts": over.get("hosts") or row["hosts"], "link": over.get("link") or row["link"]})
        parts = split_text(one["text"], part_bytes)
        row.update({"parts": len(parts), "mb": round(len(one["text"]) / 1e6, 1)})
        secret |= one["secret"]
        pieces.append((f"run {row['id']}", one["text"], one["obj"]))
        if one["unknown"]:
            unknown.append(f"{row['id']} ({len(one['unknown'])} of its requests)")
        rows.append(row)
        texts[row["id"]] = parts
        log(f"[site] {row['id']}: {row['tokens']} tokens, {row['tokens_per_s']:.2f} tokens per second, {row['mb']} MB in {len(parts)} part(s)")
    index = json.dumps(rows, indent=1)
    data = page_data(pre, rows, log)
    html = timeline.fill_page(PAGE.read_text(), data)
    lanes = LANES_JS.read_text()
    total = sum(len(t) for parts in texts.values() for t in parts)
    keys = [p["key"] for p in data["presets"]]
    readme = README.format(title=data["title"], n=len(rows), part=part_bytes // 10 ** 6, mb=round(total / 1e6), preset=keys[0] if keys else "KEY",
                           presets=", ".join(f"`{k}`" for k in keys) or "none")
    if unknown and not unchecked_inputs:
        raise SiteError("nothing was written, the prompt text of some requests is not known on this machine (no job.json in the run folder that "
                        "can be read, no prompt set with the id), so the site cannot be checked for it: " + "; ".join(unknown)
                        + ". Build where the job.json files are, or pass --unchecked-inputs to build without that check")
    for what, text, obj in pieces:
        why += leaks(what, text, obj, secret)
    why += (leaks("index.json", index, rows, secret, True, reviewed) + leaks("index.html", html, data, secret, True, reviewed)
            + leaks("lanes.js", lanes, None, secret) + leaks("README.md", readme, [readme], secret, True, reviewed))
    if unknown:
        log(f"[site] not checked for the prompt texts of: {'; '.join(unknown)} (--unchecked-inputs)")
    if why:
        raise SiteError("nothing was written, the site would hold what must stay private: " + "; ".join(why))
    (site / "runs").mkdir(parents=True, exist_ok=True)
    for old in (site / "runs").glob("*.part*.txt"):
        old.unlink()
    for rid, parts in texts.items():
        for i, t in enumerate(parts):
            (site / "runs" / f"{rid}.part{i}.txt").write_text(t, encoding="ascii")
    (site / "index.json").write_text(index + "\n")
    (site / "index.html").write_text(html)
    (site / "lanes.js").write_text(lanes)
    (site / "README.md").write_text(readme)
    (site / ".nojekyll").write_text("")
    log(f"[site] wrote {site}: {len(rows)} run(s), {total / 1e6:.1f} MB of run data, {len(data['presets'])} preset(s). "
        f"Open it through a web server, for example: python3 -m http.server 8000 --bind localhost --directory {site}")
    return {"runs": rows, "bytes": total, "presets": keys}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nocturne.dashboard.site", description=__doc__.splitlines()[0])
    ap.add_argument("--site", required=True, help="the folder to write: index.html, lanes.js, index.json, runs/")
    ap.add_argument("run_dirs", nargs="+", help="run folders recorded with --timeline")
    ap.add_argument("--presets", help=f"the texts, labels and presets of the page (default {PRESETS.name} beside this module)")
    ap.add_argument("--unchecked-inputs", action="store_true", help="build also when the prompt text of a run is not known on this machine "
                    "(no job.json, no prompt set): the site is then not checked for that text")
    a = ap.parse_args(argv)
    try:
        build(a.site, a.run_dirs, a.presets, unchecked_inputs=a.unchecked_inputs)
    except SiteError as e:
        print(f"[site] {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
