"""The operator's side of the guest view (docs/DASHBOARD.md section 16, docs/INTERNET.md section 14): the line of a run
in flight goes to the tracker every 2 s, and when the run ends its run card and its timeline, with the operator key.
Usage: python -m nocturne.dashboard.push --tracker HOST:PORT [--follow] [--no-pages] [--remove SESSION/RUN_ID] [RUN_DIR ...]
The pages hold the model, the workload, the placement, the host names and the times of the run; anyone who reaches the
tracker's port reads them (ADR-009). Every address (IPv4, IPv6, hardware) and every home folder name in a page is masked
before it leaves this machine, and a page that holds a prompt or answer text of its run is not sent."""
import argparse
import html
import json
import re
import sys
import threading
import time
from pathlib import Path

from ..net.client import Tracker, TrackerError, parse
from . import jobs
from .runs import ADDRESS6, RunIndex, brief

INTERVAL_S = 2.0
RUN_PAGES = ("run_card.html", "timeline.html")
RUN_FIELDS = ("date", "ts", "outcome", "model", "mode", "hosts", "n_ranks", "ms_per_step", "tok_per_s", "tokens_out")
MODES = ("off", "live", "pages")
HOME = re.compile(r"/(Users|home)/(?!\(user\))(?:[^/\n\"'<>\\]+(?=/)|[^/\s\"'<>]+)")      # a name with a space is one name when a folder follows it
WIN_HOME = re.compile(r"([A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/))(?:[^\\/\n\"'<>]+(?=[\\/])|[^\\/\s\"'<>]+)")
LABEL4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d)(?!\.\d)(?::\d+)?")     # also inside a label: run_192.168.1.5_x
MAC_HYPHEN = re.compile(r"(?<![0-9A-Za-z-])[0-9A-Fa-f]{2}(?:-[0-9A-Fa-f]{2}){5}(?![0-9A-Za-z-])")
UNKNOWN = "the prompt texts of the run are not known on this machine, so the page cannot be checked for them; Show on the tracker's page sends it"
HOLDS = "it holds a prompt or answer text of the run"
RETRY_S = 60.0              # after a tracker that has no route for the guest view (it runs older code), ask again this late
OFF = "publishing is off for this dashboard (--publish off): nothing of a run goes to the tracker's page. Start the dashboard with --publish live or pages"
PENDING_S = 600.0           # a run that ended while the tracker did not answer is published when it answers again, for this long


def status_of(e) -> int | None:
    """The HTTP status in the text of a tracker client's error; None when the tracker did not answer. Pure."""
    m = re.search(r": (\d{3}) ", str(e) + " ")
    return int(m.group(1)) if m else None


def old_code(e) -> bool:
    return status_of(e) in (404, 405)


def refused(e) -> bool:
    """A refusal a second try does not change: the tracker answered, and said no to this run (a page too large, a name it does not take)."""
    s = status_of(e)
    return s is not None and 400 <= s < 500 and s not in (404, 405, 408, 429)


def live_line(a: dict) -> dict:
    """What the tracker's page shows of a run in flight, from one row of jobs.live(): names, the phase, counts, the
    shipping bytes per rank. No log line: a log holds addresses. Pure."""
    ship = [{k: s.get(k) for k in ("rank", "sent", "need", "total", "mb_per_s", "left_s", "done")} for s in a.get("ship") or []]
    return {"run_id": str(a.get("run_id")), "session": str(a.get("session")), "phase": a.get("phase"), "elapsed_s": a.get("elapsed_s"),
            "prompts_total": a.get("prompts_total"), "prompts_done": a.get("prompts_done"), "tokens_done": a.get("tokens_done"),
            "tokens_per_s": a.get("tokens_per_s"), "ship": ship}


def run_line(s: dict) -> dict:
    """The row of a finished run in the tracker's list, from its summary: a fixed list of fields. Pure."""
    def clean(v):
        return public_page(v)[0] if isinstance(v, str) else [clean(x) for x in v] if isinstance(v, list) else v
    return {k: clean(s.get(k)) for k in RUN_FIELDS}


def public_page(page: str) -> tuple:
    """(the text with every address and every home folder name masked, how many were masked). Pure."""
    out, n = LABEL4.subn("(address)", page)
    out, k = ADDRESS6.subn("(address)", out)
    out, j = MAC_HYPHEN.subn("(address)", out)
    out, w = WIN_HOME.subn(lambda x: x.group(1) + "(user)", out)
    out, m = HOME.subn(lambda x: f"/{x.group(1)}/(user)", out)
    return out, n + k + j + m + w


def texts_of(run_dir: Path) -> tuple:
    """(the prompt and answer texts of a run that this machine holds, long ones; the request ids whose prompt text it
    does not hold). A run with no readable record is one unknown."""
    from . import site
    try:
        rec = json.loads((Path(run_dir) / "record.json").read_text())
    except (OSError, ValueError):
        return set(), ["the record of the run"]
    return {t.strip() for t in site.run_texts(Path(run_dir), rec) if len(t.strip()) >= site.MIN_TEXT}, site.unknown_inputs(Path(run_dir), rec)


def holds_text(page: str, texts) -> bool:
    """Is one of the texts in the page, as it is, as JSON writes it or as HTML writes it. Pure."""
    return any(t in page or json.dumps(t)[1:-1] in page or html.escape(t) in page for t in texts)


def publish(tr, run_dir: Path, summary: dict, pages: bool = True, approved: bool = False) -> dict:
    """Send the row of a finished run and, with `pages`, its two pages. A page that holds a prompt or answer text of the
    run is never sent. A page of a run whose prompt texts this machine does not hold cannot be checked: it is sent only
    with `approved` (the operator asked for this run by name). {"session", "run_id", "pages", "masked", "held": {page: why}}."""
    session, run_id = str(summary["session"]), str(summary["run_id"])
    base = f"/api/view/runs/{session}/{run_id}"
    tr.call("PUT", base, json=run_line(summary))
    sent, masked, held = [], 0, {}
    texts, unknown = texts_of(run_dir) if pages else (set(), [])
    for name in RUN_PAGES if pages else ():
        f = Path(run_dir) / name
        if f.is_symlink() or not f.is_file():
            continue
        text, n = public_page(f.read_text(errors="replace"))
        if holds_text(text, texts):
            held[name] = HOLDS
        elif unknown and not approved:
            held[name] = UNKNOWN
        else:
            tr.call("PUT", f"{base}/{name}", content=text.encode(), headers={"content-type": "text/html"}, timeout=120.0)
            sent.append(name)
            masked += n
    return {"session": session, "run_id": run_id, "pages": sent, "masked": masked, "held": held}


class Pusher:
    """Follows the runs in flight on this machine and tells the tracker. `mode`: off, live (the line only), pages (the
    line, and the pages of a run when it ends). One tick does nothing over the network when no run is in flight."""

    def __init__(self, view, index: RunIndex, store=None, mode: str = "pages", interval: float = INTERVAL_S, live=None, log=print, now=time.time):
        if mode not in MODES:
            raise ValueError(f"mode: one of {', '.join(MODES)}")
        self.view, self.index, self.store, self.mode, self.interval, self.log, self.now = view, index, store, mode, float(interval), log, now
        self._live = live or (lambda: jobs.live(self.store))
        self.flying: set = set()
        self.pending: dict = {}             # (session, run_id) of a run that ended -> when it ended
        self.removed: set = set()           # runs the operator took off the tracker's page: never sent again unless asked for by name
        self._work = threading.Lock()       # one publication or removal at a time
        self.silent_until = 0.0
        self.state = {"mode": mode, "ok": None, "error": None, "at": None, "live": 0, "published": []}
        self._stop, self._thread, self._lock = threading.Event(), None, threading.Lock()

    def status(self) -> dict:
        with self._lock:
            return dict(self.state, published=list(self.state["published"]))

    def _said(self, ok: bool, error: str | None = None, **more) -> None:
        with self._lock:
            if error and error != self.state["error"]:
                self.log(f"[push] {error}")
            self.state.update(ok=ok, error=error, at=self.now(), **more)

    def tick(self) -> dict:
        if self.mode == "off":
            return self.status()
        now = self.now()
        flying = {(str(a.get("session")), str(a.get("run_id"))): a for a in self._live() if a.get("run_id")}
        self.pending.update({k: now for k in self.flying if k not in flying})
        self.pending = {k: t for k, t in self.pending.items() if now - t <= PENDING_S and k not in flying}
        self.flying = set(flying)
        if not flying and not self.pending:
            with self._lock:
                self.state["live"] = 0
            return self.status()
        if now < self.silent_until:
            return self.status()
        if not self.view.can_order():
            self._said(False, "the run is not shown on the tracker's page: " + (self.view.status().get("why_read_only") or "the tracker takes no order"), live=0)
            return self.status()
        tr = self.view.client()
        try:
            for a in flying.values():
                tr.call("POST", "/api/view/live", json=live_line(a))
        except TrackerError as e:
            return self._failed(e, now)
        left = None
        for key in sorted(self.pending):                    # each run by itself: one that fails does not hold the next
            with self._work:
                if key not in self.pending:                 # taken off the page while this tick ran
                    continue
                try:
                    tr.call("POST", "/api/view/live", json={"run_id": key[1], "session": key[0], "ended": True})
                    if key not in self.removed:
                        self._publish(tr, *key)
                    del self.pending[key]
                except TrackerError as e:
                    if old_code(e) or status_of(e) is None:         # no route, or no answer: the next run fares the same
                        return self._failed(e, now)
                    if refused(e):
                        del self.pending[key]
                        self.log(f"[push] {key[0]}/{key[1]}: the tracker refused it, so it is not sent again: {str(e)[-160:]}")
                    left = f"the tracker did not take {key[0]}/{key[1]}: {str(e)[-160:]}"
        self._said(left is None, left, live=len(flying))
        return self.status()

    def _failed(self, e, now: float) -> dict:
        if old_code(e):
            self.silent_until = now + RETRY_S
            self._said(False, "the tracker has no route for the guest view: it runs code from before part 7 (docs/INTERNET.md section 14)", live=0)
        else:
            self._said(False, f"the tracker did not take the line of the run: {str(e)[-160:]}", live=0)
        return self.status()

    def _publish(self, tr, session: str, run_id: str) -> None:
        if self.mode != "pages":
            return
        self.index.all(max_age=0.0)
        s, d = self.index.get(session, run_id), self.index.run_dir(session, run_id)
        if not s or not d:
            self.log(f"[push] {session}/{run_id} ended with no record in this checkout: nothing published")
            return
        got = publish(tr, d, brief(s))
        self.log(f"[push] {session}/{run_id}: on the tracker's page" + (f" with {', '.join(got['pages'])}" if got["pages"] else ", no page")
                 + (f"; {got['masked']} address(es) masked" if got["masked"] else "")
                 + "".join(f"; {name} was not sent: {why}" for name, why in got["held"].items()))
        with self._lock:
            self.state["published"] = (self.state["published"] + [dict(got, at=self.now())])[-20:]

    def publish_run(self, session: str, run_id: str) -> dict:
        """The page action: the row and the pages of one finished run, now. Refused when publishing is off."""
        if self.mode == "off":
            raise jobs.JobError(OFF)
        s, d = self.index.get(session, run_id), self.index.run_dir(session, run_id)
        if not s or not d:
            raise jobs.JobError("no such run")
        if not self.view.can_order():
            raise jobs.JobError("the tracker takes nothing from this machine: " + (self.view.status().get("why_read_only") or "no operator key"))
        with self._work:
            try:
                got = publish(self.view.client(), d, brief(s), pages=True, approved=True)
            except TrackerError as e:
                raise jobs.JobError(f"the tracker did not take the run: {str(e)[-200:]}") from e
            self.removed.discard((session, run_id))
            self.pending.pop((session, run_id), None)
        with self._lock:
            self.state["published"] = (self.state["published"] + [dict(got, at=self.now())])[-20:]
        return got

    def remove_run(self, session: str, run_id: str) -> dict:
        """The page action: take a run off the tracker's page, in every mode. The run is not sent again by itself:
        what waits for it is dropped, and a later end of the same run publishes nothing."""
        with self._work:
            self.removed.add((session, run_id))
            self.pending.pop((session, run_id), None)
            if not self.view.can_order():
                raise jobs.JobError("the tracker takes nothing from this machine: " + (self.view.status().get("why_read_only") or "no operator key"))
            try:
                return self.view.client().call("DELETE", f"/api/view/runs/{session}/{run_id}")
            except TrackerError as e:
                raise jobs.JobError(f"the tracker did not remove the run: {str(e)[-200:]}") from e

    def can_publish(self) -> tuple:
        """(may the page action send a run now, why not)."""
        if self.mode == "off":
            return False, OFF
        if not self.view.can_order():
            return False, "This machine holds no operator key the tracker accepts"
        return True, None

    def published(self) -> dict:
        """{"session/run_id": [page names]} of what the tracker shows, read from its public list. Empty when it does not answer."""
        try:
            rows = self.view.client().call("GET", "/api/view/runs?limit=200")["runs"]
        except (TrackerError, KeyError, TypeError):
            return {}
        return {f"{r.get('session')}/{r.get('run_id')}": r.get("pages") or [] for r in rows if r.get("pushed")}

    def start(self) -> None:
        if self.mode == "off" or self._thread:
            return

        def loop():
            while not self._stop.wait(self.interval):
                try:
                    self.tick()
                except Exception as e:      # noqa: BLE001 - the guest view never stops the console
                    self._said(False, f"{type(e).__name__}: {str(e)[-160:]}")
        self._thread = threading.Thread(target=loop, daemon=True, name="push")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


class _View:
    """The little of a TrackerView the pusher needs, for the command line."""

    def __init__(self, addr: tuple):
        self.tr = Tracker(*addr, timeout=10.0)

    def client(self):
        return self.tr

    def can_order(self) -> bool:
        try:
            return bool(self.tr.whoami().get("local"))
        except TrackerError:
            return False

    def status(self) -> dict:
        return {"why_read_only": "the tracker does not answer, or this machine holds no operator key for it (~/.nocturne/operator_keys.json)"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nocturne.dashboard.push", description=__doc__.splitlines()[0])
    ap.add_argument("--tracker", required=True, help="HOST:PORT of the tracker; this machine must hold its operator key (ADR-011)")
    ap.add_argument("--follow", action="store_true", help="stay, and send the line of every run in flight on this machine every 2 s")
    ap.add_argument("--no-pages", action="store_true", help="send the line and the row of a run, not its run card and its timeline")
    ap.add_argument("--remove", action="append", default=[], metavar="SESSION/RUN_ID", help="take a run off the tracker's page")
    ap.add_argument("run_dirs", nargs="*", help="finished run folders to show on the tracker's page")
    a = ap.parse_args(argv)
    view, index = _View(parse(a.tracker)), RunIndex()
    if not view.can_order():
        print(f"[push] {view.status()['why_read_only']}", file=sys.stderr)
        return 1
    p = Pusher(view, index, mode="live" if a.no_pages else "pages")
    try:
        for item in a.remove:
            session, _, run_id = item.partition("/")
            print(f"[push] {item}: {'removed' if p.remove_run(session, run_id).get('removed') else 'was not on the page'}")
        for d in a.run_dirs:
            d = Path(d).resolve()
            s = index.get(d.parent.parent.name, d.name)
            if not s:
                print(f"[push] {d}: no record of this run in the experiments folder", file=sys.stderr)
                return 1
            got = publish(view.client(), d, brief(s), pages=not a.no_pages, approved=True)
            print(f"[push] {got['session']}/{got['run_id']}: on the tracker's page" + (f" with {', '.join(got['pages'])}" if got["pages"] else ", no page")
                  + (f"; {got['masked']} address(es) masked" if got["masked"] else "")
                  + "".join(f"; {name} was not sent: {why}" for name, why in got["held"].items()))
    except (jobs.JobError, TrackerError) as e:
        print(f"[push] {e}", file=sys.stderr)
        return 1
    if a.follow:
        print("[push] following the runs in flight; Ctrl-C to stop", flush=True)
        try:
            while True:
                p.tick()
                time.sleep(INTERVAL_S)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
