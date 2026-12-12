"""Recorder and sampler of one rank process (session 10, A3). Off unless the run asks for a timeline.
Recorder: a cursor on the raw monotonic clock (clock.now_ns, not slewed by the OS time service). lap(kind) closes the span from the cursor to now with that kind, so every
instant of a step belongs to exactly one span. Kinds: compute (ends after a device sync, so it is real device time),
host_copy (tensor to the host, sum, tensor back to the device), send (bytes, destination), recv_wait (blocked on the
upstream link or on a head rank, with source), allreduce_wait (blocked on a group peer), other (Python between steps).
Before an all-reduce a rank of a TP group records two compute spans: its thread's work, then the wait for the device,
marked `ch` = CH_SYNC (session 14). Both are compute to every reader; tpcost.py tells them apart.
With --async-send the sender thread adds its own spans, which overlap those: tx_wait (it waits for a tensor to reach the
host) and tx_send (bytes, destination). The compute thread then does no device sync, so its spans are thread time.
Events stay in memory and are written once, at shutdown, as timeline_<rank>.jsonl.gz: a header line, then one JSON
array per event in the order of COLS (gzip: a TP run of 500 steps is 7 MB per rank as plain text).
Sampler: a thread that reads cumulative counters every 20 ms (process CPU seconds; for the host sampler also host busy
CPU seconds and bytes per network interface). On a host with a CUDA rank the host sampler also runs one nvidia-smi for
every GPU of the host, every 100 ms; it ends with its rank (atexit, and on Linux a parent death signal). Written as
samples_rank_<rank>.jsonl.gz (timeline.py merges them into samples_<host>.jsonl). Rates are formed later from differences (timeline.py).
Session 11: phase spans (manifest, connect, link_probe, load, ship, wait_ready, clock_sync, tokenizer, warmup, teardown; on a
rank link_probe, receive_slices, load, ready). Each is [name, t0_ns, t1_ns, info] on the same clock and is written in the header line of the timeline
file (key `phases`), so files and readers from before session 11 are unchanged. docs/MEASUREMENT.md section 9."""
import atexit
import contextlib
import gzip
import json
import os
import shutil
import subprocess
import threading
import time
import weakref
from pathlib import Path

from . import clock as _clock
from .clock import now_ns
from .devices import SHARED_RAM

COLS = ("kind", "t0_ns", "t1_ns", "step", "req", "peer", "bytes", "tokens", "slot", "ch", "r0_ns")
# r0_ns (session 14): on a wait span, when the header of the awaited frame had been read: the wait ends there and the read
# of the frame begins. None on every other span. On a wait whose frame another thread read it is the time that thread read
# the header, which can lie before the span (None in files of 2026-12-11 and before). Older files have ten columns.
CH_GROUP, CH_PIPE, CH_CTL = "g", "p", "c"      # which socket to that peer: the group link, the pipeline link, the control link
CH_SYNC = "y"                                  # on a compute span: the wait for the device before an all-reduce (session 14, tpcost)
KINDS = ("compute", "host_copy", "send", "recv_wait", "allreduce_wait", "other")
ASYNC_KINDS = ("tx_wait", "tx_send")      # spans of a sending thread; they overlap the spans above. tx_wait: only --async-send.
                                          # tx_send: also an all-reduce frame that left on a thread (hybrid.FrameThread):
                                          # too large to send inline, or behind a frame that is still leaving
INTERVAL_S = 0.02
GPU_INTERVAL_MS = 100


def file_name(prefix: str, rank: str) -> str:
    return f"{prefix}_{rank.replace('/', '_')}.jsonl.gz"


def _stamp() -> int:
    """The clock of the read start (transport.STAMP). It asks the clock module at every call, so it is the raw clock of
    this process whatever a test did to the name `now_ns` of this module."""
    return _clock.now_ns()


_live = 0
_live_lock = threading.Lock()


def _release() -> None:
    """One recorder less. With none left the links of this process read no clock again, as in a process that never recorded."""
    global _live
    from . import transport
    with _live_lock:
        _live = max(0, _live - 1)
        if not _live and transport.STAMP is _stamp:
            transport.STAMP = None


class Recorder:
    def __init__(self, name: str, gid: int, host: str, device: str):
        global _live
        from . import transport
        with _live_lock:
            _live += 1
            transport.STAMP = _stamp        # this process records: its links keep when the header of each frame arrived
        self.close = weakref.finalize(self, _release)      # at write(), at close() or when the recorder is dropped; once
        self.meta = {"rank": name, "gid": gid, "host": host, "device": device, "pid": os.getpid(), "clock": "monotonic_raw_ns",
                     "cols": list(COLS)}
        self.ev: list[tuple] = []
        self.phases: list[list] = []
        self.t = now_ns()
        self.step, self.req, self.tokens, self.slot = -1, 0, 0, 0
        self._steps = 0
        self._req_seen = 0

    def begin(self, req: int, tokens: int, slot: int = 0) -> tuple:
        """A new step starts; the cursor stays where the previous step left it. Returns the step's context, for use()."""
        self.step = self._steps
        self._steps += 1
        self.req, self.tokens, self.slot = req, tokens, slot
        return (self.step, req, tokens, slot)

    def full_req(self, low: int, mod: int) -> int:
        """The request number of a frame from its low bits (the frame carries it modulo `mod`): the number nearest to the
        last one seen. Right while the requests in flight are fewer than mod / 2 apart, so a long run keeps its numbers."""
        d = (low - self._req_seen) % mod
        if d >= mod // 2:
            d -= mod
        self._req_seen = max(0, self._req_seen + d)
        return self._req_seen

    def use(self, ctx: tuple) -> None:
        """Spans from now on belong to this step (two interleaved requests take turns on one cursor)."""
        self.step, self.req, self.tokens, self.slot = ctx

    def skip(self) -> None:
        """Move the cursor to now without a span (the time between requests on the coordinator)."""
        self.t = now_ns()

    def lap(self, kind: str, peer: str | None = None, nbytes: int = 0, ch: str | None = None, read0: int | None = None) -> None:
        """`ch` names the socket of a send or a wait: two ranks can share two sockets (group link and control link).
        `read0`: on a wait, when the header of the frame had arrived (transport.Link.last_head_ns)."""
        t = now_ns()
        self.ev.append((kind, self.t, t, self.step, self.req, peer, nbytes, self.tokens, self.slot, ch, read0))
        self.t = t

    def lap_to(self, kind: str, t1: int, peer: str | None = None, nbytes: int = 0, ch: str | None = None,
               read0: int | None = None) -> None:
        """A wait that ended at `t1` on another thread: the reader thread had the frame off the socket then, whenever this
        thread came to take it. The span runs from the cursor to t1 and the cursor moves there. A frame that was
        complete before the cursor was not waited for: its span has no length, at t1. `read0`: when that thread had
        read the header of the frame; it can lie before the span."""
        t1 = min(int(t1), now_ns())
        t0 = min(self.t, t1)
        self.ev.append((kind, t0, t1, self.step, self.req, peer, nbytes, self.tokens, self.slot, ch, read0))
        self.t = max(self.t, t1)

    def ctx(self) -> tuple:
        """The context of the step in work, for a span another thread records later (span)."""
        return (self.step, self.req, self.tokens, self.slot)

    def span(self, kind: str, t0: int, t1: int, ctx: tuple | None, peer: str | None = None, nbytes: int = 0,
             ch: str | None = None) -> None:
        """A span of another thread (the sender), with its own times and the context of the step it serves."""
        step, req, tokens, slot = ctx or (-1, 0, 0, 0)
        self.ev.append((kind, t0, t1, step, req, peer, nbytes, tokens, slot, ch, None))

    def phase(self, name: str, t0: int, t1: int, **info) -> None:
        """A phase of the run outside the steps (setup, warm-up, teardown), with its own times on this clock."""
        self.phases.append([name, int(t0), int(t1), info])

    def write(self, run_dir: str | Path) -> Path:
        d = Path(run_dir)
        d.mkdir(parents=True, exist_ok=True)
        p = d / file_name("timeline", self.meta["rank"])
        with gzip.open(p, "wt") as f:
            f.write(json.dumps(dict(self.meta, events=len(self.ev), phases=self.phases)) + "\n")
            for e in self.ev:
                f.write(json.dumps(e, separators=(",", ":")) + "\n")
        self.close()
        return p


@contextlib.contextmanager
def phase_span(rec: "Recorder | None", name: str, **info):
    """Record the block as a phase span. Without a recorder (no --timeline) it does nothing and reads no clock. The
    block may add to the yielded dict; a block that raises leaves no span."""
    if rec is None:
        yield info
        return
    t0 = now_ns()
    yield info
    rec.phase(name, t0, now_ns(), **info)


def ifaces_for(addrs: list[str]) -> list[str]:
    """Names of the interfaces that carry the given addresses (the ones the rank listens on)."""
    try:
        import psutil
    except ImportError:
        return []
    out = []
    for name, lst in psutil.net_if_addrs().items():
        if any(a.address in addrs for a in lst) and name not in out:
            out.append(name)
    return out


def parse_smi(line: str) -> tuple[int, float, float] | None:
    """"0, 37, 2048" (GPU index, utilization percent, memory used MiB) from nvidia-smi csv,noheader,nounits."""
    parts = [x.strip() for x in line.split(",")]
    try:
        return int(parts[0]), float(parts[1]), float(parts[2])
    except (ValueError, IndexError):
        return None


def smi_argv() -> list[str]:
    """Every GPU of the host, one line per GPU per interval."""
    return ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-lms", str(GPU_INTERVAL_MS)]


def _die_with_parent() -> None:
    """Linux: the child gets SIGTERM when this process dies, however it dies (prctl PR_SET_PDEATHSIG)."""
    try:
        import ctypes
        import signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)
    except Exception:      # noqa: BLE001 - not Linux, or no libc: atexit still stops the child on a normal exit
        pass


class Sampler:
    def __init__(self, rank: str, host: str, device: str, ifaces: list[str], host_level: bool, interval_s: float = INTERVAL_S,
                 gpu: bool | None = None):
        self.meta = {"rank": rank, "host": host, "device": device, "pid": os.getpid(), "ifaces": ifaces, "host_level": host_level,
                     "interval_s": interval_s, "clock": "monotonic_raw_ns", "notes": []}
        self.rows: list[dict] = []
        self.ifaces, self.host_level, self.interval = ifaces, host_level, interval_s
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._smi = None
        self.gpu = host_level and (device.split(":")[0] == "cuda" if gpu is None else gpu)      # gpu: the host has a CUDA rank
        # session 13: a cpu or xpu rank lives in the system RAM, so its samples carry the resident memory of the process
        # (rss) and, on the host level sampler, the free RAM of the host (ma). Other ranks: the rows of before
        self.ram = device.split(":")[0] in SHARED_RAM
        if device.split(":")[0] == "xpu":
            self.meta["notes"].append("xpu: no utilization samples (no source without root that is safe from a second thread); "
                                      "the device's compute comes from the engine's own stamps")
        self._stopped = False

    def start(self) -> "Sampler":
        try:
            import psutil
            self._ps = psutil
            self._proc = psutil.Process()
            self.meta["ncpu"] = psutil.cpu_count()
            self._threads.append(threading.Thread(target=self._loop, daemon=True))
        except ImportError:
            self.meta["notes"].append("psutil missing: no CPU and network samples")
        if self.gpu:
            if shutil.which("nvidia-smi"):
                self._smi = subprocess.Popen(smi_argv(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                             preexec_fn=_die_with_parent if os.uname().sysname == "Linux" else None)
                self._threads.append(threading.Thread(target=self._gpu_loop, daemon=True))
            else:
                self.meta["notes"].append("nvidia-smi not found: no GPU samples")
        for t in self._threads:
            t.start()
        atexit.register(self.stop)
        return self

    def _sample(self) -> dict:
        ps = self._ps
        c = self._proc.cpu_times()
        row = {"t": now_ns(), "pc": c.user + c.system}
        if self.ram:
            row["rss"] = self._proc.memory_info().rss
            if self.host_level:
                row["ma"] = ps.virtual_memory().available
        if self.host_level:
            h = ps.cpu_times()
            row["hb"] = sum(h) - h.idle - getattr(h, "iowait", 0.0)
            if self.ifaces:
                io = ps.net_io_counters(pernic=True)
                row["net"] = {n: [io[n].bytes_recv, io[n].bytes_sent] for n in self.ifaces if n in io}
        return row

    def _loop(self) -> None:
        t0, k = time.monotonic(), 0
        while not self._stop.is_set():
            try:
                self.rows.append(self._sample())
            except Exception as e:      # noqa: BLE001 - a sampler must never end a run
                self.meta["notes"].append(f"sample failed: {type(e).__name__}: {e}")
                return
            k = max(k + 1, int((time.monotonic() - t0) / self.interval) + 1)      # the next slot on the grid, never a burst
            self._stop.wait(max(0.0, t0 + k * self.interval - time.monotonic()))

    def _gpu_loop(self) -> None:
        for line in self._smi.stdout:
            v = parse_smi(line)
            if v:
                self.rows.append({"t": now_ns(), "gi": v[0], "gu": v[1], "gm": v[2]})
            if self._stop.is_set():
                return

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._stop.set()
        if self._smi is not None:
            self._smi.terminate()
            try:
                self._smi.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._smi.kill()
        for t in self._threads:
            t.join(timeout=3)

    def write(self, run_dir: str | Path) -> Path:
        d = Path(run_dir)
        d.mkdir(parents=True, exist_ok=True)
        p = d / file_name("samples_rank", self.meta["rank"])
        rows = sorted(self.rows, key=lambda r: r["t"])
        with gzip.open(p, "wt") as f:
            f.write(json.dumps(dict(self.meta, rows=len(rows))) + "\n")
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        return p
