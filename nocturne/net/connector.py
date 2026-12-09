"""One process's end of every link of an internet run (docs/INTERNET.md section 7). Blocking sockets, standard library.
Endpoint.open(link, dial) walks the ladder for one link and returns a connected socket and the record of the walk.
Every link starts on the relayed path through the tracker, which always works. On it the dialing side tries the direct
steps in order (lan, mapped, reverse), each a new connection with its own handshake; the first that passes becomes the
link and the relayed connection is closed. With none, the relayed connection is the link.
The move is inside open(): the relayed connection carries only the negotiation, never a frame of the caller, and the
socket open() returns is the link for the rest of the run. No link changes path later. The record holds the moment the
relayed connection came up and the moment the final path was agreed, wall clock and the engine's raw monotonic clock.
The caller cannot tell which side opened the socket it gets. Security: a peer needs the job token, nothing more (ADR-009)."""
import ipaddress
import socket
import threading
import time

from . import handshake, ladder
from .handshake import pack

PATH_S = 180.0
TAKE_S = 5.0
_RAW = getattr(time, "CLOCK_MONOTONIC_RAW", None)


def now_ns() -> int:
    """The engine's recorder clock (torch_tp/clock.py): raw monotonic ns."""
    return time.clock_gettime_ns(_RAW) if _RAW is not None else time.monotonic_ns()


class LinkFailed(ConnectionError):
    pass


def _wild(addr) -> bool:
    a = str(addr or "").strip()
    if a in ("", "::", "0"):
        return True
    try:
        return ipaddress.ip_address(a).is_unspecified
    except ValueError:
        return False


def _addr_ok(a) -> bool:
    return (isinstance(a, (list, tuple)) and len(a) == 2 and isinstance(a[1], int) and 0 < a[1] < 65536
            and ladder.address_kind(a[0]) in ("loopback", "private", "cgnat", "public"))


class Endpoint:
    def __init__(self, job: str, token: str, tracker: tuple, me: dict, steps=ladder.STEPS, listen=(), log=print):
        self.job, self.token, self.tracker, self.me, self.log = job, token, (str(tracker[0]), int(tracker[1])), dict(me), log
        self.steps = [s for s in ladder.STEPS if s in steps]
        self.tracker_local = ladder.address_kind(self.tracker[0]) == "loopback"
        self._held: dict[tuple, socket.socket] = {}
        self._cv = threading.Condition()
        self._closed = False
        self.socks = []
        for a in listen:
            if _wild(a):
                raise ValueError("refusing to bind every address: choose the address on purpose (CLAUDE.md rule 7)")
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((a, int(self.me["port"])))
            srv.listen(64)
            self.socks.append(srv)
            threading.Thread(target=self._accept, args=(srv,), daemon=True).start()
            log(f"[net] listening on {a}:{self.me['port']}; a connection needs the job token, security deferred by ADR-009")

    # ---- inbound direct connections ----------------------------------------------------------------------------------
    def _accept(self, srv) -> None:
        while True:
            try:
                sock, _ = srv.accept()
            except OSError:
                return
            threading.Thread(target=self._greet, args=(sock,), daemon=True).start()

    def _greet(self, sock) -> None:
        try:
            msg = handshake.read(sock)
            if not handshake.matches(msg, self.job, self.token) or not ladder.valid_link(msg.get("link")) or not msg.get("direct"):
                raise handshake.HandshakeError("wrong job, token or link")
            sock.sendall(pack({"ok": True}))
        except (OSError, handshake.HandshakeError):
            sock.close()
            return
        with self._cv:
            if self._closed:
                sock.close()
                return
            old = self._held.pop((msg["link"], msg.get("n")), None)
            if old is not None:
                old.close()
            self._held[(msg["link"], msg.get("n"))] = sock
            self._cv.notify_all()

    def _take(self, link: str, n, timeout: float = TAKE_S):
        end = time.monotonic() + timeout
        with self._cv:
            while (link, n) not in self._held:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self._cv.wait(left)
            return self._held.pop((link, n))

    def _drop(self, link: str) -> None:
        with self._cv:
            for k in [k for k in self._held if k[0] == link]:
                self._held.pop(k).close()

    # ---- outbound ----------------------------------------------------------------------------------------------------
    def _bootstrap(self, link: str, timeout_s: float):
        t0 = time.monotonic()
        last = None
        while True:
            try:
                sock = socket.create_connection(self.tracker, timeout=10)
                break
            except OSError as e:
                last = e
                if time.monotonic() - t0 > min(timeout_s, 60.0):
                    raise LinkFailed(f"link {link}: the tracker at {self.tracker[0]}:{self.tracker[1]} does not answer: {last}") from e
                time.sleep(0.5)
        try:
            sock.sendall(pack({"job": self.job, "token": self.token, "link": link, "relay": True, "host": self.me.get("host")}))
            r = handshake.read(sock, timeout=timeout_s)
        except (OSError, handshake.HandshakeError) as e:
            sock.close()
            raise LinkFailed(f"link {link}: no partner through the tracker ({e}); wrong job token, or the other side never dialed") from e
        if r.get("ok") is not True:
            sock.close()
            raise LinkFailed(f"link {link}: the tracker refused the link")
        return sock, time.monotonic() - t0

    def _direct(self, addr, link: str, n: int, limit: float):
        try:
            s = socket.create_connection((addr[0], int(addr[1])), timeout=limit)
        except OSError as e:
            return None, f"{type(e).__name__}: {e}"
        try:
            s.sendall(pack({"job": self.job, "token": self.token, "link": link, "direct": True, "n": n, "host": self.me.get("host")}))
            if handshake.read(s, timeout=limit).get("ok") is True:
                return s, None
            why = "the far side refused the handshake"
        except (OSError, handshake.HandshakeError) as e:
            why = f"{type(e).__name__}: {e}"
        s.close()
        return None, why

    @staticmethod
    def _say(sock, msg: dict) -> None:
        sock.sendall(pack(msg))

    @staticmethod
    def _hear(sock, timeout: float = PATH_S) -> dict:
        return handshake.read(sock, handshake.MAX_PATH, timeout)

    # ---- the ladder --------------------------------------------------------------------------------------------------
    def open(self, link: str, dial: bool, timeout_s: float = 600.0):
        """(socket, record). `dial`: this side tries the direct steps; exactly one side of a link dials."""
        t0 = time.monotonic()
        boot, boot_s = self._bootstrap(link, timeout_s)
        relay_at = (now_ns(), time.time_ns())
        steps: list = []
        try:
            self._say(boot, {"op": "offer", "cand": self.me, "steps": self.steps, "tracker_local": self.tracker_local})
            peer = self._hear(boot, 60.0)
            if peer.get("op") != "offer" or not isinstance(peer.get("cand"), dict):
                raise LinkFailed(f"link {link}: the far side sent no offer")
            pc = peer["cand"]
            enabled = [s for s in self.steps if s in (peer.get("steps") or [])]
            sock, path = self._dial_side(boot, link, pc, enabled, steps) if dial else self._accept_side(boot, link, steps)
        except (OSError, handshake.HandshakeError, KeyError, TypeError, ValueError) as e:
            boot.close()
            self._drop(link)
            if isinstance(e, LinkFailed):
                raise
            raise LinkFailed(f"link {link}: {type(e).__name__}: {e}") from e
        final_at = (now_ns(), time.time_ns())      # both ends agreed: from here the link has one socket and keeps it
        if sock is not boot:
            boot.close()
        self._drop(link)
        sock.settimeout(None)
        rec = {"link": link, "path": path, "dialed": bool(dial), "host": self.me.get("host"), "peer": pc.get("host"),
               "bootstrap_s": boot_s, "total_s": time.monotonic() - t0, "steps": steps,
               "relay_mono_ns": relay_at[0], "relay_wall_ns": relay_at[1], "final_mono_ns": final_at[0], "final_wall_ns": final_at[1],
               "relay_local": bool(self.tracker_local or peer.get("tracker_local")) if path == "relay" else None}
        self.log(f"[net] link {link} to {pc.get('host')}: {path}" + (" (the tracker is on one end's host)" if rec["relay_local"] else "")
                 + f", {rec['total_s']:.2f} s")
        return sock, rec

    def _dial_side(self, boot, link: str, pc: dict, enabled: list, steps: list):
        n = 0
        for att in ladder.attempts(self.me, pc, enabled):
            step, t0 = att["step"], time.monotonic()
            if att["skip"]:
                steps.append({"step": step, "ok": False, "s": 0.0, "why": att["skip"]})
                continue
            if step == "relay":
                done = {"step": step, "ok": True, "s": 0.0}
                self._say(boot, {"op": "use", "step": step, "steps": steps + [done]})
                if self._hear(boot).get("op") != "ok":
                    raise LinkFailed(f"link {link}: the far side did not take the relayed path")
                steps.append(done)
                return boot, step
            why = None
            if att["by"] == "dialer":
                for addr in att["addrs"]:
                    n += 1
                    s, why = self._direct(addr, link, n, ladder.LIMIT_S[step])
                    if s is None:
                        continue
                    done = {"step": step, "ok": True, "s": time.monotonic() - t0, "addr": list(addr)}
                    self._say(boot, {"op": "use", "step": step, "n": n, "steps": steps + [done]})
                    if self._hear(boot).get("op") == "ok":
                        steps.append(done)
                        return s, step
                    s.close()
                    why = "the far side did not hold the connection"
            else:
                n += 1
                limit = ladder.LIMIT_S[step]
                self._say(boot, {"op": "dial", "addrs": att["addrs"], "n": n, "limit": limit})
                r = self._hear(boot, limit * len(att["addrs"]) + 30.0)
                why = r.get("why") or "the far side could not dial"
                if r.get("op") == "dialed" and r.get("ok"):
                    s = self._take(link, n)
                    if s is not None:
                        done = {"step": step, "ok": True, "s": time.monotonic() - t0, "addr": r.get("addr")}
                        self._say(boot, {"op": "use", "step": step, "n": n, "steps": steps + [done]})
                        if self._hear(boot).get("op") == "ok":
                            steps.append(done)
                            return s, step
                        s.close()
                    why = "the dialed connection did not arrive"
            steps.append({"step": step, "ok": False, "s": time.monotonic() - t0, "why": why, "addrs": att["addrs"]})
        self._say(boot, {"op": "fail"})
        raise LinkFailed(f"link {link}: no path worked: " + "; ".join(f"{s['step']}: {s.get('why')}" for s in steps))

    def _accept_side(self, boot, link: str, steps: list):
        mine: dict = {}
        try:
            while True:
                m = self._hear(boot)
                op = m.get("op")
                if op == "use":
                    step = m.get("step")
                    steps[:] = [s for s in m.get("steps") or [] if isinstance(s, dict)][:16]
                    if step == "relay":
                        self._say(boot, {"op": "ok"})
                        return boot, step
                    s = mine.pop(m.get("n"), None) if step == "reverse" else self._take(link, m.get("n"))
                    if s is None or step not in ("lan", "mapped", "reverse"):
                        self._say(boot, {"op": "no"})
                        continue
                    self._say(boot, {"op": "ok"})
                    return s, step
                if op == "dial":
                    ok, why, used = False, "no address to dial", None
                    limit = min(float(m.get("limit") or 5.0), 10.0)
                    for addr in [a for a in (m.get("addrs") or [])[:8] if _addr_ok(a)]:
                        s, why = self._direct(addr, link, m.get("n"), limit)
                        if s is not None:
                            mine[m.get("n")], ok, used = s, True, list(addr)
                            break
                    self._say(boot, {"op": "dialed", "ok": ok, "why": None if ok else why, "addr": used})
                    continue
                raise LinkFailed(f"link {link}: " + ("the dialing side found no path" if op == "fail" else f"unexpected message {op!r}"))
        finally:
            for s in mine.values():
                s.close()

    def close(self) -> None:
        with self._cv:
            self._closed = True
            for s in self._held.values():
                s.close()
            self._held.clear()
        for s in self.socks:
            try:
                s.close()
            except OSError:
                pass
