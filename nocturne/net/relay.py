"""The relay and the front of the tracker's one port (docs/INTERNET.md sections 3 and 6). asyncio, standard library.
Front: the first five bytes of a connection say what it is. A HELLO frame is a relay connection; anything else is
HTTP and is passed, byte for byte, to the HTTP server of the same process on a loopback port.
Relay: two connections that carry the same job, link id and that job's token are spliced. Bytes are copied with back
pressure and counted per link and direction. A job has a byte cap. The relay never parses what it copies.
Security: any peer that knows a job token is accepted; deferred by ADR-009. The caller chooses the bind address."""
import asyncio
import ipaddress
import socket
import time

from . import handshake
from .ladder import valid_link

CHUNK = 1 << 18
DEFAULT_CAP = 64 << 30
PAIR_S = 600.0
KEEP_S = 3600.0


def _tune(writer) -> None:
    sock = writer.get_extra_info("socket")
    if sock is not None:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        except OSError:
            pass


async def _close(writer) -> None:
    try:
        writer.close()
        await writer.wait_closed()
    except (OSError, asyncio.CancelledError):
        pass


class Relay:
    def __init__(self, cap_bytes: int = DEFAULT_CAP, pair_s: float = PAIR_S, log=print):
        self.cap_bytes, self.pair_s, self.log = cap_bytes, pair_s, log
        self.jobs: dict[str, dict] = {}
        self.dropped = 0

    # ---- jobs --------------------------------------------------------------------------------------------------------
    def add_job(self, job: str, token: str, cap_bytes: int | None = None) -> None:
        self.jobs[job] = {"token": token, "cap": self.cap_bytes if cap_bytes is None else cap_bytes, "bytes": 0, "links": {},
                          "t0": time.time(), "closed": None, "t_closed": None, "writers": set()}
        self.prune()

    def close_job(self, job: str, reason: str = "ended") -> None:
        """No new link, and every spliced link of the job is closed. The counters stay readable for KEEP_S."""
        j = self.jobs.get(job)
        if j and not j["closed"]:
            j["closed"], j["t_closed"] = reason, time.time()
            for w in list(j["writers"]):
                w.close()

    def prune(self, now: float | None = None) -> None:
        now = now or time.time()
        for name in [n for n, j in self.jobs.items() if j["closed"] and now - j["t_closed"] > KEEP_S]:
            del self.jobs[name]

    def stats(self, job: str) -> dict | None:
        j = self.jobs.get(job)
        if j is None:
            return None
        return {"job": job, "bytes": j["bytes"], "cap_bytes": j["cap"], "closed": j["closed"], "t0": j["t0"],
                "links": {k: {"state": s["state"], "sides": s["sides"], "bytes_ab": s["bytes"][0], "bytes_ba": s["bytes"][1],
                              "wait_s": s.get("wait_s"), "t_pair": s.get("t_pair"), "t_end": s.get("t_end")}
                          for k, s in j["links"].items()}}

    # ---- one connection ----------------------------------------------------------------------------------------------
    async def handle(self, reader, writer, msg: dict) -> None:
        """`msg` is the handshake the front has read. Returns when the connection is over."""
        name, link = msg.get("job"), msg.get("link")
        j = self.jobs.get(name) if isinstance(name, str) else None
        if j is None or j["closed"] or not handshake.matches(msg, name, j["token"]) or not valid_link(link):
            self.dropped += 1
            return await _close(writer)
        _tune(writer)
        st = j["links"].get(link)
        if st is not None and st["state"] == "waiting":          # the second half: the first handler does the copying
            st["state"], st["sides"][1] = "spliced", msg.get("host")
            st["waiter"].set_result((reader, writer))
            await st["done"].wait()
            return
        if st is not None and st["state"] == "spliced":
            self.dropped += 1
            return await _close(writer)
        st = {"state": "waiting", "waiter": asyncio.get_running_loop().create_future(), "done": asyncio.Event(), "bytes": [0, 0],
              "sides": [msg.get("host"), None], "t_wait": time.time()}
        j["links"][link] = st
        other = None
        gone = asyncio.ensure_future(reader.read(1))             # a waiting half must stay silent; EOF means it left
        try:
            done, _ = await asyncio.wait({st["waiter"], gone}, timeout=self.pair_s, return_when=asyncio.FIRST_COMPLETED)
            if st["waiter"] not in done:
                st["state"] = "left" if gone in done else "no partner"
                if st["waiter"].done():                          # the partner arrived in the same moment
                    other = st["waiter"].result()
                return
            gone.cancel()
            other = st["waiter"].result()
            st["t_pair"] = time.time()
            st["wait_s"] = st["t_pair"] - st["t_wait"]
            ok = handshake.pack({"ok": True, "relay": True})
            for w in (writer, other[1]):
                w.write(ok)
                j["writers"].add(w)
            await asyncio.gather(writer.drain(), other[1].drain())
            await asyncio.gather(self._pipe(reader, other[1], st, 0, j, name), self._pipe(other[0], writer, st, 1, j, name))
            st["state"] = "closed"
        except (ConnectionError, OSError):
            st["state"] = "closed"
        finally:
            gone.cancel()
            st["t_end"] = time.time()
            if st["state"] in ("waiting", "spliced"):
                st["state"] = "closed"
            for w in (writer,) + ((other[1],) if other else ()):
                j["writers"].discard(w)
                await _close(w)
            st["done"].set()

    async def _pipe(self, r, w, st: dict, i: int, j: dict, name: str) -> None:
        try:
            while True:
                data = await r.read(CHUNK)
                if not data:
                    break
                st["bytes"][i] += len(data)
                j["bytes"] += len(data)
                if j["cap"] and j["bytes"] > j["cap"]:
                    self.log(f"[relay] job {name} passed its cap of {j['cap']} bytes; closing its links")
                    self.close_job(name, "cap")
                    break
                w.write(data)
                await w.drain()
        except (ConnectionError, OSError):
            pass
        finally:
            w.close()


def _wild(bind) -> bool:
    b = str(bind).strip()
    if b in ("", "*", "0"):
        return True
    try:
        infos = socket.getaddrinfo(b, None, type=socket.SOCK_STREAM, flags=socket.AI_NUMERICHOST)
    except (socket.gaierror, UnicodeError, ValueError):
        return True
    return any(ipaddress.ip_address(i[4][0].split("%")[0]).is_unspecified for i in infos)


class Front:
    """The one listening port. `http`: (host, port) of the HTTP server behind it, or None for a relay alone.
    `peers` maps the local port of every proxied HTTP connection to the real peer address, for the HTTP application."""

    def __init__(self, relay: Relay, http: tuple | None = None, log=print):
        self.relay, self.http, self.log = relay, http, log
        self.peers: dict[int, tuple] = {}
        self.servers: list = []
        self.live: set = set()

    async def start(self, bind: str, port: int):
        """Listen on one more address. Call it once per address chosen on purpose."""
        if _wild(bind):
            raise ValueError("refusing to bind every address: choose the address on purpose (CLAUDE.md rule 7)")
        self.servers.append(await asyncio.start_server(self._on, bind, port, limit=1 << 20))
        return self.servers[-1]

    def close(self) -> None:
        """Stop listening and drop every open connection, so an agent's held poll ends at once and it starts to reconnect."""
        for s in self.servers:
            s.close()
        for w in list(self.live):
            try:
                w.close()
            except Exception:       # noqa: BLE001
                pass

    async def _on(self, reader, writer) -> None:
        self.live.add(writer)
        try:
            await self._serve(reader, writer)
        finally:
            self.live.discard(writer)

    async def _serve(self, reader, writer) -> None:
        try:
            try:
                first = await asyncio.wait_for(reader.readexactly(5), handshake.FIRST_S)
            except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError):
                return await _close(writer)
            if handshake.looks_like_hello(first):
                try:
                    msg = await handshake.read_async(reader, first=first)
                except handshake.HandshakeError:
                    self.relay.dropped += 1
                    return await _close(writer)
                return await self.relay.handle(reader, writer, msg)
            if self.http is None:
                return await _close(writer)
            await self._proxy(reader, writer, first)
        except Exception as e:      # noqa: BLE001 - one bad connection must not end the listener
            self.log(f"[front] {type(e).__name__}: {e}")
            await _close(writer)

    async def _proxy(self, reader, writer, first: bytes) -> None:
        try:
            ur, uw = await asyncio.open_connection(*self.http)
        except OSError:
            return await _close(writer)
        lport = uw.get_extra_info("sockname")[1]
        self.peers[lport] = writer.get_extra_info("peername")[:2]
        uw.write(first)

        async def copy(r, w):
            try:
                while True:
                    data = await r.read(CHUNK)
                    if not data:
                        break
                    w.write(data)
                    await w.drain()
            except (ConnectionError, OSError):
                pass
            finally:
                w.close()

        try:
            await asyncio.gather(copy(reader, uw), copy(ur, writer))
        finally:
            self.peers.pop(lport, None)
            await _close(uw)
            await _close(writer)
