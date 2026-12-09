"""The first frame of every connection of an internet run (docs/INTERNET.md section 5): an engine HELLO frame whose
JSON holds the job id, the job token and the link id, read with a size limit and a time limit before anything else.
The same frame format carries the few messages of the ladder. Not encryption, not authentication: ADR-009."""
import asyncio
import hmac
import json
import socket
import struct

HEADER = struct.Struct("<IBBHII")        # the engine's frame header (transport.py): length, kind, dtype, ndim, aux0, aux1
KIND_HELLO = 7
UINT8 = 4
MAX_FIRST = 4096
MAX_PATH = 16384
FIRST_S = 10.0


class HandshakeError(ConnectionError):
    pass


def pack(msg: dict) -> bytes:
    body = json.dumps(msg, separators=(",", ":")).encode()
    return HEADER.pack(len(body), KIND_HELLO, UINT8, 0, 0, 0) + body


def looks_like_hello(first5: bytes) -> bool:
    """Do the first five bytes of a connection start a HELLO frame of at most MAX_FIRST bytes? HTTP never does: its
    fifth byte is a letter or a space."""
    return len(first5) == 5 and struct.unpack("<I", first5[:4])[0] <= MAX_FIRST and first5[4] == KIND_HELLO


def _parse(head: bytes, limit: int) -> int:
    n, kind, dcode, ndim, _, _ = HEADER.unpack(head)
    if kind != KIND_HELLO or ndim != 0 or n > limit or n == 0:
        raise HandshakeError("the first frame is not a handshake")
    return n


def _decode(body: bytes) -> dict:
    try:
        msg = json.loads(body.decode())
    except (ValueError, UnicodeDecodeError) as e:
        raise HandshakeError("the handshake is not JSON") from e
    if not isinstance(msg, dict):
        raise HandshakeError("the handshake is not an object")
    return msg


def _exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        b = sock.recv(n - len(buf))
        if not b:
            raise HandshakeError("the peer closed the connection during the handshake")
        buf += b
    return bytes(buf)


def read(sock: socket.socket, limit: int = MAX_FIRST, timeout: float | None = FIRST_S) -> dict:
    """One handshake or path frame from a blocking socket. The socket's own time limit is put back afterwards."""
    old = sock.gettimeout()
    try:
        sock.settimeout(timeout)
        return _decode(_exact(sock, _parse(_exact(sock, HEADER.size), limit)))
    except (TimeoutError, socket.timeout) as e:
        raise HandshakeError("no handshake in time") from e
    finally:
        try:
            sock.settimeout(old)
        except OSError:
            pass


async def read_async(reader: asyncio.StreamReader, limit: int = MAX_FIRST, timeout: float = FIRST_S, first: bytes = b"") -> dict:
    """The same, for the relay. `first`: bytes of the header that were already read."""
    try:
        head = first + await asyncio.wait_for(reader.readexactly(HEADER.size - len(first)), timeout)
        return _decode(await asyncio.wait_for(reader.readexactly(_parse(head, limit)), timeout))
    except (asyncio.TimeoutError, asyncio.IncompleteReadError) as e:
        raise HandshakeError("no handshake in time") from e


def matches(msg: dict, job: str, token: str) -> bool:
    """Is this the handshake of this job? The token is compared in constant time."""
    return (isinstance(msg.get("job"), str) and isinstance(msg.get("token"), str) and msg["job"] == job
            and hmac.compare_digest(msg["token"].encode(), token.encode()))
