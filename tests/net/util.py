"""Test helpers: a relay front on a loopback port in a thread, free ports."""
import asyncio
import socket
import threading

from nocturne.net.relay import Front, Relay


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class RelayThread:
    def __init__(self, cap_bytes=1 << 30, pair_s=5.0):
        self.relay = Relay(cap_bytes=cap_bytes, pair_s=pair_s, log=lambda *_: None)
        self.front = Front(self.relay, None, log=lambda *_: None)
        self.port = free_port()
        self.loop = asyncio.new_event_loop()
        self._up = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        assert self._up.wait(5)

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self.front.start("127.0.0.1", self.port))
        self._up.set()
        self.loop.run_forever()

    def call(self, fn, *a):
        done = threading.Event()
        out = []
        self.loop.call_soon_threadsafe(lambda: (out.append(fn(*a)), done.set()))
        assert done.wait(5)
        return out[0]

    def stop(self):
        def end():
            for t in asyncio.all_tasks(self.loop):
                t.cancel()
            self.loop.call_later(0.05, self.loop.stop)
        self.loop.call_soon_threadsafe(end)
        self.thread.join(2)
