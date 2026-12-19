"""Test helper: a whole tracker (front, relay, HTTP application) on a loopback port in a thread."""
import argparse
import asyncio
import threading
import time

import httpx

from nocturne.tracker import __main__ as tracker_main

from ..net.util import free_port


class TrackerThread:
    def __init__(self, tmp, port=None, poll_s=2.0, gone_s=1.5, **kw):
        self.port = port or free_port()
        self.a = argparse.Namespace(bind="127.0.0.1", port=self.port, public=None, poll_s=poll_s, gone_s=gone_s, relay_cap_gib=1.0, pair_s=5.0,
                                    registry=str(tmp / "registry.sqlite"), blob_dir=str(tmp / "blobs"), pages_dir=str(tmp / "pages"), pages_cap_gib=1.0, catalog=None, torch="2.14.1", engine_python=None, bench_at_join=False)
        for k, v in kw.items():
            setattr(self.a, k, v)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.port}"
        end = time.time() + 10
        while True:
            try:
                httpx.get(self.url + "/healthz", timeout=1.0, trust_env=False)
                break
            except httpx.HTTPError:
                if time.time() > end:
                    raise
                time.sleep(0.05)

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.task = self.loop.create_task(tracker_main.serve(self.a, log=lambda *_: None, ready=lambda st: setattr(self, "st", st)))
        try:
            self.loop.run_until_complete(self.task)
        except (asyncio.CancelledError, Exception):      # noqa: BLE001
            pass

    def stop(self):
        self.loop.call_soon_threadsafe(self.task.cancel)
        self.thread.join(5)
