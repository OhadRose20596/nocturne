"""The leave half of the join script on a scratch HOME, and the agent's port mapping orders with a fake router.
Run: .venv/bin/python -m pytest tests/tracker/test_join.py"""
import os
import subprocess
import threading
import time

import pytest

from nocturne.net.client import Tracker
from nocturne.net.portmap import PortMapper
from nocturne.tracker import pages
from nocturne.worker_agent.agent import Agent

from .util import TrackerThread

FAKE_PY = '''#!/bin/sh
echo "$@" >> "$HOME/../python_calls"
'''


def scratch_home(tmp_path, made_cache=1, made_runs=1):
    home = tmp_path / "home"
    root = home / ".nocturne"
    for d in ("venv/bin", "src/nocturne", "uv/python", "bin", "net", "cache/abc", "cache_cold/run.1", "runs/run1", "agent"):
        (root / d).mkdir(parents=True)
    (root / "cache" / "abc" / "slice").write_bytes(b"w" * 8192)
    (root / "runs" / "run1" / "rank.log").write_text("x")
    (root / "agent" / "agent.log").write_text("log")
    (root / "agent" / "mappings.json").write_text('{"mappings": []}')
    (root / "agent" / "joined.env").write_text(f"made_root=1\nmade_cache={made_cache}\nmade_runs={made_runs}\ntracker=127.0.0.1:1\n")
    py = root / "venv" / "bin" / "python"
    py.write_text(FAKE_PY)
    py.chmod(0o755)
    return home, root


def leave(tmp_path, home):
    script = tmp_path / "join.sh"
    script.write_text(pages.join_script("127.0.0.1:1"))
    env = {"HOME": str(home), "PATH": os.environ["PATH"]}
    return subprocess.run(["bash", str(script), "--leave"], env=env, capture_output=True, text=True, timeout=60)


def test_leave_removes_everything_the_join_made(tmp_path):
    home, root = scratch_home(tmp_path)
    agent = subprocess.Popen(["sleep", "300"])
    (root / "agent" / "agent.pid").write_text(str(agent.pid))
    r = leave(tmp_path, home)
    assert r.returncode == 0, r.stdout + r.stderr
    assert agent.wait(5) is not None                            # the agent process was ended
    assert not root.exists() and list(home.iterdir()) == []     # nothing of Nocturne is left
    assert "-m nocturne.worker_agent --cleanup" in (tmp_path / "python_calls").read_text()      # port mappings are removed before the files
    assert "stopped the worker agent" in r.stdout and "nothing of Nocturne is left" in r.stdout
    assert "removing the slice cache" in r.stdout
    again = leave(tmp_path, home)
    assert again.returncode == 0 and "nothing to remove" in again.stdout


def test_leave_keeps_what_was_there_before_the_join(tmp_path):
    home, root = scratch_home(tmp_path, made_cache=0, made_runs=0)
    (root / "peers.yaml").write_text("peers: {}\n")              # an operator's own file
    r = leave(tmp_path, home)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(p.name for p in root.iterdir()) == ["cache", "cache_cold", "peers.yaml", "runs"]
    assert (root / "cache" / "abc" / "slice").stat().st_size == 8192
    assert "it was here before the join" in r.stdout and "left in" in r.stdout


def test_leave_with_a_bad_pid_file_kills_nothing(tmp_path):
    home, root = scratch_home(tmp_path)
    (root / "agent" / "agent.pid").write_text("1; rm -rf /\n")
    r = leave(tmp_path, home)
    assert r.returncode == 0 and "stopped the worker agent" not in r.stdout and not root.exists()


def test_unknown_option_is_refused(tmp_path):
    script = tmp_path / "join.sh"
    script.write_text(pages.join_script("127.0.0.1:1"))
    r = subprocess.run(["bash", str(script), "--purge"], env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]}, capture_output=True, text=True)
    assert r.returncode == 2 and not (tmp_path / ".nocturne").exists()


# ---- the agent's mapping orders, with a fake router --------------------------------------------------------------------
class FakeBackend:
    name = "upnp"

    def __init__(self):
        self.maps = {}

    def external(self):
        return "84.228.10.20"

    def add(self, port, lease_s, lan=None):
        self.maps[port] = lease_s
        return port

    def remove(self, port, outer=None):
        self.maps.pop(port, None)


@pytest.fixture()
def mapped_agent(tmp_path):
    t = TrackerThread(tmp_path)
    router = FakeBackend()
    root = tmp_path / "home" / ".nocturne"
    logs = []
    mapper = PortMapper(str(root / "agent" / "mappings.json"), backends=[router], lan="192.168.1.9", log=logs.append)
    a = Agent(("127.0.0.1", t.port), "w1", "/bin/echo", root, logs.append, mapper=mapper)
    a.inventory = {"os": "Test"}
    th = threading.Thread(target=a.serve, daemon=True)
    th.start()
    c = Tracker("127.0.0.1", t.port)
    end = time.time() + 5
    while not c.hosts()["hosts"] and time.time() < end:
        time.sleep(0.05)
    yield a, c, router
    a.stop()
    th.join(5)
    t.stop()


def test_map_and_unmap_orders_and_the_end_of_a_run(mapped_agent):
    a, c, router = mapped_agent
    r = c.run("w1", "map_ports", {"ports": [50071, 50072], "job": "run1"}, 20)
    assert r["backend"] == "upnp" and r["ports"]["50071"]["public"] == ["84.228.10.20", 50071] and set(router.maps) == {50071, 50072}
    assert c.run("w1", "unmap_ports", {"ports": [50072], "job": "run1"}, 20) == {"removed": [50072]}
    assert c.run("w1", "stop_run", {"tag": "run1"}, 20)["unmapped"] == [50071] and router.maps == {}       # the run's mappings end with the run


def test_agent_stop_removes_every_mapping(mapped_agent):
    a, c, router = mapped_agent
    c.run("w1", "map_ports", {"ports": [50071], "job": "run1"}, 20)
    assert set(router.maps) == {50071}
    a.stop()
    assert router.maps == {} and a.mapper.active == {}
