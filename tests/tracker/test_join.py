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


# ---- the join half with a fake uv, a fake curl and a fake Python: nothing is downloaded or installed --------------------
FAKE_UV = '''#!/bin/sh
echo "uv $*" >> "$HOME/../calls"
if [ "$1" = venv ]; then
  for last in "$@"; do :; done
  mkdir -p "$last/bin"
  cat > "$last/bin/python" <<'PY'
#!/bin/sh
case "$*" in
  *torch.__version__*) echo "$FAKE_TORCH" ;;
  *--cleanup*) exit 0 ;;
  *worker_agent*) echo "agent $*" >> "$HOME/../calls"; exec sleep 60 ;;
esac
PY
  chmod 755 "$last/bin/python"
fi
'''
FAKE_CURL = '''#!/bin/sh
echo "curl $*" >> "$HOME/../calls"
for last in "$@"; do :; done
case "$last" in
  */healthz) exit 0 ;;
  */dist/nocturne.tar.gz) cat "$HOME/../dist.tar.gz" ;;
  *) exit 22 ;;
esac
'''


def join(tmp_path, torch, have, *args):
    import io
    import tarfile
    home, tools = tmp_path / "home", tmp_path / "tools"
    home.mkdir(exist_ok=True), tools.mkdir(exist_ok=True)
    for name, text in (("uv", FAKE_UV), ("curl", FAKE_CURL)):
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    with tarfile.open(tmp_path / "dist.tar.gz", "w:gz") as tf:
        info = tarfile.TarInfo("nocturne/__init__.py")
        tf.addfile(info, io.BytesIO(b""))
    script = tmp_path / "join.sh"
    script.write_text(pages.join_script("127.0.0.1:1", torch).replace("sleep 3", "sleep 0.3"))
    env = {"HOME": str(home), "PATH": f"{tools}:/usr/bin:/bin", "FAKE_TORCH": have}
    r = subprocess.run(["bash", str(script), *args], env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    calls = (tmp_path / "calls").read_text() if (tmp_path / "calls").exists() else ""
    return r, calls, home


def test_join_installs_the_coordinators_torch_version_and_no_other(tmp_path):
    r, calls, home = join(tmp_path, "2.14.1+cu121", "2.14.1", "--name", "guest", "--no-map")
    try:
        assert r.returncode == 0, r.stdout + r.stderr
        assert "pip install --quiet --python " in calls and " torch==2.14.1 numpy " in calls and "astral.sh" not in calls
        assert "torch 2.14.1: the same version as the coordinator" in r.stdout
        assert "agent -u -m nocturne.worker_agent --tracker 127.0.0.1:1 --name guest --no-map" in calls
    finally:
        out = leave(tmp_path, home)
    assert out.returncode == 0 and not (home / ".nocturne").exists()


def test_join_refuses_when_the_installed_torch_is_another_version(tmp_path):
    r, calls, home = join(tmp_path, "2.14.1", "2.15.0")
    assert r.returncode == 1 and "torch 2.15.0 is installed, the coordinator runs 2.14.1: not joining" in r.stdout
    assert "worker_agent" not in calls and not (home / ".nocturne" / "agent" / "agent.pid").exists()


def test_join_installs_nothing_when_the_tracker_does_not_know_the_version(tmp_path):
    r, calls, home = join(tmp_path, None, "2.14.1")
    assert r.returncode == 1 and "does not know the coordinator's torch version" in r.stdout
    assert calls == "" and not (home / ".nocturne").exists()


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

    def list(self):
        return [{"outer": 6881, "proto": "UDP", "lan": "192.168.1.30", "inner": 6881, "desc": "console", "lease_s": 0}] + \
            [{"outer": p, "proto": "TCP", "lan": "192.168.1.9", "inner": p, "desc": "nocturne", "lease_s": s} for p, s in sorted(self.maps.items())]


@pytest.fixture()
def mapped_agent(tmp_path):
    t = TrackerThread(tmp_path)
    router = FakeBackend()
    root = tmp_path / "home" / ".nocturne"
    logs = []
    mapper = PortMapper(str(root / "agent" / "mappings.json"), backends=[router], lan="192.168.1.9", log=logs.append)
    a = Agent(("127.0.0.1", t.port), "w1", "/bin/echo", root, logs.append, mapper=mapper)
    a.inventory = {"os": "Test"}
    a.logs = logs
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


def test_the_list_order_shows_the_routers_table_before_during_and_after_a_run(mapped_agent):
    from nocturne.net.pathrec import cleanup_check
    a, c, router = mapped_agent
    before = c.run("w1", "list_ports", {}, 20)
    assert before["backend"] == "upnp" and [e["outer"] for e in before["list"]] == [6881] and before["ours"] == [] and before["held"] == []
    c.run("w1", "map_ports", {"ports": [50071, 50072], "job": "run1"}, 20)
    during = c.run("w1", "list_ports", {}, 20)
    assert [e["outer"] for e in during["ours"]] == [50071, 50072] and during["held"] == [50071, 50072]
    c.run("w1", "stop_run", {"tag": "run1"}, 20)
    after = c.run("w1", "list_ports", {}, 20)
    assert after["list"] == before["list"] and after["held"] == []
    note = {"run_ports": [50071, 50072], "router_before": before, "router_after": after}
    assert cleanup_check(note)["clean"] is True and cleanup_check(dict(note, router_after=during))["clean"] is False


def test_an_agent_maps_run_ports_only(mapped_agent):
    a, c, router = mapped_agent
    for ports in ([8080], [50071, 22222], [50079], [50069]):
        with pytest.raises(Exception, match="not run ports of this host"):
            c.run("w1", "map_ports", {"ports": ports, "job": "run1"}, 20)
    assert router.maps == {} and a.mapper.active == {}             # one bad port and nothing of the order is mapped
    c.run("w1", "map_ports", {"ports": [50070, 50078], "job": "run1"}, 20)
    assert set(router.maps) == {50070, 50078}


class FakeProc:
    def __init__(self):
        self.rc = None

    def poll(self):
        return self.rc


def test_a_mapping_does_not_outlive_its_run(mapped_agent):
    from nocturne.worker_agent import agent as agent_mod
    a, c, router = mapped_agent
    c.run("w1", "map_ports", {"ports": [50071], "job": "run1"}, 20)
    c.run("w1", "map_ports", {"ports": [50072], "job": "run2"}, 20)
    assert a.sweep_mappings() == [] and set(router.maps) == {50071, 50072}      # young, no rank yet: kept
    proc = FakeProc()
    a.ranks["run2"] = {"s1/0": {"proc": proc, "net": tmp_file(a)}}
    for m in a.mapper.active.values():
        m["t"] -= agent_mod.MAP_GRACE_S + 1
    assert a.sweep_mappings() == [50071] and set(router.maps) == {50072}        # run1 never started a rank here; run2 has a live rank
    assert any("port 50071 of run1: no rank of its run started within 1800 s" in line for line in a.logs)
    proc.rc = 1
    assert a.sweep_mappings() == [50072] and router.maps == {} and a.mapper.active == {}
    a.ranks.clear()


def tmp_file(a):
    f = a.root / "net" / "x.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("{}")
    return f


def test_agent_stop_removes_every_mapping(mapped_agent):
    a, c, router = mapped_agent
    c.run("w1", "map_ports", {"ports": [50071], "job": "run1"}, 20)
    assert set(router.maps) == {50071}
    a.stop()
    assert router.maps == {} and a.mapper.active == {}
