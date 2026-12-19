"""The leave half of the join script on a scratch HOME, and the agent's port mapping orders with a fake router.
Run: .venv/bin/python -m pytest tests/tracker/test_join.py"""
import os
import subprocess
import threading
import time

import pytest

from nocturne.net.client import Tracker
from nocturne.net.portmap import MapError, PortMapper
from nocturne.tracker import pages
from nocturne.worker_agent.agent import Agent

from .util import TrackerThread

FAKE_PY = '''#!/bin/sh
echo "$@" >> "$HOME/../python_calls"
'''


TARGETS = ("root", "venv", "src", "uv", "bin", "net", "cache", "cache_cold", "runs", "agent", "src_nocturne")


def marker(**made) -> str:
    """The record a join leaves: one line per folder, 1 when the join made it."""
    return "".join(f"made_{k}={made.get(k, 1)}\n" for k in TARGETS) + "tracker=127.0.0.1:1\n"


def lstart(pid: int) -> str:
    return " ".join(subprocess.run(["ps", "-p", str(pid), "-o", "lstart="], capture_output=True, text=True, env=dict(os.environ, LC_ALL="C")).stdout.split())


def scratch_home(tmp_path, made_cache=1, made_runs=1):
    home = tmp_path / "home"
    root = home / ".nocturne"
    for d in ("venv/bin", "src/nocturne", "uv/python", "bin", "net", "cache/abc", "cache_cold/run.1", "runs/run1", "agent"):
        (root / d).mkdir(parents=True)
    (root / "cache" / "abc" / "slice").write_bytes(b"w" * 8192)
    (root / "runs" / "run1" / "rank.log").write_text("x")
    (root / "agent" / "agent.log").write_text("log")
    (root / "agent" / "mappings.json").write_text('{"mappings": []}')
    (root / "agent" / "joined.env").write_text(marker(root=int(made_cache and made_runs), cache=made_cache, cache_cold=made_cache, runs=made_runs))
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
    (root / "agent" / "agent.start").write_text(lstart(agent.pid) + "\n")       # what the join wrote when it started the agent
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
  */uv/install.sh) printf 'cp "%s" "$UV_UNMANAGED_INSTALL/uv"\n' "$HOME/../tools_uv/uv" ;;
  */dist/nocturne.tar.gz) cat "$HOME/../dist.tar.gz" ;;
  *) exit 22 ;;
esac
'''


def join(tmp_path, torch, have, *args, uv_on_path=True):
    import io
    import tarfile
    home, tools, apart = tmp_path / "home", tmp_path / "tools", tmp_path / "tools_uv"
    home.mkdir(exist_ok=True), tools.mkdir(exist_ok=True), apart.mkdir(exist_ok=True)
    for name, text in (("uv", FAKE_UV), ("curl", FAKE_CURL)):
        f = (tools if name == "curl" or uv_on_path else apart) / name
        f.write_text(text)
        f.chmod(0o755)
    (apart / "uv").write_text(FAKE_UV)
    (apart / "uv").chmod(0o755)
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
        assert f"agent -u -m nocturne.worker_agent --tracker 127.0.0.1:1 --engine-python {home}/.nocturne/venv/bin/python --name guest --no-map" in calls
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
    assert r["router"]["held"] == [50071, 50072] and [e["outer"] for e in r["router"]["ours"]] == [50071, 50072]       # the table while it holds them
    assert c.run("w1", "unmap_ports", {"ports": [50072], "job": "other"}, 20) == {"removed": [], "outstanding": []}      # another job's order removes nothing
    assert c.run("w1", "unmap_ports", {"ports": [50072], "job": "run1"}, 20) == {"removed": [50072], "outstanding": [50071]}
    stop = c.run("w1", "stop_run", {"tag": "run1"}, 20)
    assert stop["unmapped"] == [50071] and stop["outstanding"] == [] and router.maps == {}       # the run's mappings end with the run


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


# ---- the review of a17024d: an order that runs after the agent stopped (H11), a late mapping order (H4) ----------------
def test_a_mapping_order_that_waited_while_the_agent_stopped_maps_nothing(mapped_agent):
    a, c, router = mapped_agent
    a.do_map_ports({"ports": [50072], "job": "run0"})
    took, go, out = threading.Event(), threading.Event(), {}
    real = a.port_range

    def paused():                               # the order has passed its checks and stands just before the lock
        took.set()
        go.wait(10)
        return real()

    a.port_range = paused

    def order():
        try:
            out["r"] = a.do_map_ports({"ports": [50071], "job": "run1"})
        except Exception as e:      # noqa: BLE001
            out["e"] = str(e)

    th = threading.Thread(target=order)
    th.start()
    assert took.wait(5)
    a.stop()                                    # the whole shutdown runs while the order waits
    assert router.maps == {} and a.mapper.outstanding() == []
    go.set()
    th.join(5)
    assert "the agent is stopping; nothing was mapped" in out["e"] and router.maps == {} and a.mapper.outstanding() == []
    a.port_range = real
    a._order({"id": "", "op": "map_ports", "args": {"ports": [50073], "job": "run2"}})          # an order taken after the stop is not run at all
    assert router.maps == {} and any("the agent is stopping; the order was not run" in line for line in a.logs)


def test_no_rank_starts_after_the_agent_stopped(mapped_agent, tmp_path):
    a, c, router = mapped_agent
    a.stop()
    net = {"job": "run1", "token": "t", "tracker": ["127.0.0.1", 9], "steps": ["relay"], "gid": 1, "me": {"host": "w1", "lan": [], "port": 50071}}
    with pytest.raises(RuntimeError, match="the agent is stopping; no rank was started"):
        a.do_start_rank({"tag": "run1", "name": "s1/0", "port": 50071, "device": "cpu", "listen": ["127.0.0.1"], "net": net})
    assert a.ranks == {} and not list((a.root / "net").glob("*.json"))


def test_a_rank_starts_only_on_the_run_port_its_own_candidate_names(mapped_agent):
    a, c, router = mapped_agent
    net = {"job": "run1", "token": "t", "tracker": ["127.0.0.1", 9], "steps": ["relay"], "gid": 1, "me": {"host": "w1", "lan": [], "port": 50071}}
    for port in (50072, 8095, 50079):           # another port than the candidate's, and ports outside the range
        with pytest.raises(RuntimeError, match="no rank was started"):
            a.do_start_rank({"tag": "run1", "name": "s1/0", "port": port, "device": "cpu", "listen": ["127.0.0.1"],
                             "net": net if port == 50072 else dict(net, me=dict(net["me"], port=port))})
    assert a.ranks == {}


def test_a_mapping_order_that_arrives_after_its_job_was_unmapped_is_refused(mapped_agent):
    a, c, router = mapped_agent
    assert c.run("w1", "unmap_ports", {"ports": [50071, 50072], "job": "run1"}, 20) == {"removed": [], "outstanding": []}
    with pytest.raises(Exception, match="this order came late; nothing was mapped"):
        c.run("w1", "map_ports", {"ports": [50071, 50072], "job": "run1"}, 20)          # the order the operator gave up on
    assert router.maps == {} and a.mapper.outstanding() == []
    assert c.run("w1", "map_ports", {"ports": [50071], "job": "run2"}, 20)["ports"]["50071"]["public"]     # another job is not held back
    c.run("w1", "stop_run", {"tag": "run2"}, 20)
    with pytest.raises(Exception, match="this order came late"):
        c.run("w1", "map_ports", {"ports": [50071], "job": "run2"}, 20)


def test_a_failed_removal_at_the_end_of_a_run_is_reported_and_stays_on_record(mapped_agent):
    a, c, router = mapped_agent

    def refuse(port, outer=None):
        raise MapError("UPnP: the router did not confirm the removal")

    c.run("w1", "map_ports", {"ports": [50071], "job": "run1"}, 20)
    ok, router.remove = router.remove, refuse
    stop = c.run("w1", "stop_run", {"tag": "run1"}, 20)
    assert stop["unmapped"] == [] and stop["outstanding"] == [50071]
    lst = c.run("w1", "list_ports", {"ports": [50071]}, 20)
    assert lst["held"] == [] and [u["port"] for u in lst["unresolved"]] == [50071]
    assert cleanup_of(lst)["clean"] is False
    router.remove = ok
    a.stop()
    assert router.maps == {} and a.mapper.outstanding() == []          # the stop tries again and the router confirms


def cleanup_of(after):
    from nocturne.net.pathrec import cleanup_check
    return cleanup_check({"run_ports": [50071], "ports": {"50071": ["84.228.10.20", 50071]}, "router_before": {"list": [], "status": "complete"},
                          "router_after": after})


def test_the_sweep_does_not_end_the_mapping_of_a_run_that_reuses_a_name(mapped_agent):
    a, c, router = mapped_agent

    class Ended:
        def poll(self):
            return 0

    a.ranks["run1"] = {"s1/0": {"proc": Ended(), "log": None, "net": None}}          # a run of this name ended here earlier
    c.run("w1", "map_ports", {"ports": [50071], "job": "run1"}, 20)
    assert a.sweep_mappings() == [] and set(router.maps) == {50071}


# ---- the review of a17024d, H10: leave removes only what the join made; M7: an old pid file ----------------------------
def test_leave_without_a_record_of_a_join_removes_nothing(tmp_path):
    home = tmp_path / "home"
    for d in ("bin", "venv/bin", "src/nocturne", "agent", "cache"):
        (home / ".nocturne" / d).mkdir(parents=True)
    (home / ".nocturne" / "bin" / "existing").write_text("mine")
    before = sorted(str(p.relative_to(home)) for p in home.rglob("*"))
    r = leave(tmp_path, home)
    assert r.returncode == 0 and "there is no record of a join on this machine" in r.stdout and "removes nothing here" in r.stdout
    assert sorted(str(p.relative_to(home)) for p in home.rglob("*")) == before


def test_join_then_leave_keeps_every_file_that_was_there_before(tmp_path):
    root = tmp_path / "home" / ".nocturne"
    mine = {"bin/existing": "tool", "agent/mappings_operator_x.1.json": "{}", "agent/config.json": "{}", "cache_cold/old.1/slice": "w",
            "net/peers_x.yaml": "peers: {}", "src/other/a.py": "x = 1", "peers.yaml": "peers: {}"}
    for name, text in mine.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    r, calls, home = join(tmp_path, "2.14.1", "2.14.1", uv_on_path=False)       # no uv on this machine: the join downloads its own into bin
    assert r.returncode == 0, r.stdout + r.stderr
    made = (root / "agent" / "joined.env").read_text()
    for k, v in (("root", 0), ("bin", 0), ("agent", 0), ("cache_cold", 0), ("net", 0), ("src", 0), ("venv", 1), ("cache", 1), ("runs", 1), ("uv", 1),
                 ("src_nocturne", 1), ("bin_uv", 1)):
        assert f"made_{k}={v}\n" in made, k
    assert (root / "bin" / "uv").exists() and (root / "src" / "nocturne").is_dir() and (root / "agent" / "agent.start").read_text().strip()
    (root / "cache" / "abc").mkdir(parents=True)                # what a run leaves later on
    (root / "runs" / "run1").mkdir(parents=True)
    (root / "agent" / "worker.json").write_text("{}")
    out = leave(tmp_path, home)
    assert out.returncode == 0, out.stdout + out.stderr
    left = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    assert left == sorted(mine) and all((root / n).read_text() == t for n, t in mine.items())
    for line in ("kept", "bin/uv"):
        assert line in out.stdout
    assert "stopped the worker agent" in out.stdout and "it was here before the join" in out.stdout


def test_join_does_not_replace_a_source_tree_it_did_not_make(tmp_path):
    root = tmp_path / "home" / ".nocturne"
    (root / "src" / "nocturne").mkdir(parents=True)
    (root / "src" / "nocturne" / "mine.py").write_text("x = 1")
    r, calls, home = join(tmp_path, "2.14.1", "2.14.1")
    assert r.returncode == 1 and "no join of this script made it: nothing is replaced" in r.stdout
    assert (root / "src" / "nocturne" / "mine.py").read_text() == "x = 1" and not (root / "agent").exists() and "pip install" not in calls


def test_an_old_pid_file_does_not_end_another_process(tmp_path):
    home, root = scratch_home(tmp_path)
    other = subprocess.Popen(["sleep", "300"])                  # the pid of a worker agent of long ago, now somebody else's process
    try:
        (root / "agent" / "agent.pid").write_text(str(other.pid))
        (root / "agent" / "agent.start").write_text("Mon Jan  1 00:00:00 2024\n")
        r = leave(tmp_path, home)
        assert r.returncode == 0 and "is another process now, not the worker agent: it is left alone" in r.stdout
        assert other.poll() is None and not root.exists()
        home2, root2 = scratch_home(tmp_path / "second")
        (root2 / "agent" / "agent.pid").write_text(str(other.pid))             # a join of before the start time was recorded
        r = leave(tmp_path / "second", home2)
        assert r.returncode == 0 and other.poll() is None and "it is left alone" in r.stdout
    finally:
        other.kill()


def test_leave_waits_when_the_router_did_not_confirm_a_removal(tmp_path):
    home, root = scratch_home(tmp_path)
    journal = root / "agent" / "mappings.json"
    journal.write_text('{"mappings": [], "unresolved": [{"port": 50071, "outer": 50071}]}')         # the cleanup could not remove it
    r = leave(tmp_path, home)
    assert r.returncode == 1 and "your router did not confirm that a port mapping of a run is gone" in r.stdout
    assert (root / "venv" / "bin" / "python").exists() and (root / "src" / "nocturne").exists() and journal.exists()       # so that the line can try again
    journal.unlink()                                            # what the cleanup does once the router answers, or the lease has ended
    r = leave(tmp_path, home)
    assert r.returncode == 0 and not root.exists()
