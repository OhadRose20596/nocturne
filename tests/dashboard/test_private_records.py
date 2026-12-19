"""No run record that holds a public address is committed from experiments/dashboard (docs/DASHBOARD.md section 17):
git ignores the record and the job of a dashboard run, and the dashboard writes a masked copy that is committed in their place."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from nocturne.dashboard import runs
from nocturne.net.ladder import address_kind
from tests.bench.test_session11_report import write_run

REPO = Path(__file__).resolve().parents[2]
PUBLIC, PUBLIC_2, LAN = "84.1.2.3", "2a02:14f:1:2::9", "192.168.1.5"


def git(*args):
    if not shutil.which("git") or not (REPO / ".git").exists():
        pytest.skip("not a git checkout")
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=60)


def test_git_ignores_the_record_and_the_job_of_a_dashboard_run_and_not_the_masked_copy():
    for f in ("record.json", "job.json", "coordinator.log", "coordinator_record.json"):
        assert git("check-ignore", "-q", f"experiments/dashboard/runs/any_run/{f}").returncode == 0, f
    assert git("check-ignore", "-q", "experiments/dashboard/away/records/any_run.record.json").returncode == 1
    assert git("check-ignore", "-q", "experiments/dashboard/runs/any_run/timeline.html").returncode == 1
    assert git("check-ignore", "-q", "experiments/session14_trust/runs/any_run/record.json").returncode == 1     # the records of the other sessions are evidence


def test_no_file_of_experiments_dashboard_that_git_holds_has_a_public_address():
    names = [n for n in git("ls-files", "-z", "experiments/dashboard").stdout.split("\0") if n]
    bad = []
    for n in names:
        f = REPO / n
        if not f.is_file() or f.stat().st_size > 50_000_000:
            continue
        text = f.read_bytes().decode("utf-8", "replace")
        if any(address_kind(a) == "public" for a in set(runs.PUBLIC4.findall(text))) or runs.mask_public(text)[1]:
            bad.append(n)
    assert bad == [], "files with a public address are in git: " + ", ".join(bad)
    assert not [n for n in names if n.startswith("experiments/dashboard/runs/") and n.rsplit("/", 1)[-1] in ("record.json", "job.json")]


def test_the_masked_copy_of_a_record_holds_no_public_address_and_keeps_the_rest():
    text = json.dumps({"network": {"observed": {"m5": PUBLIC, "lior": PUBLIC, "air": "5.6.7.8"}, "v6": PUBLIC_2, "tracker": f"{PUBLIC}:50080."},
                       "ranks": [{"listen": f"{LAN}:50076", "loop": "127.0.0.1", "cgnat": "100.64.0.9", "link": "fe80::1"}], "torch": "2.5.1", "t": 1.25})
    out, n = runs.mask_public(text)
    d = json.loads(out)
    assert n == 3 and PUBLIC not in out and "5.6.7.8" not in out and PUBLIC_2 not in out
    assert d["network"]["observed"] == {"m5": "(public address 1)", "lior": "(public address 1)", "air": "(public address 2)"}     # one home still reads as one
    assert d["network"]["tracker"] == "(public address 1):50080." and d["network"]["v6"] == "(public address 3)"
    assert d["ranks"] == [{"listen": f"{LAN}:50076", "loop": "127.0.0.1", "cgnat": "100.64.0.9", "link": "fe80::1"}] and d["torch"] == "2.5.1" and d["t"] == 1.25
    assert runs.mask_public(out) == (out, 0)


def test_the_dashboard_writes_the_masked_copy_and_a_checkout_without_the_record_reads_it(tmp_path):
    exp = tmp_path / "experiments"
    d = write_run(exp / "dashboard" / "runs", "D_r1")
    rec = json.loads((d / "record.json").read_text())
    rec["network"] = {"observed": {"ha": PUBLIC}}
    (d / "record.json").write_text(json.dumps(rec))
    other = write_run(exp / "sess" / "runs", "A_r1")                      # a run of another session keeps its record as it is
    index = runs.RunIndex(exp)
    assert [s["run_id"] for s in index.all(max_age=0.0)] and (other.parent.parent / "away").exists() is False
    copy = exp / "dashboard" / "away" / "records" / "D_r1.record.json"
    assert PUBLIC not in copy.read_text() and "(public address 1)" in copy.read_text() and PUBLIC in (d / "record.json").read_text()
    assert runs.keep_masked(exp) == []                                    # written once
    old = time.time() - 100
    os.utime(copy, (old, old))                                            # the record changed after the copy: written again
    assert runs.keep_masked(exp) == ["D_r1"]
    (d / "record.json").unlink()                                          # a checkout from git: no record in the run folder
    (d / "job.json").unlink(missing_ok=True)
    rows = [s for s in runs.RunIndex(exp).all(max_age=0.0) if s["run_id"] == "D_r1"]
    assert len(rows) == 1 and rows[0]["session"] == "dashboard" and PUBLIC not in json.dumps(rows[0])
