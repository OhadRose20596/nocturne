"""The findings of the review of session 14 part 7 that sit in the dashboard (experiments/session14_trust/REVIEW_DASHBOARD.md).
Run: .venv/bin/python -m pytest tests/dashboard/test_review_part7.py"""
import json

import pytest

from nocturne.dashboard import planner, regview, runs
from nocturne.dashboard.server import App
from nocturne.dashboard.store import Store
from nocturne.registry.store import Registry

SEEN, SEEN6 = "84.1.2.3", "2a02:14f:1:2::9"
PEERS = "peers:\n  m5: {ssh: null, backend: metal, mem_gb: 24, python: /usr/bin/true}\n  air: {ssh: air, backend: metal, mem_gb: 16}\n"


# ---- H4: the page never gets the address the tracker saw the writer of a record at --------------------------------------
def test_h4_the_writer_of_a_record_reaches_the_page_as_its_kind():
    assert runs.source_kind(f"agent@{SEEN}") == "agent" and runs.source_kind(f"agent@[{SEEN6}]:51000") == "agent"
    assert runs.source_kind("enroll") == "enroll" and runs.source_kind("import:experiments/s12/links.json") == "import:experiments/s12/links.json"
    assert runs.source_kind(f"probe from {SEEN}:50076") == "probe from (address)" and runs.source_kind(None) is None
    got = runs.no_writer_address({"hosts": {"m5": {"source": "registry", "row": f"agent@{SEEN}"}}, "links": [{"_source": f"agent@{SEEN6}", "rtt_ms": 3.0}]})
    assert got == {"hosts": {"m5": {"source": "registry", "row": "agent"}}, "links": [{"_source": "agent", "rtt_ms": 3.0}]}


def test_h4_the_registry_answer_of_the_workers_page_holds_no_address_the_tracker_saw(tmp_path):
    peers = tmp_path / "peers.yaml"
    peers.write_text(PEERS)
    reg = Registry(str(tmp_path / "registry.sqlite"))
    reg.put_host({"host": "m5", "device": "mps", "hostname": "M5.local"})
    reg.put_host({"host": "air", "device": "mps", "hostname": "Air.local"})
    reg.put_profile("m5", "shape-a", "default", {"host": "M5.local", "kinds": [{"decode_ms": 5.0}], "time": 1.0}, source=f"agent@{SEEN}")
    reg.put_link("m5", "air", {"rtt_ms": 2.0, "mb_per_s": 90.0, "time": 1.0}, path="lan", source=f"agent@{SEEN6}")
    st = regview.state(str(peers), reg.path)
    assert [p["source"] for p in st["hosts"]["m5"]["profiles"]] == ["agent"] and [k["source"] for k in st["hosts"]["m5"]["links"]] == ["agent"]
    app = App(Store(str(tmp_path / "state.sqlite")), str(peers), probe_interval=0, registry=reg.path, background_enroll=False)
    for answer in (st, app.get("/api/registry", {})):
        text = json.dumps(answer)
        assert SEEN not in text and SEEN6 not in text and '"agent"' in text


def test_h4_the_plan_answer_holds_no_address_the_tracker_saw(tmp_path, monkeypatch):
    monkeypatch.setattr(planner, "plans_dir", lambda: tmp_path)
    d = tmp_path / "0123456789ab"
    assert planner.PLAN_ID.fullmatch(d.name)
    d.mkdir()
    (d / "request.json").write_text(json.dumps({"model": "/models/M-Q8_0.gguf", "hosts": ["m5", "air"]}))
    sources = {"hosts": {"m5": {"source": "registry", "age_s": 60.0, "stale": [], "row": f"agent@{SEEN}"}},
               "links": {"m5 -> air": {"source": "registry", "age_s": 60.0, "stale": [], "row": f"agent@{SEEN6}"}}}
    (d / "plan_table.json").write_text(json.dumps({"rows": [], "summary": {"sources": sources, "source_lines": ["m5: profile from the registry, 1 minutes old"]},
                                                   "profile": {"sources": sources, "hosts": {}, "links": {"m5 -> air": {"lan": {"rtt_ms": 2.0, "_source": f"agent@{SEEN}"}}}}}))
    got = planner.read(d.name)
    text = json.dumps(got)
    assert SEEN not in text and SEEN6 not in text
    assert got["summary"]["sources"]["hosts"]["m5"] == {"source": "registry", "age_s": 60.0, "stale": [], "row": "agent"}
    assert got["profile"]["links"]["m5 -> air"]["lan"] == {"rtt_ms": 2.0, "_source": "agent"}
