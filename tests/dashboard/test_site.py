"""The explorer site builder (docs/DASHBOARD.md section 15): the numbers of the index, the parts, and what must never be in a site."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from nocturne.dashboard import site
from nocturne.engines.torch_tp import explorer, timeline
from tests.bench.test_session11_report import write_run

REPO = Path(__file__).resolve().parents[2]
S14 = REPO / "experiments" / "session14_trust" / "runs"
SECRET = "Tell me which mountain is the tallest on the moon, please."


def run_folder(tmp_path, run_id="A_r1", session="sess", job=True, **over):
    """A recorded pipeline run of two hosts in <session>/runs/<run_id>, times in tenths of a second, with the job that
    holds the prompt text of each of its requests (job False: a run folder that came without one)."""
    d = write_run(tmp_path / session / "runs", run_id, tok=0.75, scale=1e7, **over)
    if job:
        ids = [p["id"] for p in json.loads((d / "record.json").read_text())["prompts"]]
        (d / "job.json").write_text(json.dumps({"prompts": [{"id": i, "prompt": f"The input text of request {i} of {run_id}, which stays here.", "n": 3} for i in ids]}))
    return d


def presets_file(tmp_path, **over):
    d = {"title": "Runs of a test", "runs": {"A_r1": {"label": "the first", "hosts": "HA, HB", "link": "a cable"}},
         "presets": [{"key": "one", "title": "One run", "a": "A_r1", "b": None, "text": "One run alone."},
                     {"key": "two", "title": "Two runs", "a": "A_r1", "b": "B_r1", "text": "Two."}],
         "sections": [{"heading": "All", "before": "Before.", "table": "all", "after": "After."}], "how_to_read": "Read it."}
    d.update(over)
    p = tmp_path / "presets.json"
    p.write_text(json.dumps(d))
    return p


def joined(d, rid, n):
    return json.loads("".join((d / "runs" / f"{rid}.part{i}.txt").read_text() for i in range(n)))


def test_the_index_numbers_of_a_run_come_from_its_record_and_its_timeline(tmp_path):
    row = site.one_run(run_folder(tmp_path), {})["row"]
    assert (row["id"], row["model"], row["split"], row["k"], row["hosts"], row["link"], row["devices"]) == ("A_r1", "M", "pp", 1, "ha, hb", "LAN", 2)
    assert row["tokens"] == 3 and row["window_s"] == 4.0 and row["tokens_per_s"] == 0.75           # the rate of the record
    assert row["compute_sum_s"] == 3.1 and row["critical_s"] == 3.1                                 # 1.5 s on ha, 1.6 s on hb, one request
    assert row["compute_ms_per_token"] == pytest.approx(3100 / 3, abs=0.05) and row["critical_ms_per_decode_token"] == 1100.0
    assert row["device_ms_per_token"] == pytest.approx(2 * 4000 / 3, abs=0.05) and row["pieces_per_device_per_token"] == 0.7
    assert row["date"] == "2026-12-02T10:00:00+0200" and re.fullmatch(r"[0-9a-f]{12}", row["prompts_id"])


def test_a_run_with_no_rate_in_its_record_gets_tokens_over_the_window(tmp_path):
    a = run_folder(tmp_path)
    rec = json.loads((a / "record.json").read_text())
    (a / "record.json").write_text(json.dumps(dict(rec, throughput={"tokens_per_s": None})))
    assert site.one_run(a, {})["row"]["tokens_per_s"] == 0.75           # 3 tokens over a window of 4 s
    (a / "record.json").write_text(json.dumps(dict(rec, throughput={"tokens_per_s": 9.0})))
    assert site.one_run(a, {})["row"]["tokens_per_s"] == 9.0


def test_two_ranks_of_one_device_count_its_compute_once():
    lanes = {"ranks": ["s0/0", "s0/1", "s1/0"], "devices": [{"name": "m mps", "ranks": ["s0/0", "s0/1"]}, {"name": "g cuda:0", "ranks": ["s1/0"]}],
             "compute": [[0, 0, 1000, 1, 0, 0], [1, 500, 1500, 1, 0, 0], [0, 2000, 2500, 1, 1, 0], [2, 0, 3000, 1, 0, 0], [2, 3000, 3500, 1, 1, 0]]}
    assert site.device_compute_s(lanes) == pytest.approx(1.5 + 0.5 + 3.5)
    one_each = dict(lanes, devices=[{"name": "a", "ranks": ["s0/0"]}, {"name": "b", "ranks": ["s0/1"]}, {"name": "c", "ranks": ["s1/0"]}])
    assert site.device_compute_s(one_each) == pytest.approx(1.0 + 1.0 + 0.5 + 3.5)


def test_the_site_is_written_with_the_page_the_renderer_the_index_and_the_parts(tmp_path):
    a, b = run_folder(tmp_path), run_folder(tmp_path, "B_r1")
    out, said = tmp_path / "site", []
    got = site.build(out, [a, b], presets_file(tmp_path), log=said.append, sets={}, part_bytes=700)
    assert sorted(p.name for p in out.iterdir()) == [".nojekyll", "README.md", "index.html", "index.json", "lanes.js", "runs"]
    rows = json.loads((out / "index.json").read_text())
    assert [r["id"] for r in rows] == ["A_r1", "B_r1"] == [r["id"] for r in got["runs"]]
    assert (rows[0]["label"], rows[0]["hosts"], rows[0]["link"]) == ("the first", "HA, HB", "a cable")          # from the presets file
    assert (rows[1]["label"], rows[1]["hosts"], rows[1]["link"]) == ("B_r1", "ha, hb", "LAN")                     # derived
    for r in rows:
        files = sorted((out / "runs").glob(r["id"] + ".part*.txt"))
        assert len(files) == r["parts"] > 1 and all(f.stat().st_size <= 700 for f in files)
        data = joined(out, r["id"], r["parts"])
        assert set(data) == {"id", "about", "scope", "lanes", "table"} and data["id"] == r["id"] and data["scope"] == "the inference window of the run"
        assert data["about"] == "M \u00b7 pp \u00b7 2026-12-02T10:00:00+0200 \u00b7 0.75 tokens per second \u00b7 completed"
        assert data["lanes"]["domain"] == [0, 4000.0] and len(data["lanes"]["compute"]) == 4
    assert (out / "lanes.js").read_text() == timeline.LANES_JS.read_text()
    page = (out / "index.html").read_text()
    assert "/*DATA*/null" not in page and "/*PALETTE*/" not in page and '<script src="lanes.js">' in page
    blob = json.loads(re.search(r"const SITE = (\{.*?\});", page).group(1))
    assert blob["title"] == "Runs of a test" and [p["key"] for p in blob["presets"]] == ["one", "two"] == got["presets"]
    assert blob["sections"][0]["heading"] == "All" and blob["how_to_read"] == "Read it."
    assert "2 run(s)" in (out / "README.md").read_text() and "`one`, `two`" in (out / "README.md").read_text()


def test_a_preset_whose_run_is_not_in_the_site_is_left_out_and_said(tmp_path):
    out, said = tmp_path / "site", []
    got = site.build(out, [run_folder(tmp_path)], presets_file(tmp_path), log=said.append, sets={})
    assert got["presets"] == ["one"] and any("preset two left out" in s for s in said)
    assert "Two runs" not in (out / "index.html").read_text()


def test_a_second_build_removes_the_parts_of_the_first(tmp_path):
    a, out = run_folder(tmp_path), tmp_path / "site"
    site.build(out, [a], presets_file(tmp_path), log=lambda s: None, sets={}, part_bytes=700)
    n = len(list((out / "runs").glob("*.txt")))
    site.build(out, [a], presets_file(tmp_path), log=lambda s: None, sets={})
    assert n > 1 and [p.name for p in (out / "runs").iterdir()] == ["A_r1.part0.txt"]


def test_the_prompt_and_output_texts_of_a_run_are_not_in_the_site(tmp_path):
    prompts = [{"id": "p1", "kind": "long", "prompt_n": 4, "tokens": [1, 2, 3], "text": "The answer nobody may read is forty two."}]
    a = run_folder(tmp_path, prompts=prompts)
    (a / "job.json").write_text(json.dumps({"prompts": [{"id": "p1", "prompt": SECRET}]}))
    assert site.run_texts(a, json.loads((a / "record.json").read_text()), {"p1": "From the prompt set."}) == \
        {SECRET, "The answer nobody may read is forty two.", "From the prompt set."}
    out = tmp_path / "site"
    site.build(out, [a], presets_file(tmp_path), log=lambda s: None, sets={})
    everything = "".join(p.read_text() for p in out.rglob("*") if p.is_file())
    assert SECRET not in everything and "forty two" not in everything


@pytest.mark.parametrize("where, bad", [("scope", "served from 10.20.30.40 in the run"), ("scope", "the coordinator at fe80:0:0:0:1c2:3ff:fe4:5 said"),
                                        ("scope", "read from /Users/somebody/models"), ("scope", "its router at fe80::1c2:3ff:fe4:5 answered"), ("scope", "bound to ::1 only"), ("scope", "before " + SECRET + " after"),
                                        ("scope", "aa:bb:cc:dd:ee:ff")])
def test_the_build_fails_and_writes_nothing_when_run_data_holds_what_is_private(tmp_path, monkeypatch, where, bad):
    a = run_folder(tmp_path)
    (a / "job.json").write_text(json.dumps({"prompts": [{"id": "p1", "prompt": SECRET}]}))
    real = explorer.export
    monkeypatch.setattr(site.explorer, "export", lambda *x, **k: dict(real(*x, **k), **{where: bad}))
    out = tmp_path / "site"
    with pytest.raises(site.SiteError, match="nothing was written.*run A_r1") as e:
        site.build(out, [a], presets_file(tmp_path), log=lambda s: None, sets={})
    assert not out.exists() and bad not in str(e.value) and SECRET not in str(e.value)        # the reason names no secret
    assert site.main(["--site", str(out), str(a), "--presets", str(presets_file(tmp_path))]) == 1 and not out.exists()


def test_the_build_fails_when_the_presets_file_holds_an_address_or_a_prompt(tmp_path):
    a = run_folder(tmp_path)
    (a / "job.json").write_text(json.dumps({"prompts": [{"id": "p1", "prompt": SECRET}]}))
    out = tmp_path / "site"
    with pytest.raises(site.SiteError, match="index.json: an address"):
        site.build(out, [a], presets_file(tmp_path, runs={"A_r1": {"link": "through 203.0.113.9"}}), log=lambda s: None, sets={})
    with pytest.raises(site.SiteError, match="index.html: 1 prompt or output text"):
        site.build(out, [a], presets_file(tmp_path, how_to_read="The prompt was: " + SECRET), log=lambda s: None, sets={})
    assert not out.exists()


def test_a_short_text_is_matched_as_a_whole_value_and_a_long_one_anywhere():
    assert site.leaks("x", json.dumps({"a": "History of Hi"}), {"a": "History of Hi"}, {"Hi"}) == []
    assert site.leaks("x", json.dumps({"a": "Hi"}), {"a": "Hi"}, {"Hi"}) == ["x: 1 prompt or output text(s) of the runs"]
    long = 'He said "no" and left the room.'
    assert site.leaks("x", json.dumps({"a": "so: " + long}), None, {long}) and site.leaks("x", "so: " + long, None, {long})        # JSON form and plain
    assert site.leaks("x", json.dumps({"a": "caf\u00e9 at the end of the long road"}), None, {"caf\u00e9 at the end of the long road"})
    assert site.addresses("at 1.2.3.4 and 999.1.1.1, version 2.5.1, 12:30:45, t=1.25,3.5") == ["1.2.3.4"]
    assert site.addresses("2001:db8::8a2e:370:7334, fe80::1, ::1 and aa:bb:cc:dd:ee:ff") == ["2001:db8::8a2e:370:7334", "fe80::1", "::1", "aa:bb:cc:dd:ee:ff"]
    assert site.addresses("a::before{x:1} std::vector x[1:2] 10:20:30 {\"a\":1,\"b\":2} s0/0: 5 a :: b") == []
    assert site.leaks("x", "no secret here", None, set()) == []


def test_a_run_that_keeps_only_a_masked_record_is_built_from_it_and_its_folder_is_not_written(tmp_path):
    a = run_folder(tmp_path)
    copy = a.parent.parent / "away" / "records" / "A_r1.record.json"
    copy.parent.mkdir(parents=True)
    shutil.move(a / "record.json", copy)
    before = sorted(p.name for p in a.iterdir())
    assert site.record_file(a) == copy
    out = tmp_path / "site"
    site.build(out, [a], presets_file(tmp_path), log=lambda s: None, sets={})
    assert json.loads((out / "index.json").read_text())[0]["tokens"] == 3 and sorted(p.name for p in a.iterdir()) == before


def test_what_stops_a_build_before_anything_is_written(tmp_path):
    a, out = run_folder(tmp_path), tmp_path / "site"
    with pytest.raises(site.SiteError, match="run id A_r1 is given twice"):
        site.build(out, [a, a], presets_file(tmp_path), log=lambda s: None, sets={})
    empty = tmp_path / "sess" / "runs" / "none"
    empty.mkdir()
    with pytest.raises(site.SiteError, match="no record.json, and no masked copy"):
        site.build(out, [empty], presets_file(tmp_path), log=lambda s: None, sets={})
    no_tl = tmp_path / "sess" / "runs" / "C_r1"
    no_tl.mkdir()
    shutil.copyfile(a / "record.json", no_tl / "record.json")
    with pytest.raises(site.SiteError, match="recorded without --timeline") as e:
        site.build(out, [no_tl], presets_file(tmp_path), log=lambda s: None, sets={})
    assert str(no_tl) in str(e.value)
    with pytest.raises(site.SiteError, match="presets file .* was not read"):
        site.build(out, [a], tmp_path / "absent.json", log=lambda s: None, sets={})
    assert not out.exists()


def test_more_that_stops_a_build_a_key_that_is_a_text_of_a_run_a_number_that_is_missing_a_run_id_and_a_presets_list(tmp_path, monkeypatch):
    """What the mutation check of part 7 left alive (experiments/session14_trust/VERIFY_DASHBOARD.md)."""
    assert site.strings({"Paris": [1, {"a key": "a value "}]}) == {"Paris", "a key", "a value"}
    assert site.leaks("x.json", "{}", {"Paris": 1}, {"Paris"}) == ["x.json: 1 prompt or output text(s) of the runs"]      # a short answer as a key of the data
    a, out = run_folder(tmp_path), tmp_path / "site"
    lists = tmp_path / "list.json"
    lists.write_text(json.dumps([{"key": "one"}]))
    with pytest.raises(site.SiteError, match="a JSON object is needed"):
        site.build(out, [a], lists, log=lambda s: None, sets={})
    odd = tmp_path / "sess" / "runs" / "B r1"                         # a run folder whose record names a run id with a space
    shutil.copytree(a, odd)
    rec = json.loads((odd / "record.json").read_text())
    (odd / "record.json").write_text(json.dumps(dict(rec, run_id="B r1")))
    with pytest.raises(site.SiteError, match="cannot name a file of the site"):
        site.build(out, [odd], presets_file(tmp_path), log=lambda s: None, sets={})
    numbers = site.numbers
    monkeypatch.setattr(site, "numbers", lambda *x, **k: dict(numbers(*x, **k), critical_ms_per_decode_token=None))
    with pytest.raises(site.SiteError):                               # a run with no critical compute has no place in the tables
        site.build(out, [a], presets_file(tmp_path), log=lambda s: None, sets={})
    assert not out.exists()


def test_the_presets_file_of_the_repository_names_its_runs_and_holds_nothing_private():
    pre = site.load_presets(None)
    keys = [p["key"] for p in pre["presets"]]
    assert len(keys) == len(set(keys)) == 8 and all(re.fullmatch(r"[a-z0-9-]+", k) for k in keys)
    assert all(p["a"] in pre["runs"] and (p["b"] is None or p["b"] in pre["runs"]) and p["title"] and p["text"] for p in pre["presets"])
    assert all(set(v) <= {"label", "hosts", "link"} and v["label"] for v in pre["runs"].values())
    assert site.addresses(site.PRESETS.read_text()) == [] and site.addresses(site.PAGE.read_text()) == []
    page = site.PAGE.read_text()
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(", page) and "/*PALETTE*/" in page and "/*DATA*/null" in page       # colors from palette.py only
    assert "\u2014" not in page + site.PRESETS.read_text() and "\u2013" not in page + site.PRESETS.read_text()


@pytest.mark.parametrize("rid, want", [
    ("V5_k3_r1", {"split": "pp", "k": 3, "tokens": 320, "window_s": 21.862, "tokens_per_s": 14.634, "devices": 3, "compute_sum_s": 43.8, "critical_s": 14.87,
                  "critical_ms_per_decode_token": 129.4, "compute_ms_per_token": 136.9, "device_ms_per_token": 205.0, "pieces_per_device_per_token": 1.0}),
    ("V3_r1_tp2_m5_loop_tl_r1", {"split": "tp", "k": 1, "tokens": 320, "devices": 1, "compute_sum_s": 44.38, "critical_s": 42.7,
                                 "compute_ms_per_token": 138.7, "pieces_per_device_per_token": 230.0})])
def test_the_numbers_of_recorded_runs_are_those_of_the_site_made_by_hand_on_2026_12_19(rid, want):
    d = S14 / rid
    if not (d / "record.json").is_file() or not list(d.glob("timeline_*.jsonl*")):
        pytest.skip("the run folder is not in this checkout")
    one = site.one_run(d)
    for k, v in want.items():
        assert one["row"][k] == (pytest.approx(v, rel=6e-4) if isinstance(v, float) else v), k
    assert site.leaks("run", one["text"], one["obj"], one["secret"]) == [] and len(one["secret"]) >= 10


# ---- review of part 7, H3: four texts the build let through, and a run whose prompt text is not known here -------------
def guide(tmp_path, text, **more):
    return presets_file(tmp_path, how_to_read=text, **more)


def refused(tmp_path, a, presets, match, **kw):
    out = tmp_path / "site"
    with pytest.raises(site.SiteError, match=match) as e:
        site.build(out, a if isinstance(a, list) else [a], presets, log=lambda s: None, sets={}, **kw)
    assert not out.exists()
    return str(e.value)


def test_m9_two_runs_use_the_same_prompts_only_when_their_workloads_are_equal(tmp_path):
    a, b = run_folder(tmp_path, "A_r1"), run_folder(tmp_path, "B_r1")                       # equal request labels and counts, other texts
    assert site.one_run(a, {})["row"]["prompts_id"] == site.one_run(b, {})["row"]["prompts_id"]      # the id the operator stored in both records
    for d in (a, b):                                                                        # records from before the id was stored: the job file says
        rec = json.loads((d / "record.json").read_text())
        (d / "record.json").write_text(json.dumps({k: v for k, v in rec.items() if k != "workload"}))
    one, two = site.one_run(a, {})["row"], site.one_run(b, {})["row"]
    assert one["tokens"] == two["tokens"] and re.fullmatch(r"[0-9a-f]{12}", one["prompts_id"]) and one["prompts_id"] != two["prompts_id"]
    (b / "job.json").write_text((a / "job.json").read_text())                               # the same job: the same work
    assert site.one_run(b, {})["row"]["prompts_id"] == one["prompts_id"]
    rec = json.loads((a / "record.json").read_text())
    assert site.workload_tag(rec, {"prompts": [{"id": "p", "prompt": "a job that does not say how many tokens it asked for"}]}) is None
    assert site.workload_tag(rec) is None and site.workload_tag(dict(rec, workload={"id": "w1"})) == site.workload_tag({"workload": {"id": "w1"}})
    page = (Path(site.__file__).parent / "site_page.html").read_text()
    assert 'ma.prompts_id && ma.prompts_id === mb.prompts_id ? " from the same prompts"' in page and "ranks of one device counted once" in page


def test_h3_a_warm_up_prompt_is_a_text_of_the_run(tmp_path):
    warm = "Count slowly from one to nine and then stop, as a warm-up."
    a = run_folder(tmp_path, job=False)
    (a / "job.json").write_text(json.dumps({"prompts": [{"id": "p1", "prompt": SECRET}], "warmup": [{"id": "warmup_1", "prompt": warm, "n": 8}]}))
    assert warm in site.run_texts(a, json.loads((a / "record.json").read_text()), {})
    refused(tmp_path, a, guide(tmp_path, "The runs began with: " + warm), "index.html: 1 prompt or output text")


def test_h3_a_warm_up_request_of_the_record_is_looked_up_in_the_prompt_sets(tmp_path):
    warm = "Count slowly from one to nine and then stop, as a warm-up."
    a = run_folder(tmp_path, job=False)                                 # no job: the text is known from the prompt set alone
    rec = dict(json.loads((a / "record.json").read_text()), warmup={"n": 1, "requests": ["warmup_1"]})
    assert warm in site.run_texts(a, rec, {"warmup_1": warm}) and site.unknown_inputs(a, dict(rec, prompts=[]), {"warmup_1": warm}) == []


def test_a_run_with_no_job_is_checked_by_the_workload_file_its_record_names_when_the_hash_is_the_records(tmp_path, monkeypatch):
    warm = "Count slowly from one to nine and then stop, as a warm-up."
    a = run_folder(tmp_path, job=False)                                 # a run between homes in a clean checkout: no job.json
    rec = json.loads((a / "record.json").read_text())
    ids = [p["id"] for p in rec["prompts"]]
    work = {"schema": "nocturne_workload/1", "name": "w", "warmup": {"prompt": warm, "n": 8},
            "prompts": [{"id": i, "kind": "long", "prompt": f"The workload text of request {i}, which stays here.", "n": 3} for i in ids]}
    (tmp_path / "work").mkdir()
    f = tmp_path / "work" / "w.json"
    f.write_text(json.dumps(work))
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    monkeypatch.setattr(site, "ROOT", tmp_path)
    rec.update(warmup={"n": 1, "requests": ["warmup_1"]}, workload={"file": "work/w.json", "sha256": sha})
    assert site.unknown_inputs(a, rec, {}) == [] and warm in site.run_texts(a, rec, {})
    assert f"The workload text of request {ids[0]}, which stays here." in site.run_texts(a, rec, {})
    other = dict(rec, workload={"file": "work/w.json", "sha256": "0" * 64})                 # another file than the run read: nothing is taken from it
    assert site.unknown_inputs(a, other, {}) == ids + ["warmup_1"] and warm not in site.run_texts(a, other, {})
    outside = tmp_path.parent / "outside_w.json"
    outside.write_text(json.dumps(work))
    far = dict(rec, workload={"file": "../outside_w.json", "sha256": hashlib.sha256(outside.read_bytes()).hexdigest()})
    assert site.workload_prompts(far) == {} and site.workload_prompts(dict(rec, workload="w1")) == {} and site.workload_prompts({}) == {}
    (a / "record.json").write_text(json.dumps(rec))
    refused(tmp_path, a, guide(tmp_path, "The runs began with: " + warm), "index.html: 1 prompt or output text")      # known, so it is looked for
    out = tmp_path / "site"
    site.build(out, [a], presets_file(tmp_path), log=lambda s: None, sets={})                # and the build needs no --unchecked-inputs
    assert (out / "index.html").is_file()


def test_h3_a_short_prompt_inside_a_longer_text_of_the_page_stops_the_build_until_a_person_reviewed_it(tmp_path):
    a = run_folder(tmp_path, job=False)
    (a / "job.json").write_text(json.dumps({"prompts": [{"id": "p1", "prompt": "Say hello"}]}))
    name = site.short_id("Say hello")
    why = refused(tmp_path, a, guide(tmp_path, "We asked it: Say hello, and it did."), "1 short prompt or output text.*inside a longer text")
    assert name in why and "Say hello" not in why                       # the reason names the text by a hash, never by its words
    refused(tmp_path, a, presets_file(tmp_path, runs={"A_r1": {"label": "the Say hello run"}}), "index.json: 1 short prompt")
    out = tmp_path / "site"
    site.build(out, [a], guide(tmp_path, "The runs say hello in other words. Sayhello is one word."), log=lambda s: None, sets={})   # another case, no whole phrase
    shutil.rmtree(out)
    site.build(out, [a], guide(tmp_path, "We asked it: Say hello, and it did.", reviewed_short_texts=[name]), log=lambda s: None, sets={})
    assert (out / "index.html").is_file()


def test_h3_a_long_prompt_is_found_however_the_page_writes_it(tmp_path):
    tagged = "Explain what the </script> tag does in a page, in two lines."
    a = run_folder(tmp_path, job=False)
    (a / "job.json").write_text(json.dumps({"prompts": [{"id": "p1", "prompt": tagged}]}))
    refused(tmp_path, a, guide(tmp_path, "One prompt was: " + tagged), "index.html: 1 prompt or output text")


@pytest.mark.parametrize("text", ["The worker answered from 10.20.30.40.", "It moved from 10.20.30.40. Then it stopped.", "(10.20.30.40)", "addr=10.20.30.40,"])
def test_h3_an_address_at_the_end_of_a_sentence_is_an_address(tmp_path, text):
    assert site.addresses(text) == ["10.20.30.40"]
    refused(tmp_path, run_folder(tmp_path), guide(tmp_path, text), "index.html: an address")


def test_h3_four_numbers_inside_a_longer_dotted_number_are_not_an_address():
    assert site.addresses("version 1.2.3.4.5 and 0.1.2.3.4 and 11.22.33.44.") == ["11.22.33.44"]
    assert site.addresses("1.2.3.400 and 300.1.1.1") == []


def test_h3_the_texts_of_every_run_are_looked_for_in_the_data_of_every_run(tmp_path, monkeypatch):
    a, b = run_folder(tmp_path, "A_r1"), run_folder(tmp_path, "B_r1", job=False)
    (b / "job.json").write_text(json.dumps({"prompts": [{"id": "p1", "prompt": SECRET}]}))
    real = explorer.export
    monkeypatch.setattr(site.explorer, "export", lambda d, *x, **k: dict(real(d, *x, **k), **({"scope": "copied: " + SECRET} if Path(d).name == "A_r1" else {})))
    why = refused(tmp_path, [a, b], presets_file(tmp_path), "run A_r1: 1 prompt or output text")       # the text of B inside the data of A
    assert SECRET not in why


def test_h3_a_run_whose_prompt_text_is_not_known_here_stops_the_build(tmp_path):
    a = run_folder(tmp_path, job=False)
    rec = json.loads((a / "record.json").read_text())
    ids = [p["id"] for p in rec["prompts"]]
    assert site.unknown_inputs(a, rec, {}) == ids and site.unknown_inputs(a, rec, {i: "known from a set" for i in ids}) == []
    why = refused(tmp_path, a, presets_file(tmp_path), "the prompt text of some requests is not known on this machine")
    assert f"A_r1 ({len(ids)} of its requests)" in why and "--unchecked-inputs" in why
    (a / "job.json").write_text("{ not json")                           # a job that cannot be read is no job
    refused(tmp_path, a, presets_file(tmp_path), "not known on this machine")
    (a / "job.json").write_text(json.dumps({"prompts": [{"id": i, "prompt": "The input text of a request, long enough."} for i in ids]}))
    rec["warmup"] = {"n": 1, "requests": ["warmup_1"]}                  # a warm-up request the job does not hold
    (a / "record.json").write_text(json.dumps(rec))
    assert site.unknown_inputs(a, rec, {}) == ["warmup_1"]
    said = []
    out = tmp_path / "site"
    site.build(out, [a], presets_file(tmp_path), log=said.append, sets={}, unchecked_inputs=True)
    assert (out / "index.html").is_file() and any("not checked for the prompt texts of: A_r1 (1 of its requests)" in s for s in said)
    assert site.main(["--site", str(tmp_path / "s2"), str(a), "--presets", str(presets_file(tmp_path))]) == 1
    assert site.main(["--site", str(tmp_path / "s2"), str(a), "--presets", str(presets_file(tmp_path)), "--unchecked-inputs"]) == 0


def test_h3_a_short_answer_with_no_letter_is_matched_as_a_whole_value_only(tmp_path):
    prompts = [{"id": "p1", "kind": "short", "prompt_n": 4, "tokens": [1], "text": "12"}]
    a = run_folder(tmp_path, prompts=prompts)
    out = tmp_path / "site"
    site.build(out, [a], guide(tmp_path, "Recorded on 2026-12-12 with 12 tokens."), log=lambda s: None, sets={})      # a number in a date is no quote
    shutil.rmtree(out)
    refused(tmp_path, a, guide(tmp_path, "12"), "index.html: 1 prompt or output text")                              # the whole value still is
