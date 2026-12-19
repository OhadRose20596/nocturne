"""Mutation check (session 14, part 7): break the copy of the tracker's registry, the checks at request time, the self contradiction rule, the home rule, the guest view and the explorer site on purpose, one change at a time.
Usage: .venv/bin/python experiments/session14_trust/mutate_dashboard.py <out.json> [name substring ...]   (NOCTURNE_PY, NOCTURNE_ENGINE_PY name the two Pythons)
Works on a copy of nocturne/ and tests/ in a temporary folder, as mutate.py does. A mutation is caught by a test that passed before."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PY = os.environ.get("NOCTURNE_PY") or str(REPO / ".venv/bin/python")
ENGINE = os.environ.get("NOCTURNE_ENGINE_PY") or os.path.expanduser("~/dev/nocturne-torch/bin/python")
MI = "nocturne/registry/mirror.py"
CH = "nocturne/registry/checks.py"
FR = "nocturne/registry/freshness.py"
ST = "nocturne/registry/store.py"
PA = "nocturne/placement/paths.py"
RP = "nocturne/engines/torch_tp/regplan.py"
PU = "nocturne/dashboard/push.py"
SI = "nocturne/dashboard/site.py"
RULES_T = (PY, ["tests/placement/test_registry_rules.py", "tests/tracker/test_registry.py"])
PLAN_T = (ENGINE, ["tests/bench/test_session14_registry.py", "tests/bench/test_review_part7.py"])
MIRROR = [(PY, ["tests/tracker/test_mirror.py"])]
CHECKS = [RULES_T, PLAN_T]
HOMES = [PLAN_T]
PUSH = [(PY, ["tests/dashboard/test_push.py", "tests/tracker/test_pushed.py"])]
SITE = [(PY, ["tests/dashboard/test_site.py"])]
SETS = (MIRROR, CHECKS, HOMES, PUSH, SITE)
EXTRA = "experiments/session12_planner"     # its JSON files are read by the planner tests
HOME_OLD = '            out[h] = op if who is None or not p.get("ssh") or any(near(str(p.get("bind")), a) for a in own_lan) else None\n'
NEAR_OLD = '            return ipaddress.ip_network(f"{a}/24", strict=False) == ipaddress.ip_network(f"{b}/24", strict=False)\n'
LAN_OLD = "    return lambda a, b: a != b and home.get(a) is not None and home.get(a) == home.get(b)"
SLOPE_OLD = "        if abs(t1 - per) > max(SELF_TOL * t1, FIXED_MS):\n"
AGE_OLD = "    if not 0.0 <= age < keep_s:\n"
RATE_OLD = '    rate = (rec.get("throughput") or {}).get("tokens_per_s") or (tokens / window if window else None)\n'
GAP_OLD = "(self._t_pull is not None and now - self._t_pull < self.gap_s)"

# name, file, old, new, the test runs
MUTATIONS = [
    # the copy of the tracker's registry (registry/mirror.py)
    ("mirror: a registry of its own is opened as a copy", MI, "            if self.count():\n", "            if False:\n", MIRROR),
    ("mirror: the copy of another tracker is opened", MI, "        elif have != tag(tracker):\n", "        elif False:\n", MIRROR),
    ("mirror: the name of a tracker in the file name is its address", MI,
     '    return hashlib.sha256(f"{tracker[0]}:{int(tracker[1])}".encode()).hexdigest()[:12]\n', '    return f"{tracker[0]}_{int(tracker[1])}"\n', MIRROR),
    ("mirror: every read asks the tracker", MI, GAP_OLD, "(False)", MIRROR),
    ("mirror: a read never asks the tracker again", MI, GAP_OLD, "(self._t_pull is not None)", MIRROR),
    ("mirror: a tracker that is off is asked at every read", MI, "(self._t_fail is not None and now - self._t_fail < BACKOFF_S)", "(False)", MIRROR),
    ("mirror: a host the copy asks for is not read", MI, "sorted(set(names) | seen | self.ask | {CATALOG})", "sorted(set(names) | seen | {CATALOG})", MIRROR),
    ("mirror: the catalog is not read", MI, "sorted(set(names) | seen | self.ask | {CATALOG})", "sorted(set(names) | seen | self.ask)", MIRROR),
    ("mirror: a row the tracker marked not valid is read as valid", MI, 'int(bool(r["valid"])), r.get("note"),', '1, r.get("note"),', MIRROR),
    ("mirror: a pulled row takes the time of the pull", MI, '(float(r["t"]), r["kind"], h, r["key"], str(r["source"]),', '(time.time(), r["kind"], h, r["key"], str(r["source"]),', MIRROR),
    ("mirror: a tracker that is off stops the read", MI, "        except Exception as e:      # noqa: BLE001 - a tracker that is off", "        except ZeroDivisionError as e:      # noqa: BLE001 - a tracker that is off", MIRROR),
    ("mirror: a tracker that is off is not said", MI, '            self._t_fail, self.last_error = self.clock(), f"{type(e).__name__}: {str(e)[-200:]}"\n',
     "            self._t_fail, self.last_error = self.clock(), None\n", MIRROR),
    ("mirror: a profile written here stays here", MI, '        if kw.get("valid", True) and not freshness.contradictions(profile):', "        if False:", MIRROR),
    ("mirror: a profile that contradicts itself goes to the tracker", MI, '        if kw.get("valid", True) and not freshness.contradictions(profile):', "        if True:", MIRROR),
    ("mirror: the registry fields of a record go to the tracker", MI, '    return {k: v for k, v in rec.items() if not k.startswith("_")}', "    return dict(rec)", MIRROR),
    ("mirror: a missing file is called a copy", MI, "    if not os.path.exists(p):\n        return False\n", "    if not os.path.exists(p):\n        return True\n", MIRROR),
    ("mirror: any registry file is called a copy", MI, """            return db.execute("SELECT value FROM meta WHERE key='mirror_of'").fetchone() is not None""", "            return True", MIRROR),
    ("mirror: a tracker on this machine is read through a copy", MI, "        if tracker_is_here(tracker[0]):\n            return Registry(DEFAULT_PATH)",
     "        if False:\n            return Registry(DEFAULT_PATH)", MIRROR),
    ("mirror: a plain registry file that was given is opened as a copy", MI,
     "    elif not is_copy(path) and (os.path.exists(os.path.expanduser(path)) or tracker_is_here(tracker[0])):", "    elif False:", MIRROR),
    ("mirror: a tracker on another machine is read from the local file", MI, "        path = copy_path(tracker)\n", "        return Registry(DEFAULT_PATH)\n", MIRROR),
    ("mirror: an observation goes to a copy this machine does not hold", MI, "    return copy_path(t) if is_copy(copy_path(t)) else None", "    return copy_path(t)", MIRROR),
    ("mirror: an observation of a tracker on this machine goes to a copy", MI, "    if tracker_is_here(t[0]):\n        return None\n", "", MIRROR),
    ("mirror: a registry file that was given is not where the observation goes", MI, "    if registry or not tracker:\n        return registry\n",
     "    if not tracker:\n        return registry\n", MIRROR),
    ("mirror: upload keeps the inventory out of the copy", MI, '        if inv and (not mine or mine[0]["t"] < inv[0]["t"]):\n', "        if False:\n", MIRROR),
    # the checks at request time (registry/checks.py)
    ("checks: a pair with no link record is kept", CH, '        return "probe", "no link record"', '        return "keep", None', CHECKS),
    ("checks: a stale link is kept", CH, '    if stale:\n        return "probe", stale[0]', '    if False:\n        return "probe", stale[0]', CHECKS),
    ("checks: a round trip that moved is kept", CH, "        if moved > MOVED:\n", "        if False:\n", CHECKS),
    ("checks: a round trip may move five times", CH, "MOVED = 0.5 ", "MOVED = 5.0 ", CHECKS),
    ("checks: a round trip that fell is not a move", CH, "        moved = abs(rtt_now_ms - base) / base\n", "        moved = (rtt_now_ms - base) / base\n", CHECKS),
    ("checks: the limit of a probe is 3 s", CH, "PROBE_LIMIT_S = 8.0 ", "PROBE_LIMIT_S = 3.0 ", CHECKS),
    ("checks: an answer is kept for an hour", CH, "KEEP_S = 60.0 ", "KEEP_S = 3600.0 ", CHECKS),
    ("checks: a probe that wrote no link is called probed", CH, '    out = {"probed": bool(res["by_path"])}', '    out = {"probed": True}', CHECKS),
    ("checks: the steps a probe failed on are dropped", CH, '    if failed:\n        out["failed"] = failed', '    if False:\n        out["failed"] = failed', CHECKS),
    ("checks: a probe with no path says no error", CH, '    if not out["probed"]:\n', "    if False:\n", CHECKS),
    ("checks: an old answer is kept", CH, AGE_OLD, "    if not 0.0 <= age:\n", CHECKS),
    ("checks: an answer from a clock ahead is kept", CH, AGE_OLD, "    if not age < keep_s:\n", CHECKS),
    ("checks: an answer with no time is kept", CH, '    if not isinstance(row, dict) or row.get("_t") is None:\n        return None\n    age = now - float(row["_t"])',
     '    if not isinstance(row, dict):\n        return None\n    age = now - float(row.get("_t") or now)', CHECKS),
    ("checks: a kept answer carries the fields of the registry", CH, '    return {k: v for k, v in row.items() if not k.startswith("_")}, age', "    return dict(row), age", CHECKS),
    ("checks: a host with no answer is reachable", CH, '        return {"reachable": False, "error": error or "no answer", "s": seconds, **extra}',
     '        return {"reachable": True, "power": None, "free_bytes": None, "s": seconds, **extra}', CHECKS),
    ("checks: the power state of a host is not kept", CH, '"power": ((light.get("state") or {}).get("power"))', '"power": None', CHECKS),
    ("checks: the free RAM of a host is not kept", CH, '"free_bytes": ((light.get("ram") or {}).get("available_bytes"))', '"free_bytes": None', CHECKS),
    ("checks: what decided about a host is not said", CH, '    extra = ({"decided": decided} if decided else {}) | ', "    extra = {} | ", CHECKS),
    ("checks: the age of a kept answer is not said", CH, ' | ({"kept_s": kept_s} if kept_s is not None else {})', " | {}", CHECKS),
    ("checks: a kept answer is said as a new one", CH, '    if what == "kept":\n', '    if what == "never":\n', CHECKS),
    ("checks: a limit that passed is said as an answer", CH, '    if what == "probe":\n', '    if what != "kept":\n', CHECKS),
    ("checks: a host left out is not named", CH, "    if gone:\n", "    if False:\n", CHECKS),
    ("checks: a host that was not probed again is not named", CH, "    if again_not:\n", "    if False:\n", CHECKS),
    ("checks: a host on battery is not named", CH, "    if batt:\n", "    if False:\n", CHECKS),
    ("checks: a pair probed again is not named", CH, "    if again:\n", "    if False:\n", CHECKS),
    # a profile that contradicts itself (freshness.contradictions and where the store reads it)
    ("contradiction: a slope far from the one layer time is not said", FR, SLOPE_OLD, "        if False:\n", CHECKS),
    ("contradiction: only a slope under the one layer time counts", FR, SLOPE_OLD, "        if t1 - per > max(SELF_TOL * t1, FIXED_MS):\n", CHECKS),
    ("contradiction: only a slope above the one layer time counts", FR, SLOPE_OLD, "        if per - t1 > max(SELF_TOL * t1, FIXED_MS):\n", CHECKS),
    ("contradiction: the fixed part of a step is not allowed for", FR, SLOPE_OLD, "        if abs(t1 - per) > SELF_TOL * t1:\n", CHECKS),
    ("contradiction: the slope may differ by the layer time and a half", FR, "SELF_TOL = 0.15 ", "SELF_TOL = 1.5 ", CHECKS),
    ("contradiction: the slope may differ by 400 ms", FR, "FIXED_MS = 5.0 ", "FIXED_MS = 400.0 ", CHECKS),
    ("contradiction: only the first kind is compared", FR, "    for i, k in enumerate(kinds):\n        raw = k.get", "    for i, k in enumerate(kinds[:1]):\n        raw = k.get", CHECKS),
    ("contradiction: the second timing of the one layer step is not compared", FR,
     "    if t1 and alone and abs(t1 - alone) > max(ALONE_TOL * min(t1, alone), FIXED_MS):\n", "    if False:\n", CHECKS),
    ("contradiction: two timings may differ by half of the larger", FR, "max(ALONE_TOL * min(t1, alone), FIXED_MS)", "max(ALONE_TOL * max(t1, alone), FIXED_MS)", CHECKS),
    ("contradiction: a profile with no raw times contradicts itself", FR, "        if t1 is None or per is None or t1 <= 0:\n            continue\n",
     '        if t1 is None or per is None or t1 <= 0:\n            out.append("no raw times")\n            continue\n', CHECKS),
    ("contradiction: a contradicting profile is written valid", ST, "            why = freshness.contradictions(profile)\n", "            why = []\n", CHECKS),
    ("contradiction: a contradicting row of before the rule is read for a plan", ST,
     '            if (modes is None or mode in modes) and not freshness.contradictions(r["body"]):', "            if (modes is None or mode in modes):", CHECKS),
    ("contradiction: a contradicting row is read among the profiles of a host", ST,
     '            if not freshness.contradictions(r["body"]):\n                out[(key, mode)]', "            if True:\n                out[(key, mode)]", CHECKS),
    # the home rule (placement/paths.homes, regplan.homes, regplan.lan_ok)
    ("homes: the operator is in the tracker's home", PA, '    op = "tracker-lan" if who is None else net_id({"observed": who.get("observed")})\n', '    op = "tracker-lan"\n', HOMES),
    ("homes: an ssh host on another network is in the operator's home", PA, HOME_OLD, "            out[h] = op\n", HOMES),
    ("homes: with no tracker an ssh host has no home", PA, HOME_OLD,
     '            out[h] = op if not p.get("ssh") or any(near(str(p.get("bind")), a) for a in own_lan) else None\n', HOMES),
    ("homes: the operator's own entry needs an address near its own", PA, HOME_OLD,
     '            out[h] = op if who is None or any(near(str(p.get("bind")), a) for a in own_lan) else None\n', HOMES),
    ("homes: no ssh host is in the operator's home", PA, HOME_OLD, '            out[h] = op if who is None or not p.get("ssh") else None\n', HOMES),
    ("homes: an agent host is in the operator's home", PA, '        if p.get("agent"):\n            out[h] = net_id(', '        if False:\n            out[h] = net_id(', HOMES),
    ("homes: an agent host is where the operator was seen", PA, '            out[h] = net_id({"observed": (inventory.get(h) or {}).get("observed")})', "            out[h] = op", HOMES),
    ("homes: no address is near another", PA, NEAR_OLD, "            return False\n", HOMES),
    ("homes: two addresses of one /8 are one network", PA, NEAR_OLD,
     '            return ipaddress.ip_network(f"{a}/8", strict=False) == ipaddress.ip_network(f"{b}/8", strict=False)\n', HOMES),
    ("homes: the hosts of no known home are not named", PA, '    return " | ".join(out + (["not known: " + ", ".join(by[None])] if None in by else []))', '    return " | ".join(out)', HOMES),
    ("homes: every host is a home of its own in the names", PA, "        by.setdefault(v, []).append(h)\n", "        by.setdefault(v if v is None else (v, h), []).append(h)\n", HOMES),
    ("homes: an address this machine does not hold counts as its own", RP, ' and is_own_address(p["bind"])]', "]", HOMES),
    ("homes: the address of an ssh host counts as the operator's own", RP, 'if not p.get("agent") and not p.get("ssh") and p.get("bind")', 'if not p.get("agent") and p.get("bind")', HOMES),
    ("homes: the operator's own addresses are not passed on", RP, "    return plan_paths.homes(hosts, known, reg.hosts(), who, own_lan or ())", "    return plan_paths.homes(hosts, known, reg.hosts(), who, ())", HOMES),
    ("homes: the tracker's answer about the operator is not passed on", RP, "    return plan_paths.homes(hosts, known, reg.hosts(), who, own_lan or ())",
     "    return plan_paths.homes(hosts, known, reg.hosts(), None, own_lan or ())", HOMES),
    ("homes: where the tracker saw a host is not read", RP, "    return plan_paths.homes(hosts, known, reg.hosts(), who, own_lan or ())", "    return plan_paths.homes(hosts, known, {}, who, own_lan or ())", HOMES),
    ("homes: two hosts of no known home take the LAN", RP, LAN_OLD, "    return lambda a, b: a != b and home.get(a) == home.get(b)", HOMES),
    ("homes: two hosts in two homes take the LAN", RP, LAN_OLD, "    return lambda a, b: a != b and home.get(a) is not None", HOMES),
    # the operator's side of the guest view (dashboard/push.py)
    ("push: the line of a run in flight carries its log and its command", PU, '"tokens_per_s": a.get("tokens_per_s"), "ship": ship}',
     '"tokens_per_s": a.get("tokens_per_s"), "ship": ship, "log": a.get("log"), "cmd": a.get("cmd")}', PUSH),
    ("push: the shipping rows go whole", PU, '    ship = [{k: s.get(k) for k in ("rank", "sent", "need", "total", "mb_per_s", "left_s", "done")} for s in a.get("ship") or []]\n',
     '    ship = [dict(s) for s in a.get("ship") or []]\n', PUSH),
    ("push: an IPv6 or hardware address stays in a page", PU, '    out, k = ADDRESS6.subn("(address)", out)\n', "    k = 0\n", PUSH),
    ("push: a home folder name stays in a page", PU, '    out, m = HOME.subn(lambda x: f"/{x.group(1)}/(user)", out)\n', "    m = 0\n", PUSH),
    ("push: a page that is a link to another file is sent", PU, "        if f.is_symlink() or not f.is_file():\n", "        if not f.is_file():\n", PUSH),
    ("push: with live only the pages go too", PU, '        if self.mode != "pages":\n            return\n', "", PUSH),
    ("push: with off the line goes", PU, '        if self.mode == "off":\n            return self.status()\n        now = self.now()', "        now = self.now()", PUSH),
    ("push: the tracker is asked with no run in flight", PU, "        if not flying and not self.pending:\n", "        if False:\n", PUSH),
    ("push: a machine with no operator key sends the line", PU, '        if not self.view.can_order():\n            self._said(False, "the run is not shown',
     '        if False:\n            self._said(False, "the run is not shown', PUSH),
    ("push: a machine with no operator key is not told why", PU, '(self.view.status().get("why_read_only") or "the tracker takes no order"), live=0)', '"", live=0)', PUSH),
    ("push: a run that ended while the tracker was silent is forgotten", PU, "PENDING_S = 600.0 ", "PENDING_S = 0.0 ", PUSH),
    ("push: a run that ended is kept for publishing for ever", PU, "if now - t <= PENDING_S and k not in flying}", "if k not in flying}", PUSH),
    ("push: a run that flies again stays among the ended", PU, "if now - t <= PENDING_S and k not in flying}", "if now - t <= PENDING_S}", PUSH),
    ("push: a run with no record here stops the tick", PU, "        if not s or not d:\n            self.log(", "        if False:\n            self.log(", PUSH),
    ("push: the page action sends with no operator key", PU, '            raise jobs.JobError("no such run")\n        if not self.view.can_order():',
     '            raise jobs.JobError("no such run")\n        if False:', PUSH),
    ("push: the tracker's own runs are listed as published from here", PU, ' for r in rows if r.get("pushed")}', " for r in rows}", PUSH),
    ("push: the command line goes on with no operator key", PU, "    if not view.can_order():\n        print(", "    if False:\n        print(", PUSH),
    ("push: the command line publishes a folder with no record", PU, "            if not s:\n                print(", "            if False:\n                print(", PUSH),
    # the explorer site (dashboard/site.py)
    ("site: an address in a piece of the site is no reason to stop", SI, "for found in [addresses(text)] if found]", "for found in [addresses(text)] if False]", SITE),
    ("site: an IPv4 address is not looked for", SI, '    out = [m for m in IPV4.findall(text) if all(int(x) <= 255 for x in m.split("."))]\n', "    out = []\n", SITE),
    ("site: four numbers over 255 are an address", SI, '    out = [m for m in IPV4.findall(text) if all(int(x) <= 255 for x in m.split("."))]\n', "    out = list(IPV4.findall(text))\n", SITE),
    ("site: an IPv6 or hardware address is not looked for", SI, "    return out + IPV6.findall(text) + HOME.findall(text)", "    return out + HOME.findall(text)", SITE),
    ("site: a home folder path is not looked for", SI, "    return out + IPV6.findall(text) + HOME.findall(text)", "    return out + IPV6.findall(text)", SITE),
    ("site: the keys of the data are not looked at", SI, "            todo.extend(x.keys())\n", "", SITE),
    ("site: the text of a prompt in the record is not private", SI, '    out = {p["text"] for p in rec.get("prompts") or [] if isinstance(p.get("text"), str)}\n', "    out = set()\n", SITE),
    ("site: the reasons do not stop the build", SI, '    if why:\n        raise SiteError("nothing was written', '    if False:\n        raise SiteError("nothing was written', SITE),
    ("site: the texts of one run are not looked for in the page of all", SI, '        secret |= one["secret"]\n', "", SITE),
    ("site: two ranks of one device are summed", SI, "    return sum(timeline.length(timeline.union(iv)) for iv in by.values()) / 1000.0",
     "    return sum(sum(b - a for a, b in iv) for iv in by.values()) / 1000.0", SITE),
    ("site: tokens per second is tokens over the window", SI, RATE_OLD, "    rate = tokens / window if window else None\n", SITE),
    ("site: a run with no rate in its record has none", SI, RATE_OLD, '    rate = (rec.get("throughput") or {}).get("tokens_per_s")\n', SITE),
    ("site: device time per token is of one device", SI, "round(1000.0 * devices * window / tokens, 1)", "round(1000.0 * window / tokens, 1)", SITE),
    ("site: the pieces are counted over all devices", SI, 'round(len(lanes["compute"]) / devices / tokens, 1)', 'round(len(lanes["compute"]) / tokens, 1)', SITE),
    ("site: the line of the export about a run is kept", SI, 'data = dict(data, about=about_of(row, rec), lanes=rounded(data["lanes"]))', 'data = dict(data, lanes=rounded(data["lanes"]))', SITE),
    ("site: a run with no critical compute is built", SI, "        if row[k] is None:\n            raise SiteError(", "        if False:\n            raise SiteError(", SITE),
    ("site: a run with no record at all is looked for elsewhere", SI, "    return copy if copy.is_file() else None", "    return copy", SITE),
    ("site: the masked copy of a record is not read", SI, "    return copy if copy.is_file() else None", "    return None", SITE),
    ("site: a run id given twice is written twice", SI, '        if row["id"] in seen:\n', "        if False:\n", SITE),
    ("site: any run id names a file", SI, '        if not re.fullmatch(r"[A-Za-z0-9_.-]+", row["id"]):\n', "        if False:\n", SITE),
    ("site: a preset whose run is not in the site is kept", SI, '        if p.get("a") in have and (not p.get("b") or p["b"] in have):\n', "        if True:\n", SITE),
    ("site: a preset is kept when only its first run is in the site", SI, '        if p.get("a") in have and (not p.get("b") or p["b"] in have):\n', '        if p.get("a") in have:\n', SITE),
    ("site: the parts of an earlier build stay", SI, "        old.unlink()\n", "        pass\n", SITE),
    ("site: the run data is one part", SI, '    return [text[i:i + size] for i in range(0, len(text), size)] or [""]', "    return [text]", SITE),
    ("site: a label of the presets file is not used", SI, '"label": over.get("label") or row["id"]', '"label": row["id"]', SITE),
    ("site: a presets file that is not an object is read", SI, "    if not isinstance(d, dict):\n", "    if False:\n", SITE),
    # ---- after the review of part 7 (REVIEW_DASHBOARD.md): the mutations whose code changed, and the new rules ----
    # the copy keeps the tracker's order, sees another registry, reads in pages (H7)
    ("mirror: a row the copy read is read again", MI, '                if top is not None and int(r["id"]) <= top:\n', "                if False:\n", MIRROR),
    ("mirror: a copy that fell behind reads one page and calls the history whole", MI, '            before, limit = int(page[-1]["id"]), FIRST\n',
     '            return sorted(rows, key=lambda r: r["id"]), True, False\n', MIRROR),
    ("mirror: the rows of a read are written newest first", MI, '                        for r in rows:\n                            cur = db.execute("INSERT INTO rows',
     '                        for r in reversed(rows):\n                            cur = db.execute("INSERT INTO rows', MIRROR),
    ("mirror: the time of the last read is not kept", MI, '                    _set(db, "pulled_at", repr(time.time()))\n', "", MIRROR),
    ("mirror: a read of the copy does not pull", MI, "        self.pull()\n        out = super()._newest(kind, hosts, key_like)", "        out = super()._newest(kind, hosts, key_like)", MIRROR),
    ("mirror: another generation of the tracker's registry is not seen", MI, "                if gen and was and gen != was:\n", "                if False:\n", MIRROR),
    ("mirror: the last row read is not compared with the tracker's", MI, '                    return sorted(rows, key=lambda r: r["id"]), True, not same\n',
     '                    return sorted(rows, key=lambda r: r["id"]), True, False\n', MIRROR),
    ("mirror: a tracker with fewer rows than the copy read is the same registry", MI, '                return sorted(rows, key=lambda r: r["id"]), True, top is not None\n',
     '                return sorted(rows, key=lambda r: r["id"]), True, False\n', MIRROR),
    ("mirror: a history with a hole is called whole", MI, '                return sorted(rows, key=lambda r: r["id"]), False, False\n',
     '                return sorted(rows, key=lambda r: r["id"]), True, False\n', MIRROR),
    ("mirror: a host read whole after a hole stays listed", MI, "                        cut = (cut - {h}) if whole else (cut | {h})\n",
     "                        cut = cut if whole else (cut | {h})\n", MIRROR),
    ("mirror: a host with a hole is not read whole again", MI, "                        if h in cut:            #", "                        if False:            #", MIRROR),
    ("mirror: what was read from the other registry stays after it was replaced", MI, '            db.execute("DELETE FROM rows WHERE id IN (SELECT row FROM remote)")\n', "", MIRROR),
    ("mirror: a row written here alone goes with the tracker's rows", MI, '            db.execute("DELETE FROM rows WHERE id IN (SELECT row FROM remote)")\n',
     '            db.execute("DELETE FROM rows")\n', MIRROR),
    ("mirror: the copy file is readable by others", MI, "            os.chmod(f, 0o600)\n", "            os.chmod(f, 0o644)\n", MIRROR),
    # a record the tracker did not take waits and is sent again (H8)
    ("mirror: a device summary written here stays here", MI, '        if kw.get("valid", True):\n            self._send(rid, f"the device summary of {host}"',
     '        if False:\n            self._send(rid, f"the device summary of {host}"', MIRROR),
    ("mirror: a link written here stays here", MI, '        if kw.get("valid", True):\n            self._send(rid, f"the {path} link {a} -> {b}"',
     '        if False:\n            self._send(rid, f"the {path} link {a} -> {b}"', MIRROR),
    ("mirror: a row the tracker did not take is not said", MI, '        return [{"what": what, "why": self._why.get(row, "not sent yet")} for row, what in rows]\n', "        return []\n", MIRROR),
    ("mirror: the reason the tracker gave is not kept", MI, "            self._why[row] = why\n", "", MIRROR),
    ("mirror: a waiting row is not sent again", MI, "            resent = self._flush(tr, force)\n", "            resent = 0\n", MIRROR),
    ("mirror: a waiting row is not the newest of its key here", MI, '        by.update({(r["host"], r["key"]): r for r in ahead})\n', "", MIRROR),
    ("mirror: a row the tracker took still waits", MI, '                db.execute("DELETE FROM waiting WHERE row=?", (row,))\n', "                pass\n", MIRROR),
    ("mirror: a send that failed is counted as taken", MI, "            self._t_flush = self.clock()\n            return False\n", "            self._t_flush = self.clock()\n            return True\n", MIRROR),
    ("mirror: after a send that failed the next read tries at once", MI,
     "        if not force and self._t_flush is not None and now - self._t_flush < BACKOFF_S:\n            return 0\n", "", MIRROR),
    ("mirror: a row that fails again holds the rows after it", MI, '            ok = False\n            if "does not answer"', '            ok = False\n            break\n            if "does not answer"', MIRROR),
    ("mirror: upload sends a profile the tracker holds", MI, '                    sent["kept"] += kind == "profile"\n                    continue\n', '                    sent["kept"] += kind == "profile"\n', MIRROR),
    ("mirror: upload sends nothing new", MI, "                t = when(r)\n", "                t = when(r)\n                continue\n", MIRROR),
    ("mirror: upload sends the device summary every time", MI, '(kind == "device" or (have[r["key"]] is not None and t is not None))',
     '(kind != "device" and (have[r["key"]] is not None and t is not None))', MIRROR),
    ("mirror: upload never sends the device summary", MI, '                    row = copy.put_device_summary(h, r["body"], source=r["source"])\n', "                    continue\n", MIRROR),
    ("mirror: upload does not read the tracker first", MI, '    again = copy.pull(force=True).get("sent_again") or 0\n', "    again = 0\n", MIRROR),
    ("mirror: upload counts a record the tracker did not take as sent", MI, "                if not copy.taken(row):\n", "                if False:\n", MIRROR),
    ("mirror: upload writes a waiting record a second time", MI, '                if r["key"] in waits and (waits[r["key"]] or 0) >= (t or 0):', "                if False:", MIRROR),
    ("mirror: upload takes what the copy wrote for what the tracker holds", MI, "copy.at_tracker(kind, [h]).items()",
     '{(x["host"], x["key"]): x for x in Registry._newest(copy, kind, [h])}.items()', MIRROR),
    # the planner: a measured profile is validated (H6), the copy is read again after an agent wrote (M5)
    ("plan: a measured profile that contradicts itself prices the plan", RP, "    why = freshness.contradictions(first)\n    if not why:\n", "    why = []\n    if not why:\n", HOMES),
    ("plan: a second measurement that contradicts itself is used", RP, "    why2 = freshness.contradictions(second)\n", "    why2 = []\n", HOMES),
    ("plan: the second measurement is not kept", RP, "    if keep:\n        keep(second)\n", "", HOMES),
    ("plan: another mode that contradicts itself is searched", RP, "if m != first and freshness.contradictions(x)}", "if False}", HOMES),
    ("plan: the copy is not read again after a probe an agent wrote", RP, '    if any(r["action"] == "probe" for r in out["pairs"].values()):\n        read_again(reg)\n', "", HOMES),
    # the guest view after the review (H1, H2, M4)
    ("push: the row of a finished run is its whole summary", PU, "    return {k: clean(s.get(k)) for k in RUN_FIELDS}", "    return {k: clean(v) for k, v in s.items()}", PUSH),
    ("push: the row of a finished run is not masked", PU, "        return public_page(v)[0] if isinstance(v, str) else", "        return v if isinstance(v, str) else", PUSH),
    ("push: an IPv4 address stays in a page", PU, '    out, n = LABEL4.subn("(address)", page)\n', "    out, n = page, 0\n", PUSH),
    ("push: a hyphenated hardware address stays in a page", PU, '    out, j = MAC_HYPHEN.subn("(address)", out)\n', "    j = 0\n", PUSH),
    ("push: a Windows home folder name stays in a page", PU, '    out, w = WIN_HOME.subn(lambda x: x.group(1) + "(user)", out)\n', "    w = 0\n", PUSH),
    ("push: a page that holds a text of its run is sent", PU, "        if holds_text(text, texts):\n", "        if False:\n", PUSH),
    ("push: a page that cannot be checked goes by itself", PU, "        elif unknown and not approved:\n", "        elif False:\n", PUSH),
    ("push: a text of the run as HTML writes it is not found", PU, " or html.escape(t) in page for t in texts)", " for t in texts)", PUSH),
    ("push: a text of the run as JSON writes it is not found", PU, "t in page or json.dumps(t)[1:-1] in page or", "t in page or", PUSH),
    ("push: a run with no readable record is checked as if it had no text", PU, '        return set(), ["the record of the run"]\n', "        return set(), []\n", PUSH),
    ("push: a tracker with older code is asked at every tick", PU, "            self.silent_until = now + RETRY_S\n", "            self.silent_until = 0.0\n", PUSH),
    ("push: a tracker with older code is not named as the reason", PU, "    def _failed(self, e, now: float) -> dict:\n        if old_code(e):\n",
     "    def _failed(self, e, now: float) -> dict:\n        if False:\n", PUSH),
    ("push: the end of a run is not told", PU, '                    tr.call("POST", "/api/view/live", json={"run_id": key[1], "session": key[0], "ended": True})\n', "                    pass\n", PUSH),
    ("push: a published run is published again at every tick", PU, "                    del self.pending[key]\n                except TrackerError as e:", "                except TrackerError as e:", PUSH),
    ("push: a run taken off the page is sent again by the retry", PU, "                    if key not in self.removed:\n", "                    if True:\n", PUSH),
    ("push: a run the tracker refused is sent again", PU, "                    if refused(e):\n", "                    if False:\n", PUSH),
    ("push: a run that fails holds the next one", PU, "                    if old_code(e) or status_of(e) is None:", "                    if True:", PUSH),
    ("push: with publishing off the page action sends", PU, '        if self.mode == "off":\n            raise jobs.JobError(OFF)\n', "", PUSH),
    ("push: a removal does not stop the retry", PU, "            self.removed.add((session, run_id))\n            self.pending.pop((session, run_id), None)\n", "", PUSH),
    ("push: the page action sends the row with no page", PU, "brief(s), pages=True, approved=True)", "brief(s), pages=False, approved=True)", PUSH),
    ("push: the remove action asks with no operator key", PU, '            if not self.view.can_order():\n                raise jobs.JobError("the tracker takes nothing',
     '            if False:\n                raise jobs.JobError("the tracker takes nothing', PUSH),
    ("push: the command line sends the pages with --no-pages", PU, "brief(s), pages=not a.no_pages, approved=True)", "brief(s), pages=True, approved=True)", PUSH),
    # the explorer site after the review (H3, M9)
    ("site: a long prompt or output text is not looked for", SI, "    n_long = sum(1 for t in long_ if t in text or json.dumps(t)[1:-1] in text or any(t in h for h in held))\n", "    n_long = 0\n", SITE),
    ("site: a long text is looked for only as it is, not as JSON writes it", SI, "if t in text or json.dumps(t)[1:-1] in text or any(t in h for h in held))", "if t in text or any(t in h for h in held))", SITE),
    ("site: a long text is not looked for in the decoded values", SI, "if t in text or json.dumps(t)[1:-1] in text or any(t in h for h in held))", "if t in text or json.dumps(t)[1:-1] in text)", SITE),
    ("site: a short text is not looked for", SI, "    n_short = sum(1 for t in short if t in held)\n", "    n_short = 0\n", SITE),
    ("site: a short text is looked for anywhere", SI, "    n_short = sum(1 for t in short if t in held)\n", "    n_short = sum(1 for t in short if any(t in h for h in held))\n", SITE),
    ("site: a short text inside a text of the page is not looked for", SI, "    inside = sorted(short_id(t) for t in short if phrases and", "    inside = sorted(short_id(t) for t in short if False and", SITE),
    ("site: a short text a person reviewed still stops the build", SI, " and short_id(t) not in reviewed and any(c.isalpha() for c in t)", " and any(c.isalpha() for c in t)", SITE),
    ("site: a short text with no letter is matched inside a longer text", SI, " and short_id(t) not in reviewed and any(c.isalpha() for c in t)", " and short_id(t) not in reviewed", SITE),
    ("site: the prompt of a known set is not private", SI, "    out |= {sets[i] for i in ids if i in sets}\n", "", SITE),
    ("site: a warm-up prompt is not a text of the run", SI,
     '    ids = [p.get("id") for p in rec.get("prompts") or []] + list((rec.get("warmup") or {}).get("requests") or [])\n    out |= {sets[i]',
     '    ids = [p.get("id") for p in rec.get("prompts") or []]\n    out |= {sets[i]', SITE),
    ("site: a workload file with another hash than the record's is read", SI, '    if got["sha256"] != w.get("sha256"):\n        return {}\n', "", SITE),
    ("site: a workload file outside the checkout is read", SI, "        if not f.is_relative_to(ROOT.resolve()) or not f.is_file():\n", "        if not f.is_file():\n", SITE),
    ("site: the warm-up text of the workload file is not taken", SI,
     '    out.update({str(i): got["warmup"]["prompt"] for i in (rec.get("warmup") or {}).get("requests") or []})\n    return out\n', "    return out\n", SITE),
    ("site: a prompt of the workload file is not a text of the run", SI, "    out |= {known[str(i)] for i in ids if str(i) in known}\n", "", SITE),
    ("site: a request the workload file holds is still called unknown", SI, " and i not in sets and str(i) not in known]", " and i not in sets]", SITE),
    ("site: the prompts of job.json are not private", SI, "    out |= set((job_prompts(run_dir) or {}).values())\n", "", SITE),
    ("site: the run data is not checked", SI, "    for what, text, obj in pieces:\n        why += leaks(what, text, obj, secret)\n", "", SITE),
    ("site: index.json is not checked", SI, '    why += (leaks("index.json", index, rows, secret, True, reviewed) + leaks("index.html", html, data, secret, True, reviewed)\n',
     '    why += (leaks("index.html", html, data, secret, True, reviewed)\n', SITE),
    ("site: index.html is not checked", SI, '    why += (leaks("index.json", index, rows, secret, True, reviewed) + leaks("index.html", html, data, secret, True, reviewed)\n',
     '    why += (leaks("index.json", index, rows, secret, True, reviewed)\n', SITE),
    ("site: a run whose prompt text is not known here is built", SI, "    if unknown and not unchecked_inputs:\n", "    if False:\n", SITE),
    ("site: a run with no established workload gets a prompts id", SI, '    return None if w["source"] == runconfig.WORKLOAD_UNKNOWN else ', "    return ", SITE),
    ("site: two runs with the same request labels use the same prompts", SI, '"prompts_id": workload_tag(rec, job), "date"',
     '"prompts_id": hashlib.sha256("\\n".join(sorted(str(q.get("id")) for q in rec.get("prompts") or [])).encode()).hexdigest()[:12], "date"', SITE),
]


def pytest(root: Path, py: str, args: list) -> tuple:
    r = subprocess.run([py, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *args], cwd=root, capture_output=True, text=True, timeout=900)
    failed = [l.split(" ")[1] for l in r.stdout.splitlines() if l.startswith("FAILED ")]
    return r.returncode, failed, r.stdout[-600:]


def main() -> int:
    out_path, pick = Path(sys.argv[1]), sys.argv[2:]
    muts = [m for m in MUTATIONS if not pick or any(p in m[0] for p in pick)]
    bad = [f"{name}: the text to change occurs {(REPO / rel).read_text().count(old)} times in {rel}" for name, rel, old, _, _ in MUTATIONS
           if (REPO / rel).read_text().count(old) != 1]
    if bad or len({m[0] for m in MUTATIONS}) != len(MUTATIONS):
        print("\n".join(bad) or "two mutations share a name")
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for d in ("nocturne", "tests"):
            shutil.copytree(REPO / d, root / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "results", "live"))
        (root / EXTRA).mkdir(parents=True)
        for f in (REPO / EXTRA).glob("*.json"):
            shutil.copyfile(f, root / EXTRA / f.name)
        done = []
        for py, args in (run for runs in SETS for run in runs):
            if (py, args) in done:
                continue
            done.append((py, args))
            rc, failed, tail = pytest(root, py, args)
            if rc != 0:
                print(f"the tests do not pass on the copy as it is ({' '.join(args)}):\n{tail}")
                return 2
        rows = []
        for name, rel, old, new, runs in muts:
            path = root / rel
            src = path.read_text()
            path.write_text(src.replace(old, new))
            rc, failed = 0, []
            try:
                for py, args in runs:
                    rc, failed, tail = pytest(root, py, args)
                    if rc != 0:
                        break
            finally:
                path.write_text(src)
            rows.append({"mutation": name, "file": rel, "caught": rc != 0, "first_failure": failed[0] if failed else None})
            print(f"{'caught' if rc != 0 else 'SURVIVED':8}  {name}" + (f"  <- {failed[0].split('::')[-1]}" if failed else ""), flush=True)
    out_path.write_text(json.dumps({"mutations": len(rows), "caught": sum(r["caught"] for r in rows), "rows": rows}, indent=1))
    print(f"{sum(r['caught'] for r in rows)} of {len(rows)} caught; written {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
