"""Mutation check (session 12): break the planner on purpose, one change at a time, and record which test fails first.
Usage: python experiments/session12_planner/mutate.py <out.json> [name substring ...]
Works on a copy of nocturne/, tests/, scripts/ and the input files of the tests in a temporary folder, so the repository is never
edited. Every pytest selection must pass on the copy as it is, or the tool stops: a mutation counts as caught only by a
test that passed before. "torch": the engine's Python (~/dev/nocturne-torch). "venv": the repo's .venv."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PYS = {"torch": str(Path.home() / "dev/nocturne-torch/bin/python"), "venv": str(REPO / ".venv/bin/python")}
P = "nocturne/placement/"
E = "nocturne/engines/torch_tp/"
D = "nocturne/dashboard/"
PURE = "tests/placement/test_planner.py"
ENG = "tests/bench/test_session12_planner.py"
DB = "tests/dashboard/test_dashboard.py"
INPUTS = ("hand_timing_7b.json", "links_s11.json", "workload_w1_tokens_7b.json", "plan_s11_k3/plan_table.json", "plan_s11_k3/placement_auto.yaml")

# name, file, old, new, python, pytest args
MUTATIONS = [
    # ---- the rule (the change of 2026-12-03)
    ("rule: a larger group may win on speed", P + "search.py",
     "    pool = [c for c in cands if c.feasible and (allow_extra_hosts or c.n_hosts == n_min)]", "    pool = [c for c in cands if c.feasible]", "venv", [PURE]),
    ("rule: the group need not hold the requester", P + "search.py",
     "    return [(requester,) + c for c in combinations(rest, n - 1)]", "    return [tuple(c) for c in combinations(sorted(names), n)]", "venv", [PURE]),
    ("rule: the requester need not hold the first stage", P + "search.py",
     "    orders = [(req,) + p for p in permutations(others)][:max_orders]", "    orders = [p[::-1] for p in permutations(subset)][:max_orders]", "venv", [PURE]),
    ("rule: never one rank, even when the requester holds the model", P + "search.py",
     "    for n in range(1, len(usable) + 1):             # the smallest group", "    for n in range(2, len(usable) + 1):             # the smallest group", "venv", [PURE]),
    ("rule: the search does not stop at the smallest group", P + "search.py",
     "        if any(c.feasible for c in one):\n            n_min = n\n            break", "        if any(c.feasible for c in one):\n            n_min = n", "venv", [PURE]),
    ("rule: --allow-extra-hosts is always on", P + "search.py",
     "    best = choose(cands, n_min, opt.allow_extra_hosts)", "    best = choose(cands, n_min, True)", "venv", [PURE]),
    ("rule: a TP group may win where a pipeline fits", P + "search.py", "    if plain:\n        for c in pool:", "    if False:\n        for c in pool:", "venv", [PURE]),
    ("rule: the lowest objective wins", P + "search.py", "    return (-round(c.objective or 0.0, 6), c.n_hosts,", "    return (round(c.objective or 0.0, 6), c.n_hosts,", "venv", [PURE]),
    ("rule: K is not lowered when the KV caches do not fit", P + "search.py",
     "        if any(c.feasible for c in at + (extra or [])):\n            k, cands, more = kk, at, extra", "        if True:\n            k, cands, more = kk, at, extra", "venv", [PURE]),
    # ---- memory
    ("memory: the KV caches of K requests count once", P + "search.py",
     "+ k * (l1 - l0) * mb.kv_layer_bytes * kv_share", "+ (l1 - l0) * mb.kv_layer_bytes * kv_share", "torch", [ENG]),
    ("memory: the process itself costs nothing", P + "search.py",
     "    return max(planned, mb.mps_floor if _dev(device) == \"mps\" else 0.0) + mb.process_bytes.get(_dev(device), 0.0)",
     "    return max(planned, mb.mps_floor if _dev(device) == \"mps\" else 0.0)", "venv", [PURE]),
    ("memory: a rejected candidate is not built again with a margin", P + "search.py", "MARGINS = (0.0, 0.03, 0.08)", "MARGINS = (0.0,)", "venv", [PURE]),
    ("memory: the engine planner checks one KV slot", E + "autoplan.py", "            specs = plan(d, p, kv_slots=k, pair=pair and k >= 2)", "            specs = plan(d, p, kv_slots=1, pair=pair and k >= 2)", "torch", [ENG]),
    ("memory: the work space of a pair is not checked", E + "autoplan.py", "            specs = plan(d, p, kv_slots=k, pair=pair and k >= 2)", "            specs = plan(d, p, kv_slots=k)", "torch", [ENG]),
    ("memory: a rejection of the engine planner is taken as a fit", E + "autoplan.py",
     "        except PlanError as e:\n            return {\"ok\": False, \"error\": str(e)}\n        tot",
     "        except PlanError as e:\n            return {\"ok\": True, \"hosts\": {}}\n        tot", "torch", [ENG]),
    # ---- the split
    ("split: the dynamic program keeps one point per prefix", P + "search.py",
     "        if not any(all(q[j] <= p[j] + 1e-12 for j in range(len(p) - 1)) for q in out):\n            out.append(p)", "        if not out:\n            out.append(p)", "venv", [PURE]),
    ("split: TP shares ignore the speed of the hosts", P + "search.py",
     "    speed = [1.0 / max(1e-9, layers_ms(w.profiles[h.name], l0, l1)) for h in hosts]", "    speed = [1.0 for h in hosts]", "venv", [PURE]),
    ("split: TP shares ignore the memory of the hosts", P + "search.py", "        caps.append(lo)", "        caps.append(units)", "venv", [PURE]),
    ("placement: the output head is left out", P + "search.py", "        if st.head:\n            d[\"lm_head\"] = True", "        if False:\n            d[\"lm_head\"] = True", "venv", [PURE]),
    ("placement: every rank of a host gets the same port", P + "search.py", "\"port\": opt.port + seen.get(h, 0)}", "\"port\": opt.port}", "venv", [PURE]),
    # ---- the cost model
    ("cost: one all-reduce per layer", P + "cost.py", "    return (2 * st.n_layers + (1 if st.embed else 0)) if st.group else 0",
     "    return (st.n_layers + (1 if st.embed else 0)) if st.group else 0", "venv", [PURE]),
    ("cost: an all-reduce waits for the fastest link", P + "cost.py", "    r = max(w.link(a, b).rtt_ms for a, b in pairs)", "    r = min(w.link(a, b).rtt_ms for a, b in pairs)", "venv", [PURE]),
    ("cost: a TP stage takes its fastest rank", P + "cost.py",
     "    comp = max(rank_compute_ms(st, i, w, tokens) for i in range(len(st.hosts)))", "    comp = min(rank_compute_ms(st, i, w, tokens) for i in range(len(st.hosts)))", "venv", [PURE]),
    ("cost: no fixed time per all-reduce in a TP rank", P + "cost.py",
     "    return t + p.step_ms + allreduces(st) * w.const.tp_fixed_ms", "    return t + p.step_ms", "venv", [PURE]),
    ("cost: a prefill step charges every token", P + "cost.py",
     "dec + (tokens - 1) * _per_layer(p.prefill_ms, l0, l1)", "dec + tokens * _per_layer(p.prefill_ms, l0, l1)", "venv", [PURE]),
    ("cost: the way back to the coordinator is free", P + "cost.py",
     "    out.append([(h, coord, FRAME_HEADER + round((last.shares[i] if last.group else 1.0) * logits))\n                for i, h in enumerate(last.hosts) if i or len(stages) > 1])", "    out.append([])", "venv", [PURE]),
    ("cost: a hop costs no round trip", P + "cost.py",
     "    return w.const.hop_rtt * ln.rtt_ms + w.const.hop_fixed_ms + nbytes", "    return w.const.hop_fixed_ms + nbytes", "venv", [PURE]),
    ("cost: a TP rank is held for its compute only", P + "cost.py",
     "            out[h] = out.get(h, 0.0) + (t if st.group else rank_compute_ms(st, i, w))", "            out[h] = out.get(h, 0.0) + rank_compute_ms(st, i, w)", "venv", [PURE]),
    ("cost: R(K) does not grow with K", P + "cost.py", "    terms = [(k * 1e3 / tau, \"requests\",", "    terms = [(1e3 / tau, \"requests\",", "venv", [PURE]),
    ("cost: R(K) is the largest term", P + "cost.py", "    r, limit, why = min(terms, key=lambda t: t[0])", "    r, limit, why = max(terms, key=lambda t: t[0])", "venv", [PURE]),
    ("cost: contention also for a host with one stage", P + "cost.py",
     "    return {h: v * (w.profiles[h].contention if n[h] > 1 and shared else 1.0) for h, v in u.items()}",
     "    return {h: v * w.profiles[h].contention for h, v in u.items()}", "venv", [PURE]),
    ("cost: the recommended K is the largest", P + "cost.py",
     "    return min(r.k for r in ok if r.tokens_per_s >= share * best)", "    return max(r.k for r in ok if r.tokens_per_s >= share * best)", "venv", [PURE]),
    ("cost: a pair costs a TP step nothing", P + "cost.py", "    f = w.const.pair_step if pair else 1.0\n    return sum(stage_ms", "    f = 1.0\n    return sum(stage_ms", "venv", [PURE]),
    # ---- the simulation
    ("sim: a later step is a prefill step again", P + "sim.py", "            st[\"tokens\"] = 1\n            ready.append(s)", "            ready.append(s)", "venv", [PURE]),
    ("sim: a host with two stages serves both at once", P + "sim.py",
     "    key = [st.hosts[0] if not st.group else (\"group\", i) for i, st in enumerate(stages)]", "    key = [(\"stage\", i) for i, st in enumerate(stages)]", "venv", [PURE]),
    ("sim: a slot is not filled again", P + "sim.py",
     "            out[st[\"i\"]] = {\"prompt_n\": n, \"n_gen\": g, \"start_ms\": st[\"t0\"], \"first_token_ms\": st[\"first\"], \"end_ms\": now[0]}\n            start(s)",
     "            out[st[\"i\"]] = {\"prompt_n\": n, \"n_gen\": g, \"start_ms\": st[\"t0\"], \"first_token_ms\": st[\"first\"], \"end_ms\": now[0]}\n            table[s] = None",
     "venv", [PURE]),
    ("sim: the hops take no time", P + "sim.py", "            t = max(t, t0 + wire + w.const.hop_rtt * ln.rtt_ms + w.const.hop_fixed_ms)", "            t = max(t, t0)", "venv", [PURE]),
    ("sim: no contention on a shared host", P + "sim.py",
     "        return rank_compute_ms(st, 0, w, units[0][1]) * (w.profiles[st.hosts[0]].contention if contended else 1.0)", "        return rank_compute_ms(st, 0, w, units[0][1])", "venv", [PURE]),
    # ---- the table
    ("table: a pipe inside a cell is kept", P + "table.py", "c.replace(\"|\", \"/\")", "c", "venv", [PURE]),
    # ---- profiles and links
    ("profile: an old profile is used", E + "profile.py",
     "    if (now or time.time()) - float(profile.get(\"time\") or 0) > MAX_AGE_S:", "    if False:", "torch", [ENG]),
    ("profile: a profile of another engine version is used", E + "profile.py",
     "    if profile.get(\"engine_sha256\") != engine_sha256:", "    if False:", "torch", [ENG]),
    ("profile: a profile of another torch is used", E + "profile.py",
     "    if torch_version and profile.get(\"torch\") != torch_version:", "    if False:", "torch", [ENG]),
    ("profile: --reprofile is ignored", E + "profile.py",
     "    why = \"--reprofile\" if reprofile else \"the cached file cannot be read\" if broken else", "    why = \"the cached file cannot be read\" if broken else", "torch", [ENG]),
    ("profile: a new profile is not saved", E + "profile.py", "    os.replace(tmp, path)               # a reader never sees half a file", "    pass", "torch", [ENG]),
    ("profile: a broken cache file stops the plan", E + "profile.py", "        except (OSError, ValueError):\n            broken = True", "        except OSError:\n            broken = True", "torch", [ENG]),
    ("profile: the layer map of a mixed model is not in the key", E + "profile.py", "    one = len(shape[\"kinds\"]) == 1\n", "    one = True\n", "torch", [ENG]),
    ("profile: a profile of one kind serves only its own layer count", E + "profile.py",
     "    if len(profile[\"kinds\"]) == 1:\n        return tuple(", "    if False:\n        return tuple(", "torch", [ENG]),
    ("profile: a profile of another device is used", E + "profile.py", "    if device and profile.get(\"device\") != device:", "    if False:", "torch", [ENG]),
    ("profile: a cached file without kinds is used", E + "profile.py",
     "    if not complete(profile, shape):", "    if False:", "torch", [ENG]),
    ("profile: all hosts share one cache folder", E + "profile.py",
     "def cache_path(host: str, shape: dict, root: str = \"~/.nocturne/profile\") -> str:\n",
     "def cache_path(host: str, shape: dict, root: str = \"~/.nocturne/profile\") -> str:\n    host = \"all\"\n", "torch", [ENG]),
    ("profile: random quantized blocks may be infinite", E + "profile.py", "dtype=torch.uint8, device=device) & 0x9F, qtype)", "dtype=torch.uint8, device=device), qtype)", "torch", [ENG]),
    ("link: the two directions are swapped", E + "linkprofile.py",
     "    return {(a, b): {\"rtt_ms\": rtt, \"rtt_min_ms\": res[\"rtt_min_ns\"] / 1e6, \"mb_per_s\": res[\"out\"][\"mb_per_s\"]},",
     "    return {(a, b): {\"rtt_ms\": rtt, \"rtt_min_ms\": res[\"rtt_min_ns\"] / 1e6, \"mb_per_s\": res[\"back\"][\"mb_per_s\"]},", "torch", [ENG]),
    ("link: the listener stays open after its connection", E + "linkprofile.py",
     "        return 1\n    finally:\n        srv.close()", "        return 1\n    finally:\n        pass", "torch", [ENG]),
    # ---- the glue, the run, the card
    ("glue: the requester may be outside the hosts", E + "autoplan.py", "    if requester not in hosts:\n        raise ValueError", "    if False:\n        raise ValueError", "torch", [ENG]),
    ("glue: budgets of the command line are ignored", E + "autoplan.py", "        if budgets and h in budgets:", "        if False:", "torch", [ENG]),
    ("glue: the record does not say that extra hosts were allowed", E + "autoplan.py",
     "\"allow_extra_hosts\": s[\"allow_extra_hosts\"], \"constants\": s[\"constants\"]", "\"allow_extra_hosts\": False, \"constants\": s[\"constants\"]", "torch", [ENG]),
    ("run: a failed plan still returns success", E + "hybrid_run.py",
     "\"planner\": {\"auto\": True, \"summary\": auto[\"summary\"] if auto else None}}, indent=1, default=str))\n            return 3",
     "\"planner\": {\"auto\": True, \"summary\": auto[\"summary\"] if auto else None}}, indent=1, default=str))\n            return 0", "torch", [ENG]),
    ("run: a planner option leaks into the args of every record", E + "hybrid_run.py", "PLANNER_ARGS = (\"auto\", \"hosts\",", "PLANNER_ARGS = (\"auto\",", "torch", [ENG]),
    ("card: the warm-up requests count as measured", E + "card.py",
     "    reqs = [q for q in rec.get(\"requests\") or [] if not str(q.get(\"rid\", \"\")).startswith(\"warmup\")]", "    reqs = [q for q in rec.get(\"requests\") or []]", "torch", [ENG]),
    ("card: the error is measured against the prediction", E + "card.py",
     "    out = [r + [(r[1] - r[2]) / r[2] * 100 if r[1] is not None and r[2] else None] for r in rows]",
     "    out = [r + [(r[1] - r[2]) / r[1] * 100 if r[1] is not None and r[2] else None] for r in rows]", "torch", [ENG]),
    ("card: a run on other prompts is compared with the workload prediction", E + "card.py",
     "        return basis[\"sha256\"] == ran.get(\"sha256\")", "        return True", "torch", [ENG]),
    ("card: token counts by hand are compared with any run", E + "card.py",
     "    return basis[\"lengths_sha256\"] == runconfig.lengths_sha256(pairs)", "    return True", "torch", [ENG]),
    # ---- the fixes after the review (VERIFY.md section 7)
    ("review: contention is applied with one request in flight", P + "cost.py", "    held = held_ms(stages, w, pair, shared=k > 1)", "    held = held_ms(stages, w, pair)", "venv", [PURE]),
    ("review: bind 0 is taken as an address", E + "transport.py", "        return socket.inet_aton(b) == b\"\\0\\0\\0\\0\"", "        return False", "torch", [ENG]),
    ("review: the link probe checks only an empty bind", E + "linkprofile.py", "    if is_wildcard(addr):", "    if not addr:", "torch", [ENG]),
    ("review: a silent listener is waited for without limit", E + "linkprofile.py", "    watch.start()", "    pass", "torch", [ENG]),
    ("review: --auto checks pairs against --slots, not --k", E + "hybrid_run.py",
     "        check_overlap(a.k if a.auto else a.slots, a.prefill_chunk, a.tp_interleave)", "        check_overlap(a.slots, a.prefill_chunk, a.tp_interleave)", "torch", [ENG]),
    ("review: a K the planner lowered is not checked again", E + "hybrid_run.py",
     "                check_overlap(auto[\"result\"].k, a.prefill_chunk, a.tp_interleave)", "                pass", "torch", [ENG]),
    ("review: a plan is made while a run is in flight", D + "planner.py", "    if busy:\n", "    if False:\n", "venv", [DB]),
    ("review: two plans at once", D + "planner.py", "    if not jobs.machines.acquire(blocking=False):       #", "    if not jobs.machines.acquire(blocking=False) and False:       #", "venv", [DB]),
    # ---- the dashboard
    ("dashboard: K outside 1 to 4 is accepted", D + "planner.py", "    if ctx not in CONTEXTS or not 1 <= k <= K_MAX:", "    if ctx not in CONTEXTS:", "venv", [DB]),
    ("dashboard: this machine is not always a host", D + "planner.py",
     "    hosts = [op[\"name\"]] + [n for n in asked if n in known and n != op[\"name\"]]", "    hosts = [n for n in asked if n in known]", "venv", [DB]),
    ("dashboard: the run does not get the link numbers of the plan", D + "planner.py", "    if links:\n        out += [\"--links\", links]", "    pass", "venv", [DB]),
    ("dashboard: a plan id may be a path", D + "planner.py", "    if not PLAN_ID.fullmatch(plan_id or \"\") or not", "    if not", "venv", [DB]),
    ("dashboard: the folder of a failed plan stays", D + "planner.py",
     "        shutil.rmtree(d, ignore_errors=True)\n        raise JobError(\"the planner did not finish", "        raise JobError(\"the planner did not finish", "venv", [DB]),
    ("dashboard: prune removes folders that are not plans", D + "planner.py", "if p.is_dir() and PLAN_ID.fullmatch(p.name))", "if p.is_dir())", "venv", [DB]),
    ("dashboard: a planned run starts from a placement file", D + "jobs.py",
     "    source = [\"--auto\"] + planner.plan_args(plan[\"request\"], plan[\"links\"]) if plan else [\"--placement\", pl[\"file\"]]",
     "    source = [\"--placement\", pl[\"file\"]]", "venv", [DB]),
    ("dashboard: the v1 flag does nothing", D + "server.py", "        self.planner = \"v1\" if placement_v1 else \"v2\"", "        self.planner = \"v2\"", "venv", [DB]),
    # ---- the fixes after the Codex review (VERIFY.md section 9)
    ("codex 1: a pipeline stage is placed by the byte model, not the engine's bytes", P + "search.py",
     "            if footprints(mb, a, b, embed, head, k, (mb.n_heads,), (h.device,))[0] + _process(mb, h.device) > room(h, margin):",
     "            if rank_footprint(mb, h.device, stage_bytes(mb, a, b, embed, head, k)) > room(h, margin):", "torch", [ENG]),
    ("codex 1: TP shares are capped by the byte model, not the engine's bytes", P + "search.py",
     "    if mb.rank_bytes is not None:\n        return _engine_heads(", "    if False:\n        return _engine_heads(", "torch", [ENG]),
    ("codex 1: no allocation is tried one by one", P + "search.py",
     "    if total is None or total > sum(free) * 1.05 or n_alloc > ENUM_MAX:", "    if True:", "venv", [PURE]),
    ("codex 1: the engine's bytes are taken at one KV slot", E + "autoplan.py",
     "check_budget=False, kv_slots=k, pair=pair and k >= 2)", "check_budget=False, kv_slots=1, pair=pair and k >= 2)", "torch", [ENG]),
    ("codex 1: the engine's bytes leave the pair work space out", E + "autoplan.py",
     "check_budget=False, kv_slots=k, pair=pair and k >= 2)", "check_budget=False, kv_slots=k)", "torch", [ENG]),
    ("codex 2: frames on one link do not wait for each other", P + "sim.py",
     "                t0 = max(t0, link_free.get((a, b), 0.0))", "                pass", "venv", [PURE]),
    ("codex 3: with extra hosts K is capped by the smaller group", P + "search.py",
     "        extra = larger(kk) if opt.allow_extra_hosts else None", "        extra = None", "venv", [PURE]),
    ("codex 4: the cut search keeps splits by decode time only", P + "search.py",
     "        return t, t, stage_ms(st, w, 2) - t         # held time", "        return t, t         # held time", "venv", [PURE]),
    ("codex 4: only the best split goes to the memory check", P + "search.py",
     "        for i, (_, st) in enumerate(scored[:TRIES]):", "        for i, (_, st) in enumerate(scored[:1]):", "venv", [PURE]),
    ("codex 5: a middle TP group has one leader only", P + "search.py",
     "            key = tuple((g[0] if i < len(lay) - 1 else None, frozenset(g)) for i, g in enumerate(lay))",
     "            key = tuple(frozenset(g) for g in lay)", "venv", [PURE]),
    ("codex 6: the token of one rank reaches the coordinator a step late", P + "sim.py",
     "    local_head = n_st == 1 and not stages[0].group", "    local_head = False", "venv", [PURE]),
    ("codex 7: a pair is held together at a pipeline stage", P + "sim.py",
     "        if not stages[i].group or mate is None:", "        if mate is None:", "venv", [PURE]),
    ("codex 8: the first logits are not sent back", P + "cost.py",
     "    logits = w.shape.first_logits_bytes if first else 0", "    logits = 0", "venv", [PURE]),
    ("codex 8: the planner's shape has no first logits", E + "autoplan.py",
     "Shape(dims.n_layers, dims.hidden, first_logits_bytes=dims.vocab * 2), const)", "Shape(dims.n_layers, dims.hidden), const)", "torch", [ENG]),
    ("codex 9: a prompt longer than prefill_max is planned", E + "autoplan.py", "        if n > prefill_max:", "        if False:", "torch", [ENG]),
    ("codex 9: a request beyond the context is planned", E + "autoplan.py", "        if n + cap > max_seq_len:", "        if False:", "torch", [ENG]),
    ("codex 9: the token file is not checked", E + "autoplan.py",
     "        check_workload(wl, [g for _, g in wl], prefill_max, max_seq_len)", "        pass", "torch", [ENG]),
    ("codex 9: K above the engine's limit is planned", E + "autoplan.py", "    if not 1 <= k <= MAX_SLOTS:", "    if not 1 <= k:", "torch", [ENG]),
    ("codex 10: token counts by hand without lengths are compared", E + "card.py",
     "    if not basis.get(\"lengths_sha256\") or not pairs or any(not n or not g for n, g in pairs):\n        return False",
     "    if not basis.get(\"lengths_sha256\") or not pairs or any(not n or not g for n, g in pairs):\n        return True", "torch", [ENG]),
    ("codex 11: a run starts while a plan is being made", D + "jobs.py",
     "    if not machines.acquire(blocking=False):\n        raise JobError(\"a plan is being made", "    if False:\n        raise JobError(\"a plan is being made", "venv", [DB]),
    ("codex 12: a cache entry without the head time is used", E + "profile.py",
     "not all(num(profile.get(f)) for f in (\"head_ms\", \"embed_ms\", \"step_ms\"))", "False", "torch", [ENG]),
    ("codex 12: a kind without its times is used", E + "profile.py",
     "or not num(k.get(\"prefill_ms\")):\n            return False", "or not num(k.get(\"prefill_ms\")):\n            return True", "torch", [ENG]),
    ("codex 12: kinds that do not cover every layer are used", E + "profile.py",
     "        return sorted(i for k in kinds for i in k[\"layers\"]) == list(range(shape[\"n_layers\"]))", "        return True", "torch", [ENG]),
    ("codex low: a failed plan leaves the placement of an earlier plan", E + "autoplan.py",
     "        (out / \"placement_auto.yaml\").unlink(missing_ok=True)", "        pass", "torch", [ENG]),
    ("codex low: contention in the compute of a host at one request", P + "search.py",
     "    c.busy_ms = busy_ms(c.stages, w, shared=k > 1)", "    c.busy_ms = busy_ms(c.stages, w)", "venv", [PURE]),
    ("codex low: the help of the command line imports the engine", E + "__main__.py",
     "    from .autoargs import add_arguments\n", "    from .autoplan import add_arguments\n", "torch", [ENG]),
    ("codex low: the dashboard checks two spellings of all addresses", D + "__main__.py",
     "    if is_wildcard(a.host):", "    if a.host in (\"0.0.0.0\", \"::\"):", "venv", [DB]),
]


def make_copy(dst: Path) -> None:
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "results", "*.gguf")
    for name in ("nocturne", "tests", "scripts"):
        shutil.copytree(REPO / name, dst / name, ignore=skip)
    (dst / "experiments/session11_measure").mkdir(parents=True)
    shutil.copy(REPO / "experiments/session11_measure/workload_w1.json", dst / "experiments/session11_measure/workload_w1.json")
    for name in INPUTS:
        (dst / "experiments/session12_planner" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / "experiments/session12_planner" / name, dst / "experiments/session12_planner" / name)
    shutil.copy(REPO / "pyproject.toml", dst / "pyproject.toml")


def run_pytest(work: Path, py: str, args):
    return subprocess.run([PYS[py], "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "-o", "faulthandler_timeout=300", *args],
                          cwd=work, capture_output=True, text=True, timeout=900)


def first_failure(out: str) -> str | None:
    for line in out.splitlines():
        if line.startswith(("FAILED ", "ERROR ")):
            return line.split(" - ")[0].split(" ", 1)[1]
    return None


def main() -> int:
    out_path, only = sys.argv[1], sys.argv[2:]
    res = []
    with tempfile.TemporaryDirectory(prefix="nocturne_mut12_") as tmp:
        work = Path(tmp)
        make_copy(work)
        todo = [x for x in MUTATIONS if not only or any(o in x[0] for o in only)]
        for py, args in sorted({(x[4], tuple(x[5])) for x in todo}):
            r = run_pytest(work, py, args)
            res.append({"baseline": [py, *args], "passed": r.returncode == 0, "first_failing_test": first_failure(r.stdout)})
            print(res[-1], flush=True)
            if r.returncode != 0:
                Path(out_path).write_text(json.dumps(res, indent=1))
                print("stopped: a selection fails without any mutation\n" + r.stdout[-1500:])
                return 2
        for name, file, old, new, py, args in todo:
            p = work / file
            src = p.read_text()
            if src.count(old) != 1:
                res.append({"mutation": name, "file": file, "result": f"NOT APPLIED: the text occurs {src.count(old)} times"})
                print(res[-1], flush=True)
                continue
            p.write_text(src.replace(old, new))
            try:
                r = run_pytest(work, py, args)
                fail = first_failure(r.stdout)
                res.append({"mutation": name, "file": file, "python": py, "caught": r.returncode != 0, "first_failing_test": fail,
                            "tail": None if fail else r.stdout[-400:]})
            except subprocess.TimeoutExpired:
                res.append({"mutation": name, "file": file, "python": py, "caught": True, "first_failing_test": "timeout after 900 s (a test hung)"})
            finally:
                p.write_text(src)
            print(res[-1], flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    muts = [r for r in res if "mutation" in r]
    missed = [r["mutation"] for r in muts if not r.get("caught")]
    print(f"{len(muts)} mutations, {len(muts) - len(missed)} caught, missed: {missed}")
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
