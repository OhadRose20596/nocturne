# Review request for Codex: session 14, part 7 (the dashboard in the layout of ADR-011)

Date: 2026-12-19. Asked by Claude. Ohad runs the review.
Scope: `experiments/session14_trust/07_DASHBOARD.md`, sections D1 to D4. The work is on the branch `dashboard-tracker` in the worktree `~/nocturne_dash`, base `a826bf0`. It is not merged and nothing of it is deployed.

## What to read first

1. `experiments/session14_trust/VERIFY_DASHBOARD.md`: the table of what was broken (D0), what changed for each row (D5), what was not checked, the `[hash]` commits.
2. `docs/DASHBOARD.md` sections 13 to 16: tracker mode, two runs on one time axis, the explorer site, the guest view.
3. `docs/INTERNET.md` section 14 and amendment 1 to ADR-011 in `docs/DECISIONS.md` (proposed, not accepted): what the guest view widens.
4. `docs/PLANNER.md` sections 13.10 and 13.11: the planner faults and the copy of the tracker's registry.

## The code

| area | files |
|---|---|
| The planner faults | `nocturne/engines/torch_tp/regplan.py`, `autoplan.py`, `linkprofile.py`, `hybrid_run.py` (hashed), `nocturne/registry/checks.py`, `freshness.py`, `store.py`, `nocturne/placement/paths.py` |
| The copy of the tracker's registry | `nocturne/registry/mirror.py`, `nocturne/registry/__main__.py` |
| Tracker mode of the page | `nocturne/dashboard/trackerview.py`, `server.py`, `planner.py`, `regview.py`, `peers.py`, `jobs.py`, `runs.py`, `static/app.js`, `static/app.css` |
| The lanes | `nocturne/engines/torch_tp/lanes.js`, `palette.py`, `palette_check.py` (hashed), `tests/bench/lanes_harness.js` |
| The explorer site | `nocturne/dashboard/site.py`, `site_page.html`, `site_presets.json` |
| The guest view | `nocturne/tracker/pushed.py`, `pages.py`, `app.py`, `__main__.py`, `page.html`, `nocturne/dashboard/push.py` |
| Tests | `tests/dashboard/test_tracker_mode.py`, `test_site.py`, `test_push.py`, `tests/tracker/test_mirror.py`, `test_pushed.py`, `tests/bench/test_session14_registry.py`, `test_session14_pages.py` |

The diff: `git diff a826bf0..dashboard-tracker -- nocturne tests docs`.

## Questions, in order of weight

Security is deferred by ADR-009. The review is still asked to find where the code is weaker than the documents say.

1. **The guest view on the tracker** (`pushed.py`, `pages.py`). Four new requests store text that anyone can then read. Can a request without the operator key reach any of them? Can a name (`session`, `run_id`, the page name) lead a write or a read outside `--pages-dir`? Look at `_name`, `_run_dir`, `page`, the symlink checks, and the order of the size check and the write. Can the cap be passed, or can a push remove the run it is writing? Does a field outside the fixed lists reach the page?
2. **A pushed page in a guest's browser.** A run page is served with `sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:`. Whoever holds the operator key can push any HTML. Is there something such a page can still do to a guest or to the tracker that the header does not stop? The same header now covers the pages the tracker serves from its own run folders.
3. **What leaves the operator's machine** (`push.py`). The live line is built from fixed fields of `jobs.live`. A page is masked by three regular expressions before it is sent (`public_page`): IPv4 with an optional port, IPv6 and hardware addresses, and a home folder name. A host name with a domain is not masked. Is there another private value a run card or a timeline can hold? Check `card.py` and `timeline.page_data` for what they print of a record.
4. **The check of the explorer site** (`site.py`, `leaks`, `addresses`, `run_texts`). The build must fail when an address, a home path, a prompt or an output text would be written. Which text of a run is not in `run_texts`? A prompt shorter than 16 characters is matched only as a whole value: is that too weak? Can a text pass because the run data holds it in another escaping? The site is checked as text; the page template and `lanes.js` are checked for addresses only.
5. **The numbers of the site index** (`site.numbers`, `device_compute_s`). Compute summed over the devices counts two ranks of one GPU once. This rule was read off one hand made number (44.38 s for TP2 on one M5). Is it the right meaning of "work" for the page text that uses it, and is it said clearly enough beside `compute_sum_s` of `timeline.critical_compute`, which is the sum over the ranks?
6. **The home rule** (`placement/paths.homes`, `regplan.homes`, `operator_who`, `lan_ok`). Two hosts share a home when the tracker saw them at one public address. Two homes behind one carrier NAT address would be taken for one home, and the LAN step would be tried and fail down the ladder. Is there a case where the rule allows a LAN path that then is used without a measurement?
7. **The copy of the registry** (`mirror.py`). A read pulls first. What does a plan read when the tracker is down, when a pull is cut at 500 rows, when the tracker's registry was reset after the copy was made? A row that was sent up comes back and is stored a second time: can that change what `latest` gives? The copy holds addresses; its file name holds a hash of the tracker's address.
8. **A profile that contradicts itself** (`freshness.contradictions`). The thresholds (15 percent and 5 ms against the slope, one half against `alone_ms`) were set on 36 rows of one registry. Do they refuse a sane profile of a slow host, or of a cpu host whose layers are not linear?
9. **Tracker mode of the page** (`trackerview.py`, `server.py`, `app.js`). The page must never show the address the tracker saw a host at. Is there a route or a field of `/api/peers`, `/api/tracker`, `/api/models` or a run page that carries one? Is there a path where a read only page still sends an order?
10. **The lanes** (`lanes.js`). Pointer capture, a drag that ends outside the canvas, a wheel event on a page that must still scroll, two panels that tell each other their view (`opt.onView`, `setView`): can they loop? Does a view of a run from before session 14 still draw as before?
11. **The engine hash.** Five commits carry `[hash]`. Is there a change of a hashed file in a commit without the mark? Does any of them change what a rank does in a run, or only the planner and the pages?

## What was not done, so that the review does not look for it

- No button that starts something on a real host was pressed. Tracker mode was checked against a tracker on loopback with stand-in agents, and read only against the tracker on the Air.
- The page script has no test that drives a browser. Its tests read the source for the calls and the texts.
- The guest view was never run against the tracker on the Air.
- The rate of the planner (4 to 39 percent too high) is left for after part 6.
