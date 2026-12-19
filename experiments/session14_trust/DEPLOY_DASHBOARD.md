# Deploy of part 7: the order for the day of the merge

Written 2026-12-19 by Claude Code, in the worktree `~/nocturne_dash`, branch `dashboard-tracker`.
Nothing here was done. Nothing was merged into `main`, nothing was pushed, no host was touched.
No Hebrew in any path or command. Private values are not in this file: `TRACKER`, `TRACKER_LAN` and the home address stay in `~/.nocturne/away.env` on the M5.

The record of the part is `VERIFY_DASHBOARD.md`. The review and its answers are in `REVIEW_DASHBOARD.md`.

## 1. What the merge changes on the hosts

**The engine hash changes. The networking hash and the compute hash do not.**

| hash | hosts today (read from the tracker, 2026-12-19 15:40) | the branch (no hashed file changed after `0077d4f`) |
|---|---|---|
| engine | `1ef69edc03ea` on `air`, `lior`, `lior2` | `7e28cb8292a6` |
| networking | `80afab2f2052` | `80afab2f2052` |
| compute | `dad1580611c2` | `dad1580611c2` |

- A rank of the old engine code is refused by a run of the new code. So every host needs the new code before its next run.
- The compute hash is the same, so every profile in the registry stays fresh. No benchmark is needed because of the merge.
- The networking hash is the same, so an agent of the old code still talks to the new tracker. It only cannot run.
- If part 6 changes an engine file on `main` before it stops, the engine hash after the merge is another value. The check of section 9 compares the hosts with the checkout, not with a number.

### The seven `[hash]` commits

Every commit of the branch that touches a hashed file starts with `[hash]` (checked by a script over `a826bf0..HEAD`: 12 file changes, all inside these seven).

| commit | files | what changes |
|---|---|---|
| `38562bf` | `regplan.py`, `autoplan.py` | The home of a host is where the tracker saw it, not a guess that the operator sits on the tracker's machine. The light probe waits for a slow host up to the limit of `registry/checks.py` and keeps the answer |
| `8a75e41` | `autoplan.py`, `hybrid_run.py` | The planner and a run open the registry by the mirror rule: the copy of the tracker's registry when there is a tracker. A run writes its observation to the copy |
| `d5fe1ca` | `linkprofile.py` | The link probe of `--fresh` listens on run port 50078, not 50068 |
| `7a58507` | `regplan.py` | `regplan.homes` calls the pure rule of `placement/paths.py`. No change of behavior |
| `350b86e` | `palette.py`, `palette_check.py` | The color of the range selection of the lanes, and its check |
| `fca44f1` | `regplan.py`, `autoplan.py` | Review H6: a profile measured for a plan is held to the self contradiction rule before it prices anything. One more measurement without the cache, then the plan ends with the reason |
| `0077d4f` | `regplan.py`, `autoplan.py` | Review M5: after an order of a plan made an agent write the tracker's registry, the copy reads the tracker at once |

### What else arrives with the merge (outside the hashes)

- The tracker: the guest view (`pushed.py`, the live line and the run pages), the registry generation and paged history that the copy reads, the fix of row 19 (a report is not matched to a peer by host name when the address belongs to another peer).
- The dashboard: tracker mode, the copy of the registry, the explorer site, `--publish`.
- `.gitignore`: `record.json` and `job.json` under `experiments/dashboard/runs/` are ignored.

## 2. Three things to settle before the day

1. **`--publish` is a flag of the dashboard on the M5, not of the tracker.** The tracker on the Air gets no new flag. Its new options `--pages-dir` and `--pages-cap-gib` have defaults that fit (`~/.nocturne/tracker/pages`, 1 GiB). What guests see is chosen when the dashboard starts: `--publish off`, `live` or `pages`.
2. **Amendment 1 to ADR-011 is proposed and not decided** (`docs/DECISIONS.md`). The code default is `--publish pages`. Codex recommends `live` as the default. Until Ohad decides, the lines below start the dashboard with `--publish live`: the line of the run in flight goes to the tracker, no page is stored there. If the decision is `live`, the default in `nocturne/dashboard/__main__.py` and the texts change in one commit that touches no hashed file.
3. **A plan or a run with `lior` may ask Lior's router for a run port** (the full ladder, ports 50070 to 50078). Ohad's yes of 2026-12-19 covered the runs of that day. The checks of section 9 with `lior` need a new yes for the day of the merge.

## 3. Until the merge: one warning for the main checkout

The rule that keeps public addresses out of git is on the branch. `main` does not have it yet.
The main checkout holds `experiments/dashboard/` untracked: 156 files, and 7 of them (`record.json`) hold a public address (read on 2026-12-19, names only).
Until the merge, do not run `git add experiments/` or `git add -A` in the main checkout. After the merge git ignores those records, and `tests/dashboard/test_private_records.py` fails when a tracked file under `experiments/dashboard` holds a public address.

## 4. The M5, before the merge: `main` in the branch, both suites

**Done on 2026-12-19 after part 6 stopped.** The branch holds `main` up to `0ea1073` (merge `a96816f`, no conflict; `main` had added files under `experiments/` only). Both suites ran on it: section 12.

If `main` gets another commit before the merge, repeat. No run in flight:

```bash
pgrep -fl hybrid_run
```

It must print nothing. Then:

```bash
cd ~/nocturne_dash && git merge main
```

```bash
cd ~/nocturne_dash && ~/nocturne_repo/.venv/bin/python -m pytest -q -p no:cacheprovider tests
```

```bash
cd ~/nocturne_dash && ~/dev/nocturne-torch/bin/python -m pytest -q -p no:cacheprovider tests/bench tests/placement tests/net
```

Expected: one failure in each, the same one, older than part 7 (`test_every_recorded_run_of_session_11_...` wants 100 recorded runs of session 11 and a clean checkout holds 99). Any other failure stops the day.

## 5. The M5: the merge

The branch already holds `main`, so the merge is a fast forward: `main` becomes the commit the suites ran on.
On 2026-12-19 no file that the main checkout holds modified or untracked is changed or added by the branch (checked, read only).

```bash
cd ~/nocturne_repo && git merge --ff-only dashboard-tracker
```

If git refuses because `main` moved, repeat section 4. Then read the hashes of the checkout:

```bash
cd ~/nocturne_repo && .venv/bin/python -c "from nocturne.net import code_hashes; from nocturne.registry import compute_hash; print({k: v[:12] for k, v in code_hashes().items()}, compute_hash()[:12])"
```

To go back before anything was pushed: `git reset --keep ORIG_HEAD` in the main checkout. It keeps local changes and refuses when it cannot.

The M5 holds two copies of the tracker's registry from the work on the branch (`~/.nocturne/registry_of_tracker_*.sqlite`). Leave them. The new tracker announces a generation, the copy sees that it has none, and reads the whole registry again at the next plan.

## 6. The Air: new code, then restart the tracker (Ohad at home, both machines on the home LAN)

The tracker and the agent of the Air run from `~/.nocturne/src`, a copy of the code, not from a git checkout. So a `git pull` on the Air changes nothing for them.
The copy is what a tracker serves to a guest (every `.py` of the package and `placement/fit.json`), plus two files a tracker needs and does not serve: `join.sh` and `page.html`.

**Do not paste the join line on the Air against its own tracker.** The join removes `~/.nocturne/src/nocturne` and then fetches the code from the tracker, which serves that same folder: the archive comes back empty (checked on a scratch copy: 0 files). The restart below is the Air's join: it starts the agent with the new code, and the agent announces the new hashes.

Restarting the tracker drops what it holds in memory: the live lines and the open jobs. The registry file, the operator key and the worker keys stay. The agents of `lior` and `lior2` find the tracker again by themselves. Do it with no run in flight.

**6.1 On the Air, in Terminal (not over ssh):**

```bash
bash ~/.nocturne/bin/tracker_host.sh stop
```

**6.2 On the M5, in the main checkout.** The ssh target of the Air is read from `~/.nocturne/peers.yaml`:

```bash
cd ~/nocturne_repo && AIR_SSH=$(.venv/bin/python -c "import yaml, os; print(yaml.safe_load(open(os.path.expanduser('~/.nocturne/peers.yaml')))['peers']['air']['ssh'])")
```

The archive a tracker of this checkout would serve:

```bash
.venv/bin/python -c "from nocturne.tracker import pages; import sys; sys.stdout.buffer.write(pages.dist())" > /tmp/nocturne_dist.tar.gz
```

The old code moves aside (the way back), the new code takes its place:

```bash
ssh "$AIR_SSH" 'mv ~/.nocturne/src/nocturne ~/.nocturne/src_before_part7 && tar -xzf - -C ~/.nocturne/src' < /tmp/nocturne_dist.tar.gz
```

```bash
scp nocturne/tracker/join.sh nocturne/tracker/page.html "$AIR_SSH":.nocturne/src/nocturne/tracker/
```

```bash
scp scripts/18_tracker_host.sh "$AIR_SSH":.nocturne/bin/tracker_host.sh
```

These lines only write files. No process is started over ssh, so the macOS local network limit of `docs/INTERNET.md` section 13 does not apply.
The new tracker code imports nothing beyond the standard library and what the Air's environment already holds, so nothing is installed.

**6.3 On the Air, in Terminal (not over ssh):**

```bash
bash ~/.nocturne/bin/tracker_host.sh start --name air
```

```bash
bash ~/.nocturne/bin/tracker_host.sh status
```

It must say that the tracker and the agent run and that the tracker answers on `127.0.0.1:50080`. If macOS asks about incoming connections or the local network: Allow.
Whoever reaches the tracker's port reaches the tracker. There is no sign in. Security is deferred by ADR-009.

**6.4 On the M5:** the Air must read `same`:

```bash
cd ~/nocturne_repo && source ~/.nocturne/away.env && T="$TRACKER_LAN" .venv/bin/python - <<'EOF'
import json, os, urllib.request
from nocturne.net import code_hashes
from nocturne.registry import compute_hash
mine = dict(code_hashes(), compute=compute_hash())
print("this checkout", {k: v[:12] for k, v in sorted(mine.items())})
rows = json.load(urllib.request.urlopen("http://%s/api/hosts" % os.environ["T"], timeout=8))["hosts"]
for h in rows:
    code = (h.get("inventory") or {}).get("code") or {}
    off = sorted(k for k in mine if code.get(k) != mine[k])
    print(h["host"], h["state"], "same" if not off else "differs: " + ", ".join(off))
EOF
```

On 2026-12-19, before any deploy, this printed `differs: engine` for `air`, `lior` and `lior2`, as it should.

**The way back on the Air:** `stop` in Terminal, then on the Air `rm -rf ~/.nocturne/src/nocturne && mv ~/.nocturne/src_before_part7 ~/.nocturne/src/nocturne`, then `start --name air` in Terminal. When the day is over and the checks passed, `~/.nocturne/src_before_part7` can be deleted.

**What of this was run.** The archive, the two files and the script were unpacked into a scratch folder on the M5, and a tracker was started from that folder on loopback (port 50591): `healthz` ok, the page, `/join`, the archive (136 files) and the registry state with its generation were served, and the hashes of the folder equal the branch's. The `ssh` and `scp` lines themselves were not run.

## 7. `lior` and `lior2`: the one line join

On each machine, in its WSL terminal, by whoever is at that home. `TRACKER` is the public address and port of the tracker, typed by hand (the value of `$TRACKER` in `~/.nocturne/away.env` on the M5). No run in flight on that machine.

```bash
curl -fsSL http://TRACKER/join | bash -s -- --name lior
```

```bash
curl -fsSL http://TRACKER/join | bash -s -- --name lior2
```

Lior pastes the line on each machine; the value of `TRACKER` reaches him by a private message, not through the repo.
The join stops the old agent, fetches the new code from the Air's tracker and starts the agent again. The worker key stays, so the name is given back to the same machine. The weights in `~/.nocturne/cache` stay.
The GPU of `lior2` failed inside WSL on 2026-12-19 (`docs/CURRENT_CONTEXT.md`, point 6 of the afternoon). Its agent can join and announce the new hashes all the same; a rank on it is another matter and is in none of the checks.
Then the block of 6.4 on the M5 (with `T="$TRACKER"` when the M5 is not at home): `lior` and `lior2` must read `same`.

## 8. gtx: the pull

gtx is an ssh host with a git checkout. A plain `git pull` there reads GitHub, so it works only after the push of section 10.
To keep the push last, as asked, the new commits travel in a bundle over ssh. Only when the M5 reaches gtx (`ssh gtx true`).

```bash
cd ~/nocturne_repo && GTX_REPO=$(ssh gtx '~/dev/nocturne-torch/bin/python -c "import nocturne, pathlib; print(pathlib.Path(nocturne.__file__).resolve().parents[1])"') && echo "$GTX_REPO"
```

If that prints nothing, give the folder of the checkout on gtx by hand: `GTX_REPO=...`.

```bash
GTX_HEAD=$(ssh gtx "cd $GTX_REPO && git rev-parse HEAD") && git bundle create /tmp/nocturne_main.bundle $GTX_HEAD..main
```

```bash
scp /tmp/nocturne_main.bundle gtx:/tmp/nocturne_main.bundle
```

```bash
ssh gtx "cd $GTX_REPO && git pull --ff-only /tmp/nocturne_main.bundle main"
```

```bash
ssh gtx "cd $GTX_REPO && ~/dev/nocturne-torch/bin/python -c \"from nocturne.net import code_hashes; from nocturne.registry import compute_hash; print({k: v[:12] for k, v in code_hashes().items()}, compute_hash()[:12])\""
```

The three values must equal the M5's of section 5.

- The bundle steps were run on a scratch clone on the M5 (from `a826bf0` to `fb8f846`, 20 MB). Not on gtx.
- `--ff-only` refuses when the checkout on gtx has commits of its own. Then stop and look.
- If gtx cannot be reached that day, it waits: after the push, `ssh gtx "cd $GTX_REPO && git pull"` gives the same commit. gtx is in none of the checks of section 9 except the hashes.
- gtx still needs a new benchmark: six of its profile rows contradict themselves and are not read. That is not part of this day.

## 9. The checks

**9.1 Equal hashes on all hosts.** The block of 6.4: `air`, `lior`, `lior2` read `same`. The last line of section 8 for gtx. The Workers page of 9.2 shows the same thing in the row "Code" of every card.

**9.2 The dashboard in tracker mode, on the M5.** At home the tracker is reached at its LAN address:

```bash
cd ~/nocturne_repo && source ~/.nocturne/away.env && .venv/bin/python -m nocturne.dashboard --tracker "$TRACKER_LAN" --publish live
```

Open `http://127.0.0.1:8095/`. The dashboard listens on loopback only. The top of Workers must not say "read only": the operator key for both addresses of the tracker is in `~/.nocturne/operator_keys.json` (checked 2026-12-19, yes or no only).

**9.3 Plan with m5, air, lior gives a layout.** New run, choose `m5`, `air`, `lior`, model `qwen2.5-7b-bf16`, press Plan.
- Expected: a layout, the plan card names the registry it read (the copy of the tracker's), and no host is left out for a slow probe answer.
- The plan may order link probes of pairs with no fresh record. With `lior` that can ask Lior's router for a run port (section 2, point 3).
- If the plan ends with a reason, the reason is the result. Write it down, do not go around it.

**9.4 One 1.5B run from the page shows live on the tracker page.** New run, `m5` and `air`, model `qwen2.5-1.5b-bf16`, Plan, Start run.
- While it runs, open the tracker's page (`http://TRACKER_LAN/` at home, or the public address from a phone on cellular). It must show the run in flight: its phase, its progress, and how long ago the line was sent.
- For 1.5B the planner may put every layer on one host. The run still shows live: the dashboard sends the line of every run in flight on the M5.
- With `--publish live` no page of the run is stored on the tracker when it ends. That is expected until the amendment is decided.
- The run is a function check, not a result row. If it is kept, it goes to `experiments/RESULTS.md` as every measurement does.

**9.5 Both suites once more on `main`,** the two lines of section 4 with `cd ~/nocturne_repo` (the repository Python there is `.venv/bin/python`).

## 10. The push

Only after the checks. From Terminal, by Ohad (a push from the assistant hangs on the keychain):

```bash
cd ~/nocturne_repo && git push origin main
```

After it, the branch and the worktree can go, by Ohad's word: `git worktree remove ~/nocturne_dash`, `git branch -d dashboard-tracker`.

## 11. The review: what was held, what is fixed, what stays open

Codex reviewed the branch at `1c0ccf7` and recommended to hold the merge and the guest deployment: 8 high, 9 medium, 2 low findings.
All 19 are answered in `REVIEW_DASHBOARD.md`, each with a commit and a test. The fixes were not reviewed again by Codex. A second review of `1c0ccf7..HEAD` before the day is Ohad's choice.

Open after the fixes, in short (the full list is in the review file under "Stays open"):

- M4: a run is known by its session and run id only. A text drawn inside an image is not found by the text check. No list of approved fields per page was built. The default of `--publish` waits for the amendment.
- M6: on the tracker's own machine the page reads the tracker's file, on purpose.
- M7: Start run refuses a plan whose hosts moved networks. It does not probe again by itself.
- M1: a run whose line is on the tracker and whose pages are still on the way can be removed for another run.
- Q6: the address lists of the two sides are not aligned. Q7: a command line run fails at peer discovery when the tracker is off. Q8: the threshold and the badge. Q5: the JSON field names were kept.
- The tracker's own page shows the address it saw each host at ("Seen from"). Older than part 7, left as it is.
- The rate of the planner is 4 to 39 percent too high (row 6 of D1b). Left for after part 6.

### The fix list, not part of this day

- **A rank that dies before it dials leaves the coordinator waiting 600 s** (part 6, `VERIFY.md` section 30: the rank of `lior2` died at start and the coordinator waited the full link timeout). The agent knows that the rank process ended and could say so. The fix touches engine and agent files, so it changes the engine hash and the networking hash and every host joins again. Not now, by Ohad's word of 2026-12-19.
- From part 5, still open: the engine Python of an operator host needs `miniupnpc` and a run should say when it can ask by NAT-PMP only; the control link takes `reverse` where the data link takes `mapped`.
- From part 6, still open: the M5's TP compute without a warmer is not steady between runs; the tracker has no order that reads a GPU clock.
- Fixed on this branch, from the list of part 5: the planner's home rule and the light probe limit (`38562bf`).

## 12. The suites on the branch that is merged

Both at low priority, on `a96816f` (the branch with `main` up to `0ea1073`), 2026-12-19. The commits after it change Markdown only.

| suite | when | result |
|---|---|---|
| the repository suite (`.venv` Python, `pytest tests`) | 15:53 to 15:56 | 683 passed, 20 skipped, 1 failed |
| the engine suite (the engine Python, `pytest tests/bench tests/placement tests/net`) | 15:56 to 16:03 | 950 passed, 12 skipped, 1 failed |

The one failure is the same in both and is older than part 7 (`test_every_recorded_run_of_session_11_...`).
