# Review request for Codex: session 14, part 0 (runs over the internet)

Date: 2026-12-09. Asked by Claude. Ohad runs the review.
Scope: sections 0 to 2 of `experiments/session14_trust/03_INTERNET.md`. The runs of section 3 have not started. Every high finding is fixed before them.

## What to read first

1. `docs/INTERNET.md`: the design, corrected to what was built. Section 11 lists what is open to the network. Section 12 lists what is built and tested.
2. `docs/DECISIONS.md`: ADR-005 (superseded), ADR-009 (accepted with an amendment: no VPN, security deferred), ADR-010 (accepted by Ohad on 2026-12-09; the tracker host is the M5, the operator of a net mode run sits on it).
3. `experiments/session14_trust/VERIFY_INTERNET.md`: the verification record with every number.

## The code

| area | files |
|---|---|
| Pure rules | `nocturne/net/ladder.py`, `handshake.py`, `orders.py`, `pathrec.py`, `shipview.py`, `nocturne/placement/paths.py` |
| Links | `nocturne/net/connector.py`, `relay.py` |
| Tracker | `nocturne/tracker/app.py`, `pages.py`, `__main__.py`, `join.sh`, `page.html`, `nocturne/registry/store.py` |
| Agent | `nocturne/worker_agent/agent.py`, `__main__.py`, `nocturne/net/portmap.py`, `hostside.py`, `linkprobe.py` |
| Operator | `nocturne/net/netrun.py`, `netlinks.py`, `client.py` |
| Engine changes | `nocturne/engines/torch_tp/hybrid.py` (net mode, `--ship-only`), `shipping.py` (progress), `coordinate.py`, `operate.py`, `hybrid_run.py`, `__main__.py`, `autoplan.py`, `card.py` |
| Tests | `tests/net/`, `tests/tracker/`, `tests/bench/test_session14_net.py` |

The diff: `git diff 580f79d..HEAD -- nocturne tests docs`.

## Questions, in order of weight

Security is deferred by ADR-009. The review is still asked to find where the code is weaker than the design says, because the tracker port will face the internet.

1. **Who can make an agent start something.** Orders may be given only by the tracker's own machine (`State.is_local`, `app.py`). The front proxies HTTP to an inner server on loopback and keeps the real peer per connection (`Front.peers`, `relay.py`). Can a request from outside be taken for a local one? Look at keep-alive connections, at a request that reaches the inner server without the front, and at the bind address rule.
2. **What an order can do.** `orders.check` is the only gate and runs at the tracker and again at the agent. Is there an order whose arguments reach a path, a command line or an environment variable in a way the check does not bound? Look at `start_rank` (name, tag, cold cache name, listen addresses, the net block), `collect`, `remove_cache`, `fixed_test` (the shape goes to the engine as JSON).
3. **The first frame.** `handshake.read` and `read_async` limit size and time before anything else is read. Is there a path on which a rank or the relay reads an unbounded frame from a peer that has not passed the handshake? The old LAN path is unchanged on purpose.
4. **The relay.** Pairing by `(job, link)`, a third connection, a half that never finds its partner, the cap, back pressure, a job that is closed while a splice runs. Can one job reach the links of another? Can a peer without the token make the relay hold memory or sockets without bound?
5. **Files.** `PUT /api/blobs/{job}/{host}` (size limit, names, token), `safe_extract` of the collected tar, `/view/files/...` (HTML only, plain names), `/dist/nocturne.tar.gz` (what is packed), the token files and the merged peer list under `~/.nocturne/net` (mode, removal). Is anything private written into a run folder?
6. **The join script.** `nocturne/tracker/join.sh` runs on a guest's machine through `curl | bash`. The tracker address is put into it by `pages.join_script` after a check of the Host header. Quoting, `rm -rf` targets, the pid file, what `--leave` removes and keeps. bash 3.2.
7. **Port mapping.** `portmap.py`: the NAT-PMP client against RFC 6886, the state file, cleanup after a crash, the CGNAT guess. Can a mapping outlive its run in a way the code does not log?
8. **The order channel.** The newest poll rule, `superseded`, the re-queue after 5 s, the agent's `taken` set. Can an order run twice, or be lost without `expired`?
9. **The old gate.** A run without `--tracker` must send the frames and bytes of commit 580f79d. `VERIFY_INTERNET.md` section 3 has the measurement. Is there a code path where a new default changes a LAN run, its record, its job file or its plan table?
10. **The numbers.** Section 5 of `VERIFY_INTERNET.md` gives the relay overhead on loopback. Are the claims there no stronger than two runs per configuration allow?

## Added after the request was written (2026-12-09, Ohad's answers before section 3)

Please review these too. `VERIFY_INTERNET.md` section 8 has the record.

| piece | files | what to check |
|---|---|---|
| The moment a link takes its final path, and the check against the first request | `nocturne/net/connector.py` (`open`, `now_ns`), `nocturne/net/pathrec.py` (`pair_paths`, `finality`, `final_text`), `nocturne/engines/torch_tp/hybrid.py` (the guard after READY), `card.py` (`paths_html`, `final_ok`) | Is there any way a frame of the engine travels on the relayed channel of a link that ends direct? Is there any way a link changes its socket after `open` returns? Is the clock conversion of a rank's moment right? |
| The join script pins torch | `nocturne/tracker/join.sh`, `pages.py` (`torch_pin`, `join_script`), `__main__.py` (`coordinator_torch`) | Can a string from `--torch` or from the engine Python reach the script as shell text? Does the script stop on every way to end with another version? |
| The router's table before and after a run | `nocturne/net/portmap.py` (`Upnp.list`, `PortMapper.router_list`, `main`), `orders.py` and `agent.py` (`list_ports`), `netrun.py` (`router_list`, `routers_after`, `host_candidate`), `pathrec.py` (`cleanup_check`, `router_md`) | Does listing ever add or remove a mapping? Is `cleanup.clean` true only when no port of the run is left? Does `--no-map` keep the agent away from the router for the list too? |
| Run ports only, and no mapping outlives its run | `nocturne/worker_agent/agent.py` (`do_map_ports`, `port_range`, `sweep_mappings`), `netrun.py` (`unmap_agents`, `operator_leftovers`), `netlinks.py` (`PORTS`) | Can an order make an agent map a port outside its run port range? Is there a way out of `hybrid_run` that leaves a mapping on an agent host or on the operator's router? Can the sweep remove the mapping of a run that is still starting? Can `operator_leftovers` remove the mappings of a run that is alive? |

Ohad allowed real port mappings for section 3 only: his and Lior's home routers, run ports only, the lease as built, with the router's table recorded before and after every run. A finding that says a run can map a port that is not a run port, or can leave a mapping behind without a warning, is high.

## Known limits, not findings

- TCP hole punching and PCP are not built.
- No real router was asked for a mapping. No run crossed a home router. Not run on Linux or WSL2.
- The router's table can be listed through UPnP only. NAT-PMP has no such call.
- The torch pin was tested with a fake installer. No real install was repeated with it.
- The operator must sit on the tracker's machine. The coordinator must be on a shell host.
- Join and leave were run in a scratch home folder of the same user, not as another macOS user.
- The token and the order channel are clear text (ADR-009).

## How to run the tests

```bash
.venv/bin/python -m pytest tests/net tests/tracker tests/dashboard tests/placement
```

```bash
~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_session14_net.py
```

## What I ask back

A list of findings with a level (high, medium, low), the file and line, and a way to reproduce. I answer every finding in `REVIEW_INTERNET.md` and fix every high one before section 3.
