# tests: pytest. Start with placement (pure function, synthetic peers).
bench/: graders, schema, record writer, report, probes, cost model. Run: .venv/bin/python -m pytest tests/bench
dashboard/: run index, estimate, launch command, request guards of the operator console. Run: .venv/bin/python -m pytest tests/dashboard
placement/: the automatic placement function with synthetic machines. Run: .venv/bin/python -m pytest tests/placement
Session 11 (measurement): tests/bench/test_session11_report.py needs no torch (partition, phases, config guard, card, report). Run: .venv/bin/python -m pytest tests/bench/test_session11_report.py
tests/bench/test_session11_measure.py needs the engine Python (link probe, warm-up, cold cache, flags leave frames and tokens unchanged). Run: ~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_session11_measure.py
Mutations of session 11: experiments/session11_measure/mutate.py (works on a temporary copy, never on the repository).
Session 12 (the partition planner): tests/placement/test_planner.py is pure (cost model, simulation, search, the n_min rule, the table). Run under either Python.
tests/bench/test_session12_planner.py needs the engine Python (model bytes against the engine planner, every candidate through plan.plan, profile and cache, link probe, plan --auto on files, the run card). Run: ~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_session12_planner.py
Mutations of session 12: experiments/session12_planner/mutate.py (works on a temporary copy, never on the repository).
Session 14 part 0 (runs over the internet, docs/INTERNET.md): tests/net is pure and loopback only (ladder with fake hosts, handshake, relay splice and counters, connector on every step, port mapping against a fake NAT-PMP router and a fake UPnP client, the paths of a plan and of a record). tests/tracker runs the whole tracker on a loopback port (announce, gone hosts, who may give orders, the order channel, jobs, blobs, the registry API, the page, the join script, the agent with a stub engine, reconnect, --leave on a scratch HOME). Run: .venv/bin/python -m pytest tests/net tests/tracker
tests/bench/test_session14_net.py needs the engine Python (a net mode run equals a LAN run in tokens and link counters on every ladder step, a wrong token gets no link, --ship-only, a cut shipment, the paths in the plan). Run: ~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_session14_net.py
No test asks a real router for a port mapping.
