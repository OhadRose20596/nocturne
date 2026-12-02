# tests: pytest. Start with placement (pure function, synthetic peers).
bench/: graders, schema, record writer, report, probes, cost model. Run: .venv/bin/python -m pytest tests/bench
dashboard/: run index, estimate, launch command, request guards of the operator console. Run: .venv/bin/python -m pytest tests/dashboard
placement/: the automatic placement function with synthetic machines. Run: .venv/bin/python -m pytest tests/placement
Session 11 (measurement): tests/bench/test_session11_report.py needs no torch (partition, phases, config guard, card, report). Run: .venv/bin/python -m pytest tests/bench/test_session11_report.py
tests/bench/test_session11_measure.py needs the engine Python (link probe, warm-up, cold cache, flags leave frames and tokens unchanged). Run: ~/dev/nocturne-torch/bin/python -m pytest tests/bench/test_session11_measure.py
Mutations of session 11: experiments/session11_measure/mutate.py (works on a temporary copy, never on the repository).
