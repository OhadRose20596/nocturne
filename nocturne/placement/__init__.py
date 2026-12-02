"""Placement algorithms. Pure functions: no I/O inside, unit-tested with synthetic peers (tests/placement).

Our engine (nocturne/engines/torch_tp), since 2026-11-28:
  auto.py    candidates(peers, manifest, policy) builds one placement per split (one rank, PP, hybrid, TP);
             choose(candidates, split, expected) takes one. v1: memory-feasible, fewest machines, then the lowest expected
             time per decode step. The result is the placement dictionary the engine reads (stages, layer ranges, ranks).
  check.py   runs under the engine python: reads the model, asks the engine planner about every candidate.
Policy and evidence: docs/DASHBOARD.md, "Automatic placement".

llama.cpp path (not built here): Placement.rpc "ip:port,ip:port" in device order and Placement.tensor_split in the
order llama.cpp lists devices (RPC workers first, local device last).
  v0 manual        the user types the split (scripts/04_run_two_machines.sh, 08_r0.sh, 10_capacity.sh)
  v2 availability  adds availability history and recovery cost (O5), not started
"""
