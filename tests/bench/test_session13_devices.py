"""Session 13: a worker without a discrete GPU. The device helper for the four device kinds (a stand-in torch for the
ones this machine lacks), the shared RAM budget, the compute dtype and residency of a rank in the planner, the loader
and the runtime, the host probe's parsers, the validity of a run, and the planner's choice of a compute mode."""
import importlib.util
import threading
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors.torch")

from nocturne.engines.torch_tp import devices, hostprobe  # noqa: E402
from nocturne.engines.torch_tp.config import load_config  # noqa: E402
from nocturne.engines.torch_tp.loader import LoadSpec, load_slices  # noqa: E402
from nocturne.engines.torch_tp.model import Comm, Qwen2TP  # noqa: E402
from nocturne.engines.torch_tp.plan import (PROCESS_OVERHEAD, Dims, PlanError, QuantInfo, RankIn, RankSpec, StageIn, format_plan,  # noqa: E402
                                            host_totals, placement_from_dict, plan)
from nocturne.placement import budget  # noqa: E402

from . import gguf_tiny  # noqa: E402
from .test_hybrid import P, Q15B, free_ports, mesh, st  # noqa: E402
from .test_torch_tp import write_tiny_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
Q8 = QuantInfo(*[("Q8_0",) * 28] * 7, "Q8_0", "Q8_0")
Q15B_Q8 = Dims(**{**Q15B.__dict__, "quant": Q8})
OLD_SPEC_KEYS = {"name", "gid", "stage", "stage_name", "group_rank", "group_size", "host", "device", "port", "layers", "q0", "q1", "kv0", "kv1",
                 "m0", "m1", "embed_rows", "head_rows", "final_norm", "budget", "planned"}


def fake_torch(calls):
    ns = types.SimpleNamespace
    return ns(mps=ns(synchronize=lambda: calls.append(("mps", None)), current_allocated_memory=lambda: 11, driver_allocated_memory=lambda: 22),
              cuda=ns(synchronize=lambda d=None: calls.append(("cuda", d)), memory_allocated=lambda d: {"cuda:0": 33, "cuda:1": 34}[d],
                      memory_reserved=lambda d: {"cuda:0": 44, "cuda:1": 45}[d]),
              xpu=ns(synchronize=lambda d=None: calls.append(("xpu", d)), memory_allocated=lambda d=None: 55, memory_reserved=lambda d=None: 66))


@pytest.fixture(autouse=True)
def torch_threads_as_before():
    """A rank with `threads` sets the thread count of this process: put it back, so later tests run as they would alone."""
    before = torch.get_num_threads()
    yield
    torch.set_num_threads(before)


@pytest.fixture
def frame_dtypes(monkeypatch):
    """The dtype label of every tensor frame any rank of this process sends: [(kind name, dtype)]."""
    from nocturne.engines.torch_tp import transport
    seen = []
    real = transport.Link.send

    def send(self, kind, payload=b"", dtype=None, *a, **kw):
        if kind in (transport.KIND_HIDDEN, transport.KIND_HEAD, transport.KIND_ALLREDUCE) and dtype is not None:
            seen.append((transport.KIND_NAMES.get(kind, kind), dtype))
        return real(self, kind, payload, dtype, *a, **kw)
    monkeypatch.setattr(transport.Link, "send", send)
    return seen


# ---- the device helper ---------------------------------------------------------------------------------------------------
def test_kind_of_the_four_devices_and_an_unknown_one():
    assert [devices.kind(d) for d in ("mps", "cuda", "cuda:1", "xpu", "xpu:0", "cpu")] == ["mps", "cuda", "cuda", "xpu", "xpu", "cpu"]
    assert devices.KINDS == ("mps", "cuda", "xpu", "cpu")
    with pytest.raises(ValueError, match="vulkan"):
        devices.kind("vulkan")
    assert [devices.shared_ram(d) for d in ("mps", "cuda:0", "xpu", "cpu")] == [False, False, True, True]
    assert devices.BACKEND_DEVICE == {"metal": "mps", "mps": "mps", "cuda": "cuda", "xpu": "xpu", "cpu": "cpu"}


def test_synchronize_waits_on_the_rank_own_device_and_cpu_touches_nothing():
    calls = []
    t = fake_torch(calls)
    for d in ("mps", "cuda", "cuda:1", "xpu", "xpu:0"):
        devices.synchronize(d, t)
    assert calls == [("mps", None), ("cuda", "cuda"), ("cuda", "cuda:1"), ("xpu", "xpu"), ("xpu", "xpu:0")]
    devices.synchronize("cpu", object())            # a stand-in without any attribute: cpu asks torch for nothing
    assert len(calls) == 5


def test_memory_keeps_the_keys_of_mps_and_cuda_and_gives_real_numbers_for_cpu_and_xpu():
    t = fake_torch([])
    assert devices.memory("mps", t) == {"current_allocated_bytes": 11, "driver_allocated_bytes": 22}
    assert devices.memory("cuda:0", t) == {"current_allocated_bytes": 33, "driver_allocated_bytes": 44}
    assert devices.memory("cuda:1", t) == {"current_allocated_bytes": 34, "driver_allocated_bytes": 45}      # the rank's own card
    assert devices.memory("xpu", t) == {"current_allocated_bytes": 55, "driver_allocated_bytes": 66, "memory_source": "torch.xpu allocator"}
    cpu = devices.memory("cpu", object(), rss=lambda: 777)
    assert cpu == {"current_allocated_bytes": 777, "driver_allocated_bytes": None, "memory_source": "process RSS (psutil)"}
    real = devices.memory("cpu")
    assert real["current_allocated_bytes"] is None or real["current_allocated_bytes"] > 50 << 20      # this process, torch imported


def test_the_engine_uses_the_helper_for_sync_and_memory(monkeypatch):
    from nocturne.engines.torch_tp import engine, hybrid
    seen = []
    monkeypatch.setattr(devices, "synchronize", lambda d, t=None: seen.append(d))
    hybrid.sync("cpu")
    hybrid.sync("xpu:0")
    assert seen == ["cpu", "xpu:0"]
    monkeypatch.setattr(devices, "memory", lambda d, t=None: {"current_allocated_bytes": 5, "driver_allocated_bytes": None})
    assert engine.mem_metrics("cpu")["current_allocated_bytes"] == 5
    assert hybrid.ASYNC_COPY["xpu"] == "inline" and hybrid.xpu_metrics("cpu") == {} and hybrid.cuda_metrics("cpu") == {}


def test_place_gives_a_cpu_rank_its_own_copy_of_a_memory_mapped_tensor(tmp_path):
    import numpy as np
    np.arange(12, dtype=np.float32).tofile(tmp_path / "w.bin")
    mm = np.memmap(tmp_path / "w.bin", dtype=np.float32, mode="r")
    t = torch.from_numpy(mm)
    assert devices.place(t, "cpu") is t                         # not borrowed: as .to(device), no copy
    own = devices.place(t, "cpu", borrowed=True)
    assert own is not t and own.data_ptr() != t.data_ptr() and torch.equal(own, t)


# ---- the shared RAM budget -----------------------------------------------------------------------------------------------
def test_shared_ram_budget_arithmetic():
    b = budget.shared_ram_budget(8e9, 0.8, 2.0)
    assert b["budget_bytes"] == int(8e9 * 0.8) - 2 * (1 << 30) == 4252516352
    assert b["budget_gb"] == 4.25 and b["budget_gb"] * 1e9 <= b["budget_bytes"]         # rounded down, never up
    assert b["text"] == "8.00 GB free x 0.8 - 2 GiB OS reserve (2.15 GB) = 4.25 GB"
    assert budget.shared_ram_budget(8e9)["budget_gb"] == 4.25                            # the defaults: 0.8 and 2 GiB
    assert budget.shared_ram_budget(8e9, 1.0, 0.0)["budget_gb"] == 8.0
    assert budget.shared_ram_budget(8e9, 0.5, 1.0)["budget_bytes"] == 4_000_000_000 - (1 << 30)
    assert budget.shared_ram_budget(2e9, 0.8, 2.0)["budget_gb"] == 0.0                   # never negative
    for bad in ((8e9, 0.0, 2.0), (8e9, 1.5, 2.0), (8e9, 0.8, -1.0), (-1.0, 0.8, 2.0)):
        with pytest.raises(ValueError):
            budget.shared_ram_budget(*bad)


def test_machine_budget_and_device_of_an_xpu_and_a_cpu_peer():
    assert budget.device_of({"backend": "xpu"}) == "xpu" and budget.device_of({"backend": "cpu"}) == "cpu"
    assert budget.machine_budget({"backend": "xpu", "mem_gb": 16})[0] == 8.0
    assert budget.machine_budget({"backend": "cpu", "mem_gb": 16}) == (8.0, "half of the memory (CPU)")
    assert budget.machine_budget({"backend": "cuda", "mem_gb": 8})[0] == 7.2             # as before


# ---- the compute dtype ---------------------------------------------------------------------------------------------------
def test_pick_compute_dtype():
    pick = devices.pick_compute_dtype
    assert pick({"float32": 1.0, "bfloat16": 9.0, "float16": 0.5})["dtype"] == "float32"       # float16 is never chosen by itself
    assert pick({"float32": 1.0, "bfloat16": 1.05})["dtype"] == "bfloat16"                     # within 10 percent: the wire dtype stays
    assert pick({"float32": 1.0, "bfloat16": 1.2})["dtype"] == "float32"
    assert pick({"float32": 2.0, "bfloat16": 1.0})["dtype"] == "bfloat16"
    assert pick({"float32": 1.0, "bfloat16": None})["dtype"] == "float32"                       # the wire dtype has no kernel here
    assert pick({})["dtype"] == "bfloat16" and pick({"float16": 1.0})["dtype"] == "bfloat16"
    assert pick({"float32": 1.0, "bfloat16": 9.0}, wire="float32")["dtype"] == "float32"
    assert devices.compute_dtype_of(None, "bfloat16") == "bfloat16" and devices.compute_dtype_of("float32", "bfloat16") == "float32"


def test_rank_modes_and_mode_tokens():
    ms = {("bfloat16", None): 9.0, ("float32", None): 1.0, ("float32", "dense"): 0.95, ("bfloat16", "dense"): 8.0}
    assert devices.rank_modes(ms)[0] == ("float32", None)           # dense is 5 percent faster and holds far more: chunked first
    assert devices.rank_modes(ms)[1] == ("float32", "dense")
    assert devices.rank_modes({("bfloat16", None): 1.0, ("float32", None): 1.0})[0] == ("bfloat16", None)
    assert devices.rank_modes({("bfloat16", None): 3.0, ("float32", "dense"): 1.0})[0] == ("float32", "dense")
    assert devices.rank_modes({("bfloat16", None): None}) == []
    assert devices.mode_token("cpu") == "cpu" and devices.mode_token("cpu", None, "chunked") == "cpu"
    assert devices.mode_token("cpu", "float32", "dense") == "cpu+float32+dense"
    assert devices.split_token("cpu+float32+dense") == ("cpu", "float32", "dense")
    assert devices.split_token("xpu++dense") == ("xpu", None, "dense") and devices.split_token("cuda:0") == ("cuda:0", None, None)
    assert devices.split_token(devices.mode_token("cpu", "float32")) == ("cpu", "float32", None)
    with pytest.raises(ValueError):
        devices.split_token("cpu+float8+dense")


# ---- the planner ---------------------------------------------------------------------------------------------------------
def pp(dev1, **mode):
    return P(st("s0", (0, 14), [dict(host="a", device="mps")], embed=True),
             st("s1", (14, 28), [dict(host="b", device=dev1, **mode)], lm_head=True))


@pytest.mark.parametrize("dev", ["cpu", "xpu", "xpu:0"])
def test_a_cpu_or_xpu_rank_without_a_mode_plans_the_bytes_of_before(dev):
    ref, got = plan(Q15B, pp("cuda"))[1], plan(Q15B, pp(dev))[1]
    assert got.device == dev and got.planned == ref.planned
    assert (got.compute_dtype, got.resident, got.threads) == (None, None, None)
    assert set(got.to_json()) == OLD_SPEC_KEYS                      # the PLAN message of a rank without a mode is the one of before
    assert RankSpec.from_json(got.to_json()) == got
    tot = host_totals(plan(Q15B, pp(dev)), ())
    assert tot["b"]["total"] - got.planned["footprint"] == PROCESS_OVERHEAD[devices.kind(dev)] == 200 << 20


def test_float32_compute_doubles_what_a_dense_model_holds():
    ref, got = plan(Q15B, pp("cpu"))[1], plan(Q15B, pp("cpu", compute_dtype="float32"))[1]
    for k in ("weights", "kv", "workspace", "layer_bytes", "vocab_bytes"):
        assert got.planned[k] == 2 * ref.planned[k], k
    assert got.planned["total"] == 2 * ref.planned["total"] and got.compute_dtype == "float32"
    same = plan(Q15B, pp("cpu", compute_dtype="bfloat16"))[1]       # the run's dtype named: the bytes of before
    assert same.planned == ref.planned
    j = got.to_json()
    assert j["compute_dtype"] == "float32" and "resident" not in j and RankSpec.from_json(j) == got
    assert "Compute dtype and residency (session 13): s1/0 float32, chunked." in format_plan(plan(Q15B, pp("cpu", compute_dtype="float32")), Q15B, ())
    assert "session 13" not in format_plan(plan(Q15B, pp("cpu")), Q15B, ())


def test_residency_of_a_quantized_model_in_the_planner():
    dense_model = plan(Q15B, pp("cpu"))[1].planned
    chunked = plan(Q15B_Q8, pp("cpu"))[1].planned
    dense = plan(Q15B_Q8, pp("cpu", resident="dense"))[1]
    assert chunked["weights"] < dense.planned["weights"] == dense_model["weights"]       # dense: every element at 2 bytes, as bf16 files
    assert dense.planned["layer_bytes"] == dense_model["layer_bytes"] and dense.resident == "dense"
    d32 = plan(Q15B_Q8, pp("cpu", resident="dense", compute_dtype="float32"))[1].planned
    assert d32["weights"] == 2 * dense_model["weights"] and d32["kv"] == 2 * chunked["kv"]
    c32 = plan(Q15B_Q8, pp("cpu", compute_dtype="float32"))[1].planned                   # blocks as stored; norms and biases grow
    H, hd, L = Q15B.hidden, Q15B.head_dim, 14
    grow = L * (2 * hd * (12 + 2 * 2) + 2 * 2 * H) + 2 * H
    assert c32["weights"] - chunked["weights"] == grow and c32["kv"] == 2 * chunked["kv"]
    assert plan(Q15B_Q8, pp("cpu", resident="chunked"))[1].planned == chunked            # chunked named: the bytes of before
    assert plan(Q15B_Q8, pp("cpu", resident="chunked"))[1].resident is None
    # the placement level key serves every rank that names none; a rank's own value wins
    y = {"model": "m", "resident": "dense", "stages": [
        {"name": "s0", "layers": [0, 14], "embed": True, "ranks": [{"host": "a", "device": "cpu", "port": 1}]},
        {"name": "s1", "layers": [14, 28], "lm_head": True, "ranks": [{"host": "b", "device": "cpu", "port": 2, "resident": "chunked",
                                                                         "threads": 4}]}]}
    s0, s1 = plan(Q15B_Q8, placement_from_dict(y))
    assert (s0.resident, s1.resident, s1.threads) == ("dense", None, 4) and s1.to_json()["threads"] == 4


def test_mixed_devices_still_block_a_tp_group_and_allow_a_pipeline():
    plan(Q15B, pp("cpu"))                                           # mps then cpu, two stages: allowed
    plan(Q15B, pp("xpu"))
    grp = lambda **kw: P(st("s0", (0, 28), [dict(host="a", device="mps"), dict(host="b", device="cpu")], embed=True, lm_head=True), **kw)
    with pytest.raises(PlanError, match="mixed device types in one group"):
        plan(Q15B, grp())
    assert len(plan(Q15B, grp(allow_mixed_devices=True))) == 2
    dt = lambda **kw: P(st("s0", (0, 28), [dict(host="a", device="cpu"), dict(host="b", device="cpu", compute_dtype="float32")],
                           embed=True, lm_head=True), **kw)
    with pytest.raises(PlanError, match="mixed compute dtypes in one group"):
        plan(Q15B, dt())
    assert [s.compute_dtype for s in plan(Q15B, dt(allow_mixed_devices=True))] == [None, "float32"]
    both = P(st("s0", (0, 28), [dict(host="a", device="cpu", compute_dtype="float32"), dict(host="b", device="cpu", compute_dtype="float32")],
                embed=True, lm_head=True))
    assert len(plan(Q15B, both)) == 2                               # one dtype in the group: no drift, allowed


@pytest.mark.parametrize("rank,match", [(dict(device="vulkan"), "vulkan"), (dict(device="cpu", compute_dtype="float8"), "compute_dtype"),
                                        (dict(device="cpu", resident="lazy"), "resident"), (dict(device="cpu", threads=0), "threads")])
def test_plan_rejects_an_unknown_device_dtype_residency_or_thread_count(rank, match):
    with pytest.raises(PlanError, match=match):
        plan(Q15B, P(st("s0", (0, 28), [dict(host="a", **rank)], embed=True, lm_head=True)))


def test_the_host_budget_of_a_cpu_host_counts_the_process():
    p = P(st("s0", (0, 28), [dict(host="a", device="cpu")], embed=True, lm_head=True), host_budget_gb=(("a", 3.3),))
    total = plan(Q15B, P(st("s0", (0, 28), [dict(host="a", device="cpu")], embed=True, lm_head=True)))[0].planned["total"]
    assert 3.3e9 < total + (200 << 20) < 3.6e9
    with pytest.raises(PlanError, match="host a"):
        plan(Q15B, p)
    assert plan(Q15B, P(st("s0", (0, 28), [dict(host="a", device="cpu")], embed=True, lm_head=True), host_budget_gb=(("a", 3.6),)))


# ---- the loader and the runtime ------------------------------------------------------------------------------------------
def run_pp(model_dir, placement, dtype="bfloat16", n_tokens=6, ids=(5, 17, 99, 3, 42, 8), dims=None):
    from nocturne.engines.torch_tp.hybrid import Coordinator, decode_frames, rank_main
    cfg = load_config(model_dir)
    specs = plan(dims or Dims.of(cfg), placement)
    for s in specs[1:]:
        threading.Thread(target=rank_main, args=(["127.0.0.1"], s.port, str(model_dir), s.device),
                         kwargs={"log": lambda *a: None}, daemon=True).start()
    co = Coordinator(specs, str(model_dir), {"h": "127.0.0.1"}, ["127.0.0.1"], placement.max_seq_len, placement.reduce_dtype,
                     placement.prefill_max, device=specs[0].device, log=lambda *a: None, dtype=dtype)
    try:
        res = co.generate(list(ids), n_tokens, ignore_eos=True, first_logits=True)
        m = co.metrics()
    finally:
        co.shutdown()
    return specs, res, m, decode_frames(m)


def test_a_float32_cpu_rank_keeps_the_wire_dtype_and_loads_what_was_planned(tmp_path, frame_dtypes):
    d = write_tiny_model(tmp_path / "t")
    pts = free_ports(4)
    two = lambda a, b, **mode: P(st("s0", (0, 1), [dict(host="h", device="cpu", port=a)], embed=True),
                                 st("s1", (1, 2), [dict(host="h", device="cpu", port=b, **mode)], lm_head=True), max_seq_len=64)
    _, ref, m0, f0 = run_pp(d, two(pts[0], pts[1]))
    specs, res, m1, f1 = run_pp(d, two(pts[2], pts[3], compute_dtype="float32", threads=1))
    assert f1["sent_bytes"] == f0["sent_bytes"] and f1["sent_frames"] == f0["sent_frames"]      # the frames of before, byte for byte in size
    kinds = {k for k, _ in frame_dtypes}
    assert {"hidden", "head"} <= kinds and {dt for _, dt in frame_dtypes} == {"bfloat16"}      # hops and the head frame with the logits: the wire dtype
    lg = res["first_logits"].float()
    assert torch.equal(lg, lg.to(torch.bfloat16).float())           # the logits left the float32 rank rounded to the wire dtype
    assert (lg - ref["first_logits"].float()).abs().max().item() < 0.25
    r0, r1 = m1["ranks"]["s0/0"], m1["ranks"]["s1/0"]
    assert (r1["compute_dtype"], r1["resident"], r1["torch_threads"]) == ("float32", "chunked", 1)
    assert r1["loaded_tensor_bytes"] == r1["planned"]["weights"] == 2 * m0["ranks"]["s1/0"]["loaded_tensor_bytes"]
    assert r1["kv_bytes"] == r1["planned"]["kv"] == 2 * m0["ranks"]["s1/0"]["kv_bytes"]
    assert r0["compute_dtype"] == "bfloat16" and r0["loaded_tensor_bytes"] == r0["planned"]["weights"]
    pts = free_ports(2)                                              # the float32 rank first: its hop leaves in the dtype of the run
    first = P(st("s0", (0, 1), [dict(host="h", device="cpu", port=pts[0], compute_dtype="float32")], embed=True),
              st("s1", (1, 2), [dict(host="h", device="cpu", port=pts[1])], lm_head=True), max_seq_len=64)
    _, res2, m2, f2 = run_pp(d, first)
    assert f2["sent_bytes"] == f0["sent_bytes"] and f2["sent_frames"] == f0["sent_frames"]
    assert (res2["first_logits"].float() - ref["first_logits"].float()).abs().max().item() < 0.25
    assert m2["ranks"]["s0/0"]["compute_dtype"] == "float32" and m2["ranks"]["s1/0"]["compute_dtype"] == "bfloat16"
    assert {dt for _, dt in frame_dtypes} == {"bfloat16"}
    one = P(st("s0", (0, 2), [dict(host="h", device="cpu", port=free_ports(1)[0], compute_dtype="float32")], embed=True, lm_head=True), max_seq_len=64)
    _, res3, m3, _ = run_pp(d, one)                                  # the coordinator's own rank: its logits are rounded as a remote rank's are
    lg3 = res3["first_logits"].float()
    assert torch.equal(lg3, lg3.to(torch.bfloat16).float()) and not torch.equal(lg3, torch.zeros_like(lg3))
    assert r0["memory_source"] == "process RSS (psutil)" and r0["current_allocated_bytes"] > 0      # a cpu rank reports real memory


def test_group_ranks_that_compute_in_float32_hold_the_same_sum_rounded_to_the_wire():
    from nocturne.engines.torch_tp.hybrid import GroupComm
    n = 3
    lk = mesh(n)
    torch.manual_seed(0)
    parts = [torch.randn(4, 16) for _ in range(n)]
    out = [None] * n

    def run(i):
        out[i] = GroupComm(i, n, lk[i], "cpu", "float32", wire_dtype=torch.bfloat16).all_reduce(parts[i])
    th = [threading.Thread(target=run, args=(i,)) for i in range(n)]
    [t.start() for t in th]
    [t.join() for t in th]
    want = sum(p.to(torch.bfloat16).float() for p in parts).to(torch.bfloat16).float()
    assert all(o.dtype == torch.float32 and torch.equal(o, want) for o in out)
    assert not torch.equal(want, sum(parts))                        # the rounding is real: the float32 sum is another tensor


needs_gguf = pytest.mark.skipif(not gguf_tiny.available(), reason="llama.cpp converter or tokenizer files missing")


@needs_gguf
def test_dense_residency_loads_dense_tensors_and_computes_what_chunked_computes():
    from nocturne.engines.torch_tp.gguf_source import weight_meta
    from nocturne.engines.torch_tp.quant import QuantLinear
    from nocturne.engines.torch_tp.shard import SliceSpec
    path = gguf_tiny.build("qwen2")["q8_0"]
    cfg = load_config(path)
    dims = Dims.of(cfg, weight_meta(path))
    sl = SliceSpec(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.intermediate_size, 0, cfg.num_attention_heads,
                   0, cfg.intermediate_size)
    ls = LoadSpec((0, 2), sl, (0, cfg.vocab_size), (0, cfg.vocab_size), True)
    out = {}
    for res in ("chunked", "dense"):
        for dt in (torch.bfloat16, torch.float32):
            w, n = load_slices(path, cfg, ls, "cpu", dtype=dt, resident=res)
            quant = [k for k, v in w.items() if isinstance(v, QuantLinear)]
            assert bool(quant) == (res == "chunked")
            m = Qwen2TP(cfg, w, sl, "cpu", 32, dtype=dt)
            h = m.layers_forward(m.embed_tokens([3, 9, 27, 81]), 0, Comm())
            out[res, dt] = (m.logits_last(h).float(), n)
    for dt in (torch.bfloat16, torch.float32):
        assert torch.equal(out["chunked", dt][0], out["dense", dt][0])       # the same weights, expanded early or late
        y = lambda **mode: P(st("s0", (0, 2), [dict(host="h", device="cpu", **mode)], embed=True, lm_head=True))
        cd = {} if dt == torch.bfloat16 else {"compute_dtype": "float32"}
        for res in ("chunked", "dense"):
            planned = plan(dims, y(resident=res, **cd))[0].planned["weights"]
            assert planned == out[res, dt][1], (res, dt)                     # the planner counts what the loader holds
    assert out["dense", torch.bfloat16][1] > out["chunked", torch.bfloat16][1]


@needs_gguf
def test_dense_equals_chunked_when_the_chunk_loop_really_runs(monkeypatch):
    from nocturne.engines.torch_tp import quant
    from nocturne.engines.torch_tp.shard import SliceSpec
    path = gguf_tiny.build("qwen2")["q8_0"]
    cfg = load_config(path)
    sl = SliceSpec(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.intermediate_size, 0, cfg.num_attention_heads,
                   0, cfg.intermediate_size)
    ls = LoadSpec((0, 2), sl, (0, cfg.vocab_size), (0, cfg.vocab_size), True)
    calls = []
    real = quant.F.linear
    monkeypatch.setattr(quant, "CHUNK_ELEMS", 4 * cfg.hidden_size)             # four output rows per chunk: every matrix is over it
    monkeypatch.setattr(quant.F, "linear", lambda x, w, b=None: (calls.append(tuple(w.shape)), real(x, w, b))[1])
    got = {}
    for res in ("chunked", "dense"):
        calls.clear()
        w, _ = load_slices(path, cfg, ls, "cpu", dtype=torch.float32, resident=res)
        m = Qwen2TP(cfg, w, sl, "cpu", 32, dtype=torch.float32)
        h = m.layers_forward(m.embed_tokens([3, 9, 27, 81]), 0, Comm())
        got[res] = (m.logits_last(h).float(), len(calls))
    assert got["chunked"][1] > 4 * got["dense"][1]                              # the loop ran: many small products against one per matrix
    assert torch.allclose(got["chunked"][0], got["dense"][0], rtol=0, atol=1e-4)


@needs_gguf
def test_a_dense_rank_in_a_pipeline_reports_its_mode_and_its_bytes():
    from nocturne.engines.torch_tp.gguf_source import weight_meta
    path = gguf_tiny.build("qwen2")["q8_0"]
    dims = Dims.of(load_config(path), weight_meta(path))
    pts = free_ports(4)
    two = lambda a, b, **mode: P(st("s0", (0, 1), [dict(host="h", device="cpu", port=a)], embed=True),
                                 st("s1", (1, 2), [dict(host="h", device="cpu", port=b, **mode)], lm_head=True), max_seq_len=64)
    _, ref, m0, _ = run_pp(path, two(pts[0], pts[1]), dims=dims)
    _, res, m1, _ = run_pp(path, two(pts[2], pts[3], resident="dense"), dims=dims)
    assert res["tokens"] == ref["tokens"] and torch.equal(res["first_logits"], ref["first_logits"])
    r1 = m1["ranks"]["s1/0"]
    assert r1["resident"] == "dense" and r1["loaded_tensor_bytes"] == r1["planned"]["weights"] > m0["ranks"]["s1/0"]["loaded_tensor_bytes"]


def test_run_resident_flag_reaches_every_rank_that_names_none(tmp_path):
    from nocturne.engines.torch_tp import coordinate
    d = write_tiny_model(tmp_path / "t")
    y = {"model": "m", "stages": [{"name": "s0", "layers": [0, 2], "embed": True, "lm_head": True,
                                   "ranks": [{"host": "h", "device": "cpu", "port": 1}]}]}
    job = {"placement": y, "model_dir": str(d)}
    assert coordinate.model_info(job)[0].resident is None
    assert coordinate.model_info(dict(job, resident="dense"))[0].resident == "dense"
    assert plan(Q15B_Q8, coordinate.model_info(dict(job, placement=dict(y, stages=[dict(y["stages"][0], layers=[0, 28])]),
                                                    resident="dense"))[0])[0].resident == "dense"


# ---- the sampler ---------------------------------------------------------------------------------------------------------
def test_sampler_rows_of_a_cpu_rank_carry_memory_and_the_others_do_not():
    pytest.importorskip("psutil")
    from nocturne.engines.torch_tp.recorder import Sampler
    cpu = Sampler("r", "h", "cpu", [], True).start()
    row = cpu._sample()
    cpu.stop()
    assert row["rss"] > 10 << 20 and row["ma"] > 0
    rank_only = Sampler("r", "h", "xpu:0", [], False).start()
    row = rank_only._sample()
    rank_only.stop()
    assert "rss" in row and "ma" not in row and any("xpu" in n for n in rank_only.meta["notes"])
    for dev in ("mps", "cuda:0"):
        s = Sampler("r", "h", dev, [], True, gpu=False).start()
        row = s._sample()
        s.stop()
        assert set(row) == {"t", "pc", "hb"}                        # the rows of before


def test_timeline_summary_reports_the_memory_of_a_cpu_rank(tmp_path):
    from nocturne.engines.torch_tp import timeline
    meta = {"rank": "s1/0", "host": "pc", "device": "cpu", "host_level": True, "ncpu": 8, "notes": []}
    rows = [{"t": i * 20_000_000, "pc": i * 0.1, "hb": i * 0.2, "rss": 1000 + 10 * i, "ma": 9000 - 100 * i} for i in range(5)]
    out = timeline.write_host_samples({"samples": [{"meta": meta, "rows": rows}]}, tmp_path)
    assert out["pc"]["ranks"]["s1/0"]["rss_peak_bytes"] == 1040 and out["pc"]["ranks"]["s1/0"]["rss_last_bytes"] == 1040
    assert out["pc"]["ram_available_min_bytes"] == 8600 and out["pc"]["ram_available_first_bytes"] == 9000
    old = timeline.write_host_samples({"samples": [{"meta": dict(meta, device="mps"), "rows": [{k: v for k, v in r.items() if k not in ("rss", "ma")}
                                                                                              for r in rows]}]}, tmp_path)
    assert set(old["pc"]["ranks"]["s1/0"]) == {"process_cpu_cores", "samples", "interval_ms_mean"} and "ram_available_min_bytes" not in old["pc"]


# ---- the host probe ------------------------------------------------------------------------------------------------------
def test_host_probe_parsers():
    mi = hostprobe.meminfo("MemTotal:       16303412 kB\nMemFree:  1 kB\nMemAvailable:   10123456 kB\n")
    assert mi == {"total_bytes": 16303412 * 1024, "available_bytes": 10123456 * 1024}
    flags = "fpu sse2 avx avx2 fma f16c avx512f avx512bw avx512_vnni avx_vnni avx512_bf16 amx_tile amx_bf16 amx_int8 xsave"
    assert hostprobe.isa_of(flags) == ["avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512_vnni", "avx_vnni", "avx512_bf16", "amx_tile",
                                       "amx_bf16", "amx_int8"]
    assert hostprobe.isa_of("fpu sse2 avx") == []
    assert hostprobe.pmset_power("Now drawing from 'AC Power'\n -InternalBattery-0") == "ac"
    assert hostprobe.pmset_power("Now drawing from 'Battery Power'\n") == "battery" and hostprobe.pmset_power("") == "unknown"
    assert hostprobe.pmset_therm("CPU_Scheduler_Limit \t= 100\nCPU_Speed_Limit \t= 62\n") == {"cpu_speed_limit": 62, "throttled": True}
    assert hostprobe.pmset_therm("Note: No CPU power status has been recorded")["throttled"] is None
    assert hostprobe.cpu_mhz("cpu MHz\t\t: 2000.0\nfoo\ncpu MHz\t\t: 3000.0\n") == {"mean_mhz": 2500.0, "max_mhz": 3000.0}
    w = hostprobe.windows_state("battery_status=1\r\nplan=381b4222  (Balanced)\r\nmax_mhz=2800\r\nperf_percent=65.5\r\n")
    assert w["power"] == "battery" and w["plan"] == "381b4222  (Balanced)" and w["mhz"] == pytest.approx(1834.0) and w["perf_percent"] == 65.5
    assert hostprobe.windows_state("battery_status=2\nmax_mhz=2800\nperf_percent=\n")["power"] == "ac"
    assert [hostprobe.windows_state(f"battery_status={n}\n")["power"] for n in (1, 4, 5, 2, 3, 6)] == ["battery"] * 3 + ["ac"] * 3
    assert "catch" in hostprobe.WINDOWS_QUERY                        # a counter with a localized name does not lose the battery line
    sup = lambda **kw: {k: dict(zip(("type", "online", "status"), v)) for k, v in kw.items()}
    assert hostprobe.linux_power(sup(AC=("Mains", "1", ""), BAT0=("Battery", "", "Charging"))) == "ac"
    assert hostprobe.linux_power(sup(AC=("Mains", "0", ""), BAT0=("Battery", "", "Discharging"))) == "battery"
    assert hostprobe.linux_power(sup(ucsi=("USB", "1", ""), BAT0=("Battery", "", "Full"))) == "ac"           # a USB-C charger, no Mains entry
    assert hostprobe.linux_power(sup(ucsi=("USB", "0", ""), BAT1=("Battery", "", "Discharging"))) == "battery"
    assert hostprobe.linux_power(sup(AC=("Mains", "0", ""))) == "battery" and hostprobe.linux_power({}) == "unknown"
    assert hostprobe.windows_state("battery_status=\nmax_mhz=3600\n")["power"] == "ac"          # a desktop: no battery
    assert hostprobe.windows_state("")["power"] == "unknown"
    assert hostprobe.is_wsl("5.15.167.4-microsoft-standard-WSL2") and not hostprobe.is_wsl("6.8.0-45-generic")


def test_host_probe_light_and_full_on_this_machine():
    p = hostprobe.light()
    assert p["ram"]["total_bytes"] > p["ram"]["available_bytes"] > 0 and p["cpu"]["logical"] >= 1
    assert p["state"]["power"] in ("ac", "battery", "unknown") and isinstance(p["notes"], list)
    f = hostprobe.full("cpu", {"hidden": 64, "intermediate": 256})
    assert set(f["matmul"]["decode"]) == set(devices.COMPUTE_DTYPES) and f["matmul"]["shape"] == [256, 64]
    assert f["matmul"]["decode"]["float32"] > 0 and f["compute_dtype"]["dtype"] in devices.AUTO_DTYPES
    assert f["bandwidth"]["copy_gb_per_s"] > 0.1 and f["torch"]["version"] == torch.__version__
    assert f["matmul"]["bandwidth_bound_ms"]["float32"] == pytest.approx(2 * f["matmul"]["bandwidth_bound_ms"]["bfloat16"])


def test_validity_and_throttling_of_a_run():
    on = lambda power, **st: {"state": dict({"power": power}, **st)}
    ok = hostprobe.validity({"pc": {"start": on("ac"), "end": on("ac")}})
    assert ok == {"valid": True, "reasons": [], "forced": [], "unknown": []}
    blind = hostprobe.validity({"pc": {"start": on("ac"), "end": on("unknown")}, "x": {"start": None, "end": None}})
    assert blind["valid"] and len(blind["unknown"]) == 2 and "pc: power state not read at the end" in blind["unknown"][0]
    bad = hostprobe.validity({"pc": {"start": on("ac"), "end": on("battery")}, "m5": {"start": on("ac"), "end": on("ac")}})
    assert not bad["valid"] and "pc ran on battery" in bad["reasons"][0] and "end" in bad["reasons"][0]
    forced = hostprobe.validity({"pc": {"start": on("battery"), "end": on("battery")}}, allow_battery=True)
    assert forced["valid"] and forced["forced"] and not forced["reasons"]
    assert hostprobe.validity({"pc": {"start": None, "end": None}})["valid"]                    # no probe: nothing is claimed
    assert hostprobe.throttled_during(on("ac", throttle_count=5), on("ac", throttle_count=9)) is True
    assert hostprobe.throttled_during(on("ac", throttle_count=5), on("ac", throttle_count=5)) is False
    assert hostprobe.throttled_during(on("ac", throttled=False), on("ac", throttled=True)) is True
    assert hostprobe.throttled_during(on("ac"), on("ac")) is None and hostprobe.throttled_during(None, None) is None


# ---- the operator --------------------------------------------------------------------------------------------------------
class FakeOp:
    """What host_preflight asks of an Operator."""

    def __init__(self, y):
        self.yaml, self.applied = y, None
        self.slots = [types.SimpleNamespace(host=r["host"], device=r["device"]) for s in y["stages"] for r in s["ranks"]]

    def shared_ram_hosts(self):
        return {s.host: s.device for s in self.slots if devices.shared_ram(s.device)}

    def peer(self, h):
        return {"name": h}

    def python(self, h):
        return "python3"

    def apply(self, budgets, dtypes):
        self.applied = (budgets, dtypes)


def args(**kw):
    from nocturne.engines.torch_tp.hybrid_run import S13_ARGS
    return types.SimpleNamespace(**{**S13_ARGS, **kw})


def probe(free=8e9, power="ac", pick="float32"):
    return {"ram": {"available_bytes": free, "total_bytes": 16e9}, "state": {"power": power, "plan": None, "mhz": None},
            "matmul": {"decode": {"bfloat16": 9.0, "float32": 1.0, "float16": None}, "shape": [8960, 1536]},
            "compute_dtype": {"dtype": pick, "why": "measured"}}


def test_host_preflight_gives_a_cpu_host_its_measured_budget(monkeypatch):
    from nocturne.engines.torch_tp import hybrid_run
    y = {"stages": [{"ranks": [{"host": "m5", "device": "mps"}]}, {"ranks": [{"host": "pc", "device": "cpu", "threads": 6}]}]}
    asked = []
    monkeypatch.setattr(hostprobe, "run_remote", lambda peer, py, a, run=None, timeout=300.0: asked.append((peer["name"], a)) or probe())
    lines = []
    op = FakeOp(y)
    out = hybrid_run.host_preflight(op, args(), lines.append, shape={"hidden": 1536, "intermediate": 8960})
    assert asked == [("pc", ["--device", "cpu", "--shape", '{"hidden": 1536, "intermediate": 8960}', "--threads", "6"])]     # only the cpu host
    assert op.applied == ({"pc": 4.25}, {}) and out["budget"]["pc"]["applied"] is True
    assert any("8.00 GB free x 0.8 - 2 GiB OS reserve (2.15 GB) = 4.25 GB" in line for line in lines)      # the arithmetic is shown
    assert out["compute_dtype"] == {}                               # no --compute-dtype: no rank is changed
    # flags: another fraction and reserve, the probe's dtype, and every host probed
    op = FakeOp(y)
    out = hybrid_run.host_preflight(op, args(ram_fraction=0.5, os_reserve_gib=1.0, compute_dtype="auto", host_probe=True), lines.append)
    assert op.applied == ({"pc": 2.92}, {"pc": "float32"}) and set(out["hosts"]) == {"m5", "pc"}
    assert out["compute_dtype"]["pc"] == {"asked": "auto", "dtype": "float32", "why": "measured"}
    op = FakeOp(y)
    hybrid_run.host_preflight(op, args(compute_dtype="float16"), lines.append)
    assert op.applied[1] == {"pc": "float16"}
    # a budget in the placement is kept, and said
    op = FakeOp(dict(y, host_budget_gb={"pc": 9.0}))
    out = hybrid_run.host_preflight(op, args(), lines.append)
    assert op.applied == ({}, {}) and out["budget"]["pc"]["applied"] is False and out["budget"]["pc"]["placement_gb"] == 9.0
    assert "MORE than the measured budget" in lines[-2] or "MORE than the measured budget" in lines[-1]


def test_host_preflight_without_cpu_ranks_does_nothing_and_a_failed_probe_fails_nothing(monkeypatch):
    from nocturne.engines.torch_tp import hybrid_run
    monkeypatch.setattr(hostprobe, "run_remote", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no answer")))
    op = FakeOp({"stages": [{"ranks": [{"host": "m5", "device": "mps"}, {"host": "gtx", "device": "cuda"}]}]})
    assert hybrid_run.host_preflight(op, args(), print) == {"hosts": {}, "budget": {}, "compute_dtype": {}} and op.applied is None
    op = FakeOp({"stages": [{"ranks": [{"host": "pc", "device": "xpu"}]}]})
    out = hybrid_run.host_preflight(op, args(), lambda *a: None)
    assert out["hosts"]["pc"]["start"] is None and "no answer" in out["hosts"]["pc"]["error"] and op.applied == ({}, {})


def test_host_postflight_marks_a_run_on_battery(monkeypatch):
    from nocturne.engines.torch_tp import hybrid_run
    monkeypatch.setattr(hostprobe, "run_remote", lambda *a, **k: probe(power="battery"))
    pre = {"hosts": {"pc": {"start": probe()}}}
    lines = []
    val = hybrid_run.host_postflight(FakeOp({"stages": []}), pre, args(), lines.append)
    assert val["valid"] is False and pre["hosts"]["pc"]["end"]["state"]["power"] == "battery" and "NOT VALID" in lines[0]
    assert hybrid_run.host_postflight(FakeOp({"stages": []}), {"hosts": {"pc": {"start": probe()}}}, args(allow_battery=True), lines.append)["valid"]


def test_new_flags_are_off_and_absent_from_the_record_of_a_run_without_them():
    from nocturne.engines.torch_tp.hybrid_run import S13_ARGS
    assert S13_ARGS == {"resident": None, "compute_dtype": None, "ram_fraction": None, "os_reserve_gib": None, "allow_battery": False,
                        "host_probe": False}
    src = (ROOT / "nocturne/engines/torch_tp/hybrid_run.py").read_text()
    for flag in ("--resident", "--compute-dtype", "--ram-fraction", "--os-reserve-gib", "--allow-battery", "--host-probe"):
        assert f'"{flag}"' in src


def test_operator_fills_xpu_from_the_backend_and_threads_from_the_peer(tmp_path):
    from nocturne.engines.torch_tp import runconfig
    from nocturne.engines.torch_tp.operate import fill_devices
    peers = {"peers": {"pc": {"backend": "xpu"}, "old": {"backend": "cpu", "threads": 6}, "m5": {"backend": "metal", "threads": 4}}}
    y = {"stages": [{"ranks": [{"host": "pc"}, {"host": "old"}, {"host": "m5"}, {"host": "old", "threads": 2}]}]}
    r = fill_devices(y, peers)["stages"][0]["ranks"]
    assert [x["device"] for x in r] == ["xpu", "cpu", "mps", "cpu"]
    assert [x.get("threads") for x in r] == [None, 6, None, 2]      # threads only for a cpu rank; a rank's own value stays
    assert runconfig.canon_device("xpu") == "xpu:0" and runconfig.canon_device("cuda") == "cuda:0" and runconfig.canon_device("cpu") == "cpu"
    assert "torch.xpu.is_available()" in (ROOT / "nocturne/dashboard/peers.py").read_text()


# ---- the profile and the planner's choice of a mode ----------------------------------------------------------------------
def test_profile_shape_of_a_mode_and_a_benchmark_in_it():
    from nocturne.engines.torch_tp import profile as prof
    d = Dims(hidden=64, intermediate=128, n_layers=2, n_heads=4, n_kv_heads=2, vocab=512, tied=True,
             quant=QuantInfo(*[("Q8_0",) * 2] * 7, "Q8_0", "Q8_0"))
    shape = prof.shape_of(d)
    assert prof.mode_shape(shape) == shape and prof.shape_key(prof.mode_shape(shape, None, "chunked")) == prof.shape_key(shape)
    keys = {prof.shape_key(prof.mode_shape(shape, cd, res, th)) for cd in (None, "float32") for res in (None, "dense") for th in (None, 2)}
    assert len(keys) == 8                                           # every mode has its own cache file
    before = torch.get_num_threads()
    try:
        out = prof.bench(prof.mode_shape(shape, "float32", "dense", 1), "cpu", repeats=2, contend=False)
    finally:
        torch.set_num_threads(before)
    assert (out["compute_dtype"], out["resident"], out["torch_threads"]) == ("float32", "dense", 1)
    assert prof.complete(out, shape) and out["kinds"][0]["decode_ms"] > 0


def test_planner_expands_mode_tokens_and_tries_the_fast_and_the_small_mode():
    from nocturne.engines.torch_tp import autoplan
    from nocturne.placement.search import Host, ModelBytes
    y = {"stages": [{"ranks": [{"host": "pc", "device": "cpu+float32+dense", "port": 1}, {"host": "m5", "device": "mps", "port": 2}]}]}
    r = autoplan.expand_modes(y)["stages"][0]["ranks"]
    assert r[0] == {"host": "pc", "device": "cpu", "port": 1, "compute_dtype": "float32", "resident": "dense"} and r[1]["device"] == "mps"
    assert autoplan.host_modes(Q15B) == [("bfloat16", None), ("float32", None)]
    assert len(autoplan.host_modes(Q15B_Q8)) == 4 and autoplan.host_modes(Q15B_Q8)[0] == ("bfloat16", None)
    # the engine planner's bytes for a token are the bytes of that mode
    rb = autoplan.rank_bytes_of(Q15B_Q8, autoplan.Options())
    small = rb(0, 28, True, True, 1, (12,), ("cpu",))[0]
    big = rb(0, 28, True, True, 1, (12,), ("cpu+float32+dense",))[0]
    assert big == plan(Q15B_Q8, P(st("s0", (0, 28), [dict(host="a", device="cpu", compute_dtype="float32", resident="dense")],
                                     embed=True, lm_head=True)))[0].planned["footprint"] > 3 * small
    prof_of = lambda ms: {"kinds": [{"layers": list(range(28)), "decode_ms": ms, "prefill_ms": 0.1}], "head_ms": 1, "embed_ms": 1, "step_ms": 1}
    by_mode = {"pc": {("bfloat16", None): prof_of(9.0), ("float32", None): prof_of(3.0), ("float32", "dense"): prof_of(1.0)}}
    seen = []

    def run(hl, mb, w):
        tok = next(h.device for h in hl if h.name == "pc")
        seen.append((tok, mb.process_bytes.get(tok), w.profiles["pc"].decode_ms[0]))
        fits = tok == "cpu"                                         # only the small mode fits in this stand-in
        return types.SimpleNamespace(chosen=types.SimpleNamespace(objective=2.0) if fits else None, candidates=[])

    mb = ModelBytes("m", (1.0,) * 28, 1.0, 1.0, 1.0, 1.0, process_bytes=dict(PROCESS_OVERHEAD))
    hosts = [Host("m5", "mps", 10.0), Host("pc", "cpu", 8.0)]
    res, w, profs, note = autoplan.search_modes(by_mode, hosts, {"m5": "mps", "pc": "cpu"}, {"m5": prof_of(0.5), "pc": prof_of(9.0)}, {},
                                                autoplan.Constants(), Q15B_Q8, "bfloat16", run, mb)
    assert seen == [("cpu+float32+dense", (200 << 20) + (512 << 20), 1.0), ("cpu", (200 << 20) + (512 << 20), 9.0)]      # a GGUF model: the reader
    assert note["pc"]["chosen"] == ("bfloat16", None) and "least memory" in note["pc"]["why"] and res.chosen.objective == 2.0
    assert note["pc"]["ms_per_layer"] == {"bfloat16, chunked": 9.0, "float32, chunked": 3.0, "float32, dense": 1.0}


# ---- the join tool -------------------------------------------------------------------------------------------------------
def test_join_apply_prints_the_inventory_and_what_it_means():
    spec = importlib.util.spec_from_file_location("join_apply_s13", ROOT / "scripts" / "16_join_apply.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    facts = {"device": "cpu", "cpu_model": "Intel(R) Core(TM) Ultra 7 155H", "cpu_physical_cores": "16", "cpu_isa": "avx2,fma,avx_vnni",
             "ram_total_gb": "15.5", "ram_free_gb": "11.2", "igpu": "Intel(R) Arc(TM) Graphics", "power": "battery", "torch_xpu": "1"}
    text = "\n".join(mod.inventory_lines(facts))
    assert "CPU: Intel(R) Core(TM) Ultra 7 155H" in text and "ISA flags: avx2,fma,avx_vnni" in text
    assert "set 'backend: xpu' in peers.yaml" in text and "on battery" in text
    assert "sees no XPU device" in "\n".join(mod.inventory_lines(dict(facts, torch_xpu="0")))
    assert mod.inventory_lines({"device": "mps"}) == []
    sh = (ROOT / "scripts" / "15_join.sh").read_text()
    for fact in ("cpu_model", "cpu_physical_cores", "cpu_isa", "ram_total_gb", "ram_free_gb", "igpu", "power", "mem_copy_gbs", "torch_xpu"):
        assert f"fact {fact} " in sh, fact
    ps = (ROOT / "scripts" / "15_join.ps1").read_text()
    for fact in ("win_power", "win_cpu", "win_ram_gb", "win_video"):
        assert f"Fact {fact} " in ps, fact
    # the wheel index reaches WSL, and survives the restart as administrator
    assert "$a += @('-TorchIndex', $TorchIndex)" in ps and "NOCTURNE_TORCH_INDEX='$TorchIndex'" in ps and "&& $envW bash ~/.nocturne_join.sh" in ps


def test_numerics_include_a_compute_dtype_given_by_the_flag():
    from nocturne.engines.torch_tp import hybrid_run
    base = {"placement": {"sha256": "abc"}, "args": {"dtype": "bfloat16", "prefill_chunk": 0}, "reduce_dtype": "bfloat16"}
    assert hybrid_run.numerics_of(base) == ["abc", "bfloat16", "bfloat16", 0]
    flag = dict(base, compute_dtype={"m5": {"asked": "float32", "dtype": "float32", "why": "given"}})
    assert hybrid_run.numerics_of(flag) != hybrid_run.numerics_of(base)
    assert hybrid_run.numerics_of(flag)[:4] == hybrid_run.numerics_of(base)
    assert not hybrid_run.scheduling_only(flag, {"numerics": hybrid_run.numerics_of(base)})
    assert hybrid_run.scheduling_only(flag, {"numerics": hybrid_run.numerics_of(dict(flag))})
    assert hybrid_run.numerics_of(dict(base, compute_dtype={})) == hybrid_run.numerics_of(base)


def test_a_gguf_reader_is_counted_for_a_rank_whose_budget_is_ram():
    from nocturne.engines.torch_tp.plan import GGUF_READER_BYTES
    one = lambda dev: P(st("s0", (0, 28), [dict(host="a", device=dev)], embed=True, lm_head=True))
    cpu, mps = plan(Q15B_Q8, one("cpu"))[0], plan(Q15B_Q8, one("mps"))[0]
    assert cpu.planned["process_extra"] == GGUF_READER_BYTES == 512 << 20
    assert "process_extra" not in mps.planned and "process_extra" not in plan(Q15B, one("cpu"))[0].planned
    assert plan(Q15B_Q8, one("xpu"))[0].planned["process_extra"] == GGUF_READER_BYTES
    assert cpu.planned["total"] == mps.planned["total"]              # process memory, not tensors: the loader's budget is unchanged
    tc, tm = host_totals([cpu], ())["a"], host_totals([mps], ())["a"]
    assert tc["process_overhead"] == (200 << 20) + GGUF_READER_BYTES and tm["process_overhead"] == 200 << 20
    need = (cpu.planned["total"] + tc["process_overhead"]) / 1e9
    with pytest.raises(PlanError, match="host a"):
        plan(Q15B_Q8, P(st("s0", (0, 28), [dict(host="a", device="cpu")], embed=True, lm_head=True), host_budget_gb=(("a", need - 0.3),)))
    assert plan(Q15B_Q8, P(st("s0", (0, 28), [dict(host="a", device="cpu")], embed=True, lm_head=True), host_budget_gb=(("a", need + 0.01),)))


def test_a_cpu_rank_owns_its_safetensors_weights(tmp_path, monkeypatch):
    import torch
    from nocturne.engines.torch_tp import loader
    from nocturne.engines.torch_tp.shard import SliceSpec
    d = write_tiny_model(tmp_path / "t")
    cfg = load_config(d)
    sl = SliceSpec(cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.intermediate_size, 0, cfg.num_attention_heads,
                   0, cfg.intermediate_size)
    ls = LoadSpec((0, cfg.num_hidden_layers), sl, (0, cfg.vocab_size), (0, cfg.vocab_size), True)
    seen = []
    real = devices.place
    monkeypatch.setattr(loader.devices, "place", lambda t, device, borrowed=False: (seen.append((t.dtype, borrowed)), real(t, device, borrowed))[1])
    w, n = load_slices(d, cfg, ls, "cpu", dtype=torch.bfloat16)
    floats = [b for dt, b in seen if dt.is_floating_point]
    assert floats and all(floats)                                    # a slice in the file's dtype is a view of the map: the rank copies it
    seen.clear()
    w32, n32 = load_slices(d, cfg, ls, "cpu", dtype=torch.float32)
    assert not any(b for dt, b in seen if dt.is_floating_point)      # a conversion is a new tensor already: no second copy
    assert n32 == 2 * n and all(torch.equal(w[k].float(), w32[k]) for k in w)


def test_rss_parts_of_a_linux_process():
    text = "Name:\tpython\nVmRSS:\t 4099000 kB\nRssAnon:\t 2500000 kB\nRssFile:\t 1599000 kB\nRssShmem:\t 0 kB\n"
    assert devices.rss_parts(text) == {"rss_anon_bytes": 2500000 * 1024, "rss_file_bytes": 1599000 * 1024}
    assert devices.rss_parts("Name:\tpython\n") == {} and devices.rss_parts("") == {}


def test_operator_apply_keeps_the_budget_and_the_dtype_the_placement_names():
    from nocturne.engines.torch_tp.operate import Operator
    op = Operator.__new__(Operator)
    op.yaml = {"model": "m", "host_budget_gb": {"a": 3.0}, "stages": [
        {"name": "s0", "layers": [0, 14], "embed": True, "ranks": [{"host": "a", "device": "cpu", "port": 1, "compute_dtype": "float16"}]},
        {"name": "s1", "layers": [14, 28], "lm_head": True, "ranks": [{"host": "b", "device": "cpu", "port": 2},
                                                                         {"host": "b", "device": "mps", "port": 3}]}]}
    op.yaml["allow_mixed_devices"] = True
    op.apply({"a": 5.0, "b": 4.5}, {"a": "float32", "b": "float32"})
    assert op.yaml["host_budget_gb"] == {"a": 3.0, "b": 4.5}         # the placement's own number stays; a host without one gets the measured one
    assert dict(op.placement.host_budget_gb) == {"a": 3.0, "b": 4.5}
    r = [x for stg in op.yaml["stages"] for x in stg["ranks"]]
    assert [x.get("compute_dtype") for x in r] == ["float16", "float32", None]      # a rank's own dtype stays; an mps rank gets none


def test_the_run_card_says_when_a_run_is_not_valid():
    from nocturne.engines.torch_tp import card
    src = (ROOT / "nocturne/engines/torch_tp/card.py").read_text()
    assert 'data["validity"] = rec["validity"]' in src              # only a run that was probed carries the key
    base = {"run_id": "r", "config": {"split": "pp", "options": {}}, "partition": None, "warmup": None}
    warn_of = lambda v: card.validity_warning(dict(base, **({"validity": v} if v is not None else {})))
    assert warn_of(None) == "" and warn_of({"valid": True, "reasons": [], "forced": []}) == ""
    w = warn_of({"valid": False, "reasons": ["pc ran on battery (seen at the start of the run)"], "forced": []})
    assert "Not valid as a measurement" in w and "pc ran on battery" in w
    f = warn_of({"valid": True, "reasons": [], "forced": ["pc ran on battery (seen at the end of the run)"]})
    assert "--allow-battery" in f and "Not valid" not in f


def test_review_fixes_of_the_host_probe(monkeypatch):
    # a part of the light probe that breaks does not take the free RAM with it
    monkeypatch.setattr(hostprobe, "power_and_frequency", lambda notes: (_ for _ in ()).throw(UnicodeDecodeError("utf-8", b"x", 0, 1, "bad")))
    lp = hostprobe.light()
    assert lp["state"] is None and lp["ram"]["available_bytes"] > 0 and any("state could not be read" in n for n in lp["notes"])
    # a dtype without a fast kernel stops at the time budget and says so
    mm = hostprobe.matmul_ms(torch, "cpu", 64, 128, ("float32",), repeats=7, budget_s=0.0)
    assert mm["decode"]["float32"] > 0 and len(mm["cut_short"]) == 2 and "1 timed call" in mm["cut_short"][0]
    assert hostprobe.matmul_ms(torch, "cpu", 64, 128, ("float32",), repeats=3)["cut_short"] == []


def test_a_failed_probe_keeps_a_named_dtype_and_falls_back_to_the_peer_budget(monkeypatch):
    from nocturne.engines.torch_tp import hybrid_run
    y = {"stages": [{"ranks": [{"host": "pc", "device": "cpu"}, {"host": "old", "device": "cpu"}]}]}
    op = FakeOp(y)
    op.peer = lambda h: {"name": h, "backend": "cpu", **({"mem_gb": 16} if h == "pc" else {})}
    monkeypatch.setattr(hostprobe, "run_remote", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("no answer")))
    logs = []
    out = hybrid_run.host_preflight(op, args(compute_dtype="float32"), logs.append)
    budgets, dtypes = op.applied
    assert dtypes == {"pc": "float32", "old": "float32"} and out["compute_dtype"]["pc"]["dtype"] == "float32"
    assert budgets == {"pc": 8.0} and out["budget"]["pc"]["fallback"] is True
    assert any("old has no measured budget and no mem_gb" in l and "NOT checked" in l for l in logs)
    op2 = FakeOp(y)
    op2.peer = op.peer
    hybrid_run.host_preflight(op2, args(compute_dtype="auto"), logs.append)
    assert op2.applied[1] == {} and any("--compute-dtype auto needs the probe" in l for l in logs)


def test_the_measured_budget_is_not_applied_to_a_host_with_a_cuda_rank(monkeypatch):
    from nocturne.engines.torch_tp import hybrid_run
    y = {"stages": [{"ranks": [{"host": "gtx", "device": "cuda"}, {"host": "gtx", "device": "cpu"}, {"host": "pc", "device": "cpu"}]}]}
    op = FakeOp(y)
    monkeypatch.setattr(hostprobe, "run_remote", lambda *a, **k: probe(free=6e9))
    logs = []
    out = hybrid_run.host_preflight(op, args(), logs.append)
    assert set(op.applied[0]) == {"pc"} and out["budget"]["gtx"]["applied"] is False and out["budget"]["pc"]["applied"] is True
    assert any("gtx" in l and "NOT applied" in l and "cuda" in l for l in logs)


def test_record_args_and_the_numerics_of_the_residency_flag():
    from nocturne.engines.torch_tp import hybrid_run
    from nocturne.engines.torch_tp.hybrid_run import PLANNER_ARGS, S13_ARGS
    plain = types.SimpleNamespace(placement="p.yaml", auto=False, dtype="bfloat16", **{k: None for k in PLANNER_ARGS if k != "auto"}, **S13_ARGS)
    got = hybrid_run.record_args(plain)
    assert not set(got) & set(S13_ARGS) and got["placement"] == "p.yaml"        # a run without the new flags: the args of before
    with_flags = types.SimpleNamespace(**{**vars(plain), "resident": "dense", "allow_battery": True})
    assert {k: v for k, v in hybrid_run.record_args(with_flags).items() if k in S13_ARGS} == {"resident": "dense", "allow_battery": True}
    base = {"placement": {"sha256": "abc"}, "args": {"dtype": "bfloat16", "prefill_chunk": 0}, "reduce_dtype": "bfloat16"}
    dense = dict(base, args=dict(base["args"], resident="dense"))
    assert hybrid_run.numerics_of(dense) == hybrid_run.numerics_of(base) + [{"resident": "dense"}]
    assert not hybrid_run.scheduling_only(dense, {"numerics": hybrid_run.numerics_of(base)})


def test_the_search_counts_the_gguf_reader_and_keeps_the_smallest_group():
    from nocturne.engines.torch_tp import autoplan
    from nocturne.engines.torch_tp.plan import GGUF_READER_BYTES
    from nocturne.placement.search import Host, ModelBytes
    pb = autoplan.process_bytes_of(Q15B_Q8)
    assert pb["cpu"] == pb["xpu"] == (200 << 20) + GGUF_READER_BYTES and pb["mps"] == 200 << 20 and pb["cuda"] == 150 << 20
    assert autoplan.process_bytes_of(Q15B) == dict(PROCESS_OVERHEAD)             # safetensors: nothing is added
    assert autoplan.process_bytes_of(Q15B_Q8, "xpu:0") == pb["xpu"]
    one = P(st("s0", (0, 28), [dict(host="a", device="cpu")], embed=True, lm_head=True))
    sp = plan(Q15B_Q8, one)
    assert host_totals(sp, ())["a"]["total"] == sp[0].planned["footprint"] + pb["cpu"]      # the search and the verifier agree
    prof_of = lambda ms: {"kinds": [{"layers": list(range(28)), "decode_ms": ms, "prefill_ms": 0.1}], "head_ms": 1, "embed_ms": 1, "step_ms": 1}
    by_mode = {"pc": {("bfloat16", None): prof_of(9.0), ("float32", "dense"): prof_of(1.0)}}

    def run(hl, mb, w):                     # the fast mode needs three hosts and predicts more; the small mode needs two
        fast = next(h.device for h in hl if h.name == "pc") != "cpu"
        return types.SimpleNamespace(chosen=types.SimpleNamespace(objective=9.0 if fast else 2.0), n_min=3 if fast else 2, candidates=[])
    mb = ModelBytes("m", (1.0,) * 28, 1.0, 1.0, 1.0, 1.0, process_bytes=pb)
    res, _, _, note = autoplan.search_modes(by_mode, [Host("m5", "mps", 10.0), Host("pc", "cpu", 8.0)], {"m5": "mps", "pc": "cpu"},
                                            {"m5": prof_of(0.5), "pc": prof_of(9.0)}, {}, autoplan.Constants(), Q15B_Q8, "bfloat16", run, mb)
    assert res.n_min == 2 and res.chosen.objective == 2.0 and note["pc"]["chosen"] == ("bfloat16", None)


def test_a_profile_of_the_default_mode_keeps_the_keys_of_before():
    from nocturne.engines.torch_tp import profile as prof
    d = Dims(hidden=64, intermediate=128, n_layers=2, n_heads=4, n_kv_heads=2, vocab=512, tied=True)
    out = prof.bench(prof.shape_of(d), "cpu", repeats=2, contend=False)
    assert not {"compute_dtype", "resident"} & set(out)
    assert out["torch_threads"] == torch.get_num_threads()        # in every profile since the review of 8ff99de (M4)
    assert prof.bench(prof.mode_shape(prof.shape_of(d), None, None, 1), "cpu", repeats=2, contend=False)["torch_threads"] == 1
