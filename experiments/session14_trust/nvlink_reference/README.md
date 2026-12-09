# NVLink reference (session 14, B8). Ready, not run

Nothing here was run. Nothing was rented. Ohad and Lior decide whether to rent a machine.

## The question

Our TP between homes is slow. Is that the network, or our implementation? On one machine with two NVIDIA GPUs joined by NVLink the network is as good as it gets. If our TP2 there is close to a reference TP implementation, our all-reduce is implemented right and the home runs are bound by the network. That is the Megatron rule: TP inside a fast domain only.

## What the script runs

`run.sh`, on the rented machine, from the repository root:

1. Checks: two GPUs, the NVLink state (`nvidia-smi nvlink --status`), torch with CUDA, the model folder.
2. Writes a peers file for this one host (loopback, two devices) and three placements: one rank, TP2 and PP2 on Qwen2.5 7B Instruct bf16.
3. Our engine: every placement three times with `--timeline` and the standard workload (`experiments/session11_measure/workload_w1.json`), one warm-up request.
4. The all-reduce floor on loopback (`arfloor`, section B7).
5. vLLM, if it is installed: `vllm serve` with `--tensor-parallel-size 2` and then with one GPU, the same prompts through `vllm_client.py`, greedy, the same token counts. The script first checks that the installed `vllm serve --help` lists the flag, and stops that half if it does not.

The script installs nothing. The setup below is done by hand first.

## Before the run, by hand

- A machine with two GPUs of at least 24 GB each and NVLink between them. Check with `nvidia-smi nvlink --status`: links must be up. Two GPUs on PCIe without NVLink are a different experiment; say so in the result.
- `git clone` this repository, `git pull`, and a Python with torch for CUDA. Note the torch version in the result: the Macs run 2.14.1 and 2.15.0.
- The model: `hf download Qwen/Qwen2.5-7B-Instruct --local-dir ~/models/hf/Qwen2.5-7B-Instruct` (15.2 GB).
- vLLM in its own environment, so its torch does not replace ours: `uv venv ~/vllm-env && ~/vllm-env/bin/pip install vllm`. Set `VLLM=~/vllm-env/bin/vllm`.
- Read `docs/LEARNING_RESOURCES.md` for the vLLM link first (rule 2 of `CLAUDE.md`).

## What to read from the result

| number | where | meaning |
|---|---|---|
| tokens per second of one rank, TP2, PP2 | `runs/NV_*/record.json`, `throughput` | our engine on a fast link |
| critical compute and the wait of a TP rank | `run_card.html`, `tpcost` | how much of a TP token is not compute even on NVLink |
| the all-reduce floor | `arfloor.json` | 56 exchanges with no model, on loopback |
| vLLM tokens per second, TP2 and one GPU | `vllm_tp2.json`, `vllm_tp1.json` | the reference |

Two cautions for whoever reads the numbers.

- Our engine moves a partial sum through the host: device to host, TCP on loopback, host to device. It does not use NVLink at all. vLLM uses NCCL, which does. So the comparison says how far a TCP all-reduce through the host is from a device to device all-reduce. It does not say NVLink makes our engine faster.
- vLLM batches and uses its own kernels. Compare the ratio TP2 over one GPU inside each engine, not the absolute tokens per second across engines.

## Security

The ranks bind to 127.0.0.1. vLLM is started with `--host 127.0.0.1`. No port is opened to the network. Security is deferred by ADR-009, not forgotten.
