# Learning Resources

Rule (from the supervisor): every tool or technology that requires learning gets an entry here *before* we use it. Tag: **[must]** read before touching the tool · **[should]** read during the relevant PoC · **[background]** thesis literature.

Format: `- [tag] Title — why it matters for us. URL`

## 1. BitTorrent (the model we are copying)

- [must] **BEP 3 — The BitTorrent Protocol Specification.** The original spec: tracker, announce, choking, rarest-first. Short; read it whole. https://www.bittorrent.org/beps/bep_0003.html
- [should] **BEP 52 — BitTorrent v2.** Per-file hash trees; relevant to how we might hash model shards. https://www.bittorrent.org/beps/bep_0052.html
- [should] **BEP 5 — DHT Protocol.** How BitTorrent dropped the tracker. We are *not* doing this; read to justify why in the thesis. https://www.bittorrent.org/beps/bep_0005.html
- [background] Cohen, *Incentives Build Robustness in BitTorrent* (2003). The tit-for-tat paper. http://bittorrent.org/bittorrentecon.pdf
- [background] Legout et al., *Rarest First and Choke Algorithms Are Enough* (IMC 2006). Empirical validation of the two core mechanisms. https://arxiv.org/abs/cs/0609026
- [background] *Clustering and Sharing Incentives in BitTorrent Systems.* https://arxiv.org/pdf/cs/0703107

## 2. llama.cpp — RPC, devices, multi-GPU

- [must] **RPC backend README** (`tools/rpc/README.md`). Architecture diagram, `ggml-rpc-server` flags (`--device`, `-c` cache, `-H`, `-p`, `--mem`), RDMA note, the "never on an open network" warning. https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md
- [must] **Multi-GPU guide** (`docs/multi-gpu.md`). `--split-mode`, `--tensor-split`, `--device`, `--list-devices`, `--main-gpu`; pipeline vs tensor parallel trade-off. https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md
- [must] **Build guide** (`docs/build.md`). CMake flags for Metal, CUDA, Vulkan, RPC. https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md
- [should] **llama-server README.** The OpenAI-compatible HTTP API the requester will expose. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- [should] **llama-bench** (`tools/llama-bench/README.md`). Our measurement instrument; understand `pp` vs `tg`. https://github.com/ggml-org/llama.cpp/tree/master/tools/llama-bench
- [should] **GGUF format spec.** Needed to write the model manifest (layer count, tensor sizes). https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
- [should] Arm Learning Path, *Distributed inference with llama.cpp* — a worked two-node RPC walk-through. https://learn.arm.com/learning-paths/servers-and-cloud-computing/distributed-inference-with-llama-cpp/
- [background] DeepWiki, *Multi-GPU and Distributed Inference* in llama.cpp — code-level explanation. https://deepwiki.com/ggml-org/llama.cpp/8.4-multi-gpu-and-distributed-inference

## 3. GPU backends

- [must] Apple, **Metal overview** — what Metal is, one page. https://developer.apple.com/metal/
- [should] Apple, **Creating threads and threadgroups** — the dispatch model; explains why "choosing a core" is not exposed. https://developer.apple.com/documentation/metal/creating-threads-and-threadgroups
- [should] DeepWiki, **Metal Backend (Apple)** in llama.cpp — how ggml maps ops to Metal kernels. https://deepwiki.com/ggml-org/llama.cpp/5.2-metal-backend-(apple)
- [should] *Tuning llama.cpp on Apple Silicon: 7 flags.* Practical. https://medium.com/@michael.hannecke/tuning-llama-cpp-on-apple-silicon-843f37a6c3dc
- [must] NVIDIA, **CUDA C++ Programming Guide** — chapters 1–3 only (programming model, device selection). https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- [should] NVIDIA, `CUDA_VISIBLE_DEVICES` and env vars. https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#env-vars
- [background] Apple, **Metal Shading Language Specification** — only if we ever write a kernel. https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf

## 4. DOCA / RDMA (stretch only)

- [should] NVIDIA, **DOCA overview** — read once to be able to say precisely why it is out of scope. https://developer.nvidia.com/networking/doca
- [should] NVIDIA Technical Blog, *Developing Applications with BlueField DPU and DOCA Libraries.* https://developer.nvidia.com/blog/developing-applications-with-bluefield-dpu-and-doca-libraries/
- [background] RDMA / libibverbs programming intro (RDMAmojo). https://www.rdmamojo.com/

## 5. Distributed LLM inference — prior art (literature review core)

- [must] Borzunov et al., **Petals: Collaborative Inference and Fine-tuning of Large Models** (2022). The closest system; DHT-based, client routes through servers. Session 6: related work for hybrid placement; every server holds whole blocks (pipeline stages only), so a node smaller than one block cannot take part. https://arxiv.org/abs/2209.01188
- [must] Borzunov et al., **Distributed Inference and Fine-tuning of LLMs Over The Internet** (NeurIPS 2023). Fault tolerance and load balancing under churn — our O6 baseline. https://arxiv.org/abs/2312.08361
- [must] Li et al., **Prima.cpp: Fast 30–70B LLM Inference on Heterogeneous and Low-Resource Home Clusters** (2025). Piped-ring parallelism + Halda layer-to-device assignment — the placement algorithm to compare against. https://arxiv.org/abs/2504.08791
- [should] **exo** (exo-explore). Peer-to-peer, auto-discovery, ring memory-weighted partitioning, no master. The "no coordinator" alternative. https://github.com/exo-explore/exo
- [should] **Petals repository** — read `server/block_selection.py` for how servers pick which blocks to serve (rarest-first analog). https://github.com/bigscience-workshop/petals
- [must] Shoeybi et al., **Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism** (2019). Column and row splits of attention and MLP, and the vocab parallel embedding and output head; the split the torch_tp engine uses in session 6. https://arxiv.org/abs/1909.08053
- [must] **vLLM, `QKVParallelLinear` (source)**: how a tensor parallel group larger than the number of KV heads replicates KV heads (`num_kv_head_replicas`); the reference for session 6 KV head replication. https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/linear.py
- [should] Mei et al., **Helix: Distributed Serving of LLMs via Max-Flow on Heterogeneous GPUs** (2024). Placement as an optimization problem. https://arxiv.org/abs/2406.01566
- [should] **HexGen-2** — heterogeneous serving, placement via graph partitioning. https://arxiv.org/abs/2502.07903
- [background] Kwon et al., **vLLM / PagedAttention** (2023). KV-cache management background. https://arxiv.org/abs/2309.06180
- [background] **hivemind** — the DHT library under Petals. https://learning-at-home.github.io/
- [background] Anderson, **BOINC: A Platform for Volunteer Computing** (2019). The volunteer-computing lineage. https://arxiv.org/abs/1903.01699

## 6. Networking and infrastructure

- [must] **Tailscale docs — quickstart.** Our private mesh for anything beyond one LAN. https://tailscale.com/kb/1017/install
- [should] Tailscale, *How NAT traversal works.* Explains why we do not build this ourselves. https://tailscale.com/blog/how-nat-traversal-works
- [should] **FastAPI** — tracker HTTP service. https://fastapi.tiangolo.com/
- [should] **SQLite** — tracker state. https://www.sqlite.org/docs.html
- [background] **iroh** — if we ever go tracker-less over WAN. https://github.com/n0-computer/iroh
- [should] **Apple, Thunderbolt Bridge** — direct Mac-to-Mac network over a Thunderbolt cable; our fast-link diagnostic point. https://support.apple.com/guide/mac-help/mchlp2712/mac
- [must] **frp (fast reverse proxy)** — relay through the tracker host for workers behind NAT or CGNAT; candidate for the O5 connectivity ladder (ADR-009). https://github.com/fatedier/frp
- [should] **miniupnpc / UPnP IGD** — ask a home router to map a port automatically, as BitTorrent clients do. https://miniupnp.tuxfamily.org/
- [should] **bore** — one-command public TCP tunnel for quick WAN tests without our own server. https://github.com/ekzhang/bore
- [should] **DuckDNS** — free dynamic DNS for a worker behind a home router with port forwarding. https://www.duckdns.org/
- [should] **Microsoft, WSL2 networking** — mirrored mode and port forwarding so a worker inside WSL2 is reachable. https://learn.microsoft.com/windows/wsl/networking
- [must] **BitTorrent protocol specification (BEP 3), the handshake and the tracker**: the first bytes of every peer connection carry the info hash, and a peer drops a connection whose hash it does not serve. Our job token handshake follows it (session 14, `docs/INTERNET.md`). https://www.bittorrent.org/beps/bep_0003.html
- [must] **miniupnpc, the Python module (`miniupnpc.UPnP`: `discover`, `selectigd`, `externalipaddress`, `addportmapping`, `deleteportmapping`)**: the worker agent asks the home router for a port mapping with it (session 14, `nocturne/net/portmap.py`). https://github.com/miniupnp/miniupnp/tree/master/miniupnpc
- [must] **RFC 6886, NAT Port Mapping Protocol (NAT-PMP)**: the 12 byte UDP request to the gateway on port 5351, the lifetime and the renewal at half of it. Our own small client speaks it for routers without UPnP. https://www.rfc-editor.org/rfc/rfc6886
- [should] **RFC 6887, Port Control Protocol (PCP)**: the successor of NAT-PMP on the same port. A PCP router answers a NAT-PMP request with "unsupported version", which our client reports; a PCP client is not built. https://www.rfc-editor.org/rfc/rfc6887
- [must] **Uvicorn, running programmatically (`uvicorn.Config`, `uvicorn.Server.serve(sockets=...)`)**: the tracker runs its FastAPI application inside its own asyncio loop, behind the one public port that also carries the relay. https://www.uvicorn.org/#running-programmatically
- [must] **Python asyncio streams (`asyncio.start_server`, `StreamReader`, `StreamWriter.drain`)**: the relay splices two connections with them, with back pressure. https://docs.python.org/3/library/asyncio-stream.html
- [should] **RFC 8445 (ICE), sections 2 and 6: candidates and connectivity checks**: the idea behind our ladder, start on a path that always works and move to a direct one when a check passes. We do not implement ICE. https://www.rfc-editor.org/rfc/rfc8445
- [background] **RFC 6598, the shared address space 100.64.0.0/10 (CGNAT)**: how the agent guesses that a router's outside address is not public. https://www.rfc-editor.org/rfc/rfc6598

## 7. Tooling

- [must] **Claude Code docs** — how we develop in this repo. https://docs.claude.com/en/docs/claude-code/overview
- [should] `CLAUDE.md` best practices. https://docs.claude.com/en/docs/claude-code/memory
- [should] Hugging Face, **GGUF model hub** (`ggml-org` and `bartowski` quantizations). https://huggingface.co/models?library=gguf
- [must] Hugging Face, **CLI installation and downloads** — install `hf` with Homebrew on macOS or inside a Python virtual environment; download the exact GGUF file. https://huggingface.co/docs/huggingface_hub/en/guides/cli

## 8. Measurement tools (nocturne/bench)

- [must] **iperf3 user manual** — bandwidth between requester and worker before every bench run (`iperf3 -s` on the peer, `-J` for JSON). https://iperf.fr/iperf-doc.php
- [must] **tcpdump man page** — bytes and packets on the worker port during decode; needs sudo on macOS. We use `-nn -q -tt -l` and a `tcp port` filter. https://www.tcpdump.org/manpages/tcpdump.1.html
- [should] **Apple, powermetrics (man page)** — GPU active residency on Apple Silicon at 100 ms; needs sudo. https://www.unix.com/man-page/osx/1/powermetrics/
- [should] **NVIDIA, nvidia-smi documentation** — `--query-gpu=utilization.gpu -lms 100` for the CUDA worker. https://docs.nvidia.com/deploy/nvidia-smi/index.html
- [should] **uv** — Python environment and dependency manager used for the bench venv (`uv venv --python 3.12`). https://docs.astral.sh/uv/
- [should] **distributed-llama (README)** — external tensor-parallel engine over TCP for row B of the bench matrix; its own weight format (q40) and tokenizer, measured against its own BASELINE, never a stand-in for TP inside llama.cpp. https://github.com/b4rtaz/distributed-llama
- [should] **llama-server README, speculative decoding and timings** — `--model-draft`, `--spec-draft-n-max`, and the `timings` object we read per request. https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md
- [must] **PyTorch, MPS backend** — the Metal device for `torch` on the Macs; which ops exist, and the CPU fallback env var for the ones that do not. Used by the own tensor parallel engine (cell B1t). https://docs.pytorch.org/docs/stable/notes/mps.html
- [must] **Transformers, Qwen2 model code and GGUF loading** — the reference forward pass our sharded blocks must match, and `gguf_file=` for loading row A's exact Q4_K_M weights. https://huggingface.co/docs/transformers/en/model_doc/qwen2
- [must] **safetensors, `safe_open` and tensor slicing** — load one shard of a weight without materializing the whole file; each rank reads only its slice. https://huggingface.co/docs/safetensors/en/api/torch
- [must] **matplotlib, stacked bar charts** (`bar(..., bottom=)`) — the session 5 memory edge figures (per node model, KV and compute against the capacity line). https://matplotlib.org/stable/gallery/lines_bars_and_markers/bar_stacked.html
- [must] **PyTorch, `torch.mps.set_per_process_memory_fraction`**: caps one process's MPS allocations; session 6 uses it to enforce a rank's memory budget (checked first by a probe that allocates above the cap). https://docs.pytorch.org/docs/stable/generated/torch.mps.set_per_process_memory_fraction.html
- [must] **gguf-py (llama.cpp `gguf-py`, pinned at 1e7bcf3)**: `GGUFReader` for the header and tensor table, `gguf.quants.dequantize` as the independent reference our own torch dequant is tested against. https://github.com/ggml-org/llama.cpp/tree/master/gguf-py
- [must] **RFC 4330, Simple Network Time Protocol (SNTP)**: the four timestamps and the offset and delay formulas. `scripts/17_timesync.sh` and the engine's clock exchange use the same formula (session 10). https://www.rfc-editor.org/rfc/rfc4330
- [must] **chrony, `chronyc tracking`** and **`timedatectl timesync-status`**: the offset the OS reports on Linux and WSL2. macOS uses `sntp` (`man sntp`). https://chrony-project.org/doc/4.5/chronyc.html
- [should] **Microsoft, `w32tm`**: Windows time service status and resync. WSL2 takes its clock from Windows. https://learn.microsoft.com/en-us/windows-server/networking/windows-time-service/windows-time-service-tools-and-settings
- [must] **psutil**: CPU time per host and per process, and bytes per network interface, read as cumulative counters by the session 10 sampler. https://psutil.readthedocs.io/en/latest/
- [must] **Trace Event Format (Chrome JSON), opened by Perfetto**: the format of `trace.json` written by the session 10 recorder. Open it at ui.perfetto.dev. https://perfetto.dev/docs/getting-started/other-formats
- [must] **TCP keepalive (Linux `tcp(7)`: `SO_KEEPALIVE`, `TCP_KEEPIDLE`, `TCP_KEEPINTVL`, `TCP_KEEPCNT`; macOS names the first one `TCP_KEEPALIVE`)**: the kernel probes an idle connection and fails the socket when the peer stops answering. Every engine link sets it (`transport.keepalive`), after idle links died on the home Wi-Fi in session 11. https://man7.org/linux/man-pages/man7/tcp.7.html
- [must] **PyTorch, Getting Started on Intel GPU (`torch.xpu`)**: which Intel GPUs and operating systems the XPU device supports, the wheel index (`whl/xpu`) and the availability check. Session 13 adds `xpu` as a device of our engine for a worker with an Intel integrated GPU. https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html
- [should] **PyTorch, CPU threading (`torch.set_num_threads`, intra-op threads)**: how many threads one matrix product uses. Session 13 measures a CPU rank at several thread counts. https://docs.pytorch.org/docs/stable/notes/cpu_threading_torchscript_inference.html
- [should] **Linux `/proc/meminfo` (`MemAvailable`) and psutil `virtual_memory().available`**: the free RAM a new process can take without swapping. The shared RAM budget of a cpu or xpu host starts from it (session 13). https://man7.org/linux/man-pages/man5/proc_meminfo.5.html
- [must] **PyTorch, `torch.distributed` with the gloo backend (`init_process_group`, `all_reduce`)**: the collective a reference tensor parallel run uses on CPU tensors over TCP. Session 14 (`arfloor`) times the same exchange over gloo and over our transport, as an outside reference for the all-reduce floor. Nothing is installed: the half is skipped when the installed torch has no gloo. https://docs.pytorch.org/docs/stable/distributed.html
- [must] **Node.js, the `vm` module (`vm.createContext`, `vm.runInContext`)**: runs `lanes.js` outside a browser against a canvas that records every drawing call, so a test checks what the lanes draw at a given zoom and what a tooltip says (session 14 review, `tests/bench/lanes_harness.js`). The test is skipped on a machine with no `node`. https://nodejs.org/api/vm.html
- [should] **vLLM, distributed inference (`--tensor-parallel-size`)**: a reference tensor parallel implementation on GPUs of one machine. The NVLink script of session 14 (`experiments/session14_trust/nvlink_reference/`, not run) compares our TP2 with it on the same model. Check the flag with `vllm serve --help` on the machine first. https://docs.vllm.ai/en/latest/serving/parallelism_scaling.html
- [must] **Okabe and Ito, Color Universal Design (the eight color set)**: a palette chosen so that readers with the common color vision deficiencies can tell the colors apart. Session 14 takes the request colors from it. https://jfly.uni-koeln.de/color/
- [must] **Machado, Oliveira and Fernandes 2009, "A Physiologically-based Model for Simulation of Color Vision Deficiency"**: the 3 by 3 matrices on linear RGB that simulate protanopia, deuteranopia and tritanopia. `nocturne/engines/torch_tp/palette_check.py` applies them (severity 1.0) and measures the difference between neighbours, with no package to install. https://www.inf.ufrgs.br/~oliveira/pubs_files/CVD_Simulation/CVD_Simulation.html
- [should] **Chrome, headless mode (`--headless --screenshot --window-size`)**: renders a local page to a PNG file with no window. Session 14 part 2 uses it for the two timeline pictures of `experiments/session14_trust/FOR_CHEN.md`, so both come from the same page code at the same size. https://developer.chrome.com/docs/chromium/headless
- [must] **Li, Song, Chen, Li, Liu, Tallent and Barker 2019, "Evaluating Modern GPU Interconnect: PCIe, NVLink, NV-SLI, NVSwitch and GPUDirect"** (arXiv 1903.04611, section III-A1): the start-up latency of a message between two directly linked GPUs over NVLink is about 9 µs on a DGX-1 (P100 and V100). Session 14 part 6 takes the NVLink class point of the T3 chart from it and from the next entry. https://arxiv.org/abs/1903.04611
- [must] **Shen, Korzh, Bachan and others 2026, "Every µs Matters: Achieving Near Speed-of-Light Latency in GPU Collectives"** (arXiv 2607.16100, section I and figure 1; most authors are at NVIDIA): a small message all-reduce on four GB200 GPUs takes 11.0 µs with the ring of NCCL and 2.37 µs with their low latency kernel. So "NVLink class" on the T3 chart is 2 to 11 µs per all-reduce; the chart marks 5 µs. The paper gives no number for a message of a few kilobytes on two GPUs in its text, only in a figure. https://arxiv.org/abs/2607.16100
- [should] **Apple, powermetrics, the `gpu_power` and `cpu_power` samplers**: the GPU's active clock and the share of time at each clock step, per sample. Session 14 part 6 reads them every 20 ms beside the wait series on the M5 (`tp_close/t1_pm.py`); it needs sudo, which is Ohad's to give. Same man page as the entry above.
- [should] **NVIDIA, nvidia-smi `--query-gpu=clocks.sm,clocks.mem,pstate,power.draw` and `-lgc` / `-rgc`**: the GPU clock per sample, and a lock of the clock range from an administrator shell on Windows. Session 14 part 6 samples the clock every 20 ms beside the wait series and locks it for the kept awake runs. Check the fields with `nvidia-smi --help-query-gpu`. https://docs.nvidia.com/deploy/nvidia-smi/index.html

---

### Adding an entry

Before you run a new tool for the first time: add one `[must]` link here, commit, then run the tool. If you cannot find a source worth linking, that is a signal the tool is not well enough documented to rely on.
- [must] **MDN, Pointer events (`pointerdown`, `pointermove`, `setPointerCapture`, `touch-action`)**: one set of events for mouse, pen and touch. Session 14 part 7 moves the lanes of `lanes.js` to them, so a drag works with a finger, and `touch-action: pan-y` leaves a vertical swipe to the page. https://developer.mozilla.org/en-US/docs/Web/API/Pointer_events
- [must] **MDN, Content-Security-Policy: `sandbox` and `default-src`**: a response header that runs a page as a document of its own, with its scripts and with no access to the site that served it. The tracker serves a run page with `sandbox allow-scripts; default-src 'none'` (session 14 part 7, `docs/INTERNET.md` section 14), so a pushed page cannot call the tracker. https://developer.mozilla.org/en-US/docs/Web/HTTP/Headers/Content-Security-Policy/sandbox
- [should] **GitHub Docs, limits of GitHub Pages and of file sizes**: a site of at most 1 GB and a file of at most 100 MB. The reason the explorer site cuts the data of a run into text parts of 15 MB (`nocturne/dashboard/site.py`). https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits
