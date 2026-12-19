# Part 6, S0: what is at Lior's home (2026-12-19 11:16, read from the machines)

| name | device | memory | backend | power | network | LAN address |
|---|---|---|---|---|---|---|
| m5 | Apple M5 GPU (mps) | 25.8 GB unified | Metal, torch 2.14.1 | AC, 91 percent | Wi-Fi 802.11ac, channel 52 (5 GHz, 80 MHz), 650 Mbit/s; three Ethernet adapters known to macOS, none connected | 10.100.102.201 |
| lior | NVIDIA RTX 2000 Ada laptop GPU, 8188 MiB, 0 MiB used | 29.3 GB RAM in WSL | CUDA, torch 2.14.1+cu130, WSL2 mirrored networking | **battery, 62 percent** | Wi-Fi 866.7 Mbit/s (Qualcomm FastConnect 6900); Windows lists no wired adapter | 10.100.102.224 |
| lior2 | NVIDIA GeForce RTX 2050, 4.3 GB | 8.2 GB RAM in WSL | CUDA, torch 2.14.1+cu130, WSL2 with its own inner network | AC | not read (no way to ask Windows there) | 172.29.176.175, inside WSL only |

- `lior2` is the new machine. It was already joined when S0 started. The three code hashes of `lior` and `lior2` equal the M5's and the Air's.
- The M5 reaches `lior` over ssh on this LAN (port 2222, the host key the M5 already held from the preparation at Ohad's home; the three key types match). There is no ssh to `lior2`.
- `lior` idle: GPU in state P4, 1455 MHz, 9.6 W.
- `lior2` cannot be dialed from the LAN: its address is inside WSL. It can dial out.
- Wired: no machine has a wired link now. Whether an adapter and cables are in the home is Ohad's to say.

Memory of one rank, from the engine's planner: qwen2.5-1.5b-bf16 3,256 MB (weights 3,087, KV 117, workspace 52); qwen2.5-7b-bf16 15,582 MB (weights 15,231, KV 235, workspace 116).
