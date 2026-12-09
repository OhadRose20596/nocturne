#!/usr/bin/env bash
# Session 14 B8: our engine (one rank, TP2, PP2) and vLLM TP2 on one machine with two NVLink GPUs. Not run yet; see README.md.
# Usage: PY=~/venv/bin/python MODEL_DIR=~/models/hf/Qwen2.5-7B-Instruct [VLLM=~/vllm-env/bin/vllm] bash experiments/session14_trust/nvlink_reference/run.sh
set -u
PY="${PY:-python3}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Qwen2.5-7B-Instruct}"
VLLM="${VLLM:-}"
D=experiments/session14_trust/nvlink_reference
OUT="$D/out"
W=experiments/session11_measure/workload_w1.json
HOST="$(hostname -s)"
mkdir -p "$OUT/placements"

n_gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
if [ "$n_gpu" -lt 2 ]; then echo "need two GPUs, found $n_gpu"; exit 1; fi
nvidia-smi --query-gpu=index,name,memory.total --format=csv > "$OUT/gpus.csv"
nvidia-smi nvlink --status > "$OUT/nvlink.txt" 2>&1 || echo "nvidia-smi nvlink failed: no NVLink on this machine?" | tee -a "$OUT/nvlink.txt"
"$PY" -c "import torch; assert torch.cuda.device_count() >= 2, torch.cuda.device_count(); print('torch', torch.__version__)" | tee "$OUT/torch.txt" || exit 1
[ -f "$MODEL_DIR/config.json" ] || { echo "no model in $MODEL_DIR"; exit 1; }

cat > "$OUT/peers.yaml" <<YAML
models:
  qwen2.5-7b-bf16: {torch_model: "$MODEL_DIR", quant: bf16, engine: torch_tp}
peers:
  nv:
    host: $HOST
    ssh: null
    backend: cuda
    os: linux
    python: $PY
    bind: 127.0.0.1
YAML

head_yaml() {
  printf 'model: qwen2.5-7b-bf16\ncoordinator: {host: nv}\nreduce_dtype: float32\nmax_seq_len: 4096\nprefill_max: 256\ngranule: 128\nstages:\n'
}
{ head_yaml; printf '  - name: s0\n    layers: [0, 28]\n    embed: true\n    lm_head: true\n    ranks:\n      - {host: nv, device: "cuda:0", port: 50070}\n'; } > "$OUT/placements/NV_one.yaml"
{ head_yaml; printf '  - name: s0\n    layers: [0, 28]\n    embed: true\n    lm_head: true\n    ranks:\n      - {host: nv, device: "cuda:0", port: 50070}\n      - {host: nv, device: "cuda:1", port: 50071}\n'; } > "$OUT/placements/NV_tp2.yaml"
{ head_yaml; printf '  - name: s0\n    layers: [0, 14]\n    embed: true\n    ranks:\n      - {host: nv, device: "cuda:0", port: 50070}\n  - name: s1\n    layers: [14, 28]\n    lm_head: true\n    ranks:\n      - {host: nv, device: "cuda:1", port: 50071}\n'; } > "$OUT/placements/NV_pp2.yaml"

run() {
  id="$1"; pl="$2"
  if [ -f "$OUT/runs/$id/record.json" ]; then echo "== $id exists, skipped"; return 0; fi
  echo "== $id"
  "$PY" -m nocturne.engines.torch_tp.hybrid_run --placement "$OUT/placements/$pl.yaml" --peers "$OUT/peers.yaml" --session-dir "$OUT" \
    --run-id "$id" --timeline --warmup 1 --workload "$W" --network loopback --no-ship-weights > "$OUT/$id.out" 2>&1
  echo "   exit $?"
}
for pl in NV_one NV_tp2 NV_pp2; do
  for r in 1 2 3; do run "${pl}_r$r" "$pl"; done
done
for r in 1 2 3; do
  "$PY" -m nocturne.engines.torch_tp.tpcost "$OUT/runs/NV_tp2_r$r" > "$OUT/tpcost_NV_tp2_r$r.txt" 2>&1
done
"$PY" -m nocturne.engines.torch_tp.arfloor --peer 127.0.0.1 --hidden 3584 --count 56 --repeats 50 --out "$OUT/arfloor.json" > "$OUT/arfloor.out" 2>&1

if [ -z "$VLLM" ]; then echo "VLLM is not set: the vLLM half is skipped"; exit 0; fi
if ! "$VLLM" serve --help 2>/dev/null | grep -q -- "--tensor-parallel-size"; then
  echo "this vllm has no --tensor-parallel-size in 'vllm serve --help': the vLLM half is skipped"; exit 0
fi
vllm_run() {
  tp="$1"; gpus="$2"
  CUDA_VISIBLE_DEVICES="$gpus" "$VLLM" serve "$MODEL_DIR" --host 127.0.0.1 --port 50079 --dtype bfloat16 --tensor-parallel-size "$tp" \
    --served-model-name ref > "$OUT/vllm_tp$tp.log" 2>&1 &
  pid=$!
  for _ in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:50079/v1/models && break; sleep 5; done
  for r in 1 2 3; do
    "$PY" "$D/vllm_client.py" --url http://127.0.0.1:50079 --model ref --workload "$W" --out "$OUT/vllm_tp${tp}_r$r.json"
  done
  kill "$pid"; wait "$pid" 2>/dev/null
}
vllm_run 2 0,1
vllm_run 1 0
echo "done: $OUT"
