#!/usr/bin/env bash
# Join this machine to a Nocturne tracker as a worker, or leave again; served by the tracker at /join (docs/GUEST_JOIN.md).
# Usage: curl -fsSL http://TRACKER/join | bash          Leave: curl -fsSL http://TRACKER/join | bash -s -- --leave
set -eu
TRACKER="__TRACKER__"
ROOT="$HOME/.nocturne"
AGENT="$ROOT/agent"
MARK="$AGENT/joined.env"
PY="$ROOT/venv/bin/python"
TORCH="__TORCH__"
PACKAGES="torch==$TORCH numpy safetensors psutil httpx pyyaml miniupnpc"
MODE=join
NAME=""
NOMAP=""
while [ $# -gt 0 ]; do
  case "$1" in
    --leave) MODE=leave ;;
    --name) shift; NAME="${1:-}" ;;
    --no-map) NOMAP=1 ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
  shift
done
say() { printf '%s\n' "[nocturne] $*"; }
size_of() { if [ -e "$1" ]; then du -sh "$1" 2>/dev/null | cut -f1; else echo "0"; fi; }
stop_agent() {
  if [ -f "$AGENT/agent.pid" ]; then
    pid="$(cat "$AGENT/agent.pid")"
    case "$pid" in ''|*[!0-9]*) pid="" ;; esac
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      n=0
      while kill -0 "$pid" 2>/dev/null && [ "$n" -lt 40 ]; do sleep 0.5; n=$((n + 1)); done
      if kill -0 "$pid" 2>/dev/null; then kill -9 "$pid" 2>/dev/null || true; fi
      say "stopped the worker agent (pid $pid)"
    fi
    rm -f "$AGENT/agent.pid"
  fi
}

if [ "$MODE" = leave ]; then
  if [ ! -d "$ROOT" ]; then say "nothing to remove: $ROOT does not exist"; exit 0; fi
  stop_agent
  if [ -x "$PY" ] && [ -d "$ROOT/src/nocturne" ]; then
    PYTHONPATH="$ROOT/src" "$PY" -m nocturne.worker_agent --cleanup 2>&1 | sed 's/^/[nocturne] /' || true
  fi
  made_cache=0; made_runs=0
  if [ -f "$MARK" ]; then
    if grep -q '^made_cache=1$' "$MARK"; then made_cache=1; fi
    if grep -q '^made_runs=1$' "$MARK"; then made_runs=1; fi
  fi
  for d in venv src uv bin net; do
    if [ -e "$ROOT/$d" ]; then say "removing $ROOT/$d ($(size_of "$ROOT/$d"))"; rm -rf "${ROOT:?}/$d"; fi
  done
  for d in cache cache_cold; do
    if [ -e "$ROOT/$d" ]; then
      if [ "$made_cache" = 1 ]; then say "removing the slice cache $ROOT/$d ($(size_of "$ROOT/$d"))"; rm -rf "${ROOT:?}/$d"
      else say "kept $ROOT/$d: it was here before the join"; fi
    fi
  done
  if [ -e "$ROOT/runs" ]; then
    if [ "$made_runs" = 1 ]; then say "removing the run files $ROOT/runs ($(size_of "$ROOT/runs"))"; rm -rf "${ROOT:?}/runs"
    else say "kept $ROOT/runs: it was here before the join"; fi
  fi
  if [ -e "$AGENT" ]; then say "removing $AGENT"; rm -rf "$AGENT"; fi
  if rmdir "$ROOT" 2>/dev/null; then say "removed $ROOT: nothing of Nocturne is left on this machine"
  else say "left in $ROOT (it was here before the join): $(ls -A "$ROOT" | tr '\n' ' ')"; fi
  exit 0
fi

OS="$(uname -s)"
case "$OS" in Darwin|Linux) ;; *) say "this script runs on macOS and Linux (WSL2 included); this is $OS"; exit 1 ;; esac
for tool in curl tar; do
  if ! command -v "$tool" >/dev/null 2>&1; then say "$tool is needed and is not installed"; exit 1; fi
done
mkdir -p "$HOME"
FREE_KB="$(df -Pk "$HOME" | awk 'NR==2 {print $4}')"
if [ "${FREE_KB:-0}" -lt 4000000 ]; then say "less than 4 GB free in $HOME: the install and the weights need more"; exit 1; fi
if [ -z "$TORCH" ]; then
  say "this tracker does not know the coordinator's torch version, so nothing is installed."
  say "its operator starts it with --torch VERSION or --engine-python PATH"
  exit 1
fi
say "tracker: http://$TRACKER   install folder: $ROOT   no sudo, no Remote Login, no ssh key"
if ! curl -fsS --max-time 15 "http://$TRACKER/healthz" >/dev/null; then say "the tracker at $TRACKER does not answer"; exit 1; fi
had_root=0; had_cache=0; had_runs=0
if [ -d "$ROOT" ]; then had_root=1; fi
if [ -d "$ROOT/cache" ]; then had_cache=1; fi
if [ -d "$ROOT/runs" ]; then had_runs=1; fi
mkdir -p "$AGENT" "$ROOT/bin" "$ROOT/src"
chmod 700 "$AGENT"
if [ ! -f "$MARK" ]; then
  { echo "made_root=$((1 - had_root))"; echo "made_cache=$((1 - had_cache))"; echo "made_runs=$((1 - had_runs))"; echo "tracker=$TRACKER"; } > "$MARK"
fi
stop_agent
export UV_PYTHON_INSTALL_DIR="$ROOT/uv/python" UV_CACHE_DIR="$ROOT/uv/cache" UV_NO_PROGRESS=1
UV="$(command -v uv 2>/dev/null || true)"
if [ -z "$UV" ] && [ -x "$ROOT/bin/uv" ]; then UV="$ROOT/bin/uv"; fi
if [ -z "$UV" ]; then
  say "downloading uv (the Python installer) into $ROOT/bin; no shell profile is changed"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$ROOT/bin" sh >/dev/null
  UV="$ROOT/bin/uv"
fi
T0="$(date +%s)"
if [ ! -x "$PY" ]; then
  say "creating the Python environment $ROOT/venv (Python 3.12)"
  "$UV" venv --quiet --python 3.12 "$ROOT/venv"
fi
say "installing: $PACKAGES (torch $TORCH is the coordinator's version and the large one; this can take a few minutes)"
# shellcheck disable=SC2086
"$UV" pip install --quiet --python "$PY" $PACKAGES
HAVE="$("$PY" -c 'import torch; print(torch.__version__.split("+")[0])' 2>/dev/null || true)"
if [ "$HAVE" != "$TORCH" ]; then say "torch ${HAVE:-none} is installed, the coordinator runs $TORCH: not joining"; exit 1; fi
say "torch $HAVE: the same version as the coordinator"
say "fetching the engine and the agent from the tracker"
rm -rf "$ROOT/src/nocturne"
curl -fsS --max-time 120 "http://$TRACKER/dist/nocturne.tar.gz" | tar -xzf - -C "$ROOT/src"
set -- --tracker "$TRACKER"
if [ -n "$NAME" ]; then set -- "$@" --name "$NAME"; fi
if [ -n "$NOMAP" ]; then set -- "$@" --no-map; fi
PYTHONPATH="$ROOT/src" nohup "$PY" -u -m nocturne.worker_agent "$@" >> "$AGENT/agent.out" 2>&1 &
PID=$!
echo "$PID" > "$AGENT/agent.pid"
if [ "$OS" = Darwin ] && command -v caffeinate >/dev/null 2>&1; then
  nohup caffeinate -dimsu -w "$PID" >/dev/null 2>&1 &
  say "this Mac stays awake while the agent runs (caffeinate, it ends with the agent)"
fi
sleep 3
if ! kill -0 "$PID" 2>/dev/null; then say "the agent stopped at once; its output:"; tail -20 "$AGENT/agent.out"; exit 1; fi
say "done in $(( $(date +%s) - T0 )) s. What changed on this machine:"
say "  $ROOT/venv ($(size_of "$ROOT/venv")), $ROOT/src ($(size_of "$ROOT/src")), $ROOT/uv ($(size_of "$ROOT/uv")), $AGENT (logs)"
say "  one process: the worker agent, pid $PID. It only makes outbound connections to $TRACKER."
say "  model weights arrive later in $ROOT/cache, when a run uses this machine."
if [ -z "$NOMAP" ]; then
  say "  during a run the agent asks your router to forward the run's port to this machine (UPnP or NAT-PMP) and removes it after."
  say "  to join without that, add: -s -- --no-map"
fi
if [ "$OS" = Darwin ]; then
  say "  macOS may ask to allow incoming connections for Python. Allow gives the fastest path. Deny also works: the run then goes through the relay."
fi
say "live page: http://$TRACKER/"
say "to leave and remove everything: curl -fsSL http://$TRACKER/join | bash -s -- --leave"
