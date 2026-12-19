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
made() { [ -f "$MARK" ] && { grep -q "^made_$1=1\$" "$MARK" || grep -q '^made_root=1$' "$MARK"; }; }
flag() { if [ -e "$2" ]; then echo "made_$1=0"; else echo "made_$1=1"; fi; }
started() { LC_ALL=C ps -p "$1" -o lstart= 2>/dev/null | tr -s ' ' | sed 's/^ //;s/ $//'; }
is_agent() {
  if [ -f "$AGENT/agent.start" ]; then [ -n "$(started "$1")" ] && [ "$(started "$1")" = "$(cat "$AGENT/agent.start")" ]
  else ps -p "$1" -o command= 2>/dev/null | grep -q 'nocturne\.worker_agent'; fi
}
stop_agent() {
  if [ -f "$AGENT/agent.pid" ]; then
    pid="$(cat "$AGENT/agent.pid")"
    case "$pid" in ''|*[!0-9]*) pid="" ;; esac
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      if is_agent "$pid"; then
        kill "$pid" 2>/dev/null || true
        n=0
        while kill -0 "$pid" 2>/dev/null && [ "$n" -lt 40 ]; do sleep 0.5; n=$((n + 1)); done
        if kill -0 "$pid" 2>/dev/null; then kill -9 "$pid" 2>/dev/null || true; fi
        say "stopped the worker agent (pid $pid)"
      else
        say "pid $pid of an old pid file is another process now, not the worker agent: it is left alone"
      fi
    fi
    rm -f "$AGENT/agent.pid" "$AGENT/agent.start"
  fi
}
drop() {
  if [ ! -e "$2" ] && [ ! -L "$2" ]; then return 0; fi
  if made "$1"; then say "removing $3$2 ($(size_of "$2"))"; rm -rf "$2"; else say "kept $2: it was here before the join"; fi
}

if [ "$MODE" = leave ]; then
  if [ ! -f "$MARK" ]; then
    say "nothing to remove: there is no record of a join on this machine ($MARK)."
    say "this script removes only what its own join made, so it removes nothing here"
    exit 0
  fi
  stop_agent
  if [ -x "$PY" ] && [ -d "$ROOT/src/nocturne" ]; then
    PYTHONPATH="$ROOT/src" "$PY" -m nocturne.worker_agent --cleanup --tracker "$TRACKER" 2>&1 | sed 's/^/[nocturne] /' || true
    if [ -f "$AGENT/mappings.json" ] && grep -q '"port"' "$AGENT/mappings.json"; then
      say "your router did not confirm that a port mapping of a run is gone ($AGENT/mappings.json names the port)."
      say "nothing else is removed yet, so that this line can try again: run it once more in a few minutes."
      say "the mapping ends by itself within two hours at the latest, and the line then removes everything"
      exit 1
    fi
  fi
  drop venv "${ROOT:?}/venv" ""
  drop uv "${ROOT:?}/uv" ""
  drop net "${ROOT:?}/net" ""
  if made src; then drop src "${ROOT:?}/src" ""; else drop src_nocturne "${ROOT:?}/src/nocturne" ""; fi
  if made bin; then drop bin "${ROOT:?}/bin" ""
  elif made bin_uv; then say "removing $ROOT/bin/uv"; rm -f "${ROOT:?}/bin/uv" "${ROOT:?}/bin/uvx"
  elif [ -e "$ROOT/bin" ]; then say "kept $ROOT/bin: it was here before the join"; fi
  drop cache "${ROOT:?}/cache" "the slice cache "
  drop cache_cold "${ROOT:?}/cache_cold" "the slice cache "
  drop runs "${ROOT:?}/runs" "the run files "
  if made agent; then say "removing $AGENT"; rm -rf "${AGENT:?}"
  else
    rm -f "$AGENT/agent.pid" "$AGENT/agent.start" "$AGENT/agent.out" "$AGENT/agent.log" "$AGENT/worker.json" "$AGENT/mappings.json" "$AGENT/mappings.json.tmp" "$MARK"
    say "kept $AGENT: it was here before the join (the join's own files in it are removed)"
  fi
  if rmdir "$ROOT" 2>/dev/null; then say "removed $ROOT: nothing of Nocturne is left on this machine"
  else say "left in $ROOT: $(ls -A "$ROOT" | tr '\n' ' ')"; fi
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
if [ ! -f "$MARK" ]; then
  if [ -e "$ROOT/src/nocturne" ] || [ -e "$ROOT/venv" ]; then
    say "$ROOT/src/nocturne or $ROOT/venv is here already and no join of this script made it: nothing is replaced."
    say "move it away, then join again"
    exit 1
  fi
  NEW="$(flag root "$ROOT"; for d in venv src uv bin net cache cache_cold runs agent; do flag "$d" "$ROOT/$d"; done; echo "made_src_nocturne=1"; echo "tracker=$TRACKER")"
  mkdir -p "$AGENT"
  if printf '%s\n' "$NEW" | grep -q '^made_agent=1$'; then chmod 700 "$AGENT"; fi
  printf '%s\n' "$NEW" > "$MARK"
elif ! grep -q '^made_venv=' "$MARK" && ! grep -q '^made_src_nocturne=' "$MARK"; then
  echo "made_src_nocturne=1" >> "$MARK"
fi
mkdir -p "$ROOT/bin" "$ROOT/src"
stop_agent
export UV_PYTHON_INSTALL_DIR="$ROOT/uv/python" UV_CACHE_DIR="$ROOT/uv/cache" UV_NO_PROGRESS=1
UV="$(command -v uv 2>/dev/null || true)"
if [ -z "$UV" ] && [ -x "$ROOT/bin/uv" ]; then UV="$ROOT/bin/uv"; fi
if [ -z "$UV" ]; then
  say "downloading uv (the Python installer) into $ROOT/bin; no shell profile is changed"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$ROOT/bin" sh >/dev/null
  UV="$ROOT/bin/uv"
  if ! grep -q '^made_bin_uv=1$' "$MARK"; then echo "made_bin_uv=1" >> "$MARK"; fi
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
if made src_nocturne; then rm -rf "${ROOT:?}/src/nocturne"
elif [ -e "$ROOT/src/nocturne" ]; then say "$ROOT/src/nocturne was here before the join and is not replaced: move it away, then join again"; exit 1; fi
curl -fsS --max-time 120 "http://$TRACKER/dist/nocturne.tar.gz" | tar -xzf - -C "$ROOT/src"
set -- --tracker "$TRACKER" --engine-python "$PY"
if [ -n "$NAME" ]; then set -- "$@" --name "$NAME"; fi
if [ -n "$NOMAP" ]; then set -- "$@" --no-map; fi
PYTHONPATH="$ROOT/src" nohup "$PY" -u -m nocturne.worker_agent "$@" >> "$AGENT/agent.out" 2>&1 &
PID=$!
echo "$PID" > "$AGENT/agent.pid"
started "$PID" > "$AGENT/agent.start"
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
