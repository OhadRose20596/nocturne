#!/usr/bin/env bash
# Start, stop or show the tracker and the worker agent on one host that is both (ADR-011: the Air at home while the requester is away). Needs a join first.
# Usage: bash 18_tracker_host.sh start --name NAME [--port 50080] [--bind ADDR] [--public HOST:PORT] | stop | status   (in Terminal on that host, not over ssh)
set -eu
ROOT="$HOME/.nocturne"
PY="$ROOT/venv/bin/python"
TR="$ROOT/tracker"
AGENT="$ROOT/agent"
MODE="${1:-status}"
[ $# -gt 0 ] && shift
NAME=""
PORT=50080
BIND=""
PUBLIC=""
while [ $# -gt 0 ]; do
  case "$1" in
    --name) shift; NAME="${1:-}" ;;
    --port) shift; PORT="${1:-}" ;;
    --bind) shift; BIND="${1:-}" ;;
    --public) shift; PUBLIC="${1:-}" ;;
    *) echo "unknown option: $1"; exit 2 ;;
  esac
  shift
done
say() { printf '%s\n' "[nocturne] $*"; }
started() { LC_ALL=C ps -p "$1" -o lstart= 2>/dev/null | tr -s ' ' | sed 's/^ //;s/ $//'; }
module() { if [ "$1" = tracker ]; then echo 'nocturne\.tracker'; else echo 'nocturne\.worker_agent'; fi; }
is_ours() { ps -p "$1" -o command= 2>/dev/null | grep -q "$(module "$2")"; }
alive() {
  [ -f "$1/$2.pid" ] || return 1
  pid="$(cat "$1/$2.pid")"
  case "$pid" in ''|*[!0-9]*) return 1 ;; esac
  kill -0 "$pid" 2>/dev/null && is_ours "$pid" "$2"
}
end_pid() {
  kill "$1" 2>/dev/null || true
  n=0
  while kill -0 "$1" 2>/dev/null && [ "$n" -lt 40 ]; do sleep 0.5; n=$((n + 1)); done
  if kill -0 "$1" 2>/dev/null; then kill -9 "$1" 2>/dev/null || true; fi
  say "stopped the $2 (pid $1)"
}
stop_one() {
  if alive "$1" "$2"; then end_pid "$(cat "$1/$2.pid")" "$3"; fi
  rm -f "$1/$2.pid" "$1/$2.start"
  for pid in $(pgrep -u "$(id -u)" -f "$(module "$2")" 2>/dev/null || true); do      # one a pid file no longer names (an earlier start over ssh)
    if is_ours "$pid" "$2"; then end_pid "$pid" "$3 that no pid file named"; fi
  done
}
keep_awake() {
  if [ "$(uname -s)" = Darwin ] && command -v caffeinate >/dev/null 2>&1; then nohup caffeinate -dimsu -w "$1" >/dev/null 2>&1 & fi
}

case "$MODE" in
  stop)
    stop_one "$AGENT" agent "worker agent"
    stop_one "$TR" tracker tracker
    exit 0 ;;
  status)
    for pair in "$TR tracker" "$AGENT agent"; do
      set -- $pair
      if alive "$1" "$2"; then say "$2: running, pid $(cat "$1/$2.pid"), since $(cat "$1/$2.start")"; else say "$2: not running"; fi
    done
    if curl -fsS --max-time 5 "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then say "the tracker answers on 127.0.0.1:$PORT"; else say "nothing answers on 127.0.0.1:$PORT"; fi
    [ -f "$TR/tracker.out" ] && tail -3 "$TR/tracker.out"
    [ -f "$AGENT/agent.out" ] && tail -3 "$AGENT/agent.out"
    exit 0 ;;
  start) ;;
  *) echo "usage: $0 start --name NAME [--port P] [--bind ADDR] [--public HOST:PORT] | stop | status"; exit 2 ;;
esac

if [ -z "$NAME" ]; then say "--name NAME is needed: the name this host is listed under"; exit 2; fi
if [ ! -x "$PY" ] || [ ! -f "$ROOT/src/nocturne/tracker/__main__.py" ]; then
  say "no join was made on this machine ($PY, $ROOT/src/nocturne): join a tracker first (docs/GUEST_JOIN.md)"; exit 1
fi
for f in join.sh page.html; do
  if [ ! -f "$ROOT/src/nocturne/tracker/$f" ]; then say "$ROOT/src/nocturne/tracker/$f is missing: copy it from the repository (nocturne/tracker/$f)"; exit 1; fi
done
if ! "$PY" -c "import fastapi, uvicorn" 2>/dev/null; then
  UV="$(command -v uv 2>/dev/null || true)"
  if [ -z "$UV" ] && [ -x "$ROOT/bin/uv" ]; then UV="$ROOT/bin/uv"; fi
  if [ -z "$UV" ]; then say "the tracker needs fastapi and uvicorn in $ROOT/venv and uv is not on this machine"; exit 1; fi
  say "installing fastapi and uvicorn into $ROOT/venv (the tracker needs them)"
  "$UV" pip install --quiet --python "$PY" fastapi==0.166.0 uvicorn==0.56.0
fi
if [ -z "$BIND" ]; then
  if [ "$(uname -s)" = Darwin ]; then BIND="$(ipconfig getifaddr en0 2>/dev/null || true)"; else BIND="$(hostname -I 2>/dev/null | awk '{print $1}')"; fi
fi
if [ -z "$BIND" ]; then say "no LAN address found: give one with --bind ADDR"; exit 1; fi
mkdir -p "$TR" "$AGENT"
stop_one "$AGENT" agent "worker agent"
stop_one "$TR" tracker tracker
set -- --bind "$BIND" --port "$PORT" --engine-python "$PY" --operator-key "$TR/operator.key"
if [ -n "$PUBLIC" ]; then set -- "$@" --public "$PUBLIC"; fi
PYTHONPATH="$ROOT/src" nohup "$PY" -u -m nocturne.tracker "$@" >> "$TR/tracker.out" 2>&1 &
TPID=$!
echo "$TPID" > "$TR/tracker.pid"
started "$TPID" > "$TR/tracker.start"
keep_awake "$TPID"
n=0
until curl -fsS --max-time 2 "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; do
  n=$((n + 1))
  if [ "$n" -gt 30 ] || ! kill -0 "$TPID" 2>/dev/null; then say "the tracker did not come up; its output:"; tail -20 "$TR/tracker.out"; exit 1; fi
  sleep 1
done
sleep 1
if ! kill -0 "$TPID" 2>/dev/null; then say "the tracker stopped at once (another process answers on port $PORT?); its output:"; tail -20 "$TR/tracker.out"; exit 1; fi
PYTHONPATH="$ROOT/src" nohup "$PY" -u -m nocturne.worker_agent --tracker "127.0.0.1:$PORT" --engine-python "$PY" --name "$NAME" >> "$AGENT/agent.out" 2>&1 &
APID=$!
echo "$APID" > "$AGENT/agent.pid"
started "$APID" > "$AGENT/agent.start"
keep_awake "$APID"
sleep 3
if ! kill -0 "$APID" 2>/dev/null; then say "the agent stopped at once; its output:"; tail -20 "$AGENT/agent.out"; exit 1; fi
say "the tracker runs on $BIND:$PORT and 127.0.0.1:$PORT (pid $TPID, output in $TR/tracker.out)"
say "the worker agent $NAME runs against 127.0.0.1:$PORT (pid $APID, output in $AGENT/agent.out)"
say "the operator key of this tracker is in $TR/operator.key: the requester's machine needs it (docs/INTERNET.md section 3)"
say "whoever reaches $BIND:$PORT reaches the tracker. No sign in; security is deferred by ADR-009"
if [ "$(uname -s)" = Darwin ]; then say "this Mac stays awake while the two processes run (caffeinate)"; fi
