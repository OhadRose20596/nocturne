#!/bin/bash
# Idle link cases between this host and one peer, all at once: with and without TCP keepalive, both connect directions.
# Usage: [PORT_BASE=50171] idle_pair.sh <ssh target> <peer python> <peer address> [idle seconds, default 390] ; prints one JSON line per end
set -u
TARGET="$1"; RPY="$2"; RADDR="$3"; IDLE="${4:-390}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-$HOME/dev/nocturne-torch/bin/python}"
ME="${ME_ADDR:-$(ipconfig getifaddr en0 2>/dev/null || hostname -I | awk '{print $1}')}"
OUT="$(mktemp -t idle_pair.XXXXXX)"
B="${PORT_BASE:-50171}"
remote() {
  ssh -o BatchMode=yes -o ConnectTimeout=10 "$TARGET" \
    "if command -v caffeinate >/dev/null 2>&1; then caffeinate -i $RPY - $*; else $RPY - $*; fi" < "$HERE/idle_link.py" >> "$OUT" 2>&1 &
}
here() { "$PY" "$HERE/idle_link.py" "$@" >> "$OUT" 2>&1 & }
peer_connects() { # port first keep
  here serve --addr "$ME" --port "$1" --idle "$IDLE" --first "$2" --keep "$3"
  sleep 1
  remote connect --addr "$ME" --port "$1" --idle "$IDLE" --first "$2" --keep "$3"
}
peer_accepts() { # port first keep
  remote serve --addr "$RADDR" --port "$1" --idle "$IDLE" --first "$2" --keep "$3"
  sleep 4
  here connect --addr "$RADDR" --port "$1" --idle "$IDLE" --first "$2" --keep "$3"
}
echo "this host $ME, peer $TARGET at $RADDR, idle $IDLE s, $(date '+%Y-%m-%d %H:%M:%S')"
peer_connects $((B + 0)) serve none
peer_connects $((B + 1)) serve tcp
peer_connects $((B + 2)) connect tcp
peer_accepts $((B + 3)) serve none
peer_accepts $((B + 4)) serve tcp
peer_accepts $((B + 5)) connect tcp
wait
sort "$OUT"
rm -f "$OUT"
