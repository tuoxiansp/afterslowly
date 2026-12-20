#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -n "${DUPLEX_INSTANCE_DIR:-}" ]]; then
  cd "$DUPLEX_INSTANCE_DIR"
elif [[ -f "$PWD/config.json" ]]; then
  : # Stay in the caller's instance directory.
elif [[ -z "${DUPLEX_CONFIG_FILE:-}" && -f "$ROOT_DIR/.duplex-voice/config.json" ]]; then
  cd "$ROOT_DIR/.duplex-voice"
else
  cd "$ROOT_DIR"
fi

HOST="${DUPLEX_HOST:-127.0.0.1}"
PORT="${DUPLEX_PORT:-8765}"

if [[ -x "$ROOT_DIR/.venv/bin/afterslowly" ]]; then
  exec "$ROOT_DIR/.venv/bin/afterslowly" start --host "$HOST" --port "$PORT" "$@"
elif command -v afterslowly >/dev/null 2>&1; then
  exec afterslowly start --host "$HOST" --port "$PORT" "$@"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  exec "$ROOT_DIR/.venv/bin/python" -m afterslowly.runtime.cli start --host "$HOST" --port "$PORT" "$@"
elif command -v uv >/dev/null 2>&1; then
  exec uv run --no-sync afterslowly start --host "$HOST" --port "$PORT" "$@"
else
  exec python3 -m afterslowly.runtime.cli start --host "$HOST" --port "$PORT" "$@"
fi
