#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

HOST="${DUPLEX_WORKER_HOST:-0.0.0.0}"
PORT="${DUPLEX_WORKER_PORT:-8766}"

if [[ -z "${DUPLEX_WORKER_TOKEN:-}" ]]; then
  echo "WARNING: DUPLEX_WORKER_TOKEN is not set; worker API will accept unauthenticated requests on ${HOST}:${PORT}. Set DUPLEX_WORKER_TOKEN before exposing on a shared network." >&2
fi

if [[ -x "$ROOT_DIR/.venv/bin/afterslowly" ]]; then
  exec "$ROOT_DIR/.venv/bin/afterslowly" worker --host "$HOST" --port "$PORT" "$@"
elif command -v afterslowly >/dev/null 2>&1; then
  exec afterslowly worker --host "$HOST" --port "$PORT" "$@"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  exec "$ROOT_DIR/.venv/bin/python" -m afterslowly.runtime.cli worker --host "$HOST" --port "$PORT" "$@"
elif command -v uv >/dev/null 2>&1; then
  exec uv run --no-sync afterslowly worker --host "$HOST" --port "$PORT" "$@"
else
  exec python3 -m afterslowly.runtime.cli worker --host "$HOST" --port "$PORT" "$@"
fi
