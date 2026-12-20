#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_CONFIG="${1:-${BUILD_CONFIG:-release}}"

"$ROOT_DIR/scripts/build_macos_app.sh" "$BUILD_CONFIG"

APP_BUNDLE="$ROOT_DIR/macos/dist/AfterSlowly.app"

# Stop any previously running desktop instance so the freshly rebuilt bundle takes effect immediately.
if pgrep -x DuplexVoiceApp >/dev/null 2>&1; then
  echo "[run_desktop] Stopping previous AfterSlowly instance..."
  pkill -x DuplexVoiceApp || true
  sleep 0.4
fi

echo "[run_desktop] Launching $APP_BUNDLE ..."
open "$APP_BUNDLE"
