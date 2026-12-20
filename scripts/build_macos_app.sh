#!/usr/bin/env bash
set -euo pipefail

# Pre-flight: require Swift 6.0+ (Xcode 16+ Command Line Tools)
if ! command -v swift >/dev/null 2>&1; then
  echo "[build_macos_app] ERROR: swift toolchain not found. Install Xcode 16+ Command Line Tools (Swift 6.0+)." >&2
  exit 1
fi

SWIFT_VERSION_LINE="$(swift --version 2>&1 | head -n 1)"
SWIFT_MAJOR="$(echo "$SWIFT_VERSION_LINE" | sed -nE 's/.*Swift version ([0-9]+)\.[0-9]+.*/\1/p')"
if [[ -z "$SWIFT_MAJOR" || "$SWIFT_MAJOR" -lt 6 ]]; then
  echo "[build_macos_app] ERROR: Swift 6.0+ (Xcode 16+ CLT) is required, found: $SWIFT_VERSION_LINE" >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MACOS_DIR="$ROOT_DIR/macos"
CONFIG="${1:-${BUILD_CONFIG:-release}}" # debug | release
APP_NAME="AfterSlowly"
APP_BUNDLE="$MACOS_DIR/dist/${APP_NAME}.app"
CONTENTS_DIR="$APP_BUNDLE/Contents"
MACOS_BIN_DIR="$CONTENTS_DIR/MacOS"

echo "[build_macos_app] Building Swift package ($CONFIG) with $SWIFT_VERSION_LINE ..."
swift build --package-path "$MACOS_DIR" -c "$CONFIG"

BIN_DIR="$(swift build --package-path "$MACOS_DIR" -c "$CONFIG" --show-bin-path)"
BUILT_BIN="$BIN_DIR/DuplexVoiceApp"

if [[ ! -x "$BUILT_BIN" ]]; then
  echo "[build_macos_app] ERROR: built binary not found at $BUILT_BIN" >&2
  exit 1
fi

rm -rf "$APP_BUNDLE"
mkdir -p "$MACOS_BIN_DIR"
cp "$BUILT_BIN" "$MACOS_BIN_DIR/DuplexVoiceApp"
cp "$MACOS_DIR/Resources/Info.plist" "$CONTENTS_DIR/Info.plist"

# Stamp current project root for local checkout builds so AfterSlowly.app can auto-launch
# `afterslowly` even without an active-instance pointer. Skip on portable release artifacts.
/usr/libexec/PlistBuddy -c "Delete :DuplexProjectRoot" "$CONTENTS_DIR/Info.plist" >/dev/null 2>&1 || true
if [[ "${AFTERSLOWLY_RELEASE_BUNDLE:-0}" != "1" ]]; then
  /usr/libexec/PlistBuddy -c "Add :DuplexProjectRoot string $ROOT_DIR" "$CONTENTS_DIR/Info.plist"
fi

# Sign the bundle using:
#   1. Explicit AFTERSLOWLY_CODESIGN_IDENTITY / DUPLEX_CODESIGN_IDENTITY if provided
#   2. Auto-detected persistent local certificate ("DuplexVoice Local Dev") if installed & trusted
#   3. Auto-detected "Apple Development:" certificate in Keychain (local non-release builds)
#   4. Graceful fallback to ad-hoc signing ("-") for zero-setup open-source builds
DEFAULT_LOCAL_CERT_NAME="${DUPLEX_LOCAL_CERT_NAME:-DuplexVoice Local Dev}"
SIGN_IDENTITY="${AFTERSLOWLY_CODESIGN_IDENTITY:-${DUPLEX_CODESIGN_IDENTITY:-}}"
SIGN_DESC=""

if [[ -z "$SIGN_IDENTITY" ]] && command -v security >/dev/null 2>&1; then
  IDENTITIES_OUT="$(security find-identity -v -p codesigning 2>/dev/null || true)"
  DETECTED_HASH="$(
    printf '%s\n' "$IDENTITIES_OUT" \
      | awk -v name="\"$DEFAULT_LOCAL_CERT_NAME\"" 'index($0, name) > 0 { print $2; exit }'
  )"
  if [[ -n "$DETECTED_HASH" ]]; then
    SIGN_IDENTITY="$DETECTED_HASH"
    SIGN_DESC="$DEFAULT_LOCAL_CERT_NAME ($DETECTED_HASH)"
  elif [[ "${AFTERSLOWLY_RELEASE_BUNDLE:-0}" != "1" ]]; then
    DEV_LINE="$(
      printf '%s\n' "$IDENTITIES_OUT" \
        | awk 'index($0, "\"Apple Development:") > 0 { print; exit }'
    )"
    if [[ -n "$DEV_LINE" ]]; then
      SIGN_IDENTITY="$(printf '%s\n' "$DEV_LINE" | awk '{ print $2 }')"
      DEV_NAME="$(printf '%s\n' "$DEV_LINE" | sed -nE 's/.*"([^"]+)".*/\1/p')"
      SIGN_DESC="${DEV_NAME:-Apple Development} ($SIGN_IDENTITY)"
    fi
  fi
fi

if [[ -z "$SIGN_IDENTITY" ]]; then
  SIGN_IDENTITY="-"
  SIGN_DESC="ad-hoc (-)"
elif [[ -z "$SIGN_DESC" ]]; then
  SIGN_DESC="$SIGN_IDENTITY"
fi

if command -v codesign >/dev/null 2>&1; then
  echo "[build_macos_app] Signing app bundle with: $SIGN_DESC"
  if [[ "$SIGN_IDENTITY" == "-" ]]; then
    codesign --force --deep --sign - "$APP_BUNDLE"
    echo "[build_macos_app] Tip: Run ./scripts/create_local_signing_cert.sh once so macOS Microphone permission persists across rebuilds."
  else
    codesign --force --deep --timestamp=none --sign "$SIGN_IDENTITY" "$APP_BUNDLE"
  fi
  codesign --verify --deep --strict "$APP_BUNDLE"
fi

echo "[build_macos_app] Built app bundle: $APP_BUNDLE"
