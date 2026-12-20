#!/usr/bin/env bash
set -euo pipefail

# Creates and trusts a persistent self-signed local Code Signing certificate
# ("DuplexVoice Local Dev") in your macOS login keychain so rebuilt copies of
# DuplexVoice.app keep the same Designated Requirement and macOS Microphone TCC
# permission does not re-prompt on every rebuild.

CERT_NAME="${DUPLEX_LOCAL_CERT_NAME:-DuplexVoice Local Dev}"
KEYCHAIN="${DUPLEX_KEYCHAIN_PATH:-$HOME/Library/Keychains/login.keychain-db}"
DAYS_VALID="${DUPLEX_LOCAL_CERT_DAYS:-3650}"

if ! command -v security >/dev/null 2>&1; then
  echo "[create_local_signing_cert] ERROR: macOS 'security' CLI not found." >&2
  exit 1
fi

# Prefer macOS built-in LibreSSL (/usr/bin/openssl) so PKCS#12 cipher defaults stay
# 100% compatible with `security import` (OpenSSL 3 defaults require -legacy).
if [[ -x "/usr/bin/openssl" ]]; then
  OPENSSL_BIN="/usr/bin/openssl"
else
  OPENSSL_BIN="$(command -v openssl)"
fi

if [[ -z "${OPENSSL_BIN:-}" ]]; then
  echo "[create_local_signing_cert] ERROR: 'openssl' not found." >&2
  exit 1
fi

find_valid_hash() {
  security find-identity -v -p codesigning "$KEYCHAIN" 2>/dev/null \
    | awk -v name="\"$CERT_NAME\"" 'index($0, name) > 0 { print $2; exit }'
}

EXISTING_VALID="$(find_valid_hash)"
if [[ -n "$EXISTING_VALID" ]]; then
  echo "[create_local_signing_cert] Valid signing identity already exists: \"$CERT_NAME\" ($EXISTING_VALID)"
  echo "[create_local_signing_cert] Nothing to do. ./scripts/build_macos_app.sh will auto-detect it."
  exit 0
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/duplex-codesign.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

OPENSSL_CFG="$TMP_DIR/codesign.cnf"
KEY_PEM="$TMP_DIR/key.pem"
CERT_PEM="$TMP_DIR/cert.pem"
P12_FILE="$TMP_DIR/cert.p12"
P12_PASS="duplex-local-dev-import"

EXISTING_UNTRUSTED="$(
  security find-identity -p codesigning "$KEYCHAIN" 2>/dev/null \
    | awk -v name="\"$CERT_NAME\"" 'index($0, name) > 0 { print $2; exit }'
)"

if [[ -n "$EXISTING_UNTRUSTED" ]]; then
  echo "[create_local_signing_cert] Found existing untrusted identity \"$CERT_NAME\" ($EXISTING_UNTRUSTED) in $KEYCHAIN."
  echo "[create_local_signing_cert] Exporting certificate to mark it trusted for Code Signing (macOS will prompt once)..."
  security find-certificate -c "$CERT_NAME" -p "$KEYCHAIN" > "$CERT_PEM"
else
  cat > "$OPENSSL_CFG" <<EOF
[req]
distinguished_name = req_dn
x509_extensions = v3_codesign
prompt = no

[req_dn]
CN = $CERT_NAME

[v3_codesign]
basicConstraints = critical, CA:false
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
subjectKeyIdentifier = hash
EOF

  echo "[create_local_signing_cert] Generating 10-year self-signed Code Signing certificate \"$CERT_NAME\"..."
  "$OPENSSL_BIN" req -x509 -newkey rsa:2048 -nodes \
    -keyout "$KEY_PEM" \
    -out "$CERT_PEM" \
    -days "$DAYS_VALID" \
    -sha256 \
    -config "$OPENSSL_CFG" >/dev/null 2>&1

  if "$OPENSSL_BIN" pkcs12 -help 2>&1 | grep -q -- "-legacy"; then
    "$OPENSSL_BIN" pkcs12 -export -legacy \
      -inkey "$KEY_PEM" \
      -in "$CERT_PEM" \
      -out "$P12_FILE" \
      -passout "pass:$P12_PASS" >/dev/null 2>&1
  else
    "$OPENSSL_BIN" pkcs12 -export \
      -inkey "$KEY_PEM" \
      -in "$CERT_PEM" \
      -out "$P12_FILE" \
      -passout "pass:$P12_PASS" >/dev/null 2>&1
  fi

  echo "[create_local_signing_cert] Importing identity into $KEYCHAIN..."
  security import "$P12_FILE" \
    -k "$KEYCHAIN" \
    -P "$P12_PASS" \
    -T /usr/bin/codesign \
    -T /usr/bin/security >/dev/null
fi

echo "[create_local_signing_cert] Marking \"$CERT_NAME\" trusted for Code Signing (approve the macOS prompt once)..."
security add-trusted-cert -p codeSign -k "$KEYCHAIN" "$CERT_PEM"

NEW_VALID="$(find_valid_hash)"
if [[ -z "$NEW_VALID" ]]; then
  echo "[create_local_signing_cert] WARNING: Certificate imported, but not yet listed as valid by 'security find-identity -v -p codesigning'." >&2
  echo "[create_local_signing_cert] Open Keychain Access -> login -> \"$CERT_NAME\" -> Trust -> Code Signing = Always Trust." >&2
  exit 1
fi

echo "[create_local_signing_cert] Ready! Persistent local signing identity installed:"
echo "  $NEW_VALID \"$CERT_NAME\""
echo ""
echo "Next, rebuild & install once (future rebuilds will keep Microphone permission automatically):"
echo "  ./scripts/build_macos_app.sh release && ditto macos/dist/DuplexVoice.app /Applications/DuplexVoice.app"
