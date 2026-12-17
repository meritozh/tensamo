#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${SPLASH_VERSION:-1.8.2}"
TARGET_DIR="$ROOT/engines/splash-bundle"
ARCHIVE="splash-${VERSION}-arm64-macos26.tar.gz"
URL="https://github.com/incoai/splash/releases/download/${VERSION}/${ARCHIVE}"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "==> Downloading Splash ${VERSION} arm64 macOS runtime archive..."
curl -fL "$URL" -o "$TMP_DIR/$ARCHIVE"

echo "==> Extracting into $TARGET_DIR..."
rm -rf "$TARGET_DIR"
mkdir -p "$TARGET_DIR"
tar -xzf "$TMP_DIR/$ARCHIVE" -C "$TARGET_DIR" --strip-components=1

if [[ ! -x "$TARGET_DIR/python/bin/python3" ]]; then
  # Some release tarballs nest files at top level without a wrapper directory
  rm -rf "$TARGET_DIR"
  mkdir -p "$TARGET_DIR"
  tar -xzf "$TMP_DIR/$ARCHIVE" -C "$TARGET_DIR"
fi

echo "==> Verifying bundled Splash runtime..."
"$TARGET_DIR/python/bin/python3" -s -u "$TARGET_DIR/install/launcher.py" --version
echo "==> Bundled Splash runtime ready at $TARGET_DIR"
