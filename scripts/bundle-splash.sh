#!/usr/bin/env bash
# Downloads and bundles the self-contained Splash arm64 macOS runtime into engines/splash-bundle.
# Idempotent: skips downloading when the requested version is already bundled and verified.
# Pass --force (or FORCE=1) to force a re-download.
set -euo pipefail

FORCE="${FORCE:-0}"
for arg in "$@"; do
  if [[ "$arg" == "--force" || "$arg" == "-f" ]]; then
    FORCE=1
  fi
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${SPLASH_VERSION:-1.8.2}"
TARGET_DIR="$ROOT/engines/splash-bundle"
STAMP_FILE="$TARGET_DIR/.bundled-version"
ARCHIVE="splash-${VERSION}-arm64-macos26.tar.gz"
URL="https://github.com/incoai/splash/releases/download/${VERSION}/${ARCHIVE}"

is_splash_ready() {
  [[ -x "$TARGET_DIR/python/bin/python3" && -f "$TARGET_DIR/install/launcher.py" ]] || return 1
  if [[ -f "$STAMP_FILE" ]] && [[ "$(cat "$STAMP_FILE")" == "$VERSION" ]]; then
    return 0
  fi
  # Backfill stamp for an already-extracted matching bundle without re-downloading.
  if "$TARGET_DIR/python/bin/python3" -s -u "$TARGET_DIR/install/launcher.py" --version 2>/dev/null | grep -qF "$VERSION"; then
    printf '%s\n' "$VERSION" > "$STAMP_FILE"
    return 0
  fi
  return 1
}

if [[ "$FORCE" != "1" ]] && is_splash_ready; then
  echo "✓ Splash ${VERSION} already bundled at ${TARGET_DIR}."
  exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "==> Downloading Splash ${VERSION} arm64 macOS runtime archive..."
curl -fL "$URL" -o "$TMP_DIR/$ARCHIVE"

echo "==> Extracting into $TARGET_DIR..."
STAGE_DIR="$TMP_DIR/stage"
mkdir -p "$STAGE_DIR"
tar -xzf "$TMP_DIR/$ARCHIVE" -C "$STAGE_DIR" --strip-components=1

if [[ ! -x "$STAGE_DIR/python/bin/python3" ]]; then
  # Some release tarballs nest files at top level without a wrapper directory
  rm -rf "$STAGE_DIR"
  mkdir -p "$STAGE_DIR"
  tar -xzf "$TMP_DIR/$ARCHIVE" -C "$STAGE_DIR"
fi

echo "==> Verifying bundled Splash runtime..."
"$STAGE_DIR/python/bin/python3" -s -u "$STAGE_DIR/install/launcher.py" --version
printf '%s\n' "$VERSION" > "$STAGE_DIR/.bundled-version"

rm -rf "$TARGET_DIR"
mkdir -p "$(dirname "$TARGET_DIR")"
mv "$STAGE_DIR" "$TARGET_DIR"
echo "==> Bundled Splash runtime ready at $TARGET_DIR"
