#!/usr/bin/env bash
# Builds engines/bin/tensamo-tensa-host (linking meritozh/tensa dev branch as a Rust library).
# Idempotent: skips rebuilding when the binary exists and all source/lockfile inputs are unchanged.
# Pass --force (or FORCE=1) to refresh meritozh/tensa dev in Cargo.lock and force a rebuild.
set -euo pipefail

FORCE="${FORCE:-0}"
for arg in "$@"; do
  if [[ "$arg" == "--force" || "$arg" == "-f" ]]; then
    FORCE=1
  fi
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HOST_DIR="$ROOT/engines/tensa-host"
OUT_DIR="$ROOT/engines/bin"
OUT_BIN="$OUT_DIR/tensamo-tensa-host"
STAMP_FILE="$OUT_DIR/.tensa-host.sha256"
SCRIPT_SELF="$ROOT/scripts/build-engines.sh"
mkdir -p "$OUT_DIR"

compute_stamp() {
  (
    cd "$ROOT"
    {
      echo "script:$(shasum -a 256 "scripts/build-engines.sh" | awk '{print $1}')"
      echo "cargo:$(shasum -a 256 "engines/tensa-host/Cargo.toml" | awk '{print $1}')"
      if [[ -f "engines/tensa-host/Cargo.lock" ]]; then
        echo "lock:$(shasum -a 256 "engines/tensa-host/Cargo.lock" | awk '{print $1}')"
      fi
      find "engines/tensa-host/src" -type f | LC_ALL=C sort | while IFS= read -r f; do
        echo "src:${f}:$(shasum -a 256 "$f" | awk '{print $1}')"
      done
    } | shasum -a 256 | awk '{print $1}'
  )
}

bin_newer_than_inputs() {
  [[ -x "$OUT_BIN" ]] || return 1
  local f
  for f in "$HOST_DIR/Cargo.toml" "$HOST_DIR/Cargo.lock"; do
    [[ -f "$f" && "$f" -nt "$OUT_BIN" ]] && return 1
  done
  while IFS= read -r f; do
    [[ "$f" -nt "$OUT_BIN" ]] && return 1
  done < <(find "$HOST_DIR/src" -type f)
  return 0
}

CURRENT_STAMP="$(compute_stamp)"

if [[ "$FORCE" != "1" && -x "$OUT_BIN" ]]; then
  if [[ -f "$STAMP_FILE" ]] && [[ "$(cat "$STAMP_FILE")" == "$CURRENT_STAMP" ]]; then
    echo "✓ ${OUT_BIN} is up to date."
    exit 0
  fi
  if [[ ! -f "$STAMP_FILE" ]] && bin_newer_than_inputs; then
    printf '%s\n' "$CURRENT_STAMP" > "$STAMP_FILE"
    echo "✓ ${OUT_BIN} is up to date."
    exit 0
  fi
fi

echo "==> Checking Apple Metal Toolchain for tensamo-tensa-host..."
if ! xcrun -f metal >/dev/null 2>&1 || ! xcodebuild -showComponent MetalToolchain 2>/dev/null | grep -q "installed"; then
  echo "ERROR: Apple Metal Toolchain is required to compile Tensa's Metal shaders."
  echo "Install it once with:"
  echo "  xcodebuild -downloadComponent MetalToolchain"
  exit 1
fi

if [[ "$FORCE" == "1" && -f "$HOST_DIR/Cargo.lock" ]]; then
  echo "==> Refreshing meritozh/tensa dev branch in Cargo.lock..."
  cargo update --manifest-path "$HOST_DIR/Cargo.toml" tensa
fi

echo "==> Building tensamo-tensa-host (links meritozh/tensa dev branch directly as a Rust library)..."
cargo build --release --manifest-path "$HOST_DIR/Cargo.toml"

BIN="$HOST_DIR/target/release/tensamo-tensa-host"
if [[ ! -f "$BIN" ]]; then
  BIN="${CARGO_TARGET_DIR:-$HOME/.cargo/targets/shared-deps}/release/tensamo-tensa-host"
fi

TMP_BIN="${OUT_BIN}.tmp.$$"
trap 'rm -f "$TMP_BIN"' EXIT
cp "$BIN" "$TMP_BIN"
chmod +x "$TMP_BIN"
mv -f "$TMP_BIN" "$OUT_BIN"
printf '%s\n' "$(compute_stamp)" > "$STAMP_FILE"
echo "==> Installed $OUT_BIN"
