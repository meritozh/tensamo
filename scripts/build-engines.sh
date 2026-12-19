#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT/engines/bin"
mkdir -p "$OUT_DIR"

echo "==> Checking Apple Metal Toolchain for tensamo-tensa-host..."
if ! xcrun -f metal >/dev/null 2>&1 || ! xcodebuild -showComponent MetalToolchain 2>/dev/null | grep -q "installed"; then
  echo "ERROR: Apple Metal Toolchain is required to compile Tensa's Metal shaders."
  echo "Install it once with:"
  echo "  xcodebuild -downloadComponent MetalToolchain"
  exit 1
fi

echo "==> Building tensamo-tensa-host (links meritozh/tensa dev branch directly as a Rust library)..."
cargo build --release --manifest-path "$ROOT/engines/tensa-host/Cargo.toml"

BIN="$ROOT/engines/tensa-host/target/release/tensamo-tensa-host"
if [[ ! -f "$BIN" ]]; then
  BIN="${CARGO_TARGET_DIR:-$HOME/.cargo/targets/shared-deps}/release/tensamo-tensa-host"
fi

cp "$BIN" "$OUT_DIR/tensamo-tensa-host"
chmod +x "$OUT_DIR/tensamo-tensa-host"
echo "==> Installed $OUT_DIR/tensamo-tensa-host"
