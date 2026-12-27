#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "==> Staging macOS HIG app icon..."
"$ROOT/scripts/prepare-icon.sh" macos

echo "==> Checking Apple Metal Toolchain for embedded Tensa..."
if ! xcrun -f metal >/dev/null 2>&1 || ! xcodebuild -showComponent MetalToolchain 2>/dev/null | grep -Eiq 'status:[[:space:]]*installed([[:space:]]|$)'; then
  echo "ERROR: Apple Metal Toolchain is required to compile Tensa's Metal shaders."
  echo "Install it once with:"
  echo "  xcodebuild -downloadComponent MetalToolchain"
  exit 1
fi

echo "==> Packaging Tensamo.app with nsh..."
nsh package --target macos --arch arm64

APP="$ROOT/.nsh/out/Tensamo.app"

if [[ -d "$ROOT/magpie-plugin" ]]; then
  PLUGIN_RES="$APP/Contents/Resources/magpie-plugin"
  echo "==> Copying Magpie plugin into $PLUGIN_RES"
  rm -rf "$PLUGIN_RES"
  mkdir -p "$PLUGIN_RES"
  cp "$ROOT/magpie-plugin/package.json" "$ROOT/magpie-plugin/index.mjs" "$ROOT/magpie-plugin/README.md" "$PLUGIN_RES/"
fi

echo "==> Packaged $APP"
