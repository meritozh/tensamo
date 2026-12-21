#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "==> Staging macOS HIG app icon..."
"$ROOT/scripts/prepare-icon.sh" macos

if [[ -f "$ROOT/engines/tensa-host/Cargo.toml" ]]; then
  echo "==> Building tensamo-tensa-host..."
  "$ROOT/scripts/build-engines.sh"
fi

echo "==> Packaging Tensamo.app with nsh..."
nsh package --target macos --arch arm64

APP="$ROOT/.nsh/out/Tensamo.app"
ENGINES_RES="$APP/Contents/Resources/engines"
mkdir -p "$ENGINES_RES"

if [[ -x "$ROOT/engines/bin/tensamo-tensa-host" ]]; then
  echo "==> Embedding tensamo-tensa-host into $ENGINES_RES"
  cp "$ROOT/engines/bin/tensamo-tensa-host" "$ENGINES_RES/tensamo-tensa-host"
else
  echo "NOTE: engines/bin/tensamo-tensa-host not found (run scripts/build-engines.sh to embed Tensa)."
fi

if [[ -d "$ROOT/engines/splash-bundle" ]]; then
  echo "==> Embedding bundled Splash runtime into $ENGINES_RES/splash"
  rm -rf "$ENGINES_RES/splash"
  cp -R "$ROOT/engines/splash-bundle" "$ENGINES_RES/splash"
else
  echo "NOTE: engines/splash-bundle not found (run scripts/bundle-splash.sh to embed Splash)."
fi

if [[ -d "$ROOT/magpie-plugin" ]]; then
  PLUGIN_RES="$APP/Contents/Resources/magpie-plugin"
  echo "==> Copying Magpie plugin into $PLUGIN_RES"
  rm -rf "$PLUGIN_RES"
  mkdir -p "$PLUGIN_RES"
  cp "$ROOT/magpie-plugin/package.json" "$ROOT/magpie-plugin/index.mjs" "$ROOT/magpie-plugin/README.md" "$PLUGIN_RES/"
fi

echo "==> Packaged $APP"
