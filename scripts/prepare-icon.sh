#!/usr/bin/env bash
# Stages the macOS HIG 1024x1024 squircle app icon at apple/build/app-icon.png
# for `nsh package` and `apple-ship` pre_build_macos hooks.
set -euo pipefail

FORCE="${FORCE:-0}"
PLATFORM="${1:-${APPLE_SHIP_PLATFORM:-macos}}"

if [[ "$PLATFORM" == "--force" || "$PLATFORM" == "-f" ]]; then
  FORCE=1
  PLATFORM="${APPLE_SHIP_PLATFORM:-macos}"
fi

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC_ICON="${ROOT_DIR}/assets/app-icon.png"
BUILD_DIR="${ROOT_DIR}/apple/build"
MACOS_ICON="${BUILD_DIR}/macos/app-icon.png"
STAGED_ICON="${BUILD_DIR}/app-icon.png"
SCRIPT_SELF="${ROOT_DIR}/scripts/prepare-icon.sh"

if [[ ! -f "$SRC_ICON" ]]; then
  echo "✗ Missing source icon: ${SRC_ICON}" >&2
  exit 1
fi

mkdir -p "${BUILD_DIR}/macos"

if [[ "$PLATFORM" == "ios" ]]; then
  if [[ ! -f "$STAGED_ICON" ]] || ! cmp -s "$SRC_ICON" "$STAGED_ICON"; then
    cp -f "$SRC_ICON" "$STAGED_ICON"
  fi
  echo "✓ Staged iOS icon -> ${STAGED_ICON}"
  exit 0
fi

NEEDS_BUILD=0
if [[ "$FORCE" == "1" || ! -f "$MACOS_ICON" || "$SRC_ICON" -nt "$MACOS_ICON" || "$SCRIPT_SELF" -nt "$MACOS_ICON" ]]; then
  NEEDS_BUILD=1
fi

if [[ "$NEEDS_BUILD" == "1" ]]; then
  echo "→ Generating macOS HIG squircle icon -> ${MACOS_ICON}..."
  SWIFT_CACHE="${SWIFT_MODULE_CACHE_PATH:-/tmp/tensamo-swift-module-cache}"
  mkdir -p "$SWIFT_CACHE"
  TMP_OUT="${MACOS_ICON}.tmp.$$"
  trap 'rm -f "$TMP_OUT"' EXIT

  xcrun swift -module-cache-path "$SWIFT_CACHE" - "$SRC_ICON" "$TMP_OUT" <<'SWIFT'
import Foundation
import CoreGraphics
import ImageIO
import QuartzCore
import UniformTypeIdentifiers

let srcURL = URL(fileURLWithPath: CommandLine.arguments[1])
let dstURL = URL(fileURLWithPath: CommandLine.arguments[2])

guard let src = CGImageSourceCreateWithURL(srcURL as CFURL, nil),
      let cgSrc = CGImageSourceCreateImageAtIndex(src, 0, nil),
      let srgb = CGColorSpace(name: CGColorSpace.sRGB),
      let ctx = CGContext(
        data: nil, width: 1024, height: 1024,
        bitsPerComponent: 8, bytesPerRow: 0, space: srgb,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
      ) else {
    fputs("Failed to initialize icon rendering\n", stderr)
    exit(1)
}

ctx.interpolationQuality = .high

let root = CALayer()
root.frame = CGRect(x: 0, y: 0, width: 1024, height: 1024)
root.contentsScale = 1.0

// macOS HIG icon grid: 824x824 continuous squircle centered in 1024x1024 canvas
let iconRect = CGRect(x: 100, y: 100, width: 824, height: 824)
let radius: CGFloat = 213.5

let shadow = CALayer()
shadow.frame = iconRect
shadow.cornerRadius = radius
shadow.cornerCurve = .continuous
shadow.backgroundColor = CGColor(colorSpace: srgb, components: [0, 0, 0, 1])
shadow.shadowColor = CGColor(colorSpace: srgb, components: [0, 0, 0, 1])
shadow.shadowOpacity = 0.24
shadow.shadowOffset = CGSize(width: 0, height: -12)
shadow.shadowRadius = 16
root.addSublayer(shadow)

let card = CALayer()
card.frame = iconRect
card.cornerRadius = radius
card.cornerCurve = .continuous
card.masksToBounds = true
card.contents = cgSrc
card.contentsGravity = .resizeAspectFill
root.addSublayer(card)

root.render(in: ctx)

guard let outImage = ctx.makeImage(),
      let dest = CGImageDestinationCreateWithURL(dstURL as CFURL, UTType.png.identifier as CFString, 1, nil) else {
    fputs("Failed to write output PNG\n", stderr)
    exit(1)
}
CGImageDestinationAddImage(dest, outImage, nil)
guard CGImageDestinationFinalize(dest) else {
    fputs("Failed to finalize output PNG\n", stderr)
    exit(1)
}
SWIFT

  mv -f "$TMP_OUT" "$MACOS_ICON"
fi

if [[ -f "$STAGED_ICON" ]] && cmp -s "$MACOS_ICON" "$STAGED_ICON"; then
  echo "✓ ${STAGED_ICON} already staged for macOS."
else
  cp -f "$MACOS_ICON" "$STAGED_ICON"
  echo "✓ Staged macOS icon -> ${STAGED_ICON}"
fi
