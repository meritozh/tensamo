# Tensamo

A native macOS menu-bar local model runner built with [nsh.dev](https://nsh.dev) (Mixed Mode: TSX + Rust `nshm`), inspired by [kotuke/syntha](https://github.com/kotuke/syntha), supporting **[tyrchen/tensa](https://github.com/tyrchen/tensa)** and **[incoai/splash](https://github.com/incoai/splash)** with hardware-aware performance tuning and live benchmarking.

## Highlights

- **Zero External CLI Dependencies**
  - **Tensa (`engines/tensa-host`)**: Links `tyrchen/tensa` crates directly as pinned Rust library dependencies into an isolated release host binary.
  - **Splash (`scripts/bundle-splash.sh`)**: Embeds Splash's self-contained arm64 macOS runtime directly into `Tensamo.app/Contents/Resources/engines/splash`.
  - **Built-in Local HTTP Simulator (Dev Mode)**: Real `tokio` HTTP/1.1 + SSE server implementing OpenAI, Anthropic, Tensa, and Splash endpoints with Apple Silicon bandwidth/compute physics so every UI flow, live metric, and Auto-Tune benchmark works offline without downloading multi-GB weights.
- **Hardware-Aware Performance Optimizer ("Measure + Recommend")**
  - Probes Apple Silicon chip, GPU cores, unified memory working-set budget, memory bandwidth, thermal state, and memory pressure.
  - Recommends optimal engine (`Tensa` vs `Splash`) and launch parameters per workload goal (`Solo Speed` / `Balanced` / `Max Context` / `Throughput`).
  - **Measure & Auto-Tune**: Runs real HTTP probes against the local server across candidate parameter sets (e.g. Tensa MTP `K=1..3`, dense bits, PLE residency; Splash KV `int8`/`nvfp4`, `bf16` state, ANE split, PLE cache), ranks by measured `tok/s`, prefill, TTFT, and memory, and applies the fastest config in one click.
- **Syntha-Inspired Menu-Bar UX + Bilingual UI (简体中文 / English)**
  - Menu-bar tray icon with live `tok/s` badge, 30-segment memory & disk cache bars, live generation speed chart, macOS Keychain API key storage, and one-click coding agent launchers (`Claude`, `Codex`, `OpenCode`, `Pi`).
  - Scans local `~/.cache/huggingface/hub` models automatically and shows exact engine compatibility.

## Development

```bash
# Typecheck, build Rust nshm + TSX bundle, and run headless UI tests
nsh check && nsh build && nsh test

# Run the live macOS menu-bar app (starts in Simulated Mode by default)
nsh run --target macos
```

## Shipping with `apple-ship`

Tensamo is pre-configured for [`apple-ship`](https://github.com/meritozh/apple-ship) (`apple-ship.toml`, `packaging/developer-id.entitlements`, `scripts/prepare-icon.sh`, and `nsh.json` macOS metadata):

```bash
# Detect pinned NSH CLI version (v0.9.0)
apple-ship nsh-version

# Signed macOS hot-reload dev session (uses temp keychain from your vault)
apple-ship dev

# Build, sign, install, and launch locally on macOS
apple-ship deploy --platform macos

# Build, Developer ID sign, create DMG, notarize, and staple locally
apple-ship ship --platform macos --channel developer-id

# Configure GitHub Actions CI workflow & release via tag
apple-ship setup --platform macos --channel developer-id
apple-ship release patch
```

## Building & Packaging Real Engines (Optional)

1. **Build linked Tensa host** (requires Apple Xcode Metal Toolchain):
   ```bash
   xcodebuild -downloadComponent MetalToolchain
   ./scripts/build-engines.sh
   ```
2. **Bundle Splash runtime into app**:
   ```bash
   ./scripts/bundle-splash.sh
   ```
3. **Package `Tensamo.app` with both engines embedded**:
   ```bash
   ./scripts/package-macos.sh
   ```
