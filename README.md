# Tensamo

A native macOS menu-bar local model runner built with [nsh.dev](https://nsh.dev) (Mixed Mode: TSX + Rust `nshm`), inspired by [kotuke/syntha](https://github.com/kotuke/syntha), supporting **[tyrchen/tensa](https://github.com/tyrchen/tensa)** and **[incoai/splash](https://github.com/incoai/splash)** with hardware-aware performance tuning and live benchmarking.

## Highlights

- **Zero External CLI Dependencies**
  - **Tensa (`engines/tensa-host`)**: Links `meritozh/tensa` crates directly (tracking `dev`) into an isolated release host binary, sharing Tensamo's unified `HF_ENDPOINT` / local ModelScope mirror adapter with Splash.
  - **Splash (`scripts/bundle-splash.sh`)**: Embeds Splash's self-contained arm64 macOS runtime directly into `Tensamo.app/Contents/Resources/engines/splash`.
  - **Local Real-Model Execution**: Runs directly on locally downloaded Hugging Face / ModelScope checkpoints through the native Tensa and Splash engines (no simulated/mock engine mode).
- **Hardware-Aware Performance Optimizer ("Measure + Recommend")**
  - Probes Apple Silicon chip, GPU cores, unified memory working-set budget, memory bandwidth, thermal state, and memory pressure.
  - Recommends optimal engine (`Tensa` vs `Splash`) and launch parameters per workload goal (`Solo Speed` / `Balanced` / `Max Context` / `Throughput`).
  - **Measure & Auto-Tune**: Runs real HTTP probes against the local server across candidate parameter sets (e.g. Tensa MTP `K=1..3`, dense bits, PLE residency; Splash KV `int8`/`nvfp4`, `bf16` state, ANE split, PLE cache), ranks by measured `tok/s`, prefill, TTFT, and memory, and applies the fastest config in one click.
- **Magpie-First Unified Gateway (Zero External Server Exposure)**
  - Tensamo never binds `0.0.0.0` or exposes a fixed public port. Each engine binds strictly to an OS-assigned ephemeral loopback port (`127.0.0.1:<random>`) protected by a per-session in-memory Bearer token (zero macOS Keychain prompts).
  - Ships an embedded Magpie provider plugin ([`magpie-plugin/`](magpie-plugin)) compiled directly into the app binary for **one-click offline installation** into `~/.local/share/tensamo/magpie-plugin/` (no GitHub/npm download required, auto-refreshed on app updates).
  - Publishes live runtime state atomically to `~/.local/share/tensamo/runtime.json` (`0600`) so Magpie dynamically routes to the active engine & token without mutating `~/.config/magpie/providers.json`.
  - One-click agent routing (`Claude`, `Codex`, `OpenCode`, `Pi`) directly via `magpie <agent> tensamo/<model>`.
- **Automatic On-Demand Load & Idle TTL Unload**
  - **Auto-Load (`lazyLoad`)**: Starts at `0 GB` GPU memory in standby while advertising the model to Magpie, automatically loading weights on the first request (`tensa` omits `--preload`; `splash` releases post-warmup weights).
  - **Auto-Unload with Configurable TTL**: Supports preset TTLs (`30s`, `1m`, `5m`, `10m`, `30m`, `60m`) plus any custom TTL in seconds, with a live countdown in the Memory card and automatic GPU memory reclamation when idle.
- **Syntha-Inspired Menu-Bar UX + Bilingual UI (简体中文 / English)**
  - Menu-bar tray icon with live `tok/s` badge, 30-segment memory & disk cache bars, live generation speed chart, and local `~/.cache/huggingface/hub` model discovery.

## Development

```bash
# Typecheck, build Rust nshm + TSX bundle, and run headless UI tests
nsh check && nsh build && nsh test

# Run the live macOS menu-bar app against real local models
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
