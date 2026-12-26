# Tensamo

A native macOS menu-bar local multi-model daemon built with [nsh.dev](https://nsh.dev) (Mixed Mode: TSX + Rust `nshm`), inspired by [kotuke/syntha](https://github.com/kotuke/syntha) and powered by **[tyrchen/tensa](https://github.com/tyrchen/tensa)** (pure Rust + Metal) with hardware-aware performance tuning and live benchmarking.

## Highlights

- **Single-Process Multi-Model Tensa Daemon (Zero External CLI Dependencies)**
  - **Tensa (`engines/tensa-host`)**: Links only `tensa-server` from [Tensa v0.12.0](https://github.com/tyrchen/tensa/releases/tag/v0.12.0) into an isolated release host binary, sharing Tensamo's unified `HF_ENDPOINT` / local ModelScope mirror adapter.
  - Registers **all locally installed runnable Tensa checkpoints** (Qwen4, Gemma 4, Cohere ASR, VoxCPM2, IndexTTS 2.5, FLUX.1 Schnell, ACE-Music, LTX-2.5, Wan 2.2, Unlimited-SVG, Strands Decider, Fish Realtime) into one shared `tensa_server::host::TensaHost`.
  - Supports **simultaneous multi-model GPU residency** within the shared Metal working-set budget, with automatic LRU eviction when memory pressure requires it.
- **Resident Auto-Start + On-Demand Load + Per-Model Idle TTL Unload**
  - Starts automatically in `0 GB` GPU standby whenever Tensamo is open, exposing all local runnable models immediately as available.
  - **Auto-Load (`lazyLoad`)**: Incoming requests for any registered model automatically load its weights onto Metal via singleflight locking.
  - **Auto-Unload with Configurable TTL**: Each loaded model tracks its own idle countdown (`30s`, `1m`, `5m`, `10m`, `30m`, `60m`, or custom seconds) and automatically reclaims GPU memory when idle.
- **Magpie-First Unified Gateway (Zero External Server Exposure)**
  - Tensamo never binds `0.0.0.0` or exposes a fixed public port. The resident Tensa daemon binds strictly to an OS-assigned ephemeral loopback port (`127.0.0.1:<random>`) protected by a per-session in-memory Bearer token (zero macOS Keychain prompts).
  - Ships an embedded Magpie provider plugin ([`magpie-plugin/`](magpie-plugin)) compiled directly into the app binary for **one-click offline installation** into `~/.local/share/tensamo/magpie-plugin/`.
  - Publishes the live endpoint and full local model list atomically to `~/.local/share/tensamo/runtime.json` (`0600`) so Magpie dynamically exposes every local model without mutating `~/.config/magpie/providers.json`.
- **Hardware-Aware Performance Optimizer ("Measure + Auto-Tune")**
  - Probes Apple Silicon chip, GPU cores, unified memory working-set budget, memory bandwidth, thermal state, and memory pressure.
  - Runs real HTTP probes across candidate Tensa parameter sets (MTP `K=1..3`, dense bits, runtime profile, PLE residency), ranks by measured `tok/s`, prefill, TTFT, and memory, and applies the fastest config in one click.
- **Syntha-Inspired Menu-Bar UX + Bilingual UI (简体中文 / English)**
  - Menu-bar tray icon, live 30-segment unified memory bar with per-model GPU residency & TTL countdown, live generation speed chart, and automatic `~/.cache/huggingface/hub` model discovery.

## Tensa compatibility

Tensa v0.12.0 supports Gemma 4 MLX checkpoints with mixed 4-, 5-, 6- and 8-bit weights, including `unsloth/gemma-4-E4B-it-UD-MLX-4bit`. Metal inference reads packed 5- and 6-bit weights directly, preserving their original scales and biases. The speed chart uses average decode throughput when per-token metrics are unavailable.

For indexed checkpoints, Tensa 0.12 rejects shard symlinks that point outside the snapshot. Tensamo creates a temporary directory of hard links to the same repository’s Hugging Face blobs and removes it on graceful shutdown. The cache and engine data directory must be on the same filesystem for this to work.

The native supervisor passes `TENSAMO_API_KEY` to the host. Only `/health` is public when a key is configured. Use a Bearer token or `x-api-key` for `/metrics` and `/v1/*`. Chat requests accept the repository ID, its short name, and the `tensamo/` forms of both, in original or lowercase spelling.

Tensa 0.12 exposes Qwen profile, MTP, PLE residency and context settings through a file-based configuration. Tensamo writes these options to a private temporary file in the engine data directory during registration. For standalone Fish ATD or thinker endpoints, Tensamo uses the server’s realtime plugin until all three components (ATD, thinker and VoxCPM) are available.

## Development

```bash
# Typecheck, build Rust nshm + TSX bundle, and run headless UI tests
nsh check && nsh build && nsh test

# Run the live macOS menu-bar app against real local models
nsh run --target macos
```

## Building & Packaging Tensa Engine

Cargo fetches Tensa directly from the upstream `v0.12.0` tag. The build script uses `engines/tensa-host/Cargo.lock` to pin commit `648a26a`. Pass `--force` to bypass the build script’s cache while keeping the locked dependencies.

1. **Build linked Tensa host** (requires Apple Xcode Metal Toolchain):
   ```bash
   xcodebuild -downloadComponent MetalToolchain
   ./scripts/build-engines.sh
   ```
2. **Package `Tensamo.app` with Tensa embedded**:
   ```bash
   ./scripts/package-macos.sh
   ```
