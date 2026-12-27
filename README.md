# Tensamo

A native macOS menu-bar local multi-model daemon built with [nsh.dev](https://nsh.dev) (Mixed Mode: TSX + Rust `nshm`), inspired by [kotuke/syntha](https://github.com/kotuke/syntha) and powered by **[tyrchen/tensa](https://github.com/tyrchen/tensa)** (pure Rust + Metal) with hardware-aware performance tuning and live benchmarking.

## Highlights

- **Embedded Tensa 0.15.0**
  - The native module links the crates.io releases of `tensa-server`, `tensa`, `tensa-runtime`, `tensa-core` and the enabled model crates. The app owns one in-process `TensaHost` and one shared Metal model manager.
  - The default build registers local Gemma 4, Qwen4 and Cohere ASR checkpoints. Other catalog entries show their compatibility status.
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

Tensa 0.15.0 supports Gemma 4 MLX checkpoints with mixed 4-, 5-, 6- and 8-bit weights, including `unsloth/gemma-4-E4B-it-UD-MLX-4bit`. Metal inference reads packed 5- and 6-bit weights directly, preserving their original scales and biases. The speed chart uses average decode throughput when per-token metrics are unavailable.

Tensa 0.15 rejects single-file and indexed weight symlinks that point outside the snapshot. Tensamo creates a temporary directory of hard links to the same repository’s Hugging Face blobs and removes it on graceful shutdown. The cache and engine data directory must be on the same filesystem for this to work.

The supervisor creates a fresh token for each session. Only `/health` is public. Use a Bearer token or `x-api-key` for `/metrics` and `/v1/*`. Chat requests accept the repository ID, its short name, and the `tensamo/` forms of both, in original or lowercase spelling. A restart drains requests and unloads models before opening the next session.

| Cargo feature | Engine | API |
| --- | --- | --- |
| `gemma4` | `tensa-gemma4` | OpenAI chat completions and Anthropic messages, streaming, tools and optional inline images |
| `qwen4` | `tensa-qwen4` | Text chat completions and messages, streaming, tools, runtime profiles and MTP |
| `cohere-asr` | `tensa-cohere-asr` | Multipart WAV transcription at `/v1/audio/transcriptions` with JSON output |

The supervisor chooses Hugging Face, a custom mirror, or the local ModelScope bridge per session. It sends the Hugging Face token only to the official endpoint.

### Structured chat output

On `/v1/chat/completions`, omit `response_format`, set it to `null`, or use `{"type":"text"}` for normal chat. For a raw JSON object use `{"type":"json_object"}`. To constrain the result, include a named schema such as the following request field.

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "sum",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": { "answer": { "type": "integer" } },
        "required": ["answer"],
        "additionalProperties": false
      }
    }
  }
}
```

Gemma 4 and Qwen4 use [Tensa 0.15.0](https://github.com/tyrchen/tensa/pull/220) and llguidance to enforce the grammar from the first token, with thinking and speculative decoding disabled. The server returns the validated JSON in `message.content` even when `strict` is false or omitted. Schema validation resolves `$ref` offline with HTTP and file retrieval disabled.

For function arguments, use `tool_choice: "required"` with one function or select a declared function by name with `{"type":"function","function":{"name":"submit"}}`. Tensamo constrains the arguments to the function's `parameters` schema and returns one `tool_calls` entry. With multiple functions, an explicit name is required to force a call. Automatic tool selection continues to use the model's native tool format.

Both modes support `stream: true`, including gateways that request SSE upstream. Tensamo waits for validation before sending headers and emits the complete JSON or tool call in one delta. Stop strings are unsupported for constrained output. Do not combine a structured `response_format` with active tools.

Malformed or oversized formats, invalid or unsupported schemas, and unsupported request combinations return HTTP 400. Truncated or invalid output returns HTTP 500 with `invalid_model_output`. Cancelled requests return HTTP 503.

### Adding an engine

1. Add the optional `tensa-*` dependency and feature to [the native manifest](ext/tensamo-native/Cargo.toml). Include the feature in `default` to ship it.
2. Add a family module in [adapters](ext/tensamo-native/src/adapters/) with a checkpoint matcher, loader, and route registration. Chat models implement `Generate` and reuse the OpenAI and Anthropic handlers, request limits, and metrics.
3. Register the feature-gated module and its `FAMILY` in [adapters/mod.rs](ext/tensamo-native/src/adapters/mod.rs). The registry drives discovery, availability, and host registration.

## Development

```bash
# Typecheck, build Rust nshm + TSX bundle, and run headless UI tests
nsh check && nsh build && nsh test

# Run the live macOS menu-bar app against real local models
nsh run --target macos
```

## Building and packaging

Use Apple Silicon, Xcode with MetalToolchain, Rust, and nsh 0.11.x. MetalToolchain is required for the native build, including development and tests. Install it once with `xcodebuild -downloadComponent MetalToolchain`.

```bash
cargo test --manifest-path ext/tensamo-native/Cargo.toml
bun test magpie-plugin/index.test.mjs
./scripts/package-macos.sh
```

The packaging script prepares the app icon, checks MetalToolchain, runs `nsh package`, and bundles the Magpie plugin. The opt-in live test expects the Gemma checkpoint above, `CohereLabs/cohere-transcribe-2.0-nano`, and an English speech WAV.

```bash
TENSAMO_TEST_WAV=/path/to/speech.wav cargo test --manifest-path ext/tensamo-native/Cargo.toml --test embedded -- --ignored --nocapture
```
