# magpie-plugin-tensamo

Zero-dependency Magpie provider plugin for [Tensamo](https://github.com/meritozh/tensamo) local Apple Silicon models powered by **Tensa** (single-process multi-model runtime).

## How It Works

Instead of rewriting `~/.config/magpie/providers.json` whenever Tensamo restarts on a new ephemeral loopback port or rotates its per-session Bearer token, Tensamo runs a resident single-process Tensa daemon and atomically writes a private state file (`0600`):

```
~/.local/share/tensamo/runtime.json
```

(Overridable via `TENSAMO_STATE_DIR` or `TENSAMO_RUNTIME_FILE`.)

### `runtime.json` Schema (v2)

When ready:

```json
{
  "version": 2,
  "status": "ready",
  "engine": "tensa",
  "enginePid": 12345,
  "appPid": 12300,
  "baseUrl": "http://127.0.0.1:54321",
  "token": "sk-tensamo-...",
  "models": [
    {
      "id": "unsloth/gemma-4-E4B-it-UD-MLX-4bit",
      "name": "gemma-4-E4B-it",
      "variant": "MLX-4BIT",
      "architecture": "gemma4",
      "capability": "chat",
      "context": 131072,
      "hasVision": true,
      "reasoning": false
    },
    {
      "id": "CohereLabs/cohere-transcribe-2.0-nano",
      "name": "cohere-transcribe-2.0-nano",
      "variant": "MLX",
      "architecture": "cohere_asr",
      "capability": "asr",
      "context": 4096,
      "hasVision": false,
      "reasoning": false
    }
  ],
  "updatedAtMs": 1766300000000
}
```

When stopped:

```json
{
  "version": 2,
  "status": "stopped",
  "models": [],
  "updatedAtMs": 1766300005000
}
```

The plugin:
- Exposes **all locally installed runnable Tensa models** from `provider.models()` as immediately available while the daemon runs (even at `0 GB` GPU standby).
- Uses a placeholder base URL (`http://127.0.0.1:1/v1`) and rewrites every request inside `auth.loader`'s custom `fetch` to the live loopback `baseUrl` with the live `Bearer` token; incoming requests automatically trigger on-demand GPU loading and per-model idle TTL unloading inside Tensa's shared `ModelManager`.
- Supports simultaneous multi-model residency within the shared GPU working-set budget.
- Reports live aggregate GPU memory usage, per-model active load (`magpie.load`), and card actions (`Unload GPU`, `Open Tensamo`).

## Installation

### Recommended: One-Click from Tensamo.app

Tensamo embeds this plugin directly in the app binary (100% offline, no GitHub or npm download required). Click **Install Magpie Plugin** in the Magpie card or Settings to materialize it into `~/.local/share/tensamo/magpie-plugin/` and register it with Magpie automatically. Future app updates refresh the plugin files in place.

### Manual CLI Install

```bash
magpie plugin add ./magpie-plugin
magpie plugin login tensamo
```

## Testing

```bash
bun test magpie-plugin/index.test.mjs
```
