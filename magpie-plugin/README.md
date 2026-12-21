# magpie-plugin-tensamo

Zero-dependency Magpie provider plugin for [Tensamo](https://github.com/meritozh/tensamo) local Apple Silicon inference engines (**Tensa** and **Splash**).

## How It Works

Instead of rewriting `~/.config/magpie/providers.json` whenever Tensamo restarts on a new ephemeral loopback port or rotates its per-session Bearer token, Tensamo atomically writes a private state file (`0600`):

```
~/.local/share/tensamo/runtime.json
```

(Overridable via `TENSAMO_STATE_DIR` or `TENSAMO_RUNTIME_FILE`.)

### `runtime.json` Schema

When ready:

```json
{
  "version": 1,
  "status": "ready",
  "engine": "tensa",
  "enginePid": 12345,
  "appPid": 12300,
  "baseUrl": "http://127.0.0.1:54321",
  "token": "sk-tensamo-...",
  "model": {
    "id": "unsloth/gemma-4-E4B-it-UD-MLX-4bit",
    "name": "gemma-4-E4B-it",
    "variant": "MLX-4BIT",
    "context": 131072,
    "hasVision": true,
    "reasoning": false
  },
  "updatedAtMs": 1766300000000
}
```

When stopped:

```json
{
  "version": 1,
  "status": "stopped",
  "updatedAtMs": 1766300005000
}
```

The plugin:
- Exposes only the currently running local model from `provider.models()`, returning `{}` when stopped or when `enginePid` is no longer alive.
- Uses a placeholder base URL (`http://127.0.0.1:1/v1`) and rewrites every request inside `auth.loader`'s custom `fetch` to the live loopback `baseUrl` with the live `Bearer` token.
- Declares multi-protocol support via `also` (`@ai-sdk/anthropic`, plus `@ai-sdk/openai` on Splash).
- Reports live GPU memory usage, active load (`magpie.load`), and card actions (`Unload GPU`, `Open Tensamo`).

## Installation

### Recommended: One-Click from Tensamo.app

Tensamo embeds this plugin directly in the app binary (100% offline, no GitHub or npm download required). Click **Install Magpie Plugin** in the Magpie card or Settings to materialize it into `~/.local/share/tensamo/magpie-plugin/` and register it with Magpie automatically. Future app updates refresh the plugin files in place.

### Manual CLI Install

```bash
magpie plugin add ./magpie-plugin
magpie plugin login tensamo
```

Or from GitHub once published:

```bash
magpie plugin add github:meritozh/tensamo/magpie-plugin
magpie plugin login tensamo
```

## Testing

```bash
bun test magpie-plugin/index.test.mjs
```
