import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import pluginDefault, { TensamoPlugin, _internal } from "./index.mjs";

let tempDir = "";
let savedStateDir;
let savedRuntimeFile;

beforeEach(() => {
  tempDir = mkdtempSync(join(tmpdir(), "tensamo-plugin-test-"));
  savedStateDir = process.env.TENSAMO_STATE_DIR;
  savedRuntimeFile = process.env.TENSAMO_RUNTIME_FILE;
  process.env.TENSAMO_STATE_DIR = tempDir;
  delete process.env.TENSAMO_RUNTIME_FILE;
});

afterEach(() => {
  if (savedStateDir === undefined) delete process.env.TENSAMO_STATE_DIR;
  else process.env.TENSAMO_STATE_DIR = savedStateDir;
  if (savedRuntimeFile === undefined) delete process.env.TENSAMO_RUNTIME_FILE;
  else process.env.TENSAMO_RUNTIME_FILE = savedRuntimeFile;
  if (tempDir) rmSync(tempDir, { recursive: true, force: true });
});

function writeRuntime(payload) {
  writeFileSync(join(tempDir, "runtime.json"), JSON.stringify(payload), "utf8");
}

describe("magpie-plugin-tensamo", () => {
  test("exports default v1 plugin descriptor for single registration", () => {
    expect(pluginDefault.id).toBe("tensamo");
    expect(pluginDefault.server).toBe(TensamoPlugin);
  });

  test("config hook registers tensamo provider placeholder", async () => {
    const plugin = await TensamoPlugin({});
    const cfg = {};
    await plugin.config(cfg);
    expect(cfg.provider.tensamo).toBeDefined();
    expect(cfg.provider.tensamo.name).toBe("Tensamo");
    expect(cfg.provider.tensamo.api).toBe(_internal.PLACEHOLDER_OPENAI_URL);
    expect(cfg.provider.tensamo.npm).toBe("@ai-sdk/openai-compatible");
  });

  test("keyless auth method succeeds without prompting", async () => {
    const plugin = await TensamoPlugin({});
    expect(plugin.auth.single).toBe(true);
    expect(plugin.auth.icon.startsWith("data:image/svg+xml;base64,")).toBe(true);
    expect(plugin.auth.methods).toHaveLength(1);
    expect(plugin.auth.methods[0].keyless).toBe(true);
    const res = await plugin.auth.methods[0].authorize();
    expect(res.type).toBe("success");
    expect(res.key).toBe("tensamo-local");
  });

  test("provider.models handles missing, stopped, dead PID, and live Tensa/Splash states", async () => {
    const plugin = await TensamoPlugin({});

    // Missing file
    expect(await plugin.provider.models()).toEqual({});

    // Stopped status
    writeRuntime({ version: 1, status: "stopped", updatedAtMs: Date.now() });
    expect(await plugin.provider.models()).toEqual({});

    // Dead PID
    writeRuntime({
      version: 1,
      status: "ready",
      engine: "tensa",
      enginePid: 999999,
      baseUrl: "http://127.0.0.1:45678",
      token: "sk-dead",
      model: { id: "dead/model", name: "Dead", context: 65536 },
    });
    expect(await plugin.provider.models()).toEqual({});

    // Live Tensa
    writeRuntime({
      version: 1,
      status: "ready",
      engine: "tensa",
      enginePid: process.pid,
      baseUrl: "http://127.0.0.1:45678",
      token: "sk-live",
      model: {
        id: "unsloth/gemma-4-E4B-it-UD-MLX-4bit",
        name: "gemma-4-E4B-it",
        context: 131072,
        hasVision: true,
        reasoning: false,
      },
    });
    const tensaModels = await plugin.provider.models();
    const g = tensaModels["unsloth/gemma-4-E4B-it-UD-MLX-4bit"];
    expect(g).toBeDefined();
    expect(g.also).toEqual(["@ai-sdk/anthropic"]);
    expect(g.free).toBe(true);
    expect(g.limit.context).toBe(131072);
    expect(g.capabilities.input.image).toBe(true);
    expect(g.tag).toBe("Tensa · Local");
    expect(g.tag.length).toBeLessThanOrEqual(16);

    // Live Tensa (Qwen4 advertises Responses API too)
    writeRuntime({
      version: 1,
      status: "ready",
      engine: "tensa",
      enginePid: process.pid,
      baseUrl: "http://127.0.0.1:45678",
      token: "sk-live-qwen",
      model: {
        id: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        name: "Qwen4-35B-A3B",
        context: 131072,
        hasVision: false,
        reasoning: true,
      },
    });
    const tensaQwenModels = await plugin.provider.models();
    const qwenTensa = tensaQwenModels["mlx-community/Qwen4-35B-A3B-oQ4e-mtp"];
    expect(qwenTensa).toBeDefined();
    expect(qwenTensa.also).toEqual(["@ai-sdk/anthropic", "@ai-sdk/openai"]);

    // Live Splash
    writeRuntime({
      version: 1,
      status: "ready",
      engine: "splash",
      enginePid: process.pid,
      baseUrl: "http://127.0.0.1:45679",
      token: "sk-splash",
      model: {
        id: "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M",
        name: "Qwen3.6-35B-A3B",
        context: 262144,
        hasVision: false,
        reasoning: true,
      },
    });
    const splashModels = await plugin.provider.models();
    const q = splashModels["unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M"];
    expect(q).toBeDefined();
    expect(q.also).toEqual(["@ai-sdk/anthropic", "@ai-sdk/openai"]);
    expect(q.capabilities.reasoning).toBe(true);
    expect(q.tag).toBe("Splash · Local");
    expect(q.tag.length).toBeLessThanOrEqual(16);

    // Live Tensa (Cohere ASR)
    writeRuntime({
      version: 1,
      status: "ready",
      engine: "tensa",
      enginePid: process.pid,
      baseUrl: "http://127.0.0.1:45680",
      token: "sk-asr",
      model: {
        id: "CohereLabs/cohere-transcribe-2.0-nano",
        name: "Cohere Transcribe 2.0 Nano",
        context: 4096,
        hasVision: false,
        reasoning: false,
      },
    });
    const asrModels = await plugin.provider.models();
    const asr = asrModels["CohereLabs/cohere-transcribe-2.0-nano"];
    expect(asr).toBeDefined();
    expect(asr.also).toEqual(["@ai-sdk/openai"]);
    expect(asr.capabilities.input.audio).toBe(true);
    expect(asr.capabilities.input.image).toBe(false);
    expect(asr.capabilities.toolcall).toBe(false);
  });

  test("rewriteTargetUrl normalizes OpenAI/Anthropic/Responses paths onto live baseUrl", () => {
    expect(_internal.rewriteTargetUrl("http://127.0.0.1:1/v1/chat/completions", "http://127.0.0.1:54321")).toBe(
      "http://127.0.0.1:54321/v1/chat/completions",
    );
    expect(_internal.rewriteTargetUrl("http://127.0.0.1:1/messages?beta=true", "http://127.0.0.1:54321")).toBe(
      "http://127.0.0.1:54321/v1/messages?beta=true",
    );
    expect(_internal.rewriteTargetUrl("http://127.0.0.1:1/responses", "http://127.0.0.1:54321/")).toBe(
      "http://127.0.0.1:54321/v1/responses",
    );
    expect(_internal.rewriteTargetUrl("http://127.0.0.1:1/chat/completions", "http://127.0.0.1:54321")).toBe(
      "http://127.0.0.1:54321/v1/chat/completions",
    );
    expect(_internal.rewriteTargetUrl("http://127.0.0.1:1/models", "http://127.0.0.1:54321")).toBe(
      "http://127.0.0.1:54321/v1/models",
    );
    expect(
      _internal.rewriteTargetUrl("http://127.0.0.1:1/audio/transcriptions", "http://127.0.0.1:54321"),
    ).toBe("http://127.0.0.1:54321/v1/audio/transcriptions");
  });

  test("loader fetch returns 503 when stopped, rewrites URL and injects Bearer token when live, and supports usage/unload", async () => {
    const reportedLoads = [];
    const seen = [];
    let modelState = "ready";

    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      fetch(req) {
        const url = new URL(req.url);
        seen.push({
          method: req.method,
          path: url.pathname + url.search,
          auth: req.headers.get("authorization"),
          xApiKey: req.headers.get("x-api-key"),
        });
        if (url.pathname === "/v1/runtime/status") {
          return Response.json({
            loadedModels: modelState === "ready" ? 1 : 0,
            deviceAllocatedBytes: modelState === "ready" ? 6_200_000_000 : 0,
            memoryBudgetBytes: 31_000_000_000,
          });
        }
        if (url.pathname === "/v1/runtime/models") {
          return Response.json({
            models: [
              {
                descriptor: { id: "unsloth/gemma-4-E4B-it-UD-MLX-4bit" },
                state: modelState,
                allocatedBytes: modelState === "ready" ? 6_200_000_000 : 0,
                activeLeases: 1,
              },
            ],
          });
        }
        if (url.pathname === "/v1/runtime/models/unload" && req.method === "POST") {
          modelState = "unloaded";
          return Response.json({ unloadedCount: 1 });
        }
        return Response.json({ ok: true, path: url.pathname });
      },
    });

    try {
      const plugin = await TensamoPlugin({
        magpie: {
          load(provider, loads) {
            reportedLoads.push({ provider, loads });
          },
        },
      });
      const loader = await plugin.auth.loader();
      expect(loader.baseURL).toBe(_internal.PLACEHOLDER_OPENAI_URL);

      // Stopped -> 503
      const stoppedRes = await loader.fetch("http://127.0.0.1:1/v1/chat/completions", { method: "POST" });
      expect(stoppedRes.status).toBe(503);
      const stoppedJson = await stoppedRes.json();
      expect(stoppedJson.error.code).toBe("tensamo_stopped");

      const stoppedUsage = await plugin.auth.usage();
      expect(stoppedUsage.plan).toBe("Stopped");
      expect(stoppedUsage.actions.map((a) => a.id)).toEqual(["open-tensamo"]);

      // Live
      writeRuntime({
        version: 1,
        status: "ready",
        engine: "tensa",
        enginePid: process.pid,
        baseUrl: `http://127.0.0.1:${server.port}`,
        token: "sk-secret-token",
        model: {
          id: "unsloth/gemma-4-E4B-it-UD-MLX-4bit",
          name: "gemma-4-E4B-it",
          context: 131072,
          hasVision: true,
          reasoning: false,
        },
      });

      const chatRes = await loader.fetch("http://127.0.0.1:1/v1/chat/completions", {
        method: "POST",
        headers: {
          authorization: "Bearer stale-token",
          "x-api-key": "stale-key",
          "content-type": "application/json",
        },
        body: JSON.stringify({ model: "unsloth/gemma-4-E4B-it-UD-MLX-4bit", messages: [] }),
      });
      expect(chatRes.status).toBe(200);
      expect(await chatRes.json()).toEqual({ ok: true, path: "/v1/chat/completions" });

      const msgRes = await loader.fetch("http://127.0.0.1:1/messages?stream=true", {
        method: "POST",
        headers: { "x-api-key": "dummy" },
      });
      expect(msgRes.status).toBe(200);
      expect(await msgRes.json()).toEqual({ ok: true, path: "/v1/messages" });

      expect(seen[0]).toEqual({
        method: "POST",
        path: "/v1/chat/completions",
        auth: "Bearer sk-secret-token",
        xApiKey: null,
      });
      expect(seen[1]).toEqual({
        method: "POST",
        path: "/v1/messages?stream=true",
        auth: "Bearer sk-secret-token",
        xApiKey: null,
      });

      const usage = await plugin.auth.usage();
      expect(usage.plan).toBe("Tensa");
      expect(usage.user).toBe("gemma-4-E4B-it");
      expect(usage.windows[0].used).toBe(20);
      expect(usage.windows[0].display).toBe("6.20 GB / 31.0 GB");
      expect(usage.actions.map((a) => a.id)).toEqual(["unload-gpu", "open-tensamo"]);
      expect(reportedLoads).toEqual([
        {
          provider: "tensamo",
          loads: { "unsloth/gemma-4-E4B-it-UD-MLX-4bit": 100 },
        },
      ]);

      const unloadRes = await plugin.auth.action(null, null, { id: "unload-gpu" });
      expect(unloadRes.message).toBe("GPU memory unloaded.");
      expect(modelState).toBe("unloaded");
    } finally {
      server.stop(true);
    }
  });
});
