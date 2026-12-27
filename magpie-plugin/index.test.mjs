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

  test("provider.models exposes all locally installed Tensa models simultaneously", async () => {
    const plugin = await TensamoPlugin({});

    // Missing file
    expect(await plugin.provider.models()).toEqual({});

    // Stopped status
    writeRuntime({ version: 2, status: "stopped", models: [], updatedAtMs: Date.now() });
    expect(await plugin.provider.models()).toEqual({});

    // Dead PID
    writeRuntime({
      version: 2,
      status: "ready",
      engine: "tensa",
      enginePid: 999999,
      baseUrl: "http://127.0.0.1:45678",
      token: "sk-dead",
      models: [{ id: "dead/model", name: "Dead", context: 65536 }],
    });
    expect(await plugin.provider.models()).toEqual({});

    // Live multi-model Tensa daemon (Gemma4 + Qwen4 + Cohere ASR + VoxCPM TTS)
    writeRuntime({
      version: 2,
      status: "ready",
      engine: "tensa",
      enginePid: process.pid,
      baseUrl: "http://127.0.0.1:45678",
      token: "sk-live",
      models: [
        {
          id: "unsloth/gemma-4-E4B-it-UD-MLX-4bit",
          name: "gemma-4-E4B-it",
          architecture: "gemma4",
          capability: "chat",
          context: 131072,
          hasVision: true,
          reasoning: false,
        },
        {
          id: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
          name: "Qwen4-35B-A3B",
          architecture: "qwen4",
          capability: "chat",
          context: 262144,
          hasVision: false,
          reasoning: true,
        },
        {
          id: "CohereLabs/cohere-transcribe-2.0-nano",
          name: "Cohere Transcribe 2.0 Nano",
          architecture: "cohere_asr",
          capability: "asr",
          context: 4096,
          hasVision: false,
          reasoning: false,
        },
        {
          id: "mlx-community/VoxCPM2-8bit",
          name: "VoxCPM2",
          architecture: "voxcpm",
          capability: "tts",
          context: 4096,
          hasVision: false,
          reasoning: false,
        },
      ],
    });

    const allModels = await plugin.provider.models();
    expect(Object.keys(allModels)).toHaveLength(4);

    const g = allModels["unsloth/gemma-4-E4B-it-UD-MLX-4bit"];
    expect(g).toBeDefined();
    expect(g.also).toEqual(["@ai-sdk/anthropic", "@ai-sdk/openai"]);
    expect(g.free).toBe(true);
    expect(g.limit.context).toBe(131072);
    expect(g.capabilities.input.image).toBe(true);
    expect(g.tag).toBe("Tensa · Local");
    expect(g.tag.length).toBeLessThanOrEqual(16);

    const q = allModels["mlx-community/Qwen4-35B-A3B-oQ4e-mtp"];
    expect(q).toBeDefined();
    expect(q.also).toEqual(["@ai-sdk/anthropic", "@ai-sdk/openai"]);
    expect(q.capabilities.reasoning).toBe(true);

    const asr = allModels["CohereLabs/cohere-transcribe-2.0-nano"];
    expect(asr).toBeDefined();
    expect(asr.also).toEqual(["@ai-sdk/openai"]);
    expect(asr.capabilities.input.audio).toBe(true);
    expect(asr.capabilities.input.image).toBe(false);
    expect(asr.capabilities.toolcall).toBe(false);

    const tts = allModels["mlx-community/VoxCPM2-8bit"];
    expect(tts).toBeDefined();
    expect(tts.capabilities.output.audio).toBe(true);
    expect(tts.capabilities.toolcall).toBe(false);
  });

  test("rewriteTargetUrl normalizes OpenAI/Anthropic/Responses/Audio paths onto live baseUrl", () => {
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

  test("loader fetch routes requests, usage tracks multiple loaded models, and unload frees all", async () => {
    const reportedLoads = [];
    const seen = [];
    let gemmaState = "ready";
    let asrState = "ready";

    const server = Bun.serve({
      hostname: "127.0.0.1",
      port: 0,
      async fetch(req) {
        const url = new URL(req.url);
        seen.push({
          method: req.method,
          path: url.pathname + url.search,
          auth: req.headers.get("authorization"),
          xApiKey: req.headers.get("x-api-key"),
          ...(url.pathname === "/v1/chat/completions" ? { body: await req.json() } : {}),
        });
        if (url.pathname === "/v1/runtime/status") {
          const loadedCount = (gemmaState === "ready" ? 1 : 0) + (asrState === "ready" ? 1 : 0);
          return Response.json({
            loadedModels: loadedCount,
            deviceAllocatedBytes:
              (gemmaState === "ready" ? 6_200_000_000 : 0) +
              (asrState === "ready" ? 1_200_000_000 : 0),
            memoryBudgetBytes: 31_000_000_000,
          });
        }
        if (url.pathname === "/v1/runtime/models") {
          return Response.json({
            models: [
              {
                descriptor: { id: "unsloth/gemma-4-E4B-it-UD-MLX-4bit" },
                state: gemmaState,
                allocatedBytes: gemmaState === "ready" ? 6_200_000_000 : 0,
                activeLeases: gemmaState === "ready" ? 1 : 0,
              },
              {
                descriptor: { id: "CohereLabs/cohere-transcribe-2.0-nano" },
                state: asrState,
                allocatedBytes: asrState === "ready" ? 1_200_000_000 : 0,
                activeLeases: 0,
              },
            ],
          });
        }
        if (url.pathname === "/v1/runtime/models/unload" && req.method === "POST") {
          gemmaState = "unloaded";
          asrState = "unloaded";
          return Response.json({ unloadedCount: 2 });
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

      // Live with 2 models
      writeRuntime({
        version: 2,
        status: "ready",
        engine: "tensa",
        enginePid: process.pid,
        baseUrl: `http://127.0.0.1:${server.port}`,
        token: "sk-secret-token",
        models: [
          {
            id: "unsloth/gemma-4-E4B-it-UD-MLX-4bit",
            name: "gemma-4-E4B-it",
            capability: "chat",
            context: 131072,
            hasVision: true,
            reasoning: false,
          },
          {
            id: "CohereLabs/cohere-transcribe-2.0-nano",
            name: "Cohere Transcribe 2.0 Nano",
            capability: "asr",
            context: 4096,
            hasVision: false,
            reasoning: false,
          },
        ],
      });

      const chatBody = {
        model: "unsloth/gemma-4-E4B-it-UD-MLX-4bit",
        messages: [{ role: "user", content: "Extract tags" }],
        stream: true,
        tool_choice: "required",
        tools: [{ type: "function", function: { name: "submit", parameters: { type: "object" } } }],
      };
      const chatRes = await loader.fetch("http://127.0.0.1:1/v1/chat/completions", {
        method: "POST",
        headers: {
          authorization: "Bearer stale-token",
          "x-api-key": "stale-key",
          "content-type": "application/json",
        },
        body: JSON.stringify(chatBody),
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
        body: chatBody,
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
      expect(usage.user).toBe("2 loaded · 2 local");
      expect(usage.windows[0].used).toBe(24);
      expect(usage.windows[0].display).toBe("7.40 GB / 31.0 GB");
      expect(usage.actions.map((a) => a.id)).toEqual(["unload-gpu", "open-tensamo"]);
      expect(reportedLoads).toEqual([
        {
          provider: "tensamo",
          loads: {
            "unsloth/gemma-4-E4B-it-UD-MLX-4bit": 100,
            "CohereLabs/cohere-transcribe-2.0-nano": 0,
          },
        },
      ]);

      const unloadRes = await plugin.auth.action(null, null, { id: "unload-gpu" });
      expect(unloadRes.message).toBe("GPU memory unloaded.");
      expect(gemmaState).toBe("unloaded");
      expect(asrState).toBe("unloaded");

      const standbyUsage = await plugin.auth.usage();
      expect(standbyUsage.windows[0].display).toBe("0 GB · Standby (2 available)");
    } finally {
      server.stop(true);
    }
  });
});
