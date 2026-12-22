// Magpie provider plugin for Tensamo local Apple Silicon models (Tensa & Splash).
//
// Reads Tensamo's dynamic runtime state file (`~/.local/share/tensamo/runtime.json`,
// written with mode 0600) on every model listing and request, so Tensamo never has
// to mutate ~/.config/magpie/providers.json when ephemeral ports or tokens rotate.

import { spawn } from "node:child_process";
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const PROVIDER_ID = "tensamo";
const PROVIDER_NAME = "Tensamo";
const PLACEHOLDER_ORIGIN = "http://127.0.0.1:1";
const PLACEHOLDER_OPENAI_URL = `${PLACEHOLDER_ORIGIN}/v1`;
const DEFAULT_CONTEXT = 131_072;
const DEFAULT_OUTPUT = 16_384;
const STATUS_TIMEOUT_MS = 2_000;

const ICON_SVG =
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">' +
  '<rect width="64" height="64" rx="16" fill="#0f172a"/>' +
  '<g transform="translate(14 14) scale(1.5)">' +
  '<path d="M12 2L14.6 9.4L22 12L14.6 14.6L12 22L9.4 14.6L2 12L9.4 9.4L12 2Z" fill="#f8fafc"/>' +
  "</g></svg>";
const ICON_DATA_URI = `data:image/svg+xml;base64,${Buffer.from(ICON_SVG, "utf8").toString("base64")}`;

function stateDir() {
  const override = process.env.TENSAMO_STATE_DIR?.trim();
  if (override) return override;
  return join(homedir(), ".local", "share", "tensamo");
}

function runtimeFilePath() {
  const override = process.env.TENSAMO_RUNTIME_FILE?.trim();
  if (override) return override;
  return join(stateDir(), "runtime.json");
}

function isPidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err) {
    return err?.code === "EPERM";
  }
}

function isLoopbackBaseUrl(raw) {
  if (typeof raw !== "string" || !raw.trim()) return false;
  try {
    const parsed = new URL(raw.trim());
    if (parsed.protocol !== "http:") return false;
    const host = parsed.hostname.toLowerCase();
    const isLoopback = host === "127.0.0.1" || host === "localhost" || host === "::1" || host === "[::1]";
    const port = Number(parsed.port);
    return isLoopback && Number.isInteger(port) && port > 0 && port <= 65_535;
  } catch {
    return false;
  }
}

function readLiveRuntime() {
  const file = runtimeFilePath();
  let parsed;
  try {
    parsed = JSON.parse(readFileSync(file, "utf8"));
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object") return null;
  if (parsed.status !== "ready") return null;
  if (!isLoopbackBaseUrl(parsed.baseUrl)) return null;
  const enginePid = Number(parsed.enginePid ?? 0);
  if (enginePid > 0 && !isPidAlive(enginePid)) return null;
  return {
    version: Number(parsed.version ?? 1),
    status: "ready",
    engine: parsed.engine === "splash" ? "splash" : "tensa",
    enginePid: Number.isInteger(enginePid) && enginePid > 0 ? enginePid : 0,
    appPid: Number.isInteger(Number(parsed.appPid)) ? Number(parsed.appPid) : 0,
    baseUrl: String(parsed.baseUrl).trim().replace(/\/+$/, ""),
    token: typeof parsed.token === "string" ? parsed.token : "",
    model:
      parsed.model && typeof parsed.model === "object"
        ? {
            id: typeof parsed.model.id === "string" ? parsed.model.id.trim() : "",
            name: typeof parsed.model.name === "string" ? parsed.model.name.trim() : "",
            variant: typeof parsed.model.variant === "string" ? parsed.model.variant.trim() : "",
            context: Number(parsed.model.context ?? 0),
            hasVision: Boolean(parsed.model.hasVision),
            reasoning: Boolean(parsed.model.reasoning),
          }
        : null,
    updatedAtMs: Number(parsed.updatedAtMs ?? 0),
  };
}

function normalizePathname(pathname) {
  const p = pathname.startsWith("/") ? pathname : `/${pathname}`;
  if (p === "/messages" || p.startsWith("/messages/")) return `/v1${p}`;
  if (p === "/chat/completions" || p.startsWith("/chat/completions/")) return `/v1${p}`;
  if (p === "/audio/transcriptions" || p.startsWith("/audio/transcriptions/")) return `/v1${p}`;
  if (p === "/audio/transcribe/dual" || p.startsWith("/audio/transcribe/dual/")) return `/v1${p}`;
  if (p === "/audio/align" || p.startsWith("/audio/align/")) return `/v1${p}`;
  if (p === "/audio/speech" || p.startsWith("/audio/speech/")) return `/v1${p}`;
  if (p === "/images/generations" || p.startsWith("/images/generations/")) return `/v1${p}`;
  if (p === "/music/generations" || p.startsWith("/music/generations/")) return `/v1${p}`;
  if (p === "/videos/generations" || p.startsWith("/videos/generations/")) return `/v1${p}`;
  if (p === "/svg/vectorize" || p.startsWith("/svg/vectorize/")) return `/v1${p}`;
  if (p === "/decide" || p.startsWith("/decide/")) return `/v1${p}`;
  if (p === "/responses" || p.startsWith("/responses/")) return `/v1${p}`;
  if (p === "/completions" || p.startsWith("/completions/")) return `/v1${p}`;
  if (p === "/models" || p.startsWith("/models/")) return `/v1${p}`;
  return p;
}

function rewriteTargetUrl(inputUrl, baseUrl) {
  const cleanBase = String(baseUrl).trim().replace(/\/+$/, "");
  const raw = typeof inputUrl === "string" ? inputUrl : inputUrl instanceof URL ? inputUrl.href : String(inputUrl?.url ?? "");
  let parsed;
  try {
    parsed = new URL(raw, PLACEHOLDER_ORIGIN);
  } catch {
    const suffix = normalizePathname(raw);
    return `${cleanBase}${suffix}`;
  }
  const pathname = normalizePathname(parsed.pathname);
  return `${cleanBase}${pathname}${parsed.search}`;
}

function buildModelEntry(runtime) {
  const model = runtime.model;
  const ctx = Number(model.context);
  const contextLimit = Number.isFinite(ctx) && ctx > 0 ? Math.floor(ctx) : DEFAULT_CONTEXT;
  const lowerId = String(model.id).toLowerCase();
  const isAsr = lowerId.includes("cohere-transcribe") || lowerId.includes("cohere_asr");
  const hasVision = !isAsr && Boolean(model.hasVision);
  const tag = runtime.engine === "tensa" ? "Tensa · Local" : "Splash · Local";
  return {
    id: model.id,
    providerID: PROVIDER_ID,
    name: model.name || model.id,
    api: {
      id: model.id,
      url: PLACEHOLDER_OPENAI_URL,
      npm: "@ai-sdk/openai-compatible",
    },
    also: isAsr
      ? ["@ai-sdk/openai"]
      : runtime.engine === "splash" || lowerId.includes("qwen4")
        ? ["@ai-sdk/anthropic", "@ai-sdk/openai"]
        : ["@ai-sdk/anthropic"],
    cost: {
      input: 0,
      output: 0,
      cache: { read: 0, write: 0 },
    },
    free: true,
    limit: {
      context: contextLimit,
      output: DEFAULT_OUTPUT,
    },
    capabilities: {
      temperature: !isAsr,
      reasoning: !isAsr && Boolean(model.reasoning),
      attachment: hasVision || isAsr,
      toolcall: !isAsr,
      input: {
        text: !isAsr,
        image: hasVision,
        audio: isAsr,
        video: false,
        pdf: false,
      },
      output: {
        text: true,
        image: false,
        audio: false,
        video: false,
        pdf: false,
      },
    },
    tag,
  };
}

function stoppedResponse() {
  return new Response(
    JSON.stringify({
      error: {
        message: "Tensamo local engine is stopped. Start a model in Tensamo first.",
        type: "server_error",
        code: "tensamo_stopped",
      },
    }),
    {
      status: 503,
      headers: { "content-type": "application/json" },
    },
  );
}

async function tensamoFetch(input, init = {}) {
  const runtime = readLiveRuntime();
  if (!runtime) return stoppedResponse();

  const isReq = typeof Request !== "undefined" && input instanceof Request;
  const sourceUrl = typeof input === "string" || input instanceof URL ? input : isReq ? input.url : String(input ?? "");
  const targetUrl = rewriteTargetUrl(sourceUrl, runtime.baseUrl);

  const headers = new Headers(init?.headers ?? (isReq ? input.headers : undefined));
  headers.delete("authorization");
  headers.delete("x-api-key");
  headers.delete("host");
  headers.delete("content-length");
  if (runtime.token) {
    headers.set("authorization", `Bearer ${runtime.token}`);
  }

  const method = init?.method ?? (isReq ? input.method : undefined);
  const body = init?.body !== undefined ? init.body : isReq ? input.body : undefined;
  const signal = init?.signal ?? (isReq ? input.signal : undefined);

  return globalThis.fetch(targetUrl, {
    ...init,
    ...(method ? { method } : {}),
    ...(body !== undefined ? { body } : {}),
    ...(signal ? { signal } : {}),
    headers,
  });
}

function formatGb(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 GB";
  const gb = bytes / 1e9;
  if (gb >= 10) return `${gb.toFixed(1)} GB`;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${Math.round(bytes / 1e6)} MB`;
}

function openTensamoAction() {
  return {
    id: "open-tensamo",
    label: "Open Tensamo",
    labels: { zh: "打开 Tensamo" },
  };
}

function authHeaders(runtime, json = false) {
  const headers = {};
  if (json) headers["content-type"] = "application/json";
  if (runtime.token) headers.authorization = `Bearer ${runtime.token}`;
  return headers;
}

async function fetchJsonWithTimeout(url, headers) {
  const res = await globalThis.fetch(url, {
    headers,
    signal: AbortSignal.timeout(STATUS_TIMEOUT_MS),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function probeEngineTelemetry(runtime) {
  const headers = authHeaders(runtime);
  if (runtime.engine === "tensa") {
    const [status, modelsBody] = await Promise.all([
      fetchJsonWithTimeout(`${runtime.baseUrl}/v1/runtime/status`, headers),
      fetchJsonWithTimeout(`${runtime.baseUrl}/v1/runtime/models`, headers).catch(() => ({ models: [] })),
    ]);
    const list = Array.isArray(modelsBody?.models) ? modelsBody.models : [];
    const targetId = runtime.model?.id ?? "";
    const entry = list.find((item) => item?.descriptor?.id === targetId) ?? list[0];
    const loaded = entry ? entry.state === "ready" : Number(status?.loadedModels ?? status?.loaded_models ?? 0) > 0;
    const usedBytes = loaded
      ? Number(
          status?.deviceAllocatedBytes ??
            status?.device_allocated_bytes ??
            entry?.allocatedBytes ??
            status?.trackedModelBytes ??
            0,
        )
      : 0;
    const budgetBytes = Number(status?.memoryBudgetBytes ?? status?.memory_budget_bytes ?? 0);
    const active = Number(entry?.activeLeases ?? 0);
    return { loaded, usedBytes, budgetBytes, active };
  }

  const st = await fetchJsonWithTimeout(`${runtime.baseUrl}/status`, headers);
  const loaded = !st?.weights?.released;
  const usedBytes = loaded ? Number(st?.memory_actual?.current_bytes ?? 0) : 0;
  const budgetBytes = Number(st?.memory_plan?.budget?.hard_budget_bytes ?? 0);
  const active = Number(st?.scheduler?.decoding ?? 0) + Number(st?.scheduler?.prefilling ?? 0);
  return { loaded, usedBytes, budgetBytes, active };
}

export async function TensamoPlugin(input) {
  return {
    async config(cfg) {
      cfg.provider ??= {};
      const existing = cfg.provider[PROVIDER_ID];
      cfg.provider[PROVIDER_ID] = {
        name: PROVIDER_NAME,
        npm: "@ai-sdk/openai-compatible",
        api: PLACEHOLDER_OPENAI_URL,
        models: {},
        ...(existing && typeof existing === "object" ? existing : {}),
      };
    },

    provider: {
      id: PROVIDER_ID,
      async models() {
        const runtime = readLiveRuntime();
        if (!runtime?.model?.id) return {};
        return {
          [runtime.model.id]: buildModelEntry(runtime),
        };
      },
    },

    auth: {
      provider: PROVIDER_ID,
      single: true,
      icon: ICON_DATA_URI,
      methods: [
        {
          type: "api",
          keyless: true,
          label: "Connect to local Tensamo",
          labels: { zh: "连接本机 Tensamo" },
          async authorize() {
            return {
              type: "success",
              key: "tensamo-local",
              metadata: { email: "Local Mac" },
            };
          },
        },
      ],

      async loader() {
        return {
          baseURL: PLACEHOLDER_OPENAI_URL,
          apiKey: "tensamo-local",
          fetch: tensamoFetch,
        };
      },

      async usage() {
        const runtime = readLiveRuntime();
        if (!runtime) {
          return {
            plan: "Stopped",
            user: "Local Mac",
            windows: [],
            actions: [openTensamoAction()],
          };
        }

        const engineLabel = runtime.engine === "tensa" ? "Tensa" : "Splash";
        const modelLabel = runtime.model?.name || runtime.model?.id || "Local Model";
        let loaded = false;
        let usedBytes = 0;
        let budgetBytes = 0;
        let active = 0;

        try {
          const telemetry = await probeEngineTelemetry(runtime);
          loaded = telemetry.loaded;
          usedBytes = telemetry.usedBytes;
          budgetBytes = telemetry.budgetBytes;
          active = telemetry.active;
          if (runtime.model?.id) {
            try {
              input?.magpie?.load?.(PROVIDER_ID, { [runtime.model.id]: active > 0 ? 100 : 0 });
            } catch {}
          }
        } catch (err) {
          return {
            plan: engineLabel,
            user: modelLabel,
            error: String(err?.message ?? err),
            windows: [],
            actions: [openTensamoAction()],
          };
        }

        const pct = budgetBytes > 0 ? Math.min(100, Math.round((usedBytes / budgetBytes) * 100)) : 0;
        const display = loaded
          ? budgetBytes > 0
            ? `${formatGb(usedBytes)} / ${formatGb(budgetBytes)}`
            : formatGb(usedBytes)
          : "0 GB · Standby";

        const actions = [];
        if (loaded) {
          actions.push({
            id: "unload-gpu",
            label: "Unload GPU",
            labels: { zh: "卸载显存" },
          });
        }
        actions.push(openTensamoAction());

        return {
          plan: engineLabel,
          user: modelLabel,
          windows: [
            {
              name: "GPU Memory",
              used: pct,
              display,
            },
          ],
          actions,
        };
      },

      async action(_getAuth, _provider, { id } = {}) {
        if (id === "unload-gpu") {
          const runtime = readLiveRuntime();
          if (!runtime) {
            return {
              message: "Tensamo engine is already stopped.",
              messages: { zh: "Tensamo 引擎当前已停止。" },
            };
          }
          const url =
            runtime.engine === "tensa"
              ? `${runtime.baseUrl}/v1/runtime/models/unload`
              : `${runtime.baseUrl}/v1/memory/release`;
          const body = runtime.engine === "tensa" ? JSON.stringify({ all: true }) : "{}";
          const res = await globalThis.fetch(url, {
            method: "POST",
            headers: authHeaders(runtime, true),
            body,
            signal: AbortSignal.timeout(STATUS_TIMEOUT_MS),
          });
          if (!res.ok) {
            throw new Error(`Unload failed with HTTP ${res.status}`);
          }
          return {
            message: "GPU memory unloaded.",
            messages: { zh: "已卸载 GPU 显存。" },
          };
        }

        if (id === "open-tensamo") {
          if (process.platform === "darwin") {
            const child = spawn("/usr/bin/open", ["-a", "Tensamo"], {
              stdio: "ignore",
              detached: true,
            });
            child.unref();
          }
          return {
            message: "Opening Tensamo.",
            messages: { zh: "正在打开 Tensamo。" },
          };
        }

        throw new Error(`Unknown action: ${String(id)}`);
      },
    },
  };
}

export const _internal = {
  PROVIDER_ID,
  PLACEHOLDER_ORIGIN,
  PLACEHOLDER_OPENAI_URL,
  stateDir,
  runtimeFilePath,
  isPidAlive,
  isLoopbackBaseUrl,
  readLiveRuntime,
  normalizePathname,
  rewriteTargetUrl,
  buildModelEntry,
  tensamoFetch,
};

export default {
  id: PROVIDER_ID,
  server: TensamoPlugin,
};
