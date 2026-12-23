// Magpie provider plugin for Tensamo local Apple Silicon models (Tensa multi-model runtime).
//
// Reads Tensamo's dynamic runtime state file (`~/.local/share/tensamo/runtime.json`,
// written with mode 0600) on every model listing and request, exposing ALL locally installed
// runnable Tensa models as available so requests transparently trigger on-demand GPU loading
// and automatic per-model idle TTL unloading.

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

function inferCapability(rawCap, id, arch) {
  const c = typeof rawCap === "string" ? rawCap.trim().toLowerCase() : "";
  if (c) return c;
  const hay = `${String(arch ?? "")} ${String(id ?? "")}`.toLowerCase();
  if (hay.includes("cohere-transcribe") || hay.includes("cohere_asr")) return "asr";
  if (hay.includes("voxcpm") || hay.includes("indextts") || hay.includes("index_tts")) return "tts";
  if (hay.includes("ace-music") || hay.includes("ace_music")) return "music";
  if (hay.includes("ltx-2") || hay.includes("wan_2.2") || hay.includes("wan-2.2")) return "video";
  if (hay.includes("flux.1-schnell") || hay.includes("flux-schnell") || hay.includes("flux_schnell")) return "image";
  if (hay.includes("unlimited-svg") || hay.includes("unlimited_svg")) return "svg";
  if (hay.includes("realtime1-mini") || hay.includes("fish-realtime") || hay.includes("fish_realtime")) return "realtime";
  if (hay.includes("strands-decider") || hay.includes("strands_decider")) return "decide";
  return "chat";
}

function normalizeModel(raw) {
  if (!raw || typeof raw !== "object") return null;
  const id = typeof raw.id === "string" ? raw.id.trim() : "";
  if (!id) return null;
  const architecture = typeof raw.architecture === "string" ? raw.architecture.trim() : "";
  return {
    id,
    name: typeof raw.name === "string" && raw.name.trim() ? raw.name.trim() : id,
    variant: typeof raw.variant === "string" ? raw.variant.trim() : "",
    architecture,
    capability: inferCapability(raw.capability, id, architecture),
    context: Number(raw.context ?? 0),
    hasVision: Boolean(raw.hasVision),
    reasoning: Boolean(raw.reasoning),
  };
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

  const models = [];
  const seen = new Set();
  if (Array.isArray(parsed.models)) {
    for (const item of parsed.models) {
      const m = normalizeModel(item);
      if (m && !seen.has(m.id)) {
        seen.add(m.id);
        models.push(m);
      }
    }
  }
  const primary = normalizeModel(parsed.model);
  if (primary && !seen.has(primary.id)) {
    seen.add(primary.id);
    models.unshift(primary);
  }

  return {
    version: Number(parsed.version ?? 2),
    status: "ready",
    engine: "tensa",
    enginePid: Number.isInteger(enginePid) && enginePid > 0 ? enginePid : 0,
    appPid: Number.isInteger(Number(parsed.appPid)) ? Number(parsed.appPid) : 0,
    baseUrl: String(parsed.baseUrl).trim().replace(/\/+$/, ""),
    token: typeof parsed.token === "string" ? parsed.token : "",
    model: primary ?? models[0] ?? null,
    models,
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

function buildModelEntry(model) {
  const ctx = Number(model.context);
  const contextLimit = Number.isFinite(ctx) && ctx > 0 ? Math.floor(ctx) : DEFAULT_CONTEXT;
  const cap = inferCapability(model.capability, model.id, model.architecture);
  const isChat = cap === "chat";
  const isAsr = cap === "asr";
  const isTts = cap === "tts";
  const isImage = cap === "image";
  const isMusic = cap === "music";
  const isVideo = cap === "video";
  const isSvg = cap === "svg";
  const isDecide = cap === "decide";
  const isRealtime = cap === "realtime";
  const hasVision = (isChat || isSvg || isDecide) && Boolean(model.hasVision);

  const also = isChat
    ? ["@ai-sdk/anthropic", "@ai-sdk/openai"]
    : ["@ai-sdk/openai"];

  return {
    id: model.id,
    providerID: PROVIDER_ID,
    name: model.name || model.id,
    api: {
      id: model.id,
      url: PLACEHOLDER_OPENAI_URL,
      npm: "@ai-sdk/openai-compatible",
    },
    also,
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
      temperature: isChat,
      reasoning: isChat && Boolean(model.reasoning),
      attachment: hasVision || isAsr || isRealtime,
      toolcall: isChat,
      input: {
        text: !isAsr && !isSvg,
        image: hasVision || isSvg,
        audio: isAsr || isRealtime,
        video: false,
        pdf: false,
      },
      output: {
        text: isChat || isAsr || isSvg || isDecide || isRealtime,
        image: isImage,
        audio: isTts || isMusic || isRealtime,
        video: isVideo,
        pdf: false,
      },
    },
    tag: "Tensa · Local",
  };
}

function stoppedResponse() {
  return new Response(
    JSON.stringify({
      error: {
        message: "Tensamo local daemon is stopped. Open Tensamo to start the Tensa runtime.",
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
  const [status, modelsBody] = await Promise.all([
    fetchJsonWithTimeout(`${runtime.baseUrl}/v1/runtime/status`, headers),
    fetchJsonWithTimeout(`${runtime.baseUrl}/v1/runtime/models`, headers).catch(() => ({ models: [] })),
  ]);
  const list = Array.isArray(modelsBody?.models) ? modelsBody.models : [];
  const loadedEntries = list.filter((item) => item?.state === "ready");
  const loadedCount = loadedEntries.length > 0
    ? loadedEntries.length
    : Number(status?.loadedModels ?? status?.loaded_models ?? 0);
  const loaded = loadedCount > 0;
  const sumEntryBytes = loadedEntries.reduce((acc, item) => acc + Number(item?.allocatedBytes ?? 0), 0);
  const usedBytes = loaded
    ? Number(
        status?.deviceAllocatedBytes ??
          status?.device_allocated_bytes ??
          status?.trackedModelBytes ??
          sumEntryBytes ??
          0,
      )
    : 0;
  const budgetBytes = Number(status?.memoryBudgetBytes ?? status?.memory_budget_bytes ?? 0);

  const loadMap = {};
  for (const m of runtime.models) {
    loadMap[m.id] = 0;
  }
  for (const item of list) {
    const id = item?.descriptor?.id;
    if (typeof id === "string" && id) {
      loadMap[id] = Number(item?.activeLeases ?? 0) > 0 ? 100 : 0;
    }
  }

  return {
    loaded,
    loadedCount,
    loadedIds: loadedEntries.map((e) => e?.descriptor?.id).filter(Boolean),
    usedBytes,
    budgetBytes,
    loadMap,
  };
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
        if (!runtime || runtime.models.length === 0) return {};
        const out = {};
        for (const model of runtime.models) {
          out[model.id] = buildModelEntry(model);
        }
        return out;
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

        const totalAvailable = runtime.models.length;
        const nameById = new Map(runtime.models.map((m) => [m.id, m.name || m.id]));
        let loaded = false;
        let loadedCount = 0;
        let loadedIds = [];
        let usedBytes = 0;
        let budgetBytes = 0;

        try {
          const telemetry = await probeEngineTelemetry(runtime);
          loaded = telemetry.loaded;
          loadedCount = telemetry.loadedCount;
          loadedIds = telemetry.loadedIds;
          usedBytes = telemetry.usedBytes;
          budgetBytes = telemetry.budgetBytes;
          if (Object.keys(telemetry.loadMap).length > 0) {
            try {
              input?.magpie?.load?.(PROVIDER_ID, telemetry.loadMap);
            } catch {}
          }
        } catch (err) {
          return {
            plan: "Tensa",
            user: `${totalAvailable} local models`,
            error: String(err?.message ?? err),
            windows: [],
            actions: [openTensamoAction()],
          };
        }

        const userLabel =
          loadedCount === 1 && loadedIds[0]
            ? nameById.get(loadedIds[0]) || loadedIds[0]
            : loadedCount > 1
              ? `${loadedCount} loaded · ${totalAvailable} local`
              : totalAvailable === 1
                ? nameById.get(runtime.models[0].id) || runtime.models[0].id
                : `${totalAvailable} local models`;

        const pct = budgetBytes > 0 ? Math.min(100, Math.round((usedBytes / budgetBytes) * 100)) : 0;
        const display = loaded
          ? budgetBytes > 0
            ? `${formatGb(usedBytes)} / ${formatGb(budgetBytes)}`
            : formatGb(usedBytes)
          : `0 GB · Standby (${totalAvailable} available)`;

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
          plan: "Tensa",
          user: userLabel,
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
              message: "Tensamo daemon is already stopped.",
              messages: { zh: "Tensamo 服务当前已停止。" },
            };
          }
          const res = await globalThis.fetch(`${runtime.baseUrl}/v1/runtime/models/unload`, {
            method: "POST",
            headers: authHeaders(runtime, true),
            body: JSON.stringify({ all: true }),
            signal: AbortSignal.timeout(STATUS_TIMEOUT_MS),
          });
          if (!res.ok) {
            throw new Error(`Unload failed with HTTP ${res.status}`);
          }
          return {
            message: "GPU memory unloaded.",
            messages: { zh: "已卸载全部 GPU 显存。" },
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
