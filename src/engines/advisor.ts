import type { HardwareProfile } from "tensamo-native";
import { isAsrModel, isNonChatModel, modelCapability, type EngineId, type ModelDescriptor } from "./catalog";
import { resolvedLocale } from "../i18n";

export type WorkloadGoal = "solo" | "balanced" | "context" | "throughput";

export interface TuningConfig {
  maxContext: number; // 0 = auto
  noVision: boolean;
  maxConcurrency: number;
  memoryBudgetGib: number; // 0 = auto

  // Tensa knobs
  tensaProfile: "native" | "balanced" | "fast" | "compact";
  tensaMtp: boolean;
  tensaMtpDepth: 1 | 2 | 3;
  tensaDenseBits: "native" | "6" | "4";
  tensaPleResident: boolean;
}

export interface MemoryEstimate {
  weightsBytes: number;
  visionBytes: number;
  kvBytes: number;
  reserveBytes: number;
  totalBytes: number;
  budgetBytes: number;
  ratio: number;
  status: "fits" | "tight" | "shorter" | "overflow";
  effectiveContext: number;
}

export interface PerformanceEstimate {
  engine: EngineId;
  decodeTps: number;
  prefillTps: number;
  ttftMs: number;
  memory: MemoryEstimate;
  tuning: TuningConfig;
  summaryPills: string[];
  reasons: string[];
}

export interface RecommendationReport {
  winner: EngineId;
  tensa: PerformanceEstimate;
  active: PerformanceEstimate;
}

export interface BenchmarkMeasurement {
  id: string;
  label: string;
  engine: EngineId;
  modelId: string;
  tuning: TuningConfig;
  decodeTps: number;
  prefillTps: number;
  ttftMs: number;
  aggregateTps: number;
  memoryBytes: number;
  score: number;
  measuredAtMs: number;
  latencyMs?: number;
}

export function defaultTuningForHardware(
  hw: HardwareProfile,
  model: ModelDescriptor,
  goal: WorkloadGoal,
): TuningConfig {
  const ramGb = hw.totalMemoryBytes / 1e9;
  const generousRam = ramGb >= 46;
  const isQwen4 = model.architecture.toLowerCase().includes("qwen4");

  const baseContext =
    goal === "context"
      ? Math.min(model.maxContext, isQwen4 ? 524_288 : 262_144)
      : goal === "throughput"
        ? Math.min(model.nativeContext, 65_536)
        : Math.min(model.nativeContext, 131_072);

  const isGemma4 = model.architecture.toLowerCase().includes("gemma4");
  const isNonChat = isNonChatModel(model);
  const maxConcurrency =
    isGemma4 || isNonChat
      ? 1
      : goal === "throughput"
        ? 8
        : goal === "solo"
          ? 2
          : 4;

  // Tensa loads the full PLE table into unified RAM (no SSD streaming).
  // On < 64 GB Macs, default Qwen4 to `compact` (3-bit PLE + 4-bit dense + zh-en vocab) to avoid OOM.
  const needCompactPle = !isGemma4 && !isNonChat && model.hasPle && ramGb < 64;
  const tensaProfile: TuningConfig["tensaProfile"] = needCompactPle
    ? "compact"
    : goal === "solo"
      ? "fast"
      : goal === "context"
        ? "compact"
        : "balanced";
  const tensaMtp = !isNonChat && (model.hasMtp || isQwen4);
  const tensaMtpDepth: 1 | 2 | 3 =
    goal === "solo" ? 3 : goal === "throughput" ? 2 : 2;
  const tensaDenseBits: TuningConfig["tensaDenseBits"] = needCompactPle
    ? "4"
    : goal === "solo" || !generousRam
      ? "4"
      : "native";
  const tensaPleResident =
    !isNonChat && model.hasPle && ramGb >= 64 && goal === "solo" && model.sizeBytes <= 40e9;

  return {
    maxContext: isNonChat ? model.nativeContext : baseContext,
    noVision: (isNonChat && !model.hasVision) || goal === "context" || goal === "throughput",
    maxConcurrency,
    memoryBudgetGib: 0,

    tensaProfile: isGemma4 || isNonChat ? "native" : tensaProfile,
    tensaMtp,
    tensaMtpDepth,
    tensaDenseBits: isGemma4 || isNonChat ? "native" : tensaDenseBits,
    tensaPleResident,
  };
}

export function estimateMemory(
  hw: HardwareProfile,
  model: ModelDescriptor,
  tuning: TuningConfig,
): MemoryEstimate {
  const budgetBytes =
    tuning.memoryBudgetGib > 0
      ? tuning.memoryBudgetGib * 1024 * 1024 * 1024
      : hw.recommendedWorkingSetBytes;

  const effectiveContext =
    tuning.maxContext > 0
      ? Math.min(tuning.maxContext, model.maxContext)
      : Math.min(model.nativeContext, 131_072);

  const gemma = model.architecture.toLowerCase().includes("gemma4");
  const isNonChat = isNonChatModel(model);
  let weightsBytes = model.sizeBytes;
  if (isNonChat) {
    weightsBytes = model.sizeBytes;
  } else if (gemma) {
    // The MLX shards already include vision. Qwen profile discounts do not apply.
    weightsBytes = Math.max(0, model.sizeBytes - model.visionBytes);
  } else {
    const pleBytes = model.streamedBytes > 0 ? model.streamedBytes : 0;
    const pleRam = tuning.tensaProfile === "compact" ? pleBytes * 0.625 : pleBytes;
    const baseWeights = Math.max(0, model.sizeBytes - pleBytes);
    const denseScale =
      tuning.tensaDenseBits === "4" ? 0.88 : tuning.tensaDenseBits === "6" ? 0.94 : 1.0;
    const vocabSaving =
      tuning.tensaProfile === "compact" || tuning.tensaProfile === "fast"
        ? Math.min(baseWeights * 0.02, 0.35e9)
        : 0;
    weightsBytes = Math.max(0, baseWeights * denseScale - vocabSaving) + pleRam;
  }

  const visionBytes = model.hasVision && !tuning.noVision ? model.visionBytes : 0;
  const kvBytesPerEl = 1.05; // Tensa INT8 GDN + QSA sparse KV

  const laneFactor = Math.max(1, Math.min(4, tuning.maxConcurrency * 0.5));
  const kvAt = (context: number) =>
    isNonChat
      ? 0
      : gemma
        ? 2 *
          (model.kvElementsPerToken * context +
            (model.slidingKvElementsPerToken ?? 0) * Math.min(context, 512))
        : model.kvElementsPerToken * kvBytesPerEl * context * (laneFactor * 0.45);
  const kvBytes = kvAt(effectiveContext);
  const reserveBytes = isNonChat
    ? Math.min(1.0e9, Math.max(320e6, model.sizeBytes * 0.15))
    : 1.4e9;
  const totalBytes = weightsBytes + visionBytes + kvBytes + reserveBytes;
  const ratio = budgetBytes > 0 ? totalBytes / budgetBytes : 1;

  let status: MemoryEstimate["status"] = "fits";
  if (ratio > 1.0) {
    const shortKv = gemma ? kvAt(32_768) : model.kvElementsPerToken * kvBytesPerEl * 32_768 * 0.45;
    const shortTotal = weightsBytes + visionBytes + shortKv + reserveBytes;
    status = shortTotal <= budgetBytes ? "shorter" : "overflow";
  } else if (ratio >= 0.88) {
    status = "tight";
  }

  return {
    weightsBytes,
    visionBytes,
    kvBytes,
    reserveBytes,
    totalBytes,
    budgetBytes,
    ratio,
    status,
    effectiveContext,
  };
}

export function estimatePerformance(
  hw: HardwareProfile,
  model: ModelDescriptor,
  tuning: TuningConfig,
): PerformanceEstimate {
  const engine: EngineId = "tensa";
  const memory = estimateMemory(hw, model, tuning);
  const bw = Math.max(100, hw.bandwidthGbps);
  const gpuScale = Math.max(0.25, Math.min(2.0, hw.gpuCores / 40));

  const activeGb = Math.max(1.4, model.activeParamsB * 0.56);
  const rawTps = (bw * 0.72) / activeGb;

  let decodeMult = 1.0;
  let prefillMult = 1.0;
  const ttftMs = 175 / Math.sqrt(gpuScale);
  const pills: string[] = [];
  const zh = resolvedLocale() === "zh-Hans";
  const reasons: string[] = [];

  if (isAsrModel(model)) {
    pills.push("BF16", "14-Lang ASR", "10ms Align");
    reasons.push(
      zh
        ? `纯 Rust Metal Conformer 语音转文字，${hw.chipName} 常驻约 1.2–1.6 GiB，空闲自动归零`
        : `Pure-Rust Metal Conformer ASR on ${hw.chipName} (~1.2–1.6 GiB resident, 0 GiB idle unload)`,
    );
    return {
      engine,
      decodeTps: 2100,
      prefillTps: 100,
      ttftMs: Math.round(50 / Math.sqrt(gpuScale)),
      memory,
      tuning,
      summaryPills: pills,
      reasons,
    };
  }

  if (isNonChatModel(model)) {
    const cap = modelCapability(model).toUpperCase();
    pills.push(model.variant, cap, "0 GiB Idle");
    reasons.push(
      zh
        ? `纯 Rust Metal 原生 ${cap} 引擎，${hw.chipName} 按需加载并在空闲时归零显存`
        : `Pure-Rust Metal native ${cap} runtime on ${hw.chipName} with on-demand load & 0 GiB idle unload`,
    );
    return {
      engine,
      decodeTps: Math.round(Math.max(20, Math.min(400, rawTps)) * 10) / 10,
      prefillTps: Math.round(250 * gpuScale),
      ttftMs: Math.round(120 / Math.sqrt(gpuScale)),
      memory,
      tuning,
      summaryPills: pills,
      reasons,
    };
  }

  if (model.architecture.toLowerCase().includes("gemma4")) {
    pills.push(model.variant, "BF16 KV");
    if (model.hasVision && !tuning.noVision) pills.push(zh ? "视觉" : "Vision");
    prefillMult = gpuScale;
  } else {
    const mtpBoost = tuning.tensaMtp
      ? tuning.tensaMtpDepth === 3
        ? 1.66
        : tuning.tensaMtpDepth === 2
          ? 1.56
          : 1.38
      : 1.0;
    const denseBoost =
      tuning.tensaDenseBits === "4" ? 1.09 : tuning.tensaDenseBits === "6" ? 1.04 : 1.0;
    const pleBoost = model.hasPle ? (tuning.tensaPleResident ? 1.08 : 0.96) : 1.0;
    const profBoost =
      tuning.tensaProfile === "fast"
        ? 1.06
        : tuning.tensaProfile === "compact"
          ? 0.94
          : 1.02;

    decodeMult = 1.06 * mtpBoost * denseBoost * pleBoost * profBoost;
    prefillMult = 1.05 * gpuScale;

    if (tuning.tensaMtp) pills.push(`MTP K=${tuning.tensaMtpDepth}`);
    pills.push(tuning.tensaDenseBits === "native" ? "8b Dense" : `${tuning.tensaDenseBits}b Dense`);
    pills.push(tuning.tensaProfile);
    if (model.hasPle) {
      pills.push(
        tuning.tensaPleResident
          ? "PLE GPU"
          : tuning.tensaProfile === "compact"
            ? "PLE 3b"
            : "PLE Unwired",
      );
    }

    reasons.push(
      zh
        ? `纯 Rust Metal 原生内核，${hw.chipName} (${hw.bandwidthGbps} GB/s) 空闲自动归零显存`
        : `Pure-Rust Metal kernels on ${hw.chipName} (${hw.bandwidthGbps} GB/s) with 0 GiB idle unload`,
    );
    if (tuning.tensaMtp) {
      reasons.push(
        zh
          ? `启用 Lightning MTP K=${tuning.tensaMtpDepth} + INT8 GDN 状态，单流解码提升 ~${Math.round((mtpBoost - 1) * 100)}%`
          : `Lightning MTP K=${tuning.tensaMtpDepth} + INT8 GDN state boosts solo decode by ~${Math.round((mtpBoost - 1) * 100)}%`,
      );
    }
  }

  const decodeTps = Math.round(Math.max(18, Math.min(285, rawTps * decodeMult)) * 10) / 10;
  const prefillTps = Math.round(
    Math.max(160, Math.min(4200, decodeTps * (model.isMoe ? 11.2 : 4.1) * prefillMult)),
  );

  return {
    engine,
    decodeTps,
    prefillTps,
    ttftMs: Math.round(ttftMs),
    memory,
    tuning,
    summaryPills: pills,
    reasons,
  };
}

export function recommendForHardware(
  hw: HardwareProfile,
  model: ModelDescriptor,
  goal: WorkloadGoal,
  currentTuning: TuningConfig,
): RecommendationReport {
  const tensaRecTuning = { ...defaultTuningForHardware(hw, model, goal), memoryBudgetGib: currentTuning.memoryBudgetGib };
  const tensaEst = estimatePerformance(hw, model, tensaRecTuning);
  const activeEst = estimatePerformance(hw, model, currentTuning);

  return {
    winner: "tensa",
    tensa: tensaEst,
    active: activeEst,
  };
}

export interface TuneCandidate {
  id: string;
  label: string;
  tuning: TuningConfig;
}

export function buildAutoTuneCandidates(
  hw: HardwareProfile,
  model: ModelDescriptor,
  base: TuningConfig,
): TuneCandidate[] {
  const zh = resolvedLocale() === "zh-Hans";
  const ramGb = hw.totalMemoryBytes / 1e9;

  if (isNonChatModel(model)) {
    const cap = modelCapability(model);
    return [
      {
        id: `tensa-${cap}-native`,
        label: isAsrModel(model) ? "BF16 · 14-Lang ASR" : model.variant,
        tuning: {
          ...base,
          tensaProfile: "native",
          tensaMtp: false,
          tensaDenseBits: "native",
          tensaPleResident: false,
          noVision: !model.hasVision,
          maxConcurrency: 1,
        },
      },
    ];
  }
  if (model.architecture.toLowerCase().includes("gemma4")) {
    return [
      {
        id: "gemma4-native",
        label: model.variant,
        tuning: {
          ...base,
          tensaProfile: "native",
          tensaMtp: false,
          tensaDenseBits: "native",
          maxConcurrency: 1,
        },
      },
    ];
  }
  if (model.hasPle && ramGb < 64) {
    return [
      {
        id: "tensa-compact-k3",
        label: zh ? "紧凑极速 · MTP K=3 + 3b PLE" : "Compact Fast · MTP K=3 + 3b PLE",
        tuning: {
          ...base,
          tensaProfile: "compact",
          tensaMtp: true,
          tensaMtpDepth: 3,
          tensaDenseBits: "4",
          tensaPleResident: false,
        },
      },
      {
        id: "tensa-compact-k2",
        label: zh ? "紧凑均衡 · MTP K=2 + 3b PLE" : "Compact Balanced · MTP K=2 + 3b PLE",
        tuning: {
          ...base,
          tensaProfile: "compact",
          tensaMtp: true,
          tensaMtpDepth: 2,
          tensaDenseBits: "4",
          tensaPleResident: false,
        },
      },
      {
        id: "tensa-compact-nomtp",
        label: zh ? "紧凑省内存 · 关闭 MTP + 3b PLE" : "Compact Low-Mem · MTP Off + 3b PLE",
        tuning: {
          ...base,
          tensaProfile: "compact",
          tensaMtp: false,
          tensaMtpDepth: 1,
          tensaDenseBits: "4",
          tensaPleResident: false,
        },
      },
    ];
  }
  return [
    {
      id: "tensa-fast-k3-4b",
      label: zh ? "极速 · MTP K=3 + 4b 稠密" : "Fast · MTP K=3 + 4b Dense",
      tuning: {
        ...base,
        tensaProfile: "fast",
        tensaMtp: true,
        tensaMtpDepth: 3,
        tensaDenseBits: "4",
        tensaPleResident: false,
      },
    },
    {
      id: "tensa-bal-k2-native",
      label: zh ? "均衡 · MTP K=2 + 无损 8b" : "Balanced · MTP K=2 + Native 8b",
      tuning: {
        ...base,
        tensaProfile: "balanced",
        tensaMtp: true,
        tensaMtpDepth: 2,
        tensaDenseBits: "native",
        tensaPleResident: false,
      },
    },
    ramGb >= 64
      ? {
          id: "tensa-ple-k3",
          label: zh ? "常驻 PLE · MTP K=3 + 4b" : "PLE Resident · MTP K=3 + 4b",
          tuning: {
            ...base,
            tensaProfile: "fast",
            tensaMtp: true,
            tensaMtpDepth: 3,
            tensaDenseBits: "4",
            tensaPleResident: true,
          },
        }
      : {
          id: "tensa-compact-k2",
          label: zh ? "紧凑省内存 · MTP K=2 + 4b" : "Compact · MTP K=2 + 4b",
          tuning: {
            ...base,
            tensaProfile: "compact",
            tensaMtp: true,
            tensaMtpDepth: 2,
            tensaDenseBits: "4",
            tensaPleResident: false,
          },
        },
  ];
}

export function scoreMeasurement(
  m: Pick<BenchmarkMeasurement, "decodeTps" | "prefillTps" | "ttftMs" | "aggregateTps">,
  goal: WorkloadGoal,
): number {
  if (goal === "solo") return m.decodeTps * 1.0 + m.prefillTps * 0.02 - m.ttftMs * 0.05;
  if (goal === "throughput") return m.aggregateTps * 0.8 + m.prefillTps * 0.05;
  if (goal === "context") return m.prefillTps * 0.09 + m.decodeTps * 0.65 - m.ttftMs * 0.06;
  return m.decodeTps * 0.75 + m.prefillTps * 0.04 + m.aggregateTps * 0.15 - m.ttftMs * 0.06;
}

export interface HttpBenchmarkResult {
  decodeTps: number;
  prefillTps: number;
  ttftMs: number;
  aggregateTps: number;
}

/** Runs real OpenAI `/v1/chat/completions` probes against the live local Tensa daemon. */
export async function runHttpBenchmark(
  baseUrl: string,
  apiKey: string | null,
  modelId: string,
  concurrency = 2,
): Promise<HttpBenchmarkResult> {
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

  const single = await runSingleCompletion(
    baseUrl,
    headers,
    modelId,
    "Write a concise Rust implementation of a lock-free ring buffer and explain memory ordering.",
    48,
  );

  const batchPrompt =
    "Summarize the trade-offs between INT8 and BF16 KV caches for long-context Apple Silicon inference.";
  const batchStart = Date.now();
  const lanes = Math.max(1, Math.min(4, concurrency));
  const batchResults = await Promise.all(
    Array.from({ length: lanes }, () => runSingleCompletion(baseUrl, headers, modelId, batchPrompt, 32)),
  );
  const batchElapsedSec = Math.max(0.05, (Date.now() - batchStart) / 1000);
  const totalBatchTokens = batchResults.reduce((acc, r) => acc + r.outputTokens, 0);
  const aggFromTimings = batchResults.reduce((acc, r) => acc + r.decodeTps, 0);
  const aggregateTps =
    aggFromTimings > 0
      ? Math.round(aggFromTimings * 10) / 10
      : Math.round((totalBatchTokens / batchElapsedSec) * 10) / 10;

  return {
    decodeTps: Math.round(single.decodeTps * 10) / 10,
    prefillTps: Math.round(single.prefillTps),
    ttftMs: Math.round(single.ttftMs),
    aggregateTps,
  };
}

interface SingleProbeResult {
  decodeTps: number;
  prefillTps: number;
  ttftMs: number;
  outputTokens: number;
}

async function runSingleCompletion(
  baseUrl: string,
  headers: Record<string, string>,
  modelId: string,
  prompt: string,
  maxTokens: number,
): Promise<SingleProbeResult> {
  const started = Date.now();
  const res = await fetch(`${baseUrl}/v1/chat/completions`, {
    method: "POST",
    headers,
    body: JSON.stringify({
      model: modelId,
      stream: false,
      temperature: 0,
      max_tokens: maxTokens,
      messages: [{ role: "user", content: prompt }],
    }),
  });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  const elapsedMs = Math.max(1, Date.now() - started);
  const data = (await res.json()) as {
    usage?: { prompt_tokens?: number; completion_tokens?: number };
    timings?: {
      predicted_per_second?: number;
      prompt_per_second?: number;
      ttft_ms?: number;
      prompt_ms?: number;
      predicted_n?: number;
    };
    x_tensa_generation_tps?: number;
    x_tensa_ttft_secs?: number;
  };

  const outTokens = data.timings?.predicted_n ?? data.usage?.completion_tokens ?? maxTokens;
  const decodeTps =
    data.timings?.predicted_per_second ??
    data.x_tensa_generation_tps ??
    outTokens / (elapsedMs / 1000);
  const prefillTps =
    data.timings?.prompt_per_second ??
    (data.usage?.prompt_tokens ?? 32) / Math.max(0.02, elapsedMs / 4000);
  const ttftMs =
    data.timings?.ttft_ms ??
    data.timings?.prompt_ms ??
    (typeof data.x_tensa_ttft_secs === "number"
      ? data.x_tensa_ttft_secs * 1000
      : Math.min(elapsedMs * 0.25, 450));

  return { decodeTps, prefillTps, ttftMs, outputTokens: outTokens };
}
