import type { LocalModelInfo } from "tensamo-native";

export type EngineId = "tensa" | "splash";

export interface ModelDescriptor {
  id: string;
  name: string;
  owner: string;
  variant: string;
  format: "mlx" | "gguf" | "unknown";
  architecture: string;
  /** Parameter summary e.g. "35B · 3B active" or "27B dense". */
  paramsLabel: string;
  totalParamsB: number;
  activeParamsB: number;
  isMoe: boolean;
  /** Weight size on disk in bytes. */
  sizeBytes: number;
  /** Streamed PLE / n-gram table bytes (0 if none). */
  streamedBytes: number;
  /** Vision projector bytes (0 if text-only). */
  visionBytes: number;
  /** Default draft model in-memory bytes (for Splash DFlash2). */
  draftBytes: number;
  nativeContext: number;
  maxContext: number;
  kvElementsPerToken: number;
  hasVision: boolean;
  hasMtp: boolean;
  hasPle: boolean;
  supportedEngines: EngineId[];
  isLocal: boolean;
  localPath?: string;
  compatibilityNote?: string;
}

/** Curated first-class models supported by Tensa and/or Splash (metadata only — never auto-downloaded). */
export const CURATED_MODELS: ModelDescriptor[] = [
  {
    id: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    name: "Qwen4-35B-A3B",
    owner: "mlx-community",
    variant: "oQ4e-MTP (MLX)",
    format: "mlx",
    architecture: "qwen4",
    paramsLabel: "35B · 3B active (MoE+PLE)",
    totalParamsB: 35,
    activeParamsB: 3.2,
    isMoe: true,
    sizeBytes: 29.8e9,
    streamedBytes: 10.2e9,
    visionBytes: 0,
    draftBytes: 1.3e9,
    nativeContext: 262_144,
    maxContext: 1_048_576,
    kvElementsPerToken: 16_384,
    hasVision: false,
    hasMtp: true,
    hasPle: true,
    supportedEngines: ["tensa", "splash"],
    isLocal: false,
  },
  {
    id: "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
    name: "Qwen4-35B-A3B",
    owner: "unsloth",
    variant: "UD-Q4_K_M",
    format: "gguf",
    architecture: "qwen4",
    paramsLabel: "35B · 3B active (MoE+PLE)",
    totalParamsB: 35,
    activeParamsB: 3.2,
    isMoe: true,
    sizeBytes: 34.5e9,
    streamedBytes: 11.5e9,
    visionBytes: 1.1e9,
    draftBytes: 1.3e9,
    nativeContext: 262_144,
    maxContext: 1_048_576,
    kvElementsPerToken: 16_384,
    hasVision: true,
    hasMtp: false,
    hasPle: true,
    supportedEngines: ["splash"],
    isLocal: false,
  },
  {
    id: "unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_M",
    name: "Qwen3.6-35B-A3B",
    owner: "unsloth",
    variant: "UD-Q4_K_M",
    format: "gguf",
    architecture: "qwen3_5_moe",
    paramsLabel: "35B · 3B active (MoE)",
    totalParamsB: 35,
    activeParamsB: 3.0,
    isMoe: true,
    sizeBytes: 22.1e9,
    streamedBytes: 0,
    visionBytes: 0.9e9,
    draftBytes: 1.1e9,
    nativeContext: 262_144,
    maxContext: 1_048_576,
    kvElementsPerToken: 16_384,
    hasVision: true,
    hasMtp: false,
    hasPle: false,
    supportedEngines: ["splash"],
    isLocal: false,
  },
  {
    id: "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
    name: "Qwen3.8-27B",
    owner: "unsloth",
    variant: "UD-Q4_K_M",
    format: "gguf",
    architecture: "qwen3_5",
    paramsLabel: "27B dense",
    totalParamsB: 27,
    activeParamsB: 27,
    isMoe: false,
    sizeBytes: 18.6e9,
    streamedBytes: 0,
    visionBytes: 0.9e9,
    draftBytes: 1.2e9,
    nativeContext: 262_144,
    maxContext: 1_048_576,
    kvElementsPerToken: 24_576,
    hasVision: true,
    hasMtp: false,
    hasPle: false,
    supportedEngines: ["splash"],
    isLocal: false,
  },
  {
    id: "unsloth/flint-GGUF:UD-Q4_K_XL",
    name: "Flint",
    owner: "unsloth",
    variant: "UD-Q4_K_XL",
    format: "gguf",
    architecture: "flint",
    paramsLabel: "32B dense",
    totalParamsB: 32,
    activeParamsB: 32,
    isMoe: false,
    sizeBytes: 24.4e9,
    streamedBytes: 0,
    visionBytes: 0,
    draftBytes: 1.2e9,
    nativeContext: 262_144,
    maxContext: 262_144,
    kvElementsPerToken: 24_576,
    hasVision: false,
    hasMtp: false,
    hasPle: false,
    supportedEngines: ["splash"],
    isLocal: false,
  },
  {
    id: "unsloth/Inkling-2-Mini-GGUF:UD-Q4_K_M",
    name: "Inkling-2-Mini",
    owner: "unsloth",
    variant: "UD-Q4_K_M",
    format: "gguf",
    architecture: "inkling2",
    paramsLabel: "22B · 1M native ctx",
    totalParamsB: 22,
    activeParamsB: 22,
    isMoe: false,
    sizeBytes: 16.2e9,
    streamedBytes: 0,
    visionBytes: 0.8e9,
    draftBytes: 1.0e9,
    nativeContext: 262_144,
    maxContext: 1_010_000,
    kvElementsPerToken: 16_384,
    hasVision: true,
    hasMtp: false,
    hasPle: false,
    supportedEngines: ["splash"],
    isLocal: false,
  },
];

export function mergeLocalAndCatalog(localModels: LocalModelInfo[]): ModelDescriptor[] {
  const out: ModelDescriptor[] = [];
  const localById = new Map<string, LocalModelInfo>();
  for (const m of localModels) {
    localById.set(m.id, m);
  }

  // Put discovered local models first so the user sees what is already on their Mac immediately.
  for (const lm of localModels) {
    const engines = lm.supportedEngines.filter(
      (e): e is EngineId => e === "tensa" || e === "splash",
    );
    const lower = lm.id.toLowerCase();
    const isMoe = lower.includes("a3b") || lower.includes("moe");
    const estB = Math.max(2, Math.round((lm.sizeBytes / 1e9) * 1.65));
    out.push({
      id: lm.id,
      name: lm.name,
      owner: lm.owner,
      variant: lm.variant,
      format: lm.format === "mlx" || lm.format === "gguf" ? lm.format : "unknown",
      architecture: lm.architecture,
      paramsLabel: lower.includes("e4b")
        ? "E4B (4B effective · MLX 4-bit)"
        : `${estB}B (${lm.variant})`,
      totalParamsB: lower.includes("e4b") ? 8 : estB,
      activeParamsB: lower.includes("e4b") ? 4 : isMoe ? 3.2 : estB,
      isMoe,
      sizeBytes: lm.sizeBytes,
      streamedBytes: lm.streamedBytes,
      visionBytes: lm.hasVision ? 0.6e9 : 0,
      draftBytes: 0.9e9,
      nativeContext: lm.nativeContext || 131_072,
      maxContext: Math.max(lm.nativeContext || 131_072, 262_144),
      kvElementsPerToken: lm.kvElementsPerToken || 32_768,
      hasVision: lm.hasVision,
      hasMtp: lm.hasMtp,
      hasPle: lower.includes("qwen4"),
      supportedEngines: engines,
      isLocal: true,
      localPath: lm.path,
      compatibilityNote: lm.compatibilityNote || undefined,
    });
  }

  for (const cm of CURATED_MODELS) {
    if (!localById.has(cm.id)) {
      out.push(cm);
    }
  }
  return out;
}
