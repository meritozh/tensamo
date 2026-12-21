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
  isCustom?: boolean;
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

const SAFE_SEGMENT = /^[A-Za-z0-9._-]+$/;

/**
 * Normalizes a user-supplied model name or Hugging Face / ModelScope URL into
 * `<owner>/<repo>` or `<owner>/<repo>:<quant>`. Returns `null` if invalid.
 */
export function normalizeCustomModelId(raw: string): string | null {
  let text = raw.trim();
  if (!text) return null;

  // Strip query strings / fragments first.
  text = text.split(/[?#]/, 1)[0].trim();

  // Strip known Hub URL prefixes so pasted browser links work seamlessly.
  const urlMatch = text.match(
    /^https?:\/\/(?:www\.)?(?:huggingface\.co|hf-mirror\.com|modelscope\.cn\/models)\/(.+)$/i,
  );
  if (urlMatch) {
    const parts = urlMatch[1].split("/").filter(Boolean);
    if (parts.length < 2) return null;
    text = `${parts[0]}/${parts[1]}`;
  }

  text = text.replace(/^\/+|\/+$/g, "");

  // Optional `:quant` suffix (e.g. `unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M`).
  const colonIdx = text.indexOf(":");
  if (colonIdx !== -1 && text.indexOf(":", colonIdx + 1) !== -1) {
    return null;
  }
  const repoPart = colonIdx === -1 ? text : text.slice(0, colonIdx).trim();
  const quant = colonIdx === -1 ? "" : text.slice(colonIdx + 1).trim();
  if (colonIdx !== -1 && !quant) return null;

  const segments = repoPart.split("/");
  if (segments.length !== 2) return null;
  const [owner, repo] = segments;

  const isValidSeg = (s: string) =>
    s.length > 0 && s !== "." && s !== ".." && SAFE_SEGMENT.test(s);
  if (!isValidSeg(owner) || !isValidSeg(repo)) return null;
  if (quant && !isValidSeg(quant)) return null;

  return quant ? `${owner}/${repo}:${quant}` : `${owner}/${repo}`;
}

export function createCustomModelDescriptor(id: string): ModelDescriptor {
  const colonIdx = id.indexOf(":");
  const repoPart = colonIdx === -1 ? id : id.slice(0, colonIdx);
  const quant = colonIdx === -1 ? undefined : id.slice(colonIdx + 1);
  const [owner, name] = repoPart.split("/");
  const lower = id.toLowerCase();

  const format: ModelDescriptor["format"] =
    quant || lower.includes("gguf")
      ? "gguf"
      : lower.includes("mlx") ||
          lower.includes("oq4") ||
          lower.includes("4bit") ||
          lower.includes("8bit")
        ? "mlx"
        : "unknown";

  const isMoe = lower.includes("a3b") || lower.includes("moe");
  let architecture = "custom";
  if (lower.includes("gemma-4") || lower.includes("gemma4")) architecture = "gemma4";
  else if (lower.includes("qwen4")) architecture = "qwen4";
  else if (
    lower.includes("qwen3.5") ||
    lower.includes("qwen3.6") ||
    lower.includes("qwen3_5") ||
    lower.includes("qwen3-5")
  ) {
    architecture = isMoe ? "qwen3_5_moe" : "qwen3_5";
  } else if (lower.includes("flint")) architecture = "flint";
  else if (lower.includes("inkling")) architecture = "inkling2";

  let supportedEngines: EngineId[];
  if (format === "gguf") supportedEngines = ["splash"];
  else if (architecture === "gemma4") supportedEngines = ["tensa"];
  else if (architecture === "qwen4") supportedEngines = ["tensa", "splash"];
  else if (
    architecture === "qwen3_5_moe" ||
    architecture === "qwen3_5" ||
    architecture === "flint" ||
    architecture === "inkling2"
  ) {
    supportedEngines = ["splash"];
  } else {
    supportedEngines = ["splash", "tensa"];
  }

  const paramMatch = lower.match(/(\d+(?:\.\d+)?)b(?![a-z0-9])/);
  const totalParamsB = lower.includes("e4b")
    ? 8
    : paramMatch
      ? Math.max(1, Number.parseFloat(paramMatch[1]))
      : 8;
  const activeParamsB = lower.includes("e4b") ? 4 : isMoe ? Math.min(totalParamsB, 3.2) : totalParamsB;
  const is4bit = lower.includes("4bit") || lower.includes("q4") || lower.includes("oq4");
  const sizeBytes = Math.max(2e9, totalParamsB * (is4bit ? 0.65e9 : 0.9e9));
  const variant = quant ?? (format === "mlx" ? "MLX" : format === "gguf" ? "GGUF" : "Hub");
  const hasVision = lower.includes("vl") || lower.includes("vision") || lower.includes("gemma-4");
  const hasMtp = lower.includes("mtp");
  const hasPle = architecture === "qwen4";

  return {
    id,
    name,
    owner,
    variant,
    format,
    architecture,
    paramsLabel: paramMatch ? `${paramMatch[1]}B · ${variant}` : variant,
    totalParamsB,
    activeParamsB,
    isMoe,
    sizeBytes,
    streamedBytes: hasPle ? totalParamsB * 0.28e9 : 0,
    visionBytes: hasVision ? 0.8e9 : 0,
    draftBytes: format === "gguf" ? 1.1e9 : 0,
    nativeContext: 131_072,
    maxContext: 262_144,
    kvElementsPerToken: 16_384,
    hasVision,
    hasMtp,
    hasPle,
    supportedEngines,
    isLocal: false,
    isCustom: true,
  };
}

export function mergeLocalAndCatalog(
  localModels: LocalModelInfo[],
  customModelIds: string[] = [],
): ModelDescriptor[] {
  const out: ModelDescriptor[] = [];
  const seen = new Set<string>();

  // Put discovered local models first so the user sees what is already on their Mac immediately.
  for (const lm of localModels) {
    seen.add(lm.id);
    const curated = CURATED_MODELS.find((cm) => cm.id === lm.id);
    const engines = lm.supportedEngines.filter(
      (e): e is EngineId => e === "tensa" || e === "splash",
    );
    const lower = lm.id.toLowerCase();
    const isMoe = curated ? curated.isMoe : lower.includes("a3b") || lower.includes("moe");
    const hasPle = curated ? curated.hasPle : lower.includes("qwen4");
    const estB = Math.max(2, Math.round((lm.sizeBytes / 1e9) * 1.65));
    const nativeContext = lm.nativeContext || curated?.nativeContext || 131_072;
    out.push({
      id: lm.id,
      name: curated ? curated.name : lm.name,
      owner: lm.owner || curated?.owner || "",
      variant: curated ? curated.variant : lm.variant,
      format:
        lm.format === "mlx" || lm.format === "gguf"
          ? lm.format
          : curated?.format ?? "unknown",
      architecture: lm.architecture || curated?.architecture || "custom",
      paramsLabel: curated
        ? curated.paramsLabel
        : lower.includes("e4b")
          ? "E4B (4B effective · MLX 4-bit)"
          : `${estB}B (${lm.variant})`,
      totalParamsB: curated ? curated.totalParamsB : lower.includes("e4b") ? 8 : estB,
      activeParamsB: curated
        ? curated.activeParamsB
        : lower.includes("e4b")
          ? 4
          : isMoe
            ? 3.2
            : estB,
      isMoe,
      sizeBytes: lm.sizeBytes > 0 ? lm.sizeBytes : curated?.sizeBytes ?? 0,
      streamedBytes:
        lm.streamedBytes > 0
          ? lm.streamedBytes
          : curated
            ? curated.streamedBytes
            : hasPle
              ? Math.round(lm.sizeBytes * 0.3)
              : 0,
      visionBytes: curated ? curated.visionBytes : lm.hasVision ? 0.6e9 : 0,
      draftBytes: curated ? curated.draftBytes : 0.9e9,
      nativeContext,
      maxContext: curated
        ? Math.max(lm.nativeContext || 0, curated.maxContext)
        : Math.max(nativeContext, 262_144),
      kvElementsPerToken: curated ? curated.kvElementsPerToken : lm.kvElementsPerToken || 32_768,
      hasVision: curated ? curated.hasVision : lm.hasVision,
      hasMtp: curated ? lm.hasMtp || curated.hasMtp : lm.hasMtp,
      hasPle,
      supportedEngines: engines.length > 0 ? engines : curated?.supportedEngines ?? [],
      isLocal: true,
      localPath: lm.path,
      compatibilityNote: lm.compatibilityNote || undefined,
    });
  }

  for (const cid of customModelIds) {
    if (seen.has(cid)) continue;
    const curated = CURATED_MODELS.find((cm) => cm.id === cid);
    if (curated) {
      out.push({ ...curated, isCustom: true });
    } else {
      out.push(createCustomModelDescriptor(cid));
    }
    seen.add(cid);
  }

  for (const cm of CURATED_MODELS) {
    if (!seen.has(cm.id)) {
      out.push(cm);
      seen.add(cm.id);
    }
  }
  return out;
}
