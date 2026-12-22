import type { LocalModelInfo } from "tensamo-native";

export type EngineId = "tensa" | "splash";

export interface ModelDescriptor {
  id: string;
  name: string;
  owner: string;
  variant: string;
  format: "mlx" | "gguf" | "unknown";
  architecture: string;
  /** Primary inference capability ("chat" by default, or media/audio/routing capability). */
  capability?: "chat" | "asr" | "tts" | "music" | "video" | "image" | "svg" | "realtime" | "decide";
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
  /** Additional BF16 KV elements retained in Gemma's 512-token sliding window. */
  slidingKvElementsPerToken?: number;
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
  {
    id: "unsloth/gemma-4-E4B-it-UD-MLX-4bit",
    name: "Gemma 4 E4B IT",
    owner: "unsloth",
    variant: "UD-MLX-4bit",
    format: "mlx",
    architecture: "gemma4",
    paramsLabel: "8B · 4B effective (PLE)",
    totalParamsB: 8,
    activeParamsB: 4,
    isMoe: false,
    sizeBytes: 6_574_700_807,
    streamedBytes: 0,
    visionBytes: 338_662_272,
    draftBytes: 0,
    nativeContext: 131_072,
    maxContext: 131_072,
    // Of 42 layers, 18 share KV. Four full and 20 sliding layers store K and V.
    kvElementsPerToken: 4 * 2 * 2 * 512,
    slidingKvElementsPerToken: 20 * 2 * 2 * 256,
    hasVision: true,
    hasMtp: false,
    hasPle: true,
    supportedEngines: ["tensa"],
    isLocal: false,
  },
  {
    id: "CohereLabs/cohere-transcribe-2.0-nano",
    name: "Cohere Transcribe 2.0 Nano",
    owner: "CohereLabs",
    variant: "BF16 · ASR",
    format: "mlx",
    architecture: "cohere_asr",
    capability: "asr",
    paramsLabel: "456M · 14-Lang ASR",
    totalParamsB: 0.46,
    activeParamsB: 0.46,
    isMoe: false,
    sizeBytes: 1_250_000_000,
    streamedBytes: 0,
    visionBytes: 0,
    draftBytes: 0,
    nativeContext: 4_096,
    maxContext: 4_096,
    kvElementsPerToken: 0,
    hasVision: false,
    hasMtp: false,
    hasPle: false,
    supportedEngines: ["tensa"],
    isLocal: false,
  },
  {
    id: "mlx-community/VoxCPM2-8bit",
    name: "VoxCPM2",
    owner: "mlx-community",
    variant: "8-bit · TTS",
    format: "mlx",
    architecture: "voxcpm",
    capability: "tts",
    paramsLabel: "48 kHz Zero-Shot TTS",
    totalParamsB: 1.4,
    activeParamsB: 1.4,
    isMoe: false,
    sizeBytes: 1_400_000_000,
    streamedBytes: 0,
    visionBytes: 0,
    draftBytes: 0,
    nativeContext: 4_096,
    maxContext: 4_096,
    kvElementsPerToken: 0,
    hasVision: false,
    hasMtp: false,
    hasPle: false,
    supportedEngines: ["tensa"],
    isLocal: false,
  },
  {
    id: "yunfengwang/IndexTTS-2.5-mlx",
    name: "IndexTTS 2.5",
    owner: "yunfengwang",
    variant: "MLX · Expressive TTS",
    format: "mlx",
    architecture: "index_tts",
    capability: "tts",
    paramsLabel: "Emotion + Voice Clone TTS",
    totalParamsB: 2.2,
    activeParamsB: 2.2,
    isMoe: false,
    sizeBytes: 3_500_000_000,
    streamedBytes: 0,
    visionBytes: 0,
    draftBytes: 0,
    nativeContext: 4_096,
    maxContext: 4_096,
    kvElementsPerToken: 0,
    hasVision: false,
    hasMtp: false,
    hasPle: false,
    supportedEngines: ["tensa"],
    isLocal: false,
  },
  {
    id: "baidu/Unlimited-SVG",
    name: "Unlimited-SVG",
    owner: "baidu",
    variant: "Q8 · Image→SVG",
    format: "mlx",
    architecture: "unlimited_svg",
    capability: "svg",
    paramsLabel: "SAM+CLIP · 64-Expert MoE",
    totalParamsB: 5.5,
    activeParamsB: 2.0,
    isMoe: true,
    sizeBytes: 5_700_000_000,
    streamedBytes: 0,
    visionBytes: 0,
    draftBytes: 0,
    nativeContext: 18_432,
    maxContext: 18_432,
    kvElementsPerToken: 0,
    hasVision: true,
    hasMtp: false,
    hasPle: false,
    supportedEngines: ["tensa"],
    isLocal: false,
  },
  {
    id: "ACE-Music/ACE-Music-V1-Flash",
    name: "ACE-Music V1 Flash",
    owner: "ACE-Music",
    variant: "INT4 · Music",
    format: "mlx",
    architecture: "ace_music",
    capability: "music",
    paramsLabel: "48 kHz Stereo Song Gen",
    totalParamsB: 7.2,
    activeParamsB: 7.2,
    isMoe: false,
    sizeBytes: 7_200_000_000,
    streamedBytes: 0,
    visionBytes: 0,
    draftBytes: 0,
    nativeContext: 4_096,
    maxContext: 4_096,
    kvElementsPerToken: 0,
    hasVision: false,
    hasMtp: false,
    hasPle: false,
    supportedEngines: ["tensa"],
    isLocal: false,
  },
  {
    id: "black-forest-labs/FLUX.1-schnell",
    name: "FLUX.1 Schnell",
    owner: "black-forest-labs",
    variant: "4-Step · Image",
    format: "mlx",
    architecture: "flux_schnell",
    capability: "image",
    paramsLabel: "12B · Text-to-Image + LoRA",
    totalParamsB: 12,
    activeParamsB: 12,
    isMoe: false,
    sizeBytes: 24_000_000_000,
    streamedBytes: 0,
    visionBytes: 0,
    draftBytes: 0,
    nativeContext: 512,
    maxContext: 512,
    kvElementsPerToken: 0,
    hasVision: false,
    hasMtp: false,
    hasPle: false,
    supportedEngines: ["tensa"],
    isLocal: false,
  },
  {
    id: "StrandsAgents/strands-decider-E2B-gemma4-v2-2611",
    name: "Strands Decider E2B",
    owner: "StrandsAgents",
    variant: "Gemma 4 · Decide",
    format: "mlx",
    architecture: "strands_decider",
    capability: "decide",
    paramsLabel: "E2B · Text+Image Routing",
    totalParamsB: 5.0,
    activeParamsB: 2.3,
    isMoe: false,
    sizeBytes: 9_000_000_000,
    streamedBytes: 0,
    visionBytes: 0,
    draftBytes: 0,
    nativeContext: 32_768,
    maxContext: 32_768,
    kvElementsPerToken: 0,
    hasVision: true,
    hasMtp: false,
    hasPle: true,
    supportedEngines: ["tensa"],
    isLocal: false,
  },
];

export function modelCapability(
  model: Pick<ModelDescriptor, "architecture" | "capability" | "id">,
): NonNullable<ModelDescriptor["capability"]> {
  if (model.capability) return model.capability;
  const arch = model.architecture.toLowerCase();
  const id = model.id.toLowerCase();
  if (
    arch.includes("cohere_asr") ||
    arch.includes("cohere-asr") ||
    arch.includes("cohere_transcribe") ||
    id.includes("cohere-transcribe")
  ) {
    return "asr";
  }
  if (arch.includes("voxcpm") || arch.includes("index_tts") || id.includes("voxcpm") || id.includes("indextts")) {
    return "tts";
  }
  if (arch.includes("ace_music") || id.includes("ace-music")) return "music";
  if (arch.includes("ltx") || arch.includes("wan") || id.includes("ltx-2") || id.includes("wan_2.2") || id.includes("wan-2.2")) {
    return "video";
  }
  if (arch.includes("flux") || id.includes("flux.1-schnell") || id.includes("flux-schnell")) return "image";
  if (arch.includes("unlimited_svg") || id.includes("unlimited-svg")) return "svg";
  if (arch.includes("fish_realtime") || id.includes("realtime1-mini") || id.includes("fish-realtime")) return "realtime";
  if (arch.includes("strands_decider") || id.includes("strands-decider")) return "decide";
  return "chat";
}

export function isAsrModel(
  model: Pick<ModelDescriptor, "architecture" | "capability" | "id">,
): boolean {
  return modelCapability(model) === "asr";
}

export function isNonChatModel(
  model: Pick<ModelDescriptor, "architecture" | "capability" | "id">,
): boolean {
  return modelCapability(model) !== "chat";
}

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
  if (lower.includes("cohere-transcribe") || lower.includes("cohere_asr")) architecture = "cohere_asr";
  else if (lower.includes("strands-decider")) architecture = "strands_decider";
  else if (lower.includes("voxcpm")) architecture = "voxcpm";
  else if (lower.includes("indextts")) architecture = "index_tts";
  else if (lower.includes("ace-music")) architecture = "ace_music";
  else if (lower.includes("ltx-2") || lower.includes("/ltx")) architecture = "ltx";
  else if (lower.includes("wan_2.2") || lower.includes("wan-2.2") || lower.includes("wan2.2")) architecture = "wan";
  else if (lower.includes("flux.1-schnell") || lower.includes("flux-schnell")) architecture = "flux_schnell";
  else if (lower.includes("unlimited-svg")) architecture = "unlimited_svg";
  else if (lower.includes("realtime1-mini") || lower.includes("fish-realtime")) architecture = "fish_realtime";
  else if (lower.includes("gemma-4") || lower.includes("gemma4")) architecture = "gemma4";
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

  const capability = modelCapability({ architecture, id });
  const isAsr = capability === "asr";
  const isMedia = capability !== "chat";
  let supportedEngines: EngineId[];
  if (format === "gguf") supportedEngines = ["splash"];
  else if (isMedia || architecture === "gemma4") supportedEngines = ["tensa"];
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
  const totalParamsB = isAsr
    ? lower.includes("nano")
      ? 0.46
      : 2.0
    : lower.includes("e4b")
      ? 8
      : paramMatch
        ? Math.max(1, Number.parseFloat(paramMatch[1]))
        : 8;
  const activeParamsB = isAsr
    ? totalParamsB
    : lower.includes("e4b")
      ? 4
      : isMoe
        ? Math.min(totalParamsB, 3.2)
        : totalParamsB;
  const is4bit = lower.includes("4bit") || lower.includes("q4") || lower.includes("oq4");
  const sizeBytes = isAsr
    ? lower.includes("nano")
      ? 1_250_000_000
      : 4_200_000_000
    : capability === "tts"
      ? lower.includes("indextts")
        ? 3_500_000_000
        : 1_400_000_000
      : capability === "music"
        ? 7_200_000_000
        : capability === "svg"
          ? 5_700_000_000
          : capability === "image"
            ? 24_000_000_000
            : capability === "video"
              ? lower.includes("5b")
                ? 12_000_000_000
                : 22_000_000_000
              : Math.max(2e9, totalParamsB * (is4bit ? 0.65e9 : 0.9e9));
  const variant =
    quant ??
    (isMedia
      ? capability.toUpperCase()
      : format === "mlx"
        ? "MLX"
        : format === "gguf"
          ? "GGUF"
          : "Hub");
  const hasVision =
    capability === "svg" ||
    capability === "decide" ||
    (!isMedia && (lower.includes("vl") || lower.includes("vision") || lower.includes("gemma-4")));
  const hasMtp = !isMedia && lower.includes("mtp");
  const hasPle = architecture === "qwen4";

  return {
    id,
    name,
    owner,
    variant,
    format: isMedia ? "mlx" : format,
    architecture,
    capability,
    paramsLabel: isAsr
      ? lower.includes("nano")
        ? "456M · 14-Lang ASR"
        : "2B · 14-Lang ASR"
      : isMedia
        ? `${capability.toUpperCase()} · Tensa`
        : paramMatch
          ? `${paramMatch[1]}B · ${variant}`
          : variant,
    totalParamsB,
    activeParamsB,
    isMoe,
    sizeBytes,
    streamedBytes: hasPle ? totalParamsB * 0.28e9 : 0,
    visionBytes: hasVision ? 0.8e9 : 0,
    draftBytes: format === "gguf" ? 1.1e9 : 0,
    nativeContext: isMedia ? 4_096 : 131_072,
    maxContext: isMedia ? 4_096 : 262_144,
    kvElementsPerToken: isMedia ? 0 : 16_384,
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
    const architecture = lm.architecture || curated?.architecture || "custom";
    const capability = curated?.capability ?? modelCapability({ architecture, id: lm.id });
    const isAsr = capability === "asr";
    const isMedia = capability !== "chat";
    out.push({
      id: lm.id,
      name: curated ? curated.name : lm.name,
      owner: lm.owner || curated?.owner || "",
      variant: curated ? curated.variant : isAsr ? "BF16 · ASR" : isMedia ? capability.toUpperCase() : lm.variant,
      format:
        lm.format === "mlx" || lm.format === "gguf"
          ? lm.format
          : curated?.format ?? "unknown",
      architecture,
      capability,
      paramsLabel: curated
        ? curated.paramsLabel
        : isAsr
          ? lower.includes("nano")
            ? "456M · 14-Lang ASR"
            : "2B · 14-Lang ASR"
          : isMedia
            ? `${capability.toUpperCase()} · Tensa`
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
      slidingKvElementsPerToken: curated?.slidingKvElementsPerToken,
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
