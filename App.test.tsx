import { expect, open, test } from "nsh/test";
import type { LayoutTreeNode } from "nsh/test";
import { Engines, Models } from "tensamo-native";
import {
  buildAutoTuneCandidates,
  defaultTuningForHardware,
  estimateMemory,
} from "./src/engines/advisor";
import {
  createCustomModelDescriptor,
  mergeLocalAndCatalog,
  normalizeCustomModelId,
} from "./src/engines/catalog";
import { parsePrometheus, shutdownForQuit } from "./src/store/appStore";

test("Tensa telemetry uses family totals and retains active checkpoint rates", () => {
  const metrics = parsePrometheus(`
    gemma4_requests_total{model="a",family="gemma4"} 3
    gemma4_requests_total{model="b",family="gemma4"} 5
    tensa_gemma4_requests_total 8
    gemma4_decode_tok_per_sec{model="a",family="gemma4"} 42.5
    gemma4_decode_tok_per_sec{model="b",family="gemma4"} 0
    qwen4_requests_total 2
  `);
  expect(metrics.gemma4_requests_total).toBe(8);
  expect(metrics.gemma4_decode_tok_per_sec).toBe(42.5);
  expect(metrics.qwen4_requests_total).toBe(2);
});

test("only compiled model families are offered for inference", () => {
  const catalog = mergeLocalAndCatalog([]);
  const unavailable = catalog.filter((model) => !["gemma4", "qwen4", "cohere_asr"].includes(model.architecture));
  expect(unavailable.length).toBe(6);
  for (const model of unavailable) {
    expect(model.supportedEngines).toEqual([]);
    expect(model.compatibilityNote?.includes("adapter")).toBe(true);
    expect(createCustomModelDescriptor(model.id).supportedEngines).toEqual([]);
  }
  expect(Engines.availability().tensaPath).toBe("embedded");
  expect(Engines.availability().tensaVersion).toBe("0.14.0 (embedded)");
});

function findNodeByTestId(
  nodes: LayoutTreeNode[],
  testID: string,
): LayoutTreeNode | null {
  for (const node of nodes) {
    if (node.testID === testID) return node;
    const found = findNodeByTestId(node.children, testID);
    if (found) return found;
  }
  return null;
}

function collectOverflows(
  nodes: LayoutTreeNode[],
  maxRight: number,
  out: string[] = [],
): string[] {
  for (const node of nodes) {
    if (!node.hidden && node.frame.width > 0 && node.frame.height > 0) {
      const right = node.frame.x + node.frame.width;
      if (right > maxRight) {
        out.push(
          `${node.type}${node.testID ? `#${node.testID}` : ""} right=${right.toFixed(1)} (x=${node.frame.x.toFixed(1)}, w=${node.frame.width.toFixed(1)})`,
        );
      }
    }
    collectOverflows(node.children, maxRight, out);
  }
  return out;
}

// Disable auto-start, Magpie mutation, and remote Hub access during headless UI tests so tests
// remain deterministic and never touch the user's live ~/.config/magpie.
const TEST_STORAGE = {
  "tensamo.settings.v1": JSON.stringify({
    autoStart: false,
    magpieAutoSync: false,
    offline: true,
    lazyLoad: false,
    autoUnload: true,
    ttlSeconds: 600,
  }),
};

test("renders main panel with hardware summary, Magpie card, and toggles Chinese/English", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    storage: TEST_STORAGE,
  });

  expect(app.shows("text:Magpie 统一网关")).toBe(true);
  expect(app.shows("text:Tensa 多模型常驻服务")).toBe(true);
  expect(app.shows("id:engine-select")).toBe(false);
  expect(app.shows("id:model-select")).toBe(true);
  expect(app.shows("id:model-input")).toBe(true);
  expect(app.shows("text:性能推荐与调优")).toBe(true);
  expect(app.shows("text:启动")).toBe(true);

  await app.press("id:locale-toggle");
  await app.waitFor("text:Magpie Gateway");
  expect(app.shows("text:Tensa Multi-Model Daemon")).toBe(true);
  expect(app.shows("text:Performance & Tuning")).toBe(true);
  expect(app.shows("text:Start")).toBe(true);

  await app.press("id:locale-toggle");
  await app.waitFor("text:性能推荐与调优");
});

test("navigates to Settings and Logs screens and shows Tensa-only controls, auto-start, and TTL", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    storage: TEST_STORAGE,
  });

  await app.press("id:open-settings");
  await app.waitFor("id:tensa-runtime-card");
  expect(app.shows("id:pick-engine-splash")).toBe(false);
  expect(app.shows("id:auto-start-switch")).toBe(true);
  expect(app.shows("text:自动接入 Magpie")).toBe(true);
  expect(app.shows("text:Lightning MTP 投机解码")).toBe(true);
  expect(app.shows("text:按需自动加载（Auto-Load）")).toBe(true);
  expect(app.shows("text:空闲自动卸载（Auto-Unload）")).toBe(true);
  expect(app.shows("id:ttl-seconds-input")).toBe(true);

  // Toggling Auto-Unload switch hides and restores TTL controls cleanly
  await app.press("id:auto-unload-switch");
  await app.waitUntil(() => !app.shows("id:ttl-seconds-input"));
  await app.press("id:auto-unload-switch");
  await app.waitFor("id:ttl-seconds-input");

  // Model download source selector defaults to ModelScope and supports switching
  expect(app.shows("text:模型下载源与镜像")).toBe(true);
  expect(app.shows("text:modelscope.cn")).toBe(true);
  await app.press("id:source-huggingface");
  await app.waitFor("text:huggingface.co");
  await app.press("id:source-custom");
  await app.waitFor("id:custom-mirror-input");
  await app.press("id:source-modelscope");
  await app.waitFor("text:modelscope.cn");

  expect(app.shows("text:软件更新")).toBe(true);
  expect(app.shows("id:check-update-btn")).toBe(true);
  await app.press("id:check-update-btn");
  await app.waitFor("id:floating-toast");
  expect(app.shows("text:Tensamo 已是最新版本")).toBe(true);

  await app.press("id:settings-back");
  await app.waitFor("id:open-logs");

  await app.press("id:open-logs");
  await app.waitFor("id:logs-back");
  await app.press("id:logs-back");
  await app.waitFor("id:main-action-btn");
});

test("supports animated NavStack back navigation and segmented goal switching without overflow", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    storage: TEST_STORAGE,
  });

  await app.waitFor("id:goal-solo");
  await app.press("id:goal-balanced");
  await app.press("id:goal-context");
  await app.press("id:goal-throughput");
  await app.press("id:goal-solo");
  expect(collectOverflows(app.layoutTree(), 397)).toEqual([]);

  await app.press("id:open-settings");
  await app.waitFor("id:tensa-runtime-card");
  await app.back();
  await app.waitFor("id:open-logs");

  await app.press("id:open-logs");
  await app.waitFor("id:logs-back");
  await app.back();
  await app.waitFor("id:main-action-btn");
});

test("keeps all main-panel elements within 396px width for long model metadata", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    storage: {
      "tensamo.settings.v1": JSON.stringify({
        autoStart: false,
        magpieAutoSync: false,
        offline: true,
        lazyLoad: false,
        autoUnload: true,
        ttlSeconds: 600,
        modelId: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
      }),
    },
  });

  await app.waitFor("id:model-select");
  const overflows = collectOverflows(app.layoutTree(), 397);
  expect(overflows).toEqual([]);
});

test("shows toast as floating overlay without shifting layout", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    storage: TEST_STORAGE,
  });

  await app.waitFor("id:model-select");
  const before = findNodeByTestId(app.layoutTree(), "model-select");
  expect(before).not.toBeNull();

  await app.press("id:copy-magpie-slug");
  await app.waitFor("id:floating-toast");
  const tree = app.layoutTree();
  const toast = findNodeByTestId(tree, "floating-toast");
  const after = findNodeByTestId(tree, "model-select");
  expect(toast).not.toBeNull();
  expect(after).not.toBeNull();
  expect(toast!.frame.y).toBeLessThan(100);
  expect(after!.frame.y).toBe(before!.frame.y);
});

test("validates custom owner/repo model input and normalizes HF/ModelScope URLs", async () => {
  expect(normalizeCustomModelId("mlx-community/Qwen4-35B-A3B-oQ4e-mtp")).toBe(
    "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
  );
  expect(
    normalizeCustomModelId("https://huggingface.co/mlx-community/gemma-4-E4B-it-4bit/tree/main"),
  ).toBe("mlx-community/gemma-4-E4B-it-4bit");
  expect(
    normalizeCustomModelId("https://www.modelscope.cn/models/Qwen/Qwen3-8B-MLX-4bit?foo=1"),
  ).toBe("Qwen/Qwen3-8B-MLX-4bit");
  expect(normalizeCustomModelId("invalid-single-segment")).toBeNull();
  expect(normalizeCustomModelId("a/b/c")).toBeNull();
  expect(normalizeCustomModelId("../evil")).toBeNull();

  const gguf = createCustomModelDescriptor("unsloth/Foo-7B-GGUF:Q4_K_M");
  expect(gguf.format).toBe("gguf");
  expect(gguf.supportedEngines).toEqual([]);
  expect(gguf.isCustom).toBe(true);

  const gemma = createCustomModelDescriptor("unsloth/gemma-4-E4B-it-UD-MLX-4bit");
  expect(gemma.format).toBe("mlx");
  expect(gemma.supportedEngines).toEqual(["tensa"]);

  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    storage: TEST_STORAGE,
  });

  await app.waitFor("id:model-input");
  await app.type("id:model-input", "invalid-single-segment");
  await app.press("id:main-action-btn");
  await app.waitFor("id:floating-toast");
  expect(app.shows("text:请输入有效的 owner/repo 名称，或 Hugging Face / ModelScope 链接")).toBe(
    true,
  );

  // Typing a valid ModelScope URL surfaces the custom option and switches the single button to Download & Start
  await app.type("id:model-input", "https://www.modelscope.cn/models/Qwen/Qwen3-8B-MLX-4bit");
  await app.waitFor("text:使用自定义模型 · 支持 HF / ModelScope");
  expect(app.shows("text:下载并启动")).toBe(true);

  // Opening via trigger shows both local and built-in recommended models
  await app.press("id:model-select-trigger");
  await app.waitFor("text:内置推荐");
  expect(app.shows("text:本机已有")).toBe(true);
});

test("uses compact 3-bit PLE by default on 48GB Macs and accurately estimates Tensa memory", async () => {
  const merged = mergeLocalAndCatalog([
    {
      id: "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
      name: "Qwen4-35B-A3B",
      owner: "mlx-community",
      variant: "OQ4E-MTP",
      format: "mlx",
      architecture: "qwen4",
      sizeBytes: 35e9,
      streamedBytes: 0,
      nativeContext: 262_144,
      kvElementsPerToken: 16_384,
      hasVision: false,
      hasMtp: true,
      supportedEngines: ["tensa"],
      path: "/tmp/qwen4",
      compatibilityNote: "",
    },
  ]);
  const qwen = merged.find((m) => m.id === "mlx-community/Qwen4-35B-A3B-oQ4e-mtp");
  expect(qwen).toBeDefined();
  expect(qwen!.paramsLabel).toBe("35B · 3B active (MoE+PLE)");
  expect(qwen!.streamedBytes).toBe(10.2e9);

  const hw48 = {
    chipName: "Apple M5 Pro",
    appleGpuFamily: 10,
    metalVersion: "Metal 4",
    gpuCores: 20,
    cpuCores: 14,
    perfCores: 10,
    effCores: 4,
    totalMemoryBytes: 48 * 1024 * 1024 * 1024,
    recommendedWorkingSetBytes: 38.1e9,
    bandwidthGbps: 307,
    macosVersion: "26.0",
    tensaSupported: true,
    hasAne: true,
    hasInt8Activations: true,
  };
  const hw64 = {
    ...hw48,
    totalMemoryBytes: 64 * 1024 * 1024 * 1024,
    recommendedWorkingSetBytes: 48e9,
  };

  const gemma = merged.find((m) => m.id === "unsloth/gemma-4-E4B-it-UD-MLX-4bit")!;
  expect(gemma.supportedEngines).toEqual(["tensa"]);
  expect(gemma.hasVision).toBe(true);
  const tuning = defaultTuningForHardware(hw48, gemma, "solo");
  expect(tuning.maxConcurrency).toBe(1);
  const vision = estimateMemory(hw48, gemma, tuning);
  const text = estimateMemory(hw48, gemma, { ...tuning, noVision: true });
  expect(vision.weightsBytes + vision.visionBytes).toBe(gemma.sizeBytes);
  expect(vision.totalBytes - text.totalBytes).toBe(gemma.visionBytes);

  const asr = merged.find((m) => m.id === "CohereLabs/cohere-transcribe-2.0-nano")!;
  expect(asr).toBeDefined();
  expect(asr.supportedEngines).toEqual(["tensa"]);
  expect(asr.capability).toBe("asr");
  const asrTuning = defaultTuningForHardware(hw48, asr, "solo");
  expect(asrTuning.maxConcurrency).toBe(1);
  expect(asrTuning.tensaMtp).toBe(false);
  const asrMem = estimateMemory(hw48, asr, asrTuning);
  expect(asrMem.kvBytes).toBe(0);
  expect(asrMem.totalBytes).toBeLessThan(2e9);
  expect(asrMem.status).toBe("fits");

  const tuning48 = defaultTuningForHardware(hw48, qwen!, "solo");
  const tuning64 = defaultTuningForHardware(hw64, qwen!, "solo");
  expect(tuning48.tensaProfile).toBe("compact");
  expect(tuning48.tensaDenseBits).toBe("4");
  expect(tuning48.tensaPleResident).toBe(false);
  expect(tuning64.tensaProfile).toBe("fast");
  expect(tuning64.tensaPleResident).toBe(true);

  const estCompact48 = estimateMemory(hw48, qwen!, tuning48);
  expect(estCompact48.totalBytes).toBeLessThan(32e9);
  expect(estCompact48.status).toBe("fits");

  const estFast48 = estimateMemory(hw48, qwen!, {
    ...tuning48,
    tensaProfile: "fast",
  });
  expect(estFast48.totalBytes).toBeGreaterThan(33e9);
  expect(estFast48.status).toBe("tight");

  const cands48 = buildAutoTuneCandidates(hw48, qwen!, tuning48);
  expect(cands48.length).toBe(3);
  expect(cands48.every((c) => c.tuning.tensaProfile === "compact" && !c.tuning.tensaPleResident)).toBe(
    true,
  );
  expect(cands48.some((c) => !c.tuning.tensaMtp)).toBe(true);
});

test("auto-starts resident Tensa daemon in 0 GB standby, auto-loads on request, and auto-unloads after TTL", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    network: "live",
    storage: {
      "tensamo.settings.v1": JSON.stringify({
        autoStart: true,
        magpieAutoSync: false,
        offline: true,
        lazyLoad: true,
        autoUnload: true,
        ttlSeconds: 3,
      }),
    },
  });

  try {
    // 1. Automatically starts in 0 GB standby with all local models registered
    await app.waitFor("text:待命 · 收到请求时自动加载", { timeout: 15_000 });
    expect(app.shows("text:待命")).toBe(true);
    expect(app.shows("text:0 GB")).toBe(true);
    expect(Engines.status().registeredModels.length).toBeGreaterThan(0);

    // 2. Sending a prompt triggers automatic on-demand Metal weight load & real inference
    await app.press("id:test-prompt-btn");
    await app.waitFor("text:就绪", { timeout: 60_000 });

    // 3. After 3s idle TTL expires, tensa-runtime's watchdog (5s sweep) unloads weights back to 0 GB
    await app.waitFor("text:待命", { timeout: 25_000 });
    expect(app.shows("text:0 GB")).toBe(true);
  } finally {
    shutdownForQuit(1500);
  }
});

// Both benchmarks call /v1/chat/completions. The first local model may be ASR.
function chatBenchmarkStorage() {
  const chat = mergeLocalAndCatalog(Models.scanLocal()).find(
    (model) => model.isLocal && model.capability === "chat" && model.supportedEngines.includes("tensa"),
  );
  if (!chat) throw new Error("A local Tensa chat model is required for the live benchmark");
  return {
    "tensamo.settings.v1": JSON.stringify({
      ...JSON.parse(TEST_STORAGE["tensamo.settings.v1"]),
      modelId: chat.id,
    }),
  };
}

test("runs live Measure benchmark over authenticated ephemeral loopback", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    network: "live",
    storage: chatBenchmarkStorage(),
  });

  try {
    await app.press("id:measure-btn");
    await app.waitFor("text:本机实测结果", { timeout: 90_000 });
    expect(app.shows("text:最快")).toBe(true);
  } finally {
    shutdownForQuit(1500);
  }
});

test("shuts down real daemon synchronously and clears runtime state", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    network: "live",
    storage: TEST_STORAGE,
  });

  try {
    await app.press("id:main-action-btn");
    await app.waitFor("text:就绪", { timeout: 60_000 });
    expect(Engines.status().pid).toBeGreaterThan(0);

    shutdownForQuit(1500);
    expect(Engines.status().phase).toBe("stopped");
    expect(Engines.status().pid).toBe(0);
  } finally {
    shutdownForQuit(1500);
  }
});

test("auto-tune sweeps candidates and automatically restarts the daemon with the winner", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    network: "live",
    storage: chatBenchmarkStorage(),
  });

  try {
    await app.press("id:autotune-btn");
    await app.waitFor("text:本机实测结果", { timeout: 120_000 });
    await app.waitUntil(
      () => Engines.status().phase === "ready" && Engines.status().pid > 0,
      { timeout: 60_000 },
    );
    expect(app.shows("text:最快")).toBe(true);
  } finally {
    shutdownForQuit(1500);
  }
});
