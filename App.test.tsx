import { formatBytes, formatTtl, setLocaleSetting } from "./src/i18n";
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
import {
  buildStartConfig,
  parsePrometheus,
  parsePrometheusByModel,
  selectModel,
  setModelTtl,
  shutdownForQuit,
  updateModelTuning,
} from "./src/store/appStore";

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
  const unavailable = catalog.filter(
    (model) => !["gemma4", "qwen4", "cohere_asr"].includes(model.architecture),
  );
  expect(unavailable.length).toBe(6);
  for (const model of unavailable) {
    expect(model.supportedEngines).toEqual([]);
    expect(model.compatibilityNote?.includes("adapter")).toBe(true);
    expect(createCustomModelDescriptor(model.id).supportedEngines).toEqual([]);
  }
  expect(Engines.availability().tensaPath).toBe("embedded");
  expect(Engines.availability().tensaVersion).toBe("0.15.0 (embedded)");
});

function findNodeByTestId(nodes: LayoutTreeNode[], testID: string): LayoutTreeNode | null {
  for (const node of nodes) {
    if (node.testID === testID) return node;
    const found = findNodeByTestId(node.children, testID);
    if (found) return found;
  }
  return null;
}

function collectOverflows(nodes: LayoutTreeNode[], maxRight: number, out: string[] = []): string[] {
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
    width: 420,
    height: 700,
    storage: TEST_STORAGE,
  });

  expect(app.shows("id:magpie-pill")).toBe(true);
  expect(app.shows("id:daemon-phase-badge")).toBe(true);
  expect(app.shows("id:engine-select")).toBe(false);
  expect(app.shows("id:model-select")).toBe(true);
  expect(app.shows("id:model-input")).toBe(true);
  expect(app.shows("text:速度")).toBe(true);
  expect(app.shows("text:启动")).toBe(true);

  await app.press("id:locale-toggle");
  await app.waitFor("text:Speed");
  expect(app.shows("text:Config")).toBe(true);
  expect(app.shows("text:Bench")).toBe(true);
  expect(app.shows("text:Start")).toBe(true);

  await app.press("id:locale-toggle");
  await app.waitFor("text:速度");
});

test("navigates to Settings and Logs screens and shows Tensa-only controls, auto-start, and global budget", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 420,
    height: 700,
    storage: TEST_STORAGE,
  });

  await app.press("id:open-settings");
  await app.waitFor("id:tensa-runtime-card");
  expect(app.shows("id:pick-engine-splash")).toBe(false);
  expect(app.shows("id:auto-start-switch")).toBe(true);
  expect(app.shows("text:自动接入 Magpie")).toBe(true);
  expect(app.shows("id:tensa-mtp-switch")).toBe(false);
  expect(app.shows("text:按需自动加载（Auto-Load）")).toBe(true);
  expect(app.shows("id:model-ttl-preset-select")).toBe(false);
  expect(app.shows("id:memory-budget-select")).toBe(true);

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
    width: 420,
    height: 700,
    storage: modelStorage(QWEN),
  });

  await app.press("id:tab-config");
  await app.waitFor("id:goal-solo");
  await app.press("id:goal-balanced");
  await app.press("id:goal-context");
  await app.press("id:goal-throughput");
  await app.press("id:goal-solo");
  expect(collectOverflows(app.layoutTree(), 421)).toEqual([]);

  await app.press("id:open-settings");
  await app.waitFor("id:tensa-runtime-card");
  await app.back();
  await app.waitFor("id:open-logs");

  await app.press("id:open-logs");
  await app.waitFor("id:logs-back");
  await app.back();
  await app.waitFor("id:main-action-btn");
});

test("keeps all main-panel elements within 420px width for long model metadata", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 420,
    height: 700,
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
  const overflows = collectOverflows(app.layoutTree(), 421);
  expect(overflows).toEqual([]);
});

test("shows toast as floating overlay without shifting layout", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 420,
    height: 700,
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
    width: 420,
    height: 700,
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
  expect(
    cands48.every((c) => c.tuning.tensaProfile === "compact" && !c.tuning.tensaPleResident),
  ).toBe(true);
  expect(cands48.some((c) => !c.tuning.tensaMtp)).toBe(true);
});

test("auto-starts resident Tensa daemon in 0 GB standby, auto-loads on request, and auto-unloads after TTL", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 420,
    height: 700,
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
    await app.waitFor("text:0 GB · 待命", { timeout: 15_000 });
    expect(app.shows("text:待命")).toBe(true);
    expect(app.shows("text:0 GB · 待命")).toBe(true);
    expect(Engines.status().registeredModels.length).toBeGreaterThan(0);

    // 2. Sending a prompt triggers automatic on-demand Metal weight load & real inference
    await app.press("id:test-prompt-btn");
    await app.waitFor("text:就绪", { timeout: 60_000 });

    // 3. After 3s idle TTL expires, tensa-runtime's watchdog (5s sweep) unloads weights back to 0 GB
    await app.waitFor("text:待命", { timeout: 25_000 });
    expect(app.shows("text:0 GB · 待命")).toBe(true);
  } finally {
    shutdownForQuit(1500);
  }
});

// Both benchmarks call /v1/chat/completions. The first local model may be ASR.
function chatBenchmarkStorage() {
  const chat = mergeLocalAndCatalog(Models.scanLocal())
    .sort((a, b) => Number(b.architecture === "qwen4") - Number(a.architecture === "qwen4"))
    .find(
      (model) =>
        model.isLocal && model.capability === "chat" && model.supportedEngines.includes("tensa"),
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
    width: 420,
    height: 700,
    network: "live",
    storage: chatBenchmarkStorage(),
  });

  try {
    await app.press("id:tab-bench");
    await app.press("id:measure-btn");
    await app.waitFor("id:apply-best-btn", { timeout: 90_000 });
    expect(app.shows("text:最快")).toBe(true);
  } finally {
    shutdownForQuit(1500);
  }
});

test("shuts down real daemon synchronously and clears runtime state", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 420,
    height: 700,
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

test("live chat exposes Auto-Tune only with a local Qwen4 and restarts with the winner when available", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 420,
    height: 700,
    network: "live",
    storage: chatBenchmarkStorage(),
  });

  try {
    await app.press("id:tab-bench");
    if (!app.shows("id:autotune-btn")) {
      expect(Models.scanLocal().some((m) => m.architecture === "qwen4")).toBe(false);
      return;
    }
    await app.press("id:autotune-btn");
    await app.waitFor("id:apply-best-btn", { timeout: 120_000 });
    await app.waitUntil(() => Engines.status().phase === "ready" && Engines.status().pid > 0, {
      timeout: 60_000,
    });
    expect(app.shows("text:最快")).toBe(true);
  } finally {
    shutdownForQuit(1500);
  }
});

const QWEN = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp";
const GEMMA = "unsloth/gemma-4-E4B-it-UD-MLX-4bit";
const ASR = "CohereLabs/cohere-transcribe-2.0-nano";
const viewport = { platform: "macos" as const, width: 420, height: 700 };
function modelStorage(modelId: string, extras = {}) {
  return {
    "tensamo.settings.v1": JSON.stringify({
      ...JSON.parse(TEST_STORAGE["tensamo.settings.v1"]),
      modelId,
      ...extras,
    }),
  };
}

test("workspace migration and per-model controls", async () => {
  const app = await open("./App.tsx", {
    ...viewport,
    storage: modelStorage(QWEN, {
      tuning: { maxContext: 524288, tensaMtpDepth: 2, memoryBudgetGib: 32 },
    }),
  });
  const settings = () => JSON.parse(app.storage()["tensamo.settings.v2"]);
  await app.waitUntil(() => !!app.storage()["tensamo.settings.v2"]);
  expect(settings().memoryBudgetGib).toBe(32);
  expect(settings().offline).toBe(true);
  expect(Object.keys(settings().modelConfigs)).toEqual([QWEN]);
  await app.press("id:tab-config");
  await app.waitFor("text:512K");
  await app.press("id:context-select");
  await app.press("text:256K");
  await app.waitUntil(() => settings().modelConfigs[QWEN].tuning.maxContext === 262144);
  await app.press("id:context-select");
  await app.press("text:512K");
  await app.waitUntil(() => settings().modelConfigs[QWEN].tuning.maxContext === 524288);
  await app.press("id:model-ttl-preset-select");
  await app.press("text:7 天");
  await app.waitUntil(() => settings().modelConfigs[QWEN].ttl.ttlSeconds === 604800);
  await app.type("id:model-input", GEMMA);
  await app.press("text:" + GEMMA + " >> nth=1");
  await app.waitFor("id:no-vision-switch");
  expect(app.shows("text:128K")).toBe(true);
  expect(app.shows("text:空闲 TTL 10 分钟")).toBe(true);
  await app.press("id:model-ttl-preset-select");
  await app.press("text:永不卸载（常驻）");
  await app.waitUntil(() => settings().modelConfigs[GEMMA]?.ttl.autoUnload === false);
  expect(settings().modelConfigs[GEMMA].tuning.maxContext).toBe(131072);
  await app.type("id:model-input", QWEN);
  await app.press("text:" + QWEN + " >> nth=1");
  await app.waitFor("text:512K");
  expect(app.shows("text:空闲 TTL 7 天")).toBe(true);
  expect(settings().modelConfigs[QWEN].tuning.tensaMtpDepth).toBe(2);
});

test("labelled Prometheus rates and counters never cross model boundaries", () => {
  const raw = String.raw`
 tensa_gemma4_requests_total 99
 qwen4_requests_total{family="qwen4",model="a"} 2
 gemma4_requests_total{model="b"} 4
 gemma4_decode_tok_per_sec{model="b"} 23.8
 tensa_qwen4_decode_tok_per_sec{model="a"} 42.1
 qwen4_prefill_tok_per_sec 250
 gemma4_requests_total{model="a\"b\\c"} 7
 `;
  const multi = parsePrometheusByModel(raw, ["a", "b"]);
  expect(multi.a).toEqual({ requests_total: 2, decode_tok_per_sec: 42.1 });
  expect(multi.b).toEqual({ requests_total: 4, decode_tok_per_sec: 23.8 });
  expect(multi['a"b\\c'].requests_total).toBe(7);
  const single = parsePrometheusByModel(raw, ["a"]);
  expect(single.a.requests_total).toBe(2);
  expect(single.a.prefill_tok_per_sec).toBe(250);
  expect(parsePrometheusByModel("gemma4_requests_total 2", [])).toEqual({});
});

for (const locale of ["en", "zh-Hans"]) {
  for (const modelId of [QWEN, GEMMA, ASR]) {
    test("workspace capabilities and bounds " + locale + " " + modelId, async () => {
      const app = await open("./App.tsx", {
        ...viewport,
        storage: modelStorage(modelId, { locale }),
      });
      await app.waitFor("id:test-prompt-btn");
      const check = () => expect(collectOverflows(app.layoutTree(), 421)).toEqual([]);
      check();
      if (modelId === ASR)
        expect(app.shows(locale === "en" ? "text:Test ASR" : "text:测试语音识别")).toBe(true);
      await app.press("id:tab-config");
      await app.waitFor("id:model-ttl-preset-select");
      expect(app.shows("id:context-select")).toBe(modelId !== ASR);
      expect(app.shows("id:no-vision-switch")).toBe(modelId === GEMMA);
      for (const id of [
        "concurrency-select",
        "tensa-profile-select",
        "tensa-mtp-switch",
        "tensa-ple-switch",
        "tensa-mtp-depth-select",
        "tensa-dense-bits-select",
      ])
        expect(app.shows("id:" + id)).toBe(modelId === QWEN);
      check();
      await app.press("id:tab-bench");
      await app.waitFor("id:measure-btn");
      expect(app.shows("id:autotune-btn")).toBe(modelId === QWEN);
      check();
      await app.press("id:open-settings");
      await app.waitFor("id:memory-budget-select");
      check();
    });
  }
}

function stubDaemon(
  overrides: {
    setModelTtlResult?: boolean;
    models?: Array<Record<string, unknown>>;
  } = {},
) {
  const snapshot = {
    ...Engines.status(),
    phase: "ready",
    registeredModels: [GEMMA, QWEN, ASR],
    internalPort: 12345,
    modelId: GEMMA,
    lastError: "",
  };
  return {
    modules: {
      "tensamo-native": {
        "Engines.status": snapshot,
        "Engines.start": snapshot,
        "Engines.setModelTtl": overrides.setModelTtlResult ?? true,
        "Engines.shutdown": { ...snapshot, phase: "stopped" },
        "Engines.internalToken": "test",
      },
    },
    network: {
      "*/v1/runtime/status": { body: { loadedModels: 3 } },
      "*/v1/runtime/models": {
        body: {
          models:
            overrides.models ??
            [GEMMA, QWEN, ASR].map((id) => ({
              descriptor: { id },
              state: "ready",
              allocatedBytes: 1200000000,
              keepAliveS: 604800,
              idleSeconds: 60,
            })),
        },
      },
      "*/metrics": {
        body:
          'gemma4_requests_total{model="' +
          GEMMA +
          '"} 1\ngemma4_decode_tok_per_sec{model="' +
          GEMMA +
          '"} 42.5\ntensa_qwen4_decode_tok_per_sec 70',
      },
      "POST */v1/runtime/models/load": { body: {} },
    },
  };
}

test("workspace speed history and benchmark errors follow only the target model", async () => {
  const daemon = stubDaemon();
  const app = await open("./App.tsx", {
    ...viewport,
    ...daemon,
    storage: modelStorage(GEMMA, { locale: "en" }),
    network: { ...daemon.network, "POST */v1/chat/completions": { status: 503, delay: 1200 } },
  });
  await app.waitFor("text:42.5 tok/s");
  expect(collectOverflows(app.layoutTree(), 421)).toEqual([]);
  await app.press("id:loaded-model-pill-" + QWEN);
  await app.waitFor("text:No requests yet — click Test Prompt or Measure to see live tok/s");
  expect(app.shows("text:42.5 tok/s")).toBe(false);
  await app.press("id:loaded-model-pill-" + GEMMA);
  await app.waitFor("text:42.5 tok/s");
  await app.press("id:tab-bench");
  await app.press("id:measure-btn");
  await app.press("id:loaded-model-pill-" + QWEN);
  await app.waitFor("id:bench-other-running");
  await app.waitUntil(() => !app.shows("id:bench-other-running"));
  expect(app.shows("id:bench-error-banner")).toBe(false);
  await app.press("id:loaded-model-pill-" + GEMMA);
  await app.waitFor("id:bench-error-banner");
});

test("workspace ASR benchmark runs three sequential probes and keeps its own latency results", async () => {
  const daemon = stubDaemon();
  let count = 0;
  const app = await open("./App.tsx", {
    ...viewport,
    ...daemon,
    storage: modelStorage(ASR),
    network: {
      ...daemon.network,
      "POST */v1/audio/transcriptions": () => ({
        body: { text: "" },
        delay: [50, 20, 90][count++],
      }),
    },
  });
  await app.waitFor("id:loaded-model-pill-" + ASR);
  await app.press("id:tab-bench");
  await app.press("id:measure-btn");
  await app.waitFor("text:最快");
  expect(count).toBe(3);
  expect(app.shows("id:apply-best-btn")).toBe(false);
  const results = JSON.parse(app.storage()["tensamo.benchmarks.v2"]);
  expect(results[ASR][0].latencyMs).toBeGreaterThan(0);
  expect(app.shows("text:" + results[ASR][0].latencyMs + " ms")).toBe(true);
  await app.press("id:loaded-model-pill-" + GEMMA);
  expect(app.shows("text:最快")).toBe(false);
  await app.press("id:loaded-model-pill-" + ASR);
  expect(app.shows("text:最快")).toBe(true);
});

test("workspace migrates v1 benchmark history with a separate twelve-row cap per model", async () => {
  const rows = [
    ...Array.from({ length: 15 }, (_, i) => ({ modelId: QWEN, id: "q" + i })),
    { modelId: GEMMA, id: "g" },
  ].map((row, i) => ({
    ...row,
    engine: "tensa",
    score: 100 - i,
    decodeTps: i + 1,
    memoryBytes: 1e9,
    label: row.id,
    ttftMs: 50,
    prefillTps: 20,
  }));
  const app = await open("./App.tsx", {
    ...viewport,
    storage: { ...modelStorage(GEMMA), "tensamo.benchmarks.v1": JSON.stringify(rows) },
  });
  await app.waitUntil(() => !!app.storage()["tensamo.benchmarks.v2"]);
  const saved = JSON.parse(app.storage()["tensamo.benchmarks.v2"]);
  expect(saved[QWEN].length).toBe(12);
  expect(saved[GEMMA].length).toBe(1);
  await app.press("id:tab-bench");
  await app.waitFor("text:TENSA · g");
  expect(app.shows("text:TENSA · q0")).toBe(false);
});

test("workspace auto-tune keeps the captured model when switching during a sweep", async () => {
  const daemon = stubDaemon();
  const app = await open("./App.tsx", {
    ...viewport,
    ...daemon,
    storage: modelStorage(QWEN),
    network: {
      ...daemon.network,
      "POST */v1/chat/completions": {
        body: { timings: { predicted_per_second: 50, prompt_per_second: 100, ttft_ms: 200 } },
        delay: 150,
      },
    },
  });
  await app.press("id:tab-bench");
  await app.press("id:autotune-btn");
  await app.type("id:model-input", GEMMA);
  await app.press("text:" + GEMMA + " >> nth=1");
  await app.waitFor("id:bench-other-running");
  await app.waitUntil(() => !!app.storage()["tensamo.benchmarks.v2"], { timeout: 15000 });
  const saved = JSON.parse(app.storage()["tensamo.benchmarks.v2"]);
  expect(Object.keys(saved)).toEqual([QWEN]);
  expect(saved[QWEN].length).toBeGreaterThan(1);
  const config = JSON.parse(app.storage()["tensamo.settings.v2"]);
  expect(config.modelId).toBe(GEMMA);
  expect(Object.keys(config.modelConfigs)).toEqual([QWEN]);
  expect(app.shows("id:apply-best-btn")).toBe(false);
});

test("buildStartConfig isolates per-model modelConfigs and uses default TTL fallback", () => {
  selectModel(QWEN);
  updateModelTuning(QWEN, { maxContext: 524_288 });
  void setModelTtl(QWEN, { autoUnload: false, ttlSeconds: 600 });
  updateModelTuning(GEMMA, { maxContext: 65_536, noVision: true });
  void setModelTtl(GEMMA, { autoUnload: true, ttlSeconds: 86_400 });
  const cfg = buildStartConfig();
  // Top-level idleReleaseS must stay at defaultTtl (600s), never leaking QWEN's Never (0).
  expect(cfg.idleReleaseS).toBe(600);
  const qwen = cfg.modelConfigs?.find((m) => m.modelId === QWEN);
  expect(qwen?.maxContext).toBe(524_288);
  expect(qwen?.idleReleaseS).toBe(0);
  const gemma = cfg.modelConfigs?.find((m) => m.modelId === GEMMA);
  if (gemma) {
    expect(gemma.maxContext).toBe(65_536);
    expect(gemma.noVision).toBe(true);
    expect(gemma.idleReleaseS).toBe(86_400);
  }
});

test("workspace custom TTL clamps to 365 days and respects global vs model restart state", async () => {
  const daemon = stubDaemon({
    setModelTtlResult: true,
    models: [
      {
        descriptor: { id: GEMMA },
        state: "ready",
        allocatedBytes: 1200000000,
        activeLeases: 1,
        keepAliveS: 604800,
        idleSeconds: null,
      },
      {
        descriptor: { id: QWEN },
        state: "ready",
        allocatedBytes: 1200000000,
        keepAliveS: 604800,
        idleSeconds: 60,
      },
      {
        descriptor: { id: ASR },
        state: "ready",
        allocatedBytes: 1200000000,
        keepAliveS: 604800,
        idleSeconds: 60,
      },
    ],
  });
  const app = await open("./App.tsx", {
    ...viewport,
    ...daemon,
    storage: modelStorage(GEMMA, { locale: "en" }),
  });
  await app.waitFor("id:loaded-model-pill-" + GEMMA);
  // Active generation (activeLeases=1, idleSeconds=null) keeps finite TTL instead of flashing ∞.
  expect(app.shows("text:· 1.20 GB · 7d")).toBe(true);
  await app.press("id:tab-config");
  await app.press("id:model-ttl-custom-unit");
  await app.press("text:day");
  await app.type("id:model-ttl-custom-value", "999");
  await app.waitFor("text:TTL 365d");
  const settings = () => JSON.parse(app.storage()["tensamo.settings.v2"]);
  await app.waitUntil(() => settings().modelConfigs[GEMMA]?.ttl.ttlSeconds === 31536000);
  // Live TTL update must NOT mark the model dirty.
  expect(app.shows("id:model-config-apply-btn")).toBe(false);
  // Switching Never (Pin) -> Custom immediately flips back to finite auto-unload.
  await app.press("id:model-ttl-preset-select");
  await app.press("text:Never (Pin)");
  await app.waitFor("text:Pinned");
  expect(settings().modelConfigs[GEMMA]?.ttl.autoUnload).toBe(false);
  await app.press("id:model-ttl-preset-select");
  await app.press("text:Custom…");
  await app.waitFor("text:TTL 365d");
  expect(settings().modelConfigs[GEMMA]?.ttl.autoUnload).toBe(true);
  // Load-time knob change DOES mark only GEMMA dirty.
  await app.press("id:no-vision-switch");
  await app.waitFor("id:model-config-apply-btn");
  await app.press("id:loaded-model-pill-" + ASR);
  expect(app.shows("id:model-config-apply-btn")).toBe(false);
  await app.press("id:open-settings");
  await app.waitFor("id:memory-budget-select");
  expect(app.shows("text:Changes take effect after restarting the daemon")).toBe(false);
  await app.press("id:memory-budget-select");
  await app.press("text:8 GiB");
  await app.waitFor("text:Changes take effect after restarting the daemon");
  await app.waitUntil(() => settings().memoryBudgetGib === 8);
});

test("live ASR measure stores median latency for a cached Cohere checkpoint when available", async () => {
  const asr = Models.scanLocal().find((m) => m.id === ASR);
  if (!asr) return;
  const app = await open("./App.tsx", {
    ...viewport,
    network: "live",
    storage: modelStorage(asr.id),
  });
  try {
    await app.press("id:tab-bench");
    await app.press("id:measure-btn");
    await app.waitUntil(() => app.shows("text:最快") || app.shows("id:bench-error-banner"), {
      timeout: 60000,
    });
    expect(app.shows("id:bench-error-banner")).toBe(false);
    const row = JSON.parse(app.storage()["tensamo.benchmarks.v2"])[ASR][0];
    expect(row.latencyMs).toBeGreaterThan(0);
    await app.press("id:tab-speed");
    await app.waitFor("text:已完成 3 次 · GPU " + formatBytes(row.memoryBytes));
  } finally {
    shutdownForQuit(1500);
  }
});

test("workspace TTL labels preserve 24h and use compact localized day and hour pairs", () => {
  setLocaleSetting("en");
  expect([60, 300, 900, 3600, 21600, 86400, 604800, 187200, 4800].map(formatTtl)).toEqual([
    "1m",
    "5m",
    "15m",
    "1h",
    "6h",
    "24h",
    "7d",
    "2d 4h",
    "1h 20m",
  ]);
  setLocaleSetting("zh-Hans");
  expect(formatTtl(187200)).toBe("2 天 4 小时");
  setLocaleSetting("system");
});
