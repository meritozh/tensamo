import { expect, open, test } from "nsh/test";

// Disable Magpie mutation and remote Hub access during automated headless tests so the developer's
// live ~/.config/magpie/providers.json is never modified and tests run strictly against local models.
const TEST_STORAGE = {
  "tensamo.settings.v1": JSON.stringify({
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
  expect(app.shows("id:install-magpie-plugin-btn")).toBe(true);
  expect(app.shows("text:性能推荐与调优")).toBe(true);
  expect(app.shows("text:启动")).toBe(true);

  await app.press("id:locale-toggle");
  await app.waitFor("text:Magpie Gateway");
  expect(app.shows("text:Install Magpie Plugin")).toBe(true);
  expect(app.shows("text:Performance & Tuning")).toBe(true);
  expect(app.shows("text:Start")).toBe(true);

  await app.press("id:locale-toggle");
  await app.waitFor("text:性能推荐与调优");
});

test("navigates to Settings and Logs screens, switches engines, and shows TTL controls", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    storage: TEST_STORAGE,
  });

  await app.press("id:open-settings");
  await app.waitFor("id:pick-engine-tensa");
  expect(app.shows("id:simulated-mode-switch")).toBe(false);
  expect(app.shows("text:自动接入 Magpie")).toBe(true);
  expect(app.shows("id:settings-install-magpie-plugin-btn")).toBe(true);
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

  await app.press("id:pick-engine-tensa");
  await app.waitFor("text:Lightning MTP 投机解码");

  await app.press("id:pick-engine-splash");
  await app.waitFor("text:KV 缓存格式");

  await app.press("id:settings-back");
  await app.waitFor("id:open-logs");

  await app.press("id:open-logs");
  await app.waitFor("id:logs-back");
  await app.press("id:logs-back");
  await app.waitFor("id:main-action-btn");
});

test("auto-loads model on first request and auto-unloads when idle TTL expires", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    network: "live",
    storage: {
      "tensamo.settings.v1": JSON.stringify({
        magpieAutoSync: false,
        offline: true,
        lazyLoad: true,
        autoUnload: true,
        ttlSeconds: 3,
      }),
    },
  });

  try {
    // 1. Starts in 0 GB standby (auto-load ready)
    await app.press("id:main-action-btn");
    await app.waitFor("text:待命 · 收到请求时自动加载", { timeout: 15_000 });
    expect(app.shows("text:已卸载")).toBe(true);
    expect(app.shows("text:0 GB")).toBe(true);

    // 2. Sending a prompt triggers automatic on-demand Metal weight load & real inference
    await app.press("id:test-prompt-btn");
    await app.waitFor("text:就绪", { timeout: 60_000 });

    // 3. After 3s idle TTL expires, tensa-runtime's watchdog (5s sweep) unloads weights back to 0 GB
    await app.waitFor("text:已卸载", { timeout: 25_000 });
    expect(app.shows("text:0 GB")).toBe(true);
  } finally {
    if (app.shows("text:停止")) {
      await app.press("id:main-action-btn");
      await app.waitFor("text:已停止", { timeout: 10_000 });
    }
  }
});

test("runs live Measure benchmark over authenticated ephemeral loopback", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    network: "live",
    storage: TEST_STORAGE,
  });

  try {
    await app.press("id:measure-btn");
    await app.waitFor("text:本机实测结果", { timeout: 90_000 });
    expect(app.shows("text:最快")).toBe(true);
  } finally {
    if (app.shows("text:停止")) {
      await app.press("id:main-action-btn");
      await app.waitFor("text:已停止", { timeout: 10_000 });
    }
  }
});
