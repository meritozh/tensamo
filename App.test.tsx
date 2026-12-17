import { expect, open, test } from "nsh/test";

// Disable Magpie mutation during automated headless tests so the developer's
// live ~/.config/magpie/providers.json is never modified by unit tests.
const TEST_STORAGE = {
  "tensamo.settings.v1": JSON.stringify({ magpieAutoSync: false }),
};

test("renders main panel with hardware summary, Magpie card, and toggles Chinese/English", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    storage: TEST_STORAGE,
  });

  // Defaults to Chinese UI
  expect(app.shows("text:Magpie 统一网关")).toBe(true);
  expect(app.shows("text:性能推荐与调优")).toBe(true);
  expect(app.shows("text:启动")).toBe(true);

  // Switch to English via header quick toggle
  await app.press("id:locale-toggle");
  await app.waitFor("text:Magpie Gateway");
  expect(app.shows("text:Performance & Tuning")).toBe(true);
  expect(app.shows("text:Start")).toBe(true);

  // Switch back to Chinese
  await app.press("id:locale-toggle");
  await app.waitFor("text:性能推荐与调优");
});

test("navigates to Settings and Logs screens and switches engines", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    storage: TEST_STORAGE,
  });

  await app.press("id:open-settings");
  await app.waitFor("id:pick-engine-tensa");
  expect(app.shows("text:自动接入 Magpie")).toBe(true);

  // Switch engine to Tensa and verify Tensa tuning knobs appear
  await app.press("id:pick-engine-tensa");
  await app.waitFor("text:Lightning MTP 投机解码");

  // Switch back to Splash and verify Splash tuning knobs appear
  await app.press("id:pick-engine-splash");
  await app.waitFor("text:KV 缓存格式");

  await app.press("id:settings-back");
  await app.waitFor("id:open-logs");

  await app.press("id:open-logs");
  await app.waitFor("id:logs-back");
  await app.press("id:logs-back");
  await app.waitFor("id:main-action-btn");
});

test("starts simulated engine on ephemeral loopback port and stops cleanly", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    network: "live",
    storage: TEST_STORAGE,
  });

  await app.press("id:main-action-btn");
  await app.waitFor("text:就绪", { timeout: 5000 });
  expect(app.shows("text:统一内存")).toBe(true);
  expect(app.shows("text:生成速度")).toBe(true);

  // Stop engine cleanly
  await app.press("id:main-action-btn");
  await app.waitFor("text:已停止", { timeout: 4000 });
});

test("runs live Measure benchmark over authenticated ephemeral loopback", async () => {
  const app = await open("./App.tsx", {
    platform: "macos",
    width: 396,
    height: 680,
    network: "live",
    storage: TEST_STORAGE,
  });

  await app.press("id:measure-btn");
  await app.waitFor("text:本机实测结果", { timeout: 8000 });
  expect(app.shows("text:最快")).toBe(true);

  await app.press("id:main-action-btn");
  await app.waitFor("text:已停止", { timeout: 4000 });
});
