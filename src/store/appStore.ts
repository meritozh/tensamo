import { Clipboard, Storage, computed, setColorScheme, signal } from "nsh";
import { Application } from "nsh/desktop";
import {
  Engines,
  Hardware,
  Magpie,
  Models,
  type EngineAvailability,
  type HardwareProfile,
  type LiveHardwareStatus,
  type MagpieStatus,
  type SupervisorSnapshot,
} from "tensamo-native";
import {
  CURATED_MODELS,
  mergeLocalAndCatalog,
  type EngineId,
  type ModelDescriptor,
} from "../engines/catalog";
import {
  buildAutoTuneCandidates,
  defaultTuningForHardware,
  recommendForHardware,
  runHttpBenchmark,
  scoreMeasurement,
  type BenchmarkMeasurement,
  type RecommendationReport,
  type TuningConfig,
  type WorkloadGoal,
} from "../engines/advisor";
import {
  localeSetting,
  setLocaleSetting,
  t,
  type LocaleSetting,
} from "../i18n";

export type ScreenId = "main" | "settings" | "logs";
export type ThemeSetting = "system" | "light" | "dark";
export type DownloadSource = "modelscope" | "huggingface" | "custom";
export type DerivedPhase =
  | "stopped"
  | "loading"
  | "ready"
  | "generating"
  | "released"
  | "restoring"
  | "stopping"
  | "error";

export interface LiveMetrics {
  memoryUsedBytes: number;
  memoryBudgetBytes: number;
  diskUsedBytes: number;
  diskLimitBytes: number;
  released: boolean;
  restoring: boolean;
  ttlRemainingSeconds: number | null;
  activeRequests: number;
  queuedRequests: number;
  completedRequests: number;
  liveDecodeTps: number;
  avgDecodeTps: number;
  prefillTps: number;
  ttftMs: number;
  draftAcceptRate: number;
  history: { index: number; tps: number }[];
}

export interface BenchmarkState {
  running: boolean;
  step: number;
  total: number;
  currentLabel: string;
  results: BenchmarkMeasurement[];
  error: string;
}

const STORAGE_KEY = "tensamo.settings.v1";
const BENCH_KEY = "tensamo.benchmarks.v1";

const DEFAULT_HW: HardwareProfile = {
  chipName: "Apple Silicon",
  appleGpuFamily: 9,
  metalVersion: "Metal 4",
  gpuCores: 40,
  cpuCores: 16,
  perfCores: 12,
  effCores: 4,
  totalMemoryBytes: 48 * 1024 * 1024 * 1024,
  recommendedWorkingSetBytes: 36.5 * 1024 * 1024 * 1024,
  bandwidthGbps: 546,
  macosVersion: "27.2.1",
  splashSupported: true,
  tensaSupported: true,
  hasAne: true,
  hasInt8Activations: false,
};

const DEFAULT_AVAIL: EngineAvailability = {
  tensaReady: false,
  tensaPath: "",
  tensaVersion: "0.1.0",
  tensaNote: "",
  splashReady: false,
  splashPath: "",
  splashVersion: "1.8.2",
  splashNote: "",
};

const DEFAULT_MAGPIE: MagpieStatus = {
  installed: false,
  running: false,
  version: "",
  gatewayUrl: "http://127.0.0.1:3425",
  binaryPath: "",
  providerRegistered: false,
  activeModelSlug: "",
  lastError: "",
};

const EMPTY_METRICS: LiveMetrics = {
  memoryUsedBytes: 0,
  memoryBudgetBytes: 0,
  diskUsedBytes: 0,
  diskLimitBytes: 0,
  released: false,
  restoring: false,
  ttlRemainingSeconds: null,
  activeRequests: 0,
  queuedRequests: 0,
  completedRequests: 0,
  liveDecodeTps: 0,
  avgDecodeTps: 0,
  prefillTps: 0,
  ttftMs: 0,
  draftAcceptRate: 0,
  history: [],
};

// --- Core reactive state ---
const screenSig = signal<ScreenId>("main");
const hardwareSig = signal<HardwareProfile>(DEFAULT_HW);
const liveHwSig = signal<LiveHardwareStatus>({
  thermalState: "nominal",
  memoryPressure: "normal",
});
const availabilitySig = signal<EngineAvailability>(DEFAULT_AVAIL);
const magpieSig = signal<MagpieStatus>(DEFAULT_MAGPIE);
const modelsSig = signal<ModelDescriptor[]>(CURATED_MODELS);

// User settings (zero external ports, zero LAN bind, zero Keychain secrets!)
const engineSig = signal<EngineId>("splash");
const simulatedSig = signal<boolean>(true);
const magpieAutoSyncSig = signal<boolean>(true);
const selectedModelIdSig = signal<string>(CURATED_MODELS[0].id);
const goalSig = signal<WorkloadGoal>("solo");
const tuningSig = signal<TuningConfig>(
  defaultTuningForHardware(DEFAULT_HW, "splash", CURATED_MODELS[0], "solo"),
);
const lazyLoadSig = signal<boolean>(true);
const autoUnloadSig = signal<boolean>(true);
const ttlSecondsSig = signal<number>(600);
const offlineSig = signal<boolean>(false);
const downloadSourceSig = signal<DownloadSource>("modelscope");
const customMirrorUrlSig = signal<string>("https://hf-mirror.com");
const themeSig = signal<ThemeSetting>("system");
const launchAtLoginSig = signal<boolean>(false);
const settingsDirtySig = signal<boolean>(false);

// Runtime & telemetry
const supervisorSig = signal<SupervisorSnapshot>({
  phase: "stopped",
  engine: "splash",
  modelId: "",
  simulated: true,
  internalPort: 0,
  pid: 0,
  loadStage: "",
  loadProgress: 0,
  startedAtMs: 0,
  lastError: "",
  logCount: 0,
  magpieSynced: false,
  magpieModelSlug: "",
  magpieError: "",
});
const metricsSig = signal<LiveMetrics>(EMPTY_METRICS);
const logsSig = signal<string[]>([]);
const noticeSig = signal<string>("");
const benchSig = signal<BenchmarkState>({
  running: false,
  step: 0,
  total: 0,
  currentLabel: "",
  results: [],
  error: "",
});
const nowTickSig = signal<number>(Date.now());

let initialized = false;
let pollTimer: ReturnType<typeof setInterval> | null = null;
let noticeTimer: ReturnType<typeof setTimeout> | null = null;
let lastCompletedCount = 0;
let lastActivityAtMs = Date.now();

// --- Exported read accessors ---
export const currentScreen = () => screenSig();
export const setScreen = (s: ScreenId) => {
  screenSig.set(s);
  if (s === "logs") refreshLogs();
};

export const hardware = () => hardwareSig();
export const liveHardware = () => liveHwSig();
export const engineAvailability = () => availabilitySig();
export const magpieStatus = () => magpieSig();
export const models = () => modelsSig();

export const activeEngine = () => engineSig();
export const simulatedMode = () => simulatedSig();
export const magpieAutoSync = () => magpieAutoSyncSig();
export const selectedModelId = () => selectedModelIdSig();
export const workloadGoal = () => goalSig();
export const activeTuning = () => tuningSig();
export const lazyLoadEnabled = () => lazyLoadSig();
export const autoUnloadEnabled = () => autoUnloadSig();
export const ttlSeconds = () => ttlSecondsSig();
export const effectiveTtlSeconds = computed<number>(() =>
  autoUnloadSig() ? Math.max(1, ttlSecondsSig()) : 0,
);
export const offlineMode = () => offlineSig();
export const downloadSource = () => downloadSourceSig();
export const customMirrorUrl = () => customMirrorUrlSig();
export const themeSetting = () => themeSig();
export const launchAtLogin = () => launchAtLoginSig();
export const settingsDirty = () => settingsDirtySig();

export const supervisor = () => supervisorSig();
export const liveMetrics = () => metricsSig();
export const engineLogs = () => logsSig();
export const noticeText = () => noticeSig();
export const benchmarkState = () => benchSig();
export const nowTick = () => nowTickSig();

export const selectedModel = computed<ModelDescriptor>(() => {
  const list = modelsSig();
  const id = selectedModelIdSig();
  return list.find((m) => m.id === id) ?? list[0] ?? CURATED_MODELS[0];
});

export const recommendation = computed<RecommendationReport>(() =>
  recommendForHardware(
    hardwareSig(),
    engineSig(),
    selectedModel(),
    goalSig(),
    tuningSig(),
  ),
);

export const derivedPhase = computed<DerivedPhase>(() => {
  const sup = supervisorSig();
  const m = metricsSig();
  if (sup.phase === "stopped") return "stopped";
  if (sup.phase === "loading") return "loading";
  if (sup.phase === "stopping") return "stopping";
  if (sup.phase === "error") return "error";
  if (m.restoring) return "restoring";
  if (m.released) return "released";
  if (m.activeRequests > 0) return "generating";
  return "ready";
});

export const isServerRunning = computed<boolean>(() => {
  const p = derivedPhase();
  return p === "ready" || p === "generating" || p === "released" || p === "restoring";
});

/** Model identifier exposed through Magpie's unified gateway (`tensamo/<model>`). */
export const magpieModelSlug = computed<string>(() => {
  const sup = supervisorSig();
  if (sup.magpieModelSlug) return sup.magpieModelSlug;
  return `tensamo/${selectedModel().id}`;
});

export const currentModelBenchmarks = computed<BenchmarkMeasurement[]>(() => {
  const id = selectedModelIdSig();
  return benchSig()
    .results.filter((r) => r.modelId === id)
    .slice()
    .sort((a, b) => b.score - a.score);
});

export function showNotice(msg: string) {
  noticeSig.set(msg);
  if (noticeTimer) clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => {
    noticeSig.set("");
  }, 4200);
}

// --- Internal loopback helper (never exposed as user-facing API) ---
function internalBaseUrl(): string {
  const port = supervisorSig().internalPort;
  return `http://127.0.0.1:${port}`;
}

function internalHeaders(jsonBody = false): Record<string, string> {
  const h: Record<string, string> = {};
  if (jsonBody) h["Content-Type"] = "application/json";
  try {
    const tok = Engines.internalToken();
    if (tok) h.Authorization = `Bearer ${tok}`;
  } catch {}
  return h;
}

// --- Initialization & persistence ---
export function initStore() {
  if (initialized) return;
  initialized = true;

  refreshHardwareAndModels();
  void loadPersistedState();
  void Application.launchAtLogin()
    .then((v) => launchAtLoginSig.set(v))
    .catch(() => {});

  Application.on("quit", () => {
    try {
      Engines.stop(false);
    } catch {}
  });

  pollTimer = setInterval(() => {
    nowTickSig.set(Date.now());
    void pollTick();
  }, 1000);
}

export function refreshHardwareAndModels() {
  try {
    hardwareSig.set(Hardware.probe());
  } catch {}
  try {
    liveHwSig.set(Hardware.liveStatus());
  } catch {}
  try {
    availabilitySig.set(Engines.availability());
  } catch {}
  try {
    magpieSig.set(Magpie.status());
  } catch {}
  try {
    const local = Models.scanLocal();
    const merged = mergeLocalAndCatalog(local);
    modelsSig.set(merged);
    if (!merged.some((m) => m.id === selectedModelIdSig())) {
      const preferred =
        merged.find((m) => m.id.includes("Qwen4")) ?? merged[0];
      if (preferred) selectedModelIdSig.set(preferred.id);
    }
  } catch {}
  try {
    supervisorSig.set(Engines.status());
  } catch {}
}

async function loadPersistedState() {
  let hasSavedSimulated = false;
  let hasSavedEngine = false;
  try {
    const raw = await Storage.getItem(STORAGE_KEY);
    if (raw) {
      const saved = JSON.parse(raw) as Partial<{
        engine: EngineId;
        simulated: boolean;
        magpieAutoSync: boolean;
        modelId: string;
        goal: WorkloadGoal;
        tuning: TuningConfig;
        lazyLoad: boolean;
        autoUnload: boolean;
        ttlSeconds: number;
        idleMinutes: number;
        offline: boolean;
        downloadSource: DownloadSource;
        customMirrorUrl: string;
        theme: ThemeSetting;
        locale: LocaleSetting;
      }>;
      if (saved.engine === "tensa" || saved.engine === "splash") {
        engineSig.set(saved.engine);
        hasSavedEngine = true;
      }
      if (typeof saved.simulated === "boolean") {
        simulatedSig.set(saved.simulated);
        hasSavedSimulated = true;
      }
      if (typeof saved.magpieAutoSync === "boolean") {
        magpieAutoSyncSig.set(saved.magpieAutoSync);
      }
      if (saved.modelId && modelsSig().some((m) => m.id === saved.modelId)) {
        selectedModelIdSig.set(saved.modelId);
      }
      if (saved.goal) goalSig.set(saved.goal);
      if (saved.tuning) tuningSig.set({ ...tuningSig(), ...saved.tuning });
      if (typeof saved.lazyLoad === "boolean") lazyLoadSig.set(saved.lazyLoad);
      if (typeof saved.autoUnload === "boolean") autoUnloadSig.set(saved.autoUnload);
      if (typeof saved.ttlSeconds === "number" && saved.ttlSeconds >= 1) {
        ttlSecondsSig.set(Math.floor(saved.ttlSeconds));
      } else if (typeof saved.idleMinutes === "number") {
        if (saved.idleMinutes <= 0) {
          autoUnloadSig.set(false);
        } else {
          autoUnloadSig.set(true);
          ttlSecondsSig.set(Math.floor(saved.idleMinutes * 60));
        }
      }
      if (typeof saved.offline === "boolean") offlineSig.set(saved.offline);
      if (
        saved.downloadSource === "modelscope" ||
        saved.downloadSource === "huggingface" ||
        saved.downloadSource === "custom"
      ) {
        downloadSourceSig.set(saved.downloadSource);
      }
      if (typeof saved.customMirrorUrl === "string" && saved.customMirrorUrl.trim()) {
        customMirrorUrlSig.set(saved.customMirrorUrl.trim());
      }
      if (saved.theme) {
        themeSig.set(saved.theme);
        setColorScheme(saved.theme);
      }
      if (saved.locale) setLocaleSetting(saved.locale);
    }
  } catch {}

  // Prefer real native engines automatically when present on disk unless the user explicitly
  // saved Simulated Mode in settings.
  const avail = availabilitySig();
  if (!hasSavedSimulated && (avail.splashReady || avail.tensaReady)) {
    simulatedSig.set(false);
    if (!hasSavedEngine) {
      if (engineSig() === "splash" && !avail.splashReady && avail.tensaReady) {
        engineSig.set("tensa");
      } else if (engineSig() === "tensa" && !avail.tensaReady && avail.splashReady) {
        engineSig.set("splash");
      }
    }
  }

  try {
    const rawBench = await Storage.getItem(BENCH_KEY);
    if (rawBench) {
      const list = JSON.parse(rawBench) as BenchmarkMeasurement[];
      if (Array.isArray(list)) {
        benchSig.update((b) => ({ ...b, results: list }));
      }
    }
  } catch {}
}

function persistSettings() {
  const payload = {
    engine: engineSig(),
    simulated: simulatedSig(),
    magpieAutoSync: magpieAutoSyncSig(),
    modelId: selectedModelIdSig(),
    goal: goalSig(),
    tuning: tuningSig(),
    lazyLoad: lazyLoadSig(),
    autoUnload: autoUnloadSig(),
    ttlSeconds: ttlSecondsSig(),
    offline: offlineSig(),
    downloadSource: downloadSourceSig(),
    customMirrorUrl: customMirrorUrlSig(),
    theme: themeSig(),
    locale: localeSetting(),
  };
  void Storage.setItem(STORAGE_KEY, JSON.stringify(payload)).catch(() => {});
}

function persistBenchmarks(results: BenchmarkMeasurement[]) {
  void Storage.setItem(BENCH_KEY, JSON.stringify(results.slice(0, 30))).catch(() => {});
}

// --- Settings mutators ---
export function selectEngine(next: EngineId) {
  if (engineSig() === next) return;
  if (isServerRunning()) {
    stopServer(false);
  }
  engineSig.set(next);
  tuningSig.set(defaultTuningForHardware(hardwareSig(), next, selectedModel(), goalSig()));
  settingsDirtySig.set(false);
  persistSettings();
}

export function setSimulatedMode(enabled: boolean) {
  simulatedSig.set(enabled);
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function setMagpieAutoSync(enabled: boolean) {
  magpieAutoSyncSig.set(enabled);
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function selectModel(modelId: string) {
  selectedModelIdSig.set(modelId);
  const m = selectedModel();
  if (!simulatedSig() && m.supportedEngines.length === 1 && m.supportedEngines[0] !== engineSig()) {
    engineSig.set(m.supportedEngines[0]);
  }
  tuningSig.set(defaultTuningForHardware(hardwareSig(), engineSig(), m, goalSig()));
  persistSettings();
  if (isServerRunning()) {
    void restartServer();
  }
}

export function setWorkloadGoal(goal: WorkloadGoal) {
  goalSig.set(goal);
  tuningSig.set(defaultTuningForHardware(hardwareSig(), engineSig(), selectedModel(), goal));
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function updateTuning(patch: Partial<TuningConfig>) {
  tuningSig.update((cur) => ({ ...cur, ...patch }));
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function applyRecommendedConfig() {
  const rec = recommendation();
  if (rec.winner !== engineSig()) {
    engineSig.set(rec.winner);
  }
  const best = rec.winner === "tensa" ? rec.tensa.tuning : rec.splash.tuning;
  tuningSig.set({ ...best });
  persistSettings();
  showNotice(t("noticeAppliedRec"));
  if (isServerRunning()) {
    void restartServer();
  }
}

export function applyBestMeasuredConfig() {
  const best = currentModelBenchmarks()[0];
  if (!best) return;
  engineSig.set(best.engine);
  tuningSig.set({ ...best.tuning });
  persistSettings();
  showNotice(t("noticeAppliedBest", { decode: best.decodeTps.toFixed(1) }));
  if (isServerRunning()) {
    void restartServer();
  }
}

export function setLazyLoadEnabled(enabled: boolean) {
  lazyLoadSig.set(enabled);
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function setAutoUnloadEnabled(enabled: boolean) {
  autoUnloadSig.set(enabled);
  const eff = effectiveTtlSeconds();
  if (isServerRunning()) {
    if (supervisorSig().simulated) {
      Engines.setTtlSimulated(eff);
      lastActivityAtMs = Date.now();
    } else {
      settingsDirtySig.set(true);
    }
  }
  persistSettings();
}

export function setTtlSeconds(seconds: number) {
  if (!Number.isFinite(seconds) || seconds < 1) return;
  const clamped = Math.min(86_400, Math.max(1, Math.floor(seconds)));
  ttlSecondsSig.set(clamped);
  if (!autoUnloadSig()) autoUnloadSig.set(true);
  if (isServerRunning()) {
    if (supervisorSig().simulated) {
      Engines.setTtlSimulated(clamped);
      lastActivityAtMs = Date.now();
    } else {
      settingsDirtySig.set(true);
    }
  }
  persistSettings();
}

export function setOfflineMode(val: boolean) {
  offlineSig.set(val);
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function setDownloadSource(next: DownloadSource) {
  downloadSourceSig.set(next);
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function setCustomMirrorUrl(url: string) {
  customMirrorUrlSig.set(url);
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function setTheme(next: ThemeSetting) {
  themeSig.set(next);
  setColorScheme(next);
  persistSettings();
}

export function cycleTheme() {
  const cur = themeSig();
  const next: ThemeSetting = cur === "dark" ? "light" : "dark";
  setTheme(next);
}

export function setAppLocale(next: LocaleSetting) {
  setLocaleSetting(next);
  persistSettings();
}

export async function toggleLaunchAtLogin(enabled: boolean) {
  try {
    await Application.setLaunchAtLogin(enabled);
    const actual = await Application.launchAtLogin();
    launchAtLoginSig.set(actual);
  } catch {
    launchAtLoginSig.set(enabled);
  }
}

// --- Magpie actions ---
export function copyMagpieModelSlug() {
  const slug = magpieModelSlug();
  void Clipboard.writeText(slug).then(() => showNotice(t("noticeCopiedSlug", { slug })));
}

export function syncMagpieNow() {
  try {
    const slug = Magpie.syncNow();
    supervisorSig.set(Engines.status());
    magpieSig.set(Magpie.status());
    showNotice(t("noticeMagpieSynced", { slug }));
  } catch (e) {
    showNotice(String(e));
  }
}

export function openMagpieApp() {
  try {
    Magpie.openApp();
    setTimeout(() => {
      try {
        magpieSig.set(Magpie.status());
      } catch {}
    }, 800);
  } catch (e) {
    showNotice(String(e));
  }
}

export async function assignMagpieAgent(agent: "claude" | "codex" | "opencode" | "pi") {
  if (!isServerRunning()) {
    const ok = startServer();
    if (!ok) {
      showNotice(t("agentNeedServer", { agent }));
      return;
    }
    await waitUntilReady(simulatedSig() ? 6000 : 120_000);
    // Ensure provider is synced before assigning agent in Magpie
    if (magpieAutoSyncSig() && !supervisorSig().magpieSynced) {
      try {
        Magpie.syncNow();
      } catch {}
    }
  }
  try {
    const slug = Magpie.assignAgent(agent, selectedModel().id);
    showNotice(t("agentAssigned", { agent, slug }));
  } catch (e) {
    showNotice(String(e));
  }
}

// --- Engine lifecycle ---
export function startServer(overrideTuning?: TuningConfig, syncOverride?: boolean): boolean {
  const model = selectedModel();
  const tuning = overrideTuning ?? tuningSig();
  const eng = engineSig();
  const sim = simulatedSig();
  const effectiveContext = recommendation().active.memory.effectiveContext;

  try {
    const snap = Engines.start({
      engine: eng,
      simulated: sim,
      syncMagpie: syncOverride ?? magpieAutoSyncSig(),
      modelId: model.id,
      modelPath: model.localPath ?? null,
      maxContext: tuning.maxContext,
      effectiveContext,
      idleReleaseS: effectiveTtlSeconds(),
      lazyLoad: lazyLoadSig(),
      noVision: tuning.noVision,
      offline: offlineSig(),
      downloadSource: downloadSourceSig(),
      customMirrorUrl: customMirrorUrlSig(),
      maxConcurrency: tuning.maxConcurrency,
      memoryBudgetGib: tuning.memoryBudgetGib,

      tensaProfile: tuning.tensaProfile,
      tensaMtp: tuning.tensaMtp,
      tensaMtpDepth: tuning.tensaMtpDepth,
      tensaDenseBits: tuning.tensaDenseBits,
      tensaPleResident: tuning.tensaPleResident,

      splashKvFormat: tuning.splashKvFormat,
      splashStateFormat: tuning.splashStateFormat,
      splashWeights: tuning.splashWeights,
      splashPleMemory: tuning.splashPleMemory,
      splashPleFileCache: tuning.splashPleFileCache,
      splashExpertMemory: tuning.splashExpertMemory,
      splashDisableAne: tuning.splashDisableAne,
      splashPersistentCache: tuning.splashPersistentCache,
      splashGpuShare: tuning.splashGpuShare,
    });
    supervisorSig.set(snap);
    lastActivityAtMs = Date.now();
    metricsSig.set({
      ...EMPTY_METRICS,
      released: lazyLoadSig(),
      memoryBudgetBytes: hardwareSig().recommendedWorkingSetBytes,
    });
    lastCompletedCount = 0;
    settingsDirtySig.set(false);
    refreshLogs();
    return true;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    supervisorSig.update((s) => ({ ...s, phase: "error", lastError: msg }));
    showNotice(msg);
    return false;
  }
}

export function stopServer(force = false) {
  try {
    const snap = Engines.stop(force);
    supervisorSig.set(snap);
    metricsSig.set(EMPTY_METRICS);
    lastCompletedCount = 0;
    settingsDirtySig.set(false);
    refreshLogs();
    try {
      magpieSig.set(Magpie.status());
    } catch {}
  } catch {}
}

export async function restartServer() {
  stopServer(false);
  await delay(180);
  startServer();
}

export async function unloadWeights() {
  const sup = supervisorSig();
  if (sup.simulated) {
    Engines.unloadSimulated();
    metricsSig.update((m) => ({
      ...m,
      released: true,
      memoryUsedBytes: 0,
      ttlRemainingSeconds: null,
    }));
    return;
  }
  const url =
    sup.engine === "tensa"
      ? `${internalBaseUrl()}/v1/runtime/models/unload`
      : `${internalBaseUrl()}/v1/memory/release`;
  try {
    await fetch(url, {
      method: "POST",
      headers: internalHeaders(true),
      body: sup.engine === "tensa" ? JSON.stringify({ all: true }) : "{}",
    });
    await pollTick();
  } catch (e) {
    showNotice(String(e));
  }
}

export async function loadWeights() {
  const sup = supervisorSig();
  if (sup.simulated) {
    Engines.loadSimulated();
    await pollTick();
    return;
  }
  try {
    if (sup.engine === "tensa") {
      await fetch(`${internalBaseUrl()}/v1/runtime/models/load`, {
        method: "POST",
        headers: internalHeaders(true),
        body: JSON.stringify({ model_id: sup.modelId }),
      });
    } else {
      await fetch(`${internalBaseUrl()}/v1/completions`, {
        method: "POST",
        headers: internalHeaders(true),
        body: JSON.stringify({ model: sup.modelId, prompt: "a", max_tokens: 1 }),
      });
    }
    await pollTick();
  } catch (e) {
    showNotice(String(e));
  }
}

export function refreshLogs() {
  try {
    logsSig.set(Engines.logs(120));
  } catch {}
}

export function clearLogs() {
  try {
    Engines.clearLogs();
    logsSig.set([]);
  } catch {}
}

// --- Quick test prompt & Benchmarks (Measure + Auto-Tune) ---
export async function sendTestPrompt() {
  if (!isServerRunning()) {
    const ok = startServer();
    if (!ok) return;
    await waitUntilReady(simulatedSig() ? 5000 : 120_000);
  }
  try {
    const res = await fetch(`${internalBaseUrl()}/v1/chat/completions`, {
      method: "POST",
      headers: internalHeaders(true),
      body: JSON.stringify({
        model: selectedModel().id,
        stream: false,
        max_tokens: 48,
        messages: [
          {
            role: "user",
            content: "Explain Apple Silicon unified memory bandwidth for LLM decoding in two sentences.",
          },
        ],
      }),
    });
    if (res.ok) {
      await pollTick();
      refreshLogs();
    }
  } catch (e) {
    showNotice(String(e));
  }
}

export async function runMeasureBenchmark() {
  if (benchSig().running) return;
  const eng = engineSig();
  const model = selectedModel();
  const tuning = { ...tuningSig() };

  benchSig.update((b) => ({
    ...b,
    running: true,
    step: 1,
    total: 1,
    currentLabel: `${eng.toUpperCase()} · ${recommendation().active.summaryPills.slice(0, 2).join(" ")}`,
    error: "",
  }));

  try {
    if (!isServerRunning()) {
      const ok = startServer(tuning);
      if (!ok) throw new Error("Failed to start engine");
    }
    await waitUntilReady(simulatedSig() ? 8000 : 180_000);

    const token = Engines.internalToken() || null;
    const res = await runHttpBenchmark(
      internalBaseUrl(),
      token,
      model.id,
      Math.min(4, tuning.maxConcurrency),
    );
    await pollTick();

    const memBytes =
      metricsSig().memoryUsedBytes || recommendation().active.memory.totalBytes;
    const measurement: BenchmarkMeasurement = {
      id: `${eng}-${Date.now()}`,
      label: recommendation().active.summaryPills.slice(0, 3).join(" · "),
      engine: eng,
      modelId: model.id,
      tuning,
      decodeTps: res.decodeTps,
      prefillTps: res.prefillTps,
      ttftMs: res.ttftMs,
      aggregateTps: res.aggregateTps,
      memoryBytes: memBytes,
      score: scoreMeasurement(res, goalSig()),
      measuredAtMs: Date.now(),
    };

    benchSig.update((b) => {
      const next = [
        measurement,
        ...b.results.filter((x) => x.label !== measurement.label || x.modelId !== model.id),
      ].slice(0, 24);
      persistBenchmarks(next);
      return { ...b, running: false, step: 1, total: 1, currentLabel: "", results: next };
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    benchSig.update((b) => ({ ...b, running: false, error: msg }));
    showNotice(msg);
  }
}

export async function runAutoTuneSweep() {
  if (benchSig().running) return;
  const eng = engineSig();
  const model = selectedModel();
  const hw = hardwareSig();
  const candidates = buildAutoTuneCandidates(hw, eng, model, tuningSig());

  benchSig.update((b) => ({
    ...b,
    running: true,
    step: 0,
    total: candidates.length,
    currentLabel: "",
    error: "",
  }));

  const measured: BenchmarkMeasurement[] = [];

  try {
    for (let i = 0; i < candidates.length; i++) {
      const cand = candidates[i];
      benchSig.update((b) => ({
        ...b,
        step: i + 1,
        currentLabel: cand.label,
      }));

      // Pause Magpie updates during intermediate sweep candidates; sync only the final winner!
      stopServer(false);
      await delay(140);
      const ok = startServer(cand.tuning, false);
      if (!ok) continue;
      await waitUntilReady(simulatedSig() ? 8000 : 180_000);

      const token = Engines.internalToken() || null;
      const res = await runHttpBenchmark(
        internalBaseUrl(),
        token,
        model.id,
        Math.min(4, cand.tuning.maxConcurrency),
      );
      await pollTick();
      const memBytes = metricsSig().memoryUsedBytes || recommendation().active.memory.totalBytes;

      measured.push({
        id: `${cand.id}-${Date.now()}`,
        label: cand.label,
        engine: eng,
        modelId: model.id,
        tuning: cand.tuning,
        decodeTps: res.decodeTps,
        prefillTps: res.prefillTps,
        ttftMs: res.ttftMs,
        aggregateTps: res.aggregateTps,
        memoryBytes: memBytes,
        score: scoreMeasurement(res, goalSig()),
        measuredAtMs: Date.now(),
      });
    }

    measured.sort((a, b) => b.score - a.score);

    benchSig.update((b) => {
      const others = b.results.filter((r) => r.modelId !== model.id || r.engine !== eng);
      const next = [...measured, ...others].slice(0, 24);
      persistBenchmarks(next);
      return { ...b, running: false, currentLabel: "", results: next };
    });

    if (measured[0]) {
      tuningSig.set({ ...measured[0].tuning });
      persistSettings();
      stopServer(false);
      await delay(120);
      startServer(measured[0].tuning, magpieAutoSyncSig());
      showNotice(t("noticeAppliedBest", { decode: measured[0].decodeTps.toFixed(1) }));
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    benchSig.update((b) => ({ ...b, running: false, error: msg }));
    showNotice(msg);
  }
}

// --- Background 1s poller ---
let tickCount = 0;
async function pollTick() {
  tickCount += 1;
  try {
    liveHwSig.set(Hardware.liveStatus());
  } catch {}
  let sup: SupervisorSnapshot;
  try {
    sup = Engines.status();
    supervisorSig.set(sup);
  } catch {
    return;
  }
  // Refresh Magpie status every 5 seconds to keep gateway status accurate without overhead
  if (tickCount % 5 === 0) {
    try {
      magpieSig.set(Magpie.status());
    } catch {}
  }
  if (screenSig() === "logs") {
    refreshLogs();
  }
  if (sup.phase !== "ready" || sup.internalPort === 0) return;

  const base = `http://127.0.0.1:${sup.internalPort}`;
  const headers = internalHeaders(false);

  try {
    if (sup.engine === "tensa") {
      const [rtRes, mRes] = await Promise.all([
        fetch(`${base}/v1/runtime/status`, { headers }),
        fetch(`${base}/metrics`, { headers }),
      ]);
      const rt = rtRes.ok
        ? ((await rtRes.json()) as {
            device_allocated_bytes?: number;
            memory_budget_bytes?: number;
            loaded_models?: number;
            restoring?: boolean;
            ttl_remaining_seconds?: number | null;
          })
        : {};
      const prom = mRes.ok ? parsePrometheus(await mRes.text()) : {};
      const completed = prom.qwen4_requests_total ?? 0;
      const liveDecode = prom.qwen4_decode_tok_per_sec ?? 0;
      const prefill = prom.qwen4_prefill_tok_per_sec ?? 0;
      const ttftSum = prom.qwen4_ttft_seconds_total ?? 0;
      const ttftMs = completed > 0 ? (ttftSum / completed) * 1000 : 0;
      const released = (rt.loaded_models ?? 1) === 0;
      const active = prom.qwen4_in_flight_requests ?? 0;

      updateMetricsSample({
        memoryUsedBytes: rt.device_allocated_bytes ?? prom.qwen4_gpu_memory_bytes ?? 0,
        memoryBudgetBytes:
          rt.memory_budget_bytes ??
          prom.qwen4_gpu_budget_bytes ??
          hardwareSig().recommendedWorkingSetBytes,
        diskUsedBytes: 0,
        diskLimitBytes: 0,
        released,
        restoring: Boolean(rt.restoring),
        ttlRemainingSeconds: computeTtlRemaining(
          rt.ttl_remaining_seconds,
          released,
          active,
          completed,
        ),
        activeRequests: active,
        queuedRequests: 0,
        completedRequests: completed,
        liveDecodeTps: liveDecode,
        prefillTps: prefill,
        ttftMs,
        draftAcceptRate: prom.qwen4_mtp_acceptance_ratio ?? 0,
      });
    } else {
      const [stRes, mRes] = await Promise.all([
        fetch(`${base}/status`, { headers }),
        fetch(`${base}/metrics`, { headers }),
      ]);
      const st = stRes.ok
        ? ((await stRes.json()) as {
            weights?: {
              released?: boolean;
              restoring?: boolean;
              ttl_remaining_seconds?: number | null;
            };
            memory_actual?: { current_bytes?: number };
            memory_plan?: { budget?: { hard_budget_bytes?: number } };
            disk?: { used_bytes?: number; limit_bytes?: number };
            metrics?: {
              decode_tokens_per_second?: number;
              prefill_tokens_per_second?: number;
              ttft_ms?: { p50?: number };
              draft_acceptance_rate?: number;
            };
          })
        : {};
      const prom = mRes.ok ? parsePrometheus(await mRes.text()) : {};
      const completed = prom.splash_requests_completed_total ?? 0;
      const liveDecode =
        prom.splash_decode_tokens_per_second ??
        st.metrics?.decode_tokens_per_second ??
        0;
      const prefill =
        prom.splash_prefill_tokens_per_second ??
        st.metrics?.prefill_tokens_per_second ??
        0;
      const released = Boolean(st.weights?.released);
      const active =
        (prom.splash_scheduler_decoding ?? 0) + (prom.splash_scheduler_prefilling ?? 0);

      updateMetricsSample({
        memoryUsedBytes:
          prom.splash_memory_current_bytes ?? st.memory_actual?.current_bytes ?? 0,
        memoryBudgetBytes:
          prom.splash_memory_limit_bytes ??
          st.memory_plan?.budget?.hard_budget_bytes ??
          hardwareSig().recommendedWorkingSetBytes,
        diskUsedBytes: prom.splash_disk_used_bytes ?? st.disk?.used_bytes ?? 0,
        diskLimitBytes: prom.splash_disk_limit_bytes ?? st.disk?.limit_bytes ?? 0,
        released,
        restoring: Boolean(st.weights?.restoring),
        ttlRemainingSeconds: computeTtlRemaining(
          st.weights?.ttl_remaining_seconds,
          released,
          active,
          completed,
        ),
        activeRequests: active,
        queuedRequests: prom.splash_scheduler_queued ?? 0,
        completedRequests: completed,
        liveDecodeTps: liveDecode,
        prefillTps: prefill,
        ttftMs: prom.splash_ttft_p50_milliseconds ?? st.metrics?.ttft_ms?.p50 ?? 0,
        draftAcceptRate:
          prom.splash_draft_acceptance_ratio ?? st.metrics?.draft_acceptance_rate ?? 0,
      });
    }
  } catch {
    // Engine warming up or transient poll failure
  }
}

function computeTtlRemaining(
  reported: number | null | undefined,
  released: boolean,
  active: number,
  completed: number,
): number | null {
  if (active > 0 || completed > lastCompletedCount) {
    lastActivityAtMs = Date.now();
  }
  if (released) return null;
  if (typeof reported === "number" && Number.isFinite(reported)) {
    return Math.max(0, Math.floor(reported));
  }
  const ttl = effectiveTtlSeconds();
  if (ttl <= 0) return null;
  const elapsed = Math.floor((Date.now() - lastActivityAtMs) / 1000);
  return Math.max(0, ttl - elapsed);
}

function updateMetricsSample(next: Omit<LiveMetrics, "avgDecodeTps" | "history">) {
  metricsSig.update((prev) => {
    let history = prev.history;
    if (next.completedRequests < lastCompletedCount) {
      history = [];
    }
    if (next.completedRequests > lastCompletedCount && next.liveDecodeTps > 0) {
      const nextIdx = history.length > 0 ? history[history.length - 1].index + 1 : 1;
      history = [...history, { index: nextIdx, tps: next.liveDecodeTps }].slice(-20);
    }
    lastCompletedCount = next.completedRequests;
    const avgSlice = history.slice(-10);
    const avgDecodeTps =
      avgSlice.length > 0
        ? avgSlice.reduce((s, p) => s + p.tps, 0) / avgSlice.length
        : next.liveDecodeTps;
    return {
      ...next,
      avgDecodeTps,
      history,
    };
  });
}

function parsePrometheus(text: string): Record<string, number> {
  const out: Record<string, number> = {};
  for (const rawLine of text.split("\n")) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const idx = line.lastIndexOf(" ");
    if (idx <= 0) continue;
    const keyPart = line.slice(0, idx).split("{")[0];
    const val = Number(line.slice(idx + 1));
    if (Number.isFinite(val)) out[keyPart] = val;
  }
  return out;
}

async function waitUntilReady(timeoutMs: number): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const snap = Engines.status();
      supervisorSig.set(snap);
      if (snap.phase === "ready") return;
      if (snap.phase === "error") throw new Error(snap.lastError || "Engine failed to start");
    } catch (e) {
      if (e instanceof Error && e.message.includes("Engine failed")) throw e;
    }
    await delay(120);
  }
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
