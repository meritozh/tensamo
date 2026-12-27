import { Clipboard, Storage, computed, openUrl, setColorScheme, signal } from "nsh";
import { Application } from "nsh/desktop";
import {
  checkForUpdate,
  downloadUpdate,
  installAndRestart,
  installOnQuit,
  promptForUpdate,
  shellInfo,
  type AppUpdate,
} from "nsh/updater";
import {
  Engines,
  Hardware,
  Magpie,
  Models,
  type EngineAvailability,
  type HardwareProfile,
  type LiveHardwareStatus,
  type LocalModelInfo,
  type MagpieStatus,
  type SupervisorSnapshot,
} from "tensamo-native";
import {
  CURATED_MODELS,
  isAsrModel,
  mergeLocalAndCatalog,
  normalizeCustomModelId,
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
  resolvedLocale,
  setLocaleSetting,
  t,
  type LocaleSetting,
} from "../i18n";
import { animateLayout } from "../ui/motion";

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

export interface LoadedModelStatus {
  id: string;
  state: "ready" | "loading" | "unloaded";
  allocatedBytes: number;
  activeLeases: number;
  ttlRemainingSeconds: number | null;
}

export interface LiveMetrics {
  memoryUsedBytes: number;
  memoryBudgetBytes: number;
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
  tensaSupported: true,
  hasAne: true,
  hasInt8Activations: false,
};

const DEFAULT_AVAIL: EngineAvailability = {
  tensaReady: false,
  tensaPath: "",
  tensaVersion: "0.15.0",
  tensaNote: "",
};

const DEFAULT_MAGPIE: MagpieStatus = {
  installed: false,
  running: false,
  version: "",
  gatewayUrl: "http://127.0.0.1:3425",
  binaryPath: "",
  pluginInstalled: false,
  pluginConnected: false,
  pluginSpec: "",
  providerRegistered: false,
  activeModelSlug: "",
  lastError: "",
};

const EMPTY_METRICS: LiveMetrics = {
  memoryUsedBytes: 0,
  memoryBudgetBytes: 0,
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
const magpieBusySig = signal<boolean>(false);
const customModelIdsSig = signal<string[]>([]);
const modelsSig = signal<ModelDescriptor[]>(CURATED_MODELS);
let cachedLocalModels: LocalModelInfo[] = [];

// User settings (Tensa-only resident daemon, zero external ports, zero Keychain)
const autoStartSig = signal<boolean>(true);
const magpieAutoSyncSig = signal<boolean>(true);
const selectedModelIdSig = signal<string>(CURATED_MODELS[0].id);
const goalSig = signal<WorkloadGoal>("solo");
const tuningSig = signal<TuningConfig>(
  defaultTuningForHardware(DEFAULT_HW, CURATED_MODELS[0], "solo"),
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
  engine: "tensa",
  modelId: "",
  registeredModels: [],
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
const runtimeModelsSig = signal<LoadedModelStatus[]>([]);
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
const appVersionSig = signal<string>(detectAppVersion());
const checkingUpdateSig = signal(false);
const availableUpdateSig = signal<AppUpdate | null>(null);
const downloadingUpdateSig = signal(false);
const updateDownloadPctSig = signal(0);
const updateInstallQueuedSig = signal(false);

function detectAppVersion(): string {
  try {
    const info = shellInfo();
    if (info?.version) return info.version;
  } catch {}
  return "0.1.0";
}

let updateAbort: AbortController | null = null;

let initialized = false;
let hasLoadedPersisted = false;
let pollTimer: ReturnType<typeof setInterval> | null = null;
let noticeTimer: ReturnType<typeof setTimeout> | null = null;
let lastCompletedCount = 0;
let lastActivityAtMs = Date.now();
let lastObservedDecodeTps = 0;
let lastObservedTtftMs = 0;
let lastLoadError = "";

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
export const magpieBusy = () => magpieBusySig();
export const models = () => modelsSig();
export const runtimeModels = () => runtimeModelsSig();

export const activeEngine = () => "tensa" as const;
export const autoStartEnabled = () => autoStartSig();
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
export const appVersion = () => appVersionSig();
export const checkingUpdate = () => checkingUpdateSig();
export const availableUpdate = () => availableUpdateSig();
export const downloadingUpdate = () => downloadingUpdateSig();
export const updateDownloadPct = () => updateDownloadPctSig();
export const updateInstallQueued = () => updateInstallQueuedSig();

export const localRunnableModels = computed<ModelDescriptor[]>(() =>
  modelsSig().filter((m) => m.isLocal && m.supportedEngines.includes("tensa")),
);

export const availableLocalModelCount = computed<number>(() => {
  const sup = supervisorSig();
  if (sup.phase === "ready" && sup.registeredModels.length > 0) {
    return sup.registeredModels.length;
  }
  return localRunnableModels().length;
});

export const loadedRuntimeModels = computed<LoadedModelStatus[]>(() =>
  runtimeModelsSig().filter((m) => m.state === "ready" || m.state === "loading"),
);

export const selectedModel = computed<ModelDescriptor>(() => {
  const list = modelsSig();
  const id = selectedModelIdSig();
  return list.find((m) => m.id === id) ?? list[0] ?? CURATED_MODELS[0];
});

export const selectedModelRuntimeState = computed<LoadedModelStatus | null>(() => {
  const id = selectedModel().id;
  return runtimeModelsSig().find((m) => m.id === id) ?? null;
});

export const recommendation = computed<RecommendationReport>(() =>
  recommendForHardware(hardwareSig(), selectedModel(), goalSig(), tuningSig()),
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
export const magpieModelSlug = computed<string>(() => `tensamo/${selectedModel().id}`);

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
  void checkForAppUpdate(true);

  try {
    Application.setQuitRequestOptions({ system: true });
  } catch {}

  Application.on("quitRequest", () => {
    shutdownForQuit(1500);
    Application.quit();
  });

  Application.on("quit", () => {
    try {
      Engines.shutdown(150);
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
    cachedLocalModels = local;
    const merged = mergeLocalAndCatalog(local, customModelIdsSig());
    modelsSig.set(merged);
    if (!hasLoadedPersisted) {
      const preferredLocal = merged.find((m) => m.isLocal && m.supportedEngines.includes("tensa"));
      if (preferredLocal) {
        selectedModelIdSig.set(preferredLocal.id);
        tuningSig.set(defaultTuningForHardware(hardwareSig(), preferredLocal, goalSig()));
      } else if (!merged.some((m) => m.id === selectedModelIdSig())) {
        const preferred = merged.find((m) => m.id.includes("Qwen4")) ?? merged[0];
        if (preferred) selectedModelIdSig.set(preferred.id);
      }
    } else if (!merged.some((m) => m.id === selectedModelIdSig())) {
      const preferred =
        merged.find((m) => m.isLocal && m.supportedEngines.includes("tensa")) ??
        merged.find((m) => m.id.includes("Qwen4")) ??
        merged[0];
      if (preferred) selectedModelIdSig.set(preferred.id);
    }
  } catch {}
  try {
    supervisorSig.set(Engines.status());
  } catch {}
}

async function loadPersistedState() {
  let needsPersistMigration = false;
  try {
    const raw = await Storage.getItem(STORAGE_KEY);
    if (raw) {
      const saved = JSON.parse(raw) as Partial<{
        autoStart: boolean;
        magpieAutoSync: boolean;
        modelId: string;
        customModels: string[];
        goal: WorkloadGoal;
        tuning: TuningConfig;
        tuningSchemaVersion: number;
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
      if (typeof saved.autoStart === "boolean") {
        autoStartSig.set(saved.autoStart);
      }
      if (typeof saved.magpieAutoSync === "boolean") {
        magpieAutoSyncSig.set(saved.magpieAutoSync);
      }
      if (Array.isArray(saved.customModels)) {
        const cleaned = saved.customModels
          .map((item) => (typeof item === "string" ? normalizeCustomModelId(item) : null))
          .filter((item): item is string => Boolean(item));
        const unique = Array.from(new Set(cleaned));
        customModelIdsSig.set(unique);
        modelsSig.set(mergeLocalAndCatalog(cachedLocalModels, unique));
      }
      if (saved.modelId && modelsSig().some((m) => m.id === saved.modelId)) {
        selectedModelIdSig.set(saved.modelId);
      }
      if (saved.goal) goalSig.set(saved.goal);
      if (saved.tuning) {
        const defaults = defaultTuningForHardware(hardwareSig(), selectedModel(), goalSig());
        tuningSig.set({
          maxContext: saved.tuning.maxContext ?? defaults.maxContext,
          noVision: saved.tuning.noVision ?? defaults.noVision,
          maxConcurrency: saved.tuning.maxConcurrency ?? defaults.maxConcurrency,
          memoryBudgetGib: saved.tuning.memoryBudgetGib ?? defaults.memoryBudgetGib,
          tensaProfile: saved.tuning.tensaProfile ?? defaults.tensaProfile,
          tensaMtp: saved.tuning.tensaMtp ?? defaults.tensaMtp,
          tensaMtpDepth: saved.tuning.tensaMtpDepth ?? defaults.tensaMtpDepth,
          tensaDenseBits: saved.tuning.tensaDenseBits ?? defaults.tensaDenseBits,
          tensaPleResident: saved.tuning.tensaPleResident ?? defaults.tensaPleResident,
        });
      }
      if ((saved.tuningSchemaVersion ?? 1) < 3 && hardwareSig().totalMemoryBytes / 1e9 < 64) {
        const cur = tuningSig();
        const patch: Partial<TuningConfig> = {};
        if (cur.tensaPleResident) {
          patch.tensaPleResident = false;
        }
        if (selectedModel().hasPle && cur.tensaProfile !== "compact") {
          patch.tensaProfile = "compact";
          patch.tensaDenseBits = "4";
          patch.tensaPleResident = false;
        }
        if (Object.keys(patch).length > 0) {
          tuningSig.update((prev) => ({ ...prev, ...patch }));
          needsPersistMigration = true;
        }
      }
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

  hasLoadedPersisted = true;
  if (needsPersistMigration) {
    persistSettings();
  }

  try {
    const rawBench = await Storage.getItem(BENCH_KEY);
    if (rawBench) {
      const list = JSON.parse(rawBench) as BenchmarkMeasurement[];
      if (Array.isArray(list)) {
        benchSig.update((b) => ({
          ...b,
          results: list.filter((r) => r.engine === "tensa"),
        }));
      }
    }
  } catch {}

  // Resident mode: automatically start Tensa in 0 GB standby when local runnable models exist.
  if (
    autoStartSig() &&
    availabilitySig().tensaReady &&
    localRunnableModels().length > 0 &&
    supervisorSig().phase === "stopped"
  ) {
    startServer(undefined, undefined, true);
  }
}

function persistSettings() {
  const payload = {
    autoStart: autoStartSig(),
    magpieAutoSync: magpieAutoSyncSig(),
    modelId: selectedModelIdSig(),
    customModels: customModelIdsSig(),
    goal: goalSig(),
    tuning: tuningSig(),
    tuningSchemaVersion: 4,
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
export function setAutoStartEnabled(enabled: boolean) {
  autoStartSig.set(enabled);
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
  tuningSig.set(defaultTuningForHardware(hardwareSig(), m, goalSig()));
  persistSettings();
  // In multi-model daemon mode, switching between already-registered local models does NOT restart the daemon.
  if (isServerRunning() && m.supportedEngines.includes("tensa") && !supervisorSig().registeredModels.includes(modelId) && m.isLocal) {
    void restartServer();
  }
}

export function useCustomModel(rawInput: string, startImmediately = false): boolean {
  const id = normalizeCustomModelId(rawInput);
  if (!id) {
    showNotice(t("noticeInvalidModelId"));
    return false;
  }

  const existing = modelsSig().find((m) => m.id === id);
  if (!existing) {
    const cur = customModelIdsSig();
    const nextCustom = cur.includes(id) ? cur : [id, ...cur];
    customModelIdsSig.set(nextCustom);
    modelsSig.set(mergeLocalAndCatalog(cachedLocalModels, nextCustom));
  }
  selectedModelIdSig.set(id);

  const m = selectedModel();
  tuningSig.set(defaultTuningForHardware(hardwareSig(), m, goalSig()));

  if (!m.isLocal && offlineSig()) {
    offlineSig.set(false);
  }
  persistSettings();

  if (!existing) {
    const src = downloadSourceSig();
    const sourceLabel =
      src === "huggingface"
        ? t("sourceHuggingFace")
        : src === "custom"
          ? customMirrorUrlSig().trim() || t("sourceCustom")
          : t("sourceModelScope");
    showNotice(t("noticeUseCustomModel", { id, source: sourceLabel }));
  }

  if (startImmediately) {
    if (isServerRunning()) void restartServer();
    else startServer();
  }
  return true;
}

export function setWorkloadGoal(goal: WorkloadGoal) {
  goalSig.set(goal);
  tuningSig.set(defaultTuningForHardware(hardwareSig(), selectedModel(), goal));
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function updateTuning(patch: Partial<TuningConfig>) {
  if (patch.tensaMtp !== undefined && patch.tensaMtp !== tuningSig().tensaMtp) {
    animateLayout();
  }
  tuningSig.update((cur) => ({ ...cur, ...patch }));
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function applyRecommendedConfig() {
  const rec = recommendation();
  tuningSig.set({ ...rec.tensa.tuning });
  persistSettings();
  showNotice(t("noticeAppliedRec"));
  if (isServerRunning()) {
    void restartServer();
  }
}

export function applyBestMeasuredConfig() {
  const best = currentModelBenchmarks()[0];
  if (!best) return;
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
  if (autoUnloadSig() !== enabled) {
    animateLayout();
  }
  autoUnloadSig.set(enabled);
  if (isServerRunning()) {
    settingsDirtySig.set(true);
  }
  persistSettings();
}

export function setTtlSeconds(seconds: number) {
  if (!Number.isFinite(seconds) || seconds < 1) return;
  const clamped = Math.min(86_400, Math.max(1, Math.floor(seconds)));
  ttlSecondsSig.set(clamped);
  if (!autoUnloadSig()) autoUnloadSig.set(true);
  if (isServerRunning()) {
    settingsDirtySig.set(true);
  }
  persistSettings();
}

export function setOfflineMode(val: boolean) {
  offlineSig.set(val);
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function setDownloadSource(next: DownloadSource) {
  const cur = downloadSourceSig();
  if (cur !== next && (cur === "custom" || next === "custom")) {
    animateLayout();
  }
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

export async function installMagpiePlugin() {
  if (magpieBusySig()) return;
  magpieBusySig.set(true);
  await delay(20);
  try {
    const st = Magpie.installPlugin();
    magpieSig.set(st);
    supervisorSig.set(Engines.status());
    showNotice(t("noticePluginInstalled"));
  } catch (e) {
    showNotice(String(e));
  } finally {
    magpieBusySig.set(false);
  }
}

export async function uninstallMagpiePlugin() {
  if (magpieBusySig()) return;
  magpieBusySig.set(true);
  await delay(20);
  try {
    const st = Magpie.uninstallPlugin();
    magpieSig.set(st);
    supervisorSig.set(Engines.status());
    showNotice(t("noticePluginUninstalled"));
  } catch (e) {
    showNotice(String(e));
  } finally {
    magpieBusySig.set(false);
  }
}

// --- Engine lifecycle ---
export function startServer(
  overrideTuning?: TuningConfig,
  syncOverride?: boolean,
  lazyLoadOverride?: boolean,
): boolean {
  const model = selectedModel();
  if (!model.supportedEngines.includes("tensa")) {
    showNotice(model.compatibilityNote || availabilitySig().tensaNote);
    return false;
  }
  const tuning = overrideTuning ?? tuningSig();
  const lazy = lazyLoadOverride ?? lazyLoadSig();
  const effectiveContext = recommendation().active.memory.effectiveContext;

  try {
    const snap = Engines.start({
      syncMagpie: syncOverride ?? magpieAutoSyncSig(),
      modelId: model.id,
      modelName: model.name,
      modelVariant: model.variant,
      hasVision: model.hasVision,
      modelPath: model.localPath ?? null,
      maxContext: tuning.maxContext,
      effectiveContext,
      idleReleaseS: effectiveTtlSeconds(),
      lazyLoad: lazy,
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
    });
    supervisorSig.set(snap);
    runtimeModelsSig.set([]);
    lastActivityAtMs = Date.now();
    metricsSig.set({
      ...EMPTY_METRICS,
      released: lazy,
      memoryBudgetBytes: hardwareSig().recommendedWorkingSetBytes,
    });
    lastCompletedCount = 0;
    lastObservedDecodeTps = 0;
    lastObservedTtftMs = 0;
    lastLoadError = "";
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
    runtimeModelsSig.set([]);
    metricsSig.set(EMPTY_METRICS);
    lastCompletedCount = 0;
    lastObservedDecodeTps = 0;
    lastObservedTtftMs = 0;
    lastLoadError = "";
    settingsDirtySig.set(false);
    refreshLogs();
    try {
      magpieSig.set(Magpie.status());
    } catch {}
  } catch {}
}

export function shutdownForQuit(timeoutMs = 1500) {
  try {
    const snap = Engines.shutdown(timeoutMs);
    supervisorSig.set(snap);
  } catch {}
  runtimeModelsSig.set([]);
  metricsSig.set(EMPTY_METRICS);
  lastCompletedCount = 0;
  lastObservedDecodeTps = 0;
  lastObservedTtftMs = 0;
  lastLoadError = "";
  settingsDirtySig.set(false);
}

export async function restartServer(overrideTuning?: TuningConfig, syncOverride?: boolean) {
  shutdownForQuit(2000);
  await delay(60);
  startServer(overrideTuning, syncOverride);
}

export async function unloadWeights() {
  try {
    const res = await fetch(`${internalBaseUrl()}/v1/runtime/models/unload`, {
      method: "POST",
      headers: internalHeaders(true),
      body: JSON.stringify({ all: true }),
    });
    if (!res.ok) {
      const body = await res.text().catch(() => "");
      showNotice(`Unload failed: HTTP ${res.status}${body ? ` · ${body.slice(0, 120)}` : ""}`);
    }
    await pollTick();
  } catch (e) {
    showNotice(String(e));
  }
}

export async function unloadModel(modelId: string) {
  try {
    const res = await fetch(`${internalBaseUrl()}/v1/runtime/models/unload`, {
      method: "POST",
      headers: internalHeaders(true),
      body: JSON.stringify({ modelId }),
    });
    if (!res.ok) {
      const body = await res.text().catch(() => "");
      showNotice(`Unload failed: HTTP ${res.status}${body ? ` · ${body.slice(0, 120)}` : ""}`);
    }
    await pollTick();
  } catch (e) {
    showNotice(String(e));
  }
}

export async function loadWeights(targetModelId?: string) {
  const modelId = targetModelId ?? selectedModel().id;
  const ttl = effectiveTtlSeconds();
  metricsSig.update((m) => ({ ...m, restoring: true }));
  try {
    const res = await fetch(`${internalBaseUrl()}/v1/runtime/models/load`, {
      method: "POST",
      headers: internalHeaders(true),
      body: JSON.stringify({
        modelId,
        pin: ttl === 0,
        ...(ttl > 0 ? { keepAliveS: ttl } : {}),
      }),
    });
    if (!res.ok) {
      const body = await res.text().catch(() => "");
      const msg = `Load failed: HTTP ${res.status}${body ? ` · ${body.slice(0, 120)}` : ""}`;
      lastLoadError = msg;
      supervisorSig.update((s) => ({ ...s, lastError: msg }));
      showNotice(msg);
    } else {
      lastLoadError = "";
      supervisorSig.update((s) => (s.lastError ? { ...s, lastError: "" } : s));
    }
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    lastLoadError = msg;
    supervisorSig.update((s) => ({ ...s, lastError: msg }));
    showNotice(msg);
  } finally {
    metricsSig.update((m) => ({ ...m, restoring: false }));
    await pollTick();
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

/** Builds a minimal 0.5s 16 kHz mono 16-bit silent PCM WAV wrapped in multipart/form-data. */
function buildAsrProbeMultipart(modelId: string): { contentType: string; body: Uint8Array } {
  const sampleRate = 16_000;
  const numSamples = 8_000; // 0.5 s
  const dataBytes = numSamples * 2;
  const wav = new Uint8Array(44 + dataBytes);
  const view = new DataView(wav.buffer);
  const writeStr = (off: number, s: string) => {
    for (let i = 0; i < s.length; i++) wav[off + i] = s.charCodeAt(i);
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  const boundary = "----TensamoAsrProbeBoundary";
  const enc = new TextEncoder();
  const part1 = enc.encode(
    `--${boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n${modelId}\r\n` +
      `--${boundary}\r\nContent-Disposition: form-data; name="file"; filename="probe.wav"\r\nContent-Type: audio/wav\r\n\r\n`,
  );
  const part2 = enc.encode(`\r\n--${boundary}--\r\n`);
  const body = new Uint8Array(part1.length + wav.length + part2.length);
  body.set(part1, 0);
  body.set(wav, part1.length);
  body.set(part2, part1.length + wav.length);
  return { contentType: `multipart/form-data; boundary=${boundary}`, body };
}

// --- Quick test prompt & Benchmarks (Measure + Auto-Tune) ---
export async function sendTestPrompt() {
  const model = selectedModel();
  if (!isServerRunning() || !supervisorSig().registeredModels.includes(model.id)) {
    const ok = startServer();
    if (!ok) return;
    await waitUntilReady(120_000);
  }
  try {
    const started = Date.now();
    if (isAsrModel(model)) {
      const { contentType, body } = buildAsrProbeMultipart(model.id);
      const headers = internalHeaders(false);
      headers["Content-Type"] = contentType;
      const res = await fetch(`${internalBaseUrl()}/v1/audio/transcriptions`, {
        method: "POST",
        headers,
        body,
      });
      if (res.ok) {
        const elapsedMs = Math.max(1, Date.now() - started);
        lastObservedTtftMs = elapsedMs;
        await pollTick();
        refreshLogs();
      } else {
        showNotice(`ASR HTTP ${res.status}`);
      }
      return;
    }
    const res = await fetch(`${internalBaseUrl()}/v1/chat/completions`, {
      method: "POST",
      headers: internalHeaders(true),
      body: JSON.stringify({
        model: model.id,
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
      const elapsedSec = Math.max(0.001, (Date.now() - started) / 1000);
      try {
        const data = (await res.json()) as {
          usage?: { completion_tokens?: number };
          timings?: { predicted_per_second?: number; ttft_ms?: number };
          x_tensa_generation_tps?: number;
          x_tensa_ttft_secs?: number;
        };
        const decodeTps =
          data.timings?.predicted_per_second ??
          data.x_tensa_generation_tps ??
          ((data.usage?.completion_tokens ?? 0) > 0
            ? data.usage!.completion_tokens! / elapsedSec
            : 0);
        if (decodeTps > 0 && Number.isFinite(decodeTps)) {
          lastObservedDecodeTps = decodeTps;
        }
        const ttftMs =
          typeof data.x_tensa_ttft_secs === "number" && Number.isFinite(data.x_tensa_ttft_secs)
            ? data.x_tensa_ttft_secs * 1000
            : data.timings?.ttft_ms;
        if (typeof ttftMs === "number" && ttftMs > 0 && Number.isFinite(ttftMs)) {
          lastObservedTtftMs = ttftMs;
        }
      } catch {}
      await pollTick();
      refreshLogs();
    }
  } catch (e) {
    showNotice(String(e));
  }
}

export async function runMeasureBenchmark() {
  if (benchSig().running) return;
  const model = selectedModel();
  const tuning = { ...tuningSig() };

  benchSig.update((b) => ({
    ...b,
    running: true,
    step: 1,
    total: 1,
    currentLabel: `TENSA · ${recommendation().active.summaryPills.slice(0, 2).join(" ")}`,
    error: "",
  }));

  try {
    if (!isServerRunning() || !supervisorSig().registeredModels.includes(model.id)) {
      const ok = startServer(tuning, undefined, false);
      if (!ok) throw new Error("Failed to start engine");
    }
    await waitUntilReady(180_000);
    const modelState = runtimeModelsSig().find((item) => item.id === model.id);
    if (!modelState || modelState.state !== "ready") {
      await loadWeights(model.id);
    }

    const token = Engines.internalToken() || null;
    const res = await runHttpBenchmark(
      internalBaseUrl(),
      token,
      model.id,
      Math.min(4, tuning.maxConcurrency),
    );
    if (res.decodeTps > 0) lastObservedDecodeTps = res.decodeTps;
    if (res.ttftMs > 0) lastObservedTtftMs = res.ttftMs;
    await pollTick();

    const memBytes =
      metricsSig().memoryUsedBytes || recommendation().active.memory.totalBytes;
    const measurement: BenchmarkMeasurement = {
      id: `tensa-${Date.now()}`,
      label: recommendation().active.summaryPills.slice(0, 3).join(" · "),
      engine: "tensa",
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
  const model = selectedModel();
  const hw = hardwareSig();
  const wasRunning = isServerRunning();
  const prevTuning = { ...tuningSig() };
  const candidates = buildAutoTuneCandidates(hw, model, prevTuning);

  benchSig.update((b) => ({
    ...b,
    running: true,
    step: 0,
    total: candidates.length,
    currentLabel: "",
    error: "",
  }));

  const measured: BenchmarkMeasurement[] = [];
  let lastErr = "";

  for (let i = 0; i < candidates.length; i++) {
    const cand = candidates[i];
    benchSig.update((b) => ({
      ...b,
      step: i + 1,
      currentLabel: cand.label,
    }));

    try {
      shutdownForQuit(2000);
      await delay(60);
      const ok = startServer(cand.tuning, false, false);
      if (!ok) {
        lastErr = "Failed to start engine";
        continue;
      }
      await waitUntilReady(180_000);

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
        engine: "tensa",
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
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err);
    }
  }

  if (measured.length > 0) {
    measured.sort((a, b) => b.score - a.score);
    benchSig.update((b) => {
      const others = b.results.filter((r) => r.modelId !== model.id);
      const next = [...measured, ...others].slice(0, 24);
      persistBenchmarks(next);
      return { ...b, running: false, currentLabel: "", results: next };
    });

    const winner = measured[0];
    tuningSig.set({ ...winner.tuning });
    persistSettings();
    shutdownForQuit(2000);
    await delay(60);
    startServer(winner.tuning, magpieAutoSyncSig());
    showNotice(t("noticeAppliedBest", { decode: winner.decodeTps.toFixed(1) }));
  } else {
    const errText = lastErr || "Auto-Tune failed";
    benchSig.update((b) => ({ ...b, running: false, currentLabel: "", error: errText }));
    shutdownForQuit(2000);
    if (wasRunning) {
      await delay(60);
      startServer(prevTuning, magpieAutoSyncSig());
      showNotice(t("noticeAutoTuneRestored", { error: errText }));
    } else {
      showNotice(errText);
    }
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
    supervisorSig.set(
      sup.phase === "ready" && !sup.lastError && lastLoadError
        ? { ...sup, lastError: lastLoadError }
        : sup,
    );
  } catch {
    return;
  }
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
    const [rtRes, modelsRes, mRes] = await Promise.all([
      fetch(`${base}/v1/runtime/status`, { headers }),
      fetch(`${base}/v1/runtime/models`, { headers }),
      fetch(`${base}/metrics`, { headers }),
    ]);
    const rt = rtRes.ok
      ? ((await rtRes.json()) as {
          deviceAllocatedBytes?: number;
          trackedModelBytes?: number;
          memoryBudgetBytes?: number;
          loadedModels?: number;
          device_allocated_bytes?: number;
          memory_budget_bytes?: number;
          loaded_models?: number;
          restoring?: boolean;
        })
      : {};
    const modelsBody = modelsRes.ok
      ? ((await modelsRes.json()) as {
          models?: Array<{
            descriptor?: { id?: string };
            state?: string;
            allocatedBytes?: number;
            activeLeases?: number;
            keepAliveS?: number | null;
            idleSeconds?: number | null;
          }>;
        })
      : {};
    const rawList = modelsBody.models ?? [];
    const parsedModels: LoadedModelStatus[] = rawList
      .filter((item) => Boolean(item.descriptor?.id))
      .map((item) => {
        const state: LoadedModelStatus["state"] =
          item.state === "ready"
            ? "ready"
            : item.state === "loading"
              ? "loading"
              : "unloaded";
        const ttlRem =
          state === "ready" &&
          typeof item.keepAliveS === "number" &&
          item.keepAliveS > 0 &&
          item.keepAliveS < 1_000_000_000 &&
          typeof item.idleSeconds === "number"
            ? Math.max(0, Math.floor(item.keepAliveS - item.idleSeconds))
            : null;
        return {
          id: item.descriptor!.id!,
          state,
          allocatedBytes: Number(item.allocatedBytes ?? 0),
          activeLeases: Number(item.activeLeases ?? 0),
          ttlRemainingSeconds: ttlRem,
        };
      });
    runtimeModelsSig.set(parsedModels);

    const prom = mRes.ok ? parsePrometheus(await mRes.text()) : {};
    const readyList = parsedModels.filter((item) => item.state === "ready");
    const loadingList = parsedModels.filter((item) => item.state === "loading");
    const loadedCount = rt.loadedModels ?? rt.loaded_models ?? readyList.length;
    const restoring = loadingList.length > 0 || Boolean(rt.restoring);
    const released = readyList.length === 0 && loadedCount === 0;
    if (!released && !restoring && (lastLoadError || supervisorSig().lastError)) {
      lastLoadError = "";
      supervisorSig.update((s) => (s.lastError ? { ...s, lastError: "" } : s));
    }

    const totalLeases = parsedModels.reduce((acc, item) => acc + item.activeLeases, 0);
    const active = Math.max(
      prom.qwen4_in_flight_requests ?? 0,
      prom.gemma4_in_flight_requests ?? 0,
      totalLeases,
    );
    const completed = (prom.qwen4_requests_total ?? 0) + (prom.gemma4_requests_total ?? 0);
    const streamingDecode =
      positiveOrZero(prom.gemma4_live_decode_tok_per_sec) ||
      positiveOrZero(prom.qwen4_live_decode_tok_per_sec);
    const recentDecode =
      positiveOrZero(prom.gemma4_last_decode_tok_per_sec) ||
      positiveOrZero(prom.qwen4_last_decode_tok_per_sec) ||
      positiveOrZero(prom.gemma4_decode_tok_per_sec) ||
      positiveOrZero(prom.qwen4_decode_tok_per_sec);
    const liveDecode =
      (active > 0 ? streamingDecode : 0) || recentDecode || lastObservedDecodeTps;
    const prefill =
      positiveOrZero(prom.gemma4_prefill_tok_per_sec) ||
      positiveOrZero(prom.qwen4_prefill_tok_per_sec);
    const lastTtftSecs =
      positiveOrZero(prom.gemma4_last_ttft_seconds) ||
      positiveOrZero(prom.qwen4_last_ttft_seconds);
    const ttftSum =
      (prom.qwen4_ttft_seconds_total ?? 0) + (prom.gemma4_ttft_seconds_total ?? 0);
    const ttftMs =
      lastTtftSecs > 0
        ? lastTtftSecs * 1000
        : ttftSum > 0 && completed > 0
          ? (ttftSum / completed) * 1000
          : lastObservedTtftMs;

    const minTtl = readyList.reduce<number | undefined>((acc, item) => {
      if (item.ttlRemainingSeconds === null) return acc;
      return acc === undefined ? item.ttlRemainingSeconds : Math.min(acc, item.ttlRemainingSeconds);
    }, undefined);
    const sumAllocated = readyList.reduce((acc, item) => acc + item.allocatedBytes, 0);

    updateMetricsSample(
      {
        memoryUsedBytes: released
          ? 0
          : (rt.deviceAllocatedBytes ??
            rt.device_allocated_bytes ??
            rt.trackedModelBytes ??
            sumAllocated ??
            prom.qwen4_active_gpu_bytes ??
            prom.gemma4_active_gpu_bytes ??
            0),
        memoryBudgetBytes:
          rt.memoryBudgetBytes ??
          rt.memory_budget_bytes ??
          hardwareSig().recommendedWorkingSetBytes,
        released,
        restoring,
        ttlRemainingSeconds: computeTtlRemaining(minTtl, released, active, completed),
        activeRequests: active,
        queuedRequests: 0,
        completedRequests: completed,
        liveDecodeTps: liveDecode,
        prefillTps: prefill,
        ttftMs,
        draftAcceptRate: prom.qwen4_mtp_acceptance_ratio ?? 0,
      },
      active > 0 && streamingDecode > 0,
    );
  } catch {
    // Daemon warming up or transient poll failure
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

function positiveOrZero(v: number | undefined): number {
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : 0;
}

function updateMetricsSample(
  next: Omit<LiveMetrics, "avgDecodeTps" | "history">,
  recordLivePoint = false,
) {
  metricsSig.update((prev) => {
    let history = prev.history;
    if (next.completedRequests < lastCompletedCount) {
      history = [];
    }
    const completedNew = next.completedRequests > lastCompletedCount;
    if ((recordLivePoint || completedNew) && next.liveDecodeTps > 0) {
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

export function parsePrometheus(text: string): Record<string, number> {
  const out: Record<string, number> = {};
  for (const rawLine of text.split("\n")) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    const idx = line.lastIndexOf(" ");
    if (idx <= 0) continue;
    const keyPart = line.slice(0, idx).split("{")[0];
    const val = Number(line.slice(idx + 1));
    if (!Number.isFinite(val)) continue;
    // Multi-chat hosts publish tensa_* totals and labelled per-model samples.
    // Use the totals for counters and the peak across models for rate gauges.
    const key = keyPart.replace(/^tensa_/, "");
    out[key] = Math.max(out[key] ?? val, val);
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
  throw new Error("Timed out waiting for engine to become ready");
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// --- App Updater (nsh/updater) ---
export async function checkForAppUpdate(quiet = false): Promise<AppUpdate | null> {
  if (checkingUpdateSig()) return availableUpdateSig();
  checkingUpdateSig.set(true);
  try {
    const found = await checkForUpdate({ locale: resolvedLocale() });
    availableUpdateSig.set(found);
    if (!found) {
      updateInstallQueuedSig.set(false);
      if (!quiet) showNotice(t("noticeUpToDate"));
    } else if (!quiet) {
      showNotice(t("noticeUpdateFound", { v: found.version }));
    }
    return found;
  } catch (err) {
    if (!quiet) {
      showNotice(t("noticeUpdateCheckFailed", { error: String(err) }));
    }
    return null;
  } finally {
    checkingUpdateSig.set(false);
  }
}

export async function downloadAndInstallUpdate(onQuitOnly = false): Promise<void> {
  if (downloadingUpdateSig()) return;
  const upd = availableUpdateSig();
  if (!upd) return;
  if (!upd.canInstall) {
    await openUpdateDownloadUrl();
    return;
  }
  if (!onQuitOnly && updateInstallQueuedSig()) {
    try {
      shutdownForQuit(1500);
      await installAndRestart();
    } catch (err) {
      updateInstallQueuedSig.set(false);
      showNotice(t("noticeUpdateDownloadFailed", { error: String(err) }));
    }
    return;
  }
  const controller = new AbortController();
  updateAbort = controller;
  downloadingUpdateSig.set(true);
  updateDownloadPctSig.set(0);
  try {
    await downloadUpdate(
      ({ received, total }) => {
        if (total && total > 0) {
          updateDownloadPctSig.set(Math.min(100, Math.round((received * 100) / total)));
        }
      },
      { signal: controller.signal },
    );
    updateDownloadPctSig.set(100);
    if (onQuitOnly) {
      await installOnQuit();
      updateInstallQueuedSig.set(true);
      showNotice(t("noticeUpdateInstallOnQuit"));
    } else {
      shutdownForQuit(1500);
      await installAndRestart();
    }
  } catch (err) {
    const isAbort =
      (err instanceof Error && err.name === "AbortError") ||
      String(err).includes("ABORT_ERR");
    if (!isAbort) {
      showNotice(t("noticeUpdateDownloadFailed", { error: String(err) }));
    }
  } finally {
    if (updateAbort === controller) updateAbort = null;
    downloadingUpdateSig.set(false);
  }
}

export function cancelUpdateDownload() {
  updateAbort?.abort();
}

export async function openUpdateDownloadUrl(): Promise<void> {
  const upd = availableUpdateSig();
  if (!upd?.url) return;
  try {
    await openUrl(upd.url);
  } catch (err) {
    showNotice(String(err));
  }
}

export async function promptAppUpdate(quiet = false): Promise<void> {
  try {
    await promptForUpdate({ locale: resolvedLocale(), quiet });
  } catch {}
}
