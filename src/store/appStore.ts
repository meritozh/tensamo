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
const magpieBusySig = signal<boolean>(false);
const customModelIdsSig = signal<string[]>([]);
const modelsSig = signal<ModelDescriptor[]>(CURATED_MODELS);
let cachedLocalModels: LocalModelInfo[] = [];

// User settings (zero external ports, zero LAN bind, zero Keychain secrets!)
const engineSig = signal<EngineId>("splash");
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

export const activeEngine = () => engineSig();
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

function pickCompatibleEngine(model: ModelDescriptor, preferred: EngineId): EngineId {
  if (model.supportedEngines.length === 0 || model.supportedEngines.includes(preferred)) {
    return preferred;
  }
  return model.supportedEngines[0];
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
      const preferredLocal = merged.find((m) => m.isLocal && m.supportedEngines.length > 0);
      if (preferredLocal) {
        selectedModelIdSig.set(preferredLocal.id);
        const aligned = pickCompatibleEngine(preferredLocal, engineSig());
        if (aligned !== engineSig()) engineSig.set(aligned);
        tuningSig.set(
          defaultTuningForHardware(hardwareSig(), engineSig(), preferredLocal, goalSig()),
        );
      } else if (!merged.some((m) => m.id === selectedModelIdSig())) {
        const preferred = merged.find((m) => m.id.includes("Qwen4")) ?? merged[0];
        if (preferred) selectedModelIdSig.set(preferred.id);
      }
    } else if (!merged.some((m) => m.id === selectedModelIdSig())) {
      const preferred =
        merged.find((m) => m.isLocal && m.supportedEngines.length > 0) ??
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
  let hasSavedEngine = false;
  let wasLegacySimulated = false;
  let needsPersistMigration = false;
  try {
    const raw = await Storage.getItem(STORAGE_KEY);
    if (raw) {
      const saved = JSON.parse(raw) as Partial<{
        engine: EngineId;
        simulated: boolean;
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
      if (saved.engine === "tensa" || saved.engine === "splash") {
        engineSig.set(saved.engine);
        hasSavedEngine = true;
      }
      if (typeof saved.simulated === "boolean") {
        if (saved.simulated) wasLegacySimulated = true;
        needsPersistMigration = true;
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
      if (saved.tuning) tuningSig.set({ ...tuningSig(), ...saved.tuning });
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
  const avail = availabilitySig();
  let model = selectedModel();
  if (wasLegacySimulated && !model.isLocal) {
    const localModel = modelsSig().find((m) => m.isLocal && m.supportedEngines.length > 0);
    if (localModel) {
      selectedModelIdSig.set(localModel.id);
      model = localModel;
      const aligned = pickCompatibleEngine(model, engineSig());
      engineSig.set(aligned);
      tuningSig.set(defaultTuningForHardware(hardwareSig(), aligned, model, goalSig()));
    }
  }
  if (!hasSavedEngine) {
    if (engineSig() === "splash" && !avail.splashReady && avail.tensaReady) {
      engineSig.set("tensa");
    } else if (engineSig() === "tensa" && !avail.tensaReady && avail.splashReady) {
      engineSig.set("splash");
    }
  }
  const alignedEngine = pickCompatibleEngine(model, engineSig());
  if (alignedEngine !== engineSig()) {
    engineSig.set(alignedEngine);
    tuningSig.set(defaultTuningForHardware(hardwareSig(), alignedEngine, model, goalSig()));
  }
  if (needsPersistMigration) {
    persistSettings();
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
    magpieAutoSync: magpieAutoSyncSig(),
    modelId: selectedModelIdSig(),
    customModels: customModelIdsSig(),
    goal: goalSig(),
    tuning: tuningSig(),
    tuningSchemaVersion: 3,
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
  animateLayout();
  engineSig.set(next);
  tuningSig.set(defaultTuningForHardware(hardwareSig(), next, selectedModel(), goalSig()));
  settingsDirtySig.set(false);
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
  const aligned = pickCompatibleEngine(m, engineSig());
  if (aligned !== engineSig()) {
    engineSig.set(aligned);
  }
  tuningSig.set(defaultTuningForHardware(hardwareSig(), engineSig(), m, goalSig()));
  persistSettings();
  if (isServerRunning()) {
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
  const aligned = pickCompatibleEngine(m, engineSig());
  if (aligned !== engineSig()) {
    engineSig.set(aligned);
  }
  tuningSig.set(defaultTuningForHardware(hardwareSig(), engineSig(), m, goalSig()));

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
  } else if (isServerRunning()) {
    void restartServer();
  }
  return true;
}

export function setWorkloadGoal(goal: WorkloadGoal) {
  goalSig.set(goal);
  tuningSig.set(defaultTuningForHardware(hardwareSig(), engineSig(), selectedModel(), goal));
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
  const tuning = overrideTuning ?? tuningSig();
  const eng = engineSig();
  const lazy = lazyLoadOverride ?? lazyLoadSig();
  const effectiveContext = recommendation().active.memory.effectiveContext;

  try {
    const snap = Engines.start({
      engine: eng,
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
  const sup = supervisorSig();
  const url =
    sup.engine === "tensa"
      ? `${internalBaseUrl()}/v1/runtime/models/unload`
      : `${internalBaseUrl()}/v1/memory/release`;
  try {
    const res = await fetch(url, {
      method: "POST",
      headers: internalHeaders(true),
      body: sup.engine === "tensa" ? JSON.stringify({ all: true }) : "{}",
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

export async function loadWeights() {
  const sup = supervisorSig();
  const ttl = effectiveTtlSeconds();
  metricsSig.update((m) => ({ ...m, restoring: true }));
  try {
    let res: Response;
    if (sup.engine === "tensa") {
      res = await fetch(`${internalBaseUrl()}/v1/runtime/models/load`, {
        method: "POST",
        headers: internalHeaders(true),
        body: JSON.stringify({
          modelId: sup.modelId,
          pin: ttl === 0,
          ...(ttl > 0 ? { keepAliveS: ttl } : {}),
        }),
      });
    } else {
      res = await fetch(`${internalBaseUrl()}/v1/completions`, {
        method: "POST",
        headers: internalHeaders(true),
        body: JSON.stringify({ model: sup.modelId, prompt: "a", max_tokens: 1 }),
      });
    }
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
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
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
  if (!isServerRunning()) {
    const ok = startServer();
    if (!ok) return;
    await waitUntilReady(120_000);
  }
  try {
    const started = Date.now();
    const model = selectedModel();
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
      const ok = startServer(tuning, undefined, false);
      if (!ok) throw new Error("Failed to start engine");
    }
    await waitUntilReady(180_000);
    if (metricsSig().released) {
      await loadWeights();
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
  const wasRunning = isServerRunning();
  const prevTuning = { ...tuningSig() };
  const candidates = buildAutoTuneCandidates(hw, eng, model, prevTuning);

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
      // Synchronously stop the previous engine so GPU memory is fully reclaimed before spawning the next.
      // Pause Magpie updates during intermediate probes; preload weights so cold load time doesn't skew scores.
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
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err);
    }
  }

  if (measured.length > 0) {
    measured.sort((a, b) => b.score - a.score);
    benchSig.update((b) => {
      const others = b.results.filter((r) => r.modelId !== model.id || r.engine !== eng);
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
      const modelList = modelsBody.models ?? [];
      const model =
        modelList.find((item) => item.descriptor?.id === sup.modelId) ?? modelList[0];
      const prom = mRes.ok ? parsePrometheus(await mRes.text()) : {};
      const loadedCount =
        rt.loadedModels ?? rt.loaded_models ?? (model?.state === "ready" ? 1 : 0);
      const restoring = model?.state === "loading" || Boolean(rt.restoring);
      const released = model ? model.state === "unloaded" : loadedCount === 0;
      if (!released && !restoring && (lastLoadError || supervisorSig().lastError)) {
        lastLoadError = "";
        supervisorSig.update((s) => (s.lastError ? { ...s, lastError: "" } : s));
      }
      const active = Math.max(
        prom.qwen4_in_flight_requests ?? 0,
        prom.gemma4_in_flight_requests ?? 0,
        model?.activeLeases ?? 0,
      );
      const completed =
        (prom.qwen4_requests_total ?? 0) + (prom.gemma4_requests_total ?? 0);
      const streamingDecode =
        positiveOrZero(prom.gemma4_live_decode_tok_per_sec) ||
        positiveOrZero(prom.qwen4_live_decode_tok_per_sec);
      const recentDecode =
        positiveOrZero(prom.gemma4_last_decode_tok_per_sec) ||
        positiveOrZero(prom.qwen4_last_decode_tok_per_sec) ||
        positiveOrZero(prom.gemma4_decode_tok_per_sec) ||
        positiveOrZero(prom.qwen4_decode_tok_per_sec);
      const liveDecode =
        (active > 0 ? streamingDecode : 0) ||
        recentDecode ||
        lastObservedDecodeTps;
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
      const reportedTtl =
        !released &&
        typeof model?.keepAliveS === "number" &&
        model.keepAliveS > 0 &&
        model.keepAliveS < 1_000_000_000 &&
        typeof model?.idleSeconds === "number"
          ? Math.max(0, model.keepAliveS - model.idleSeconds)
          : undefined;

      updateMetricsSample(
        {
          memoryUsedBytes: released
            ? 0
            : (rt.deviceAllocatedBytes ??
              rt.device_allocated_bytes ??
              model?.allocatedBytes ??
              rt.trackedModelBytes ??
              prom.qwen4_active_gpu_bytes ??
              prom.gemma4_active_gpu_bytes ??
              0),
          memoryBudgetBytes:
            rt.memoryBudgetBytes ??
            rt.memory_budget_bytes ??
            hardwareSig().recommendedWorkingSetBytes,
          diskUsedBytes: 0,
          diskLimitBytes: 0,
          released,
          restoring,
          ttlRemainingSeconds: computeTtlRemaining(
            reportedTtl,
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
        },
        active > 0 && streamingDecode > 0,
      );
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
      const decoding = prom.splash_scheduler_decoding ?? 0;
      const active = decoding + (prom.splash_scheduler_prefilling ?? 0);

      updateMetricsSample(
        {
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
        },
        decoding > 0 && liveDecode > 0,
      );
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
