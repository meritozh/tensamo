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
  type ModelRuntimeConfig,
  type SupervisorSnapshot,
} from "tensamo-native";

export type { ModelRuntimeConfig };
import {
  CURATED_MODELS,
  getModelCapabilities,
  createCustomModelDescriptor,
  isAsrModel,
  mergeLocalAndCatalog,
  normalizeCustomModelId,
  type ModelDescriptor,
} from "../engines/catalog";
import {
  buildAutoTuneCandidates,
  estimateMemory,
  defaultTuningForHardware,
  recommendForHardware,
  runHttpBenchmark,
  scoreMeasurement,
  type BenchmarkMeasurement,
  type RecommendationReport,
  type TuningConfig,
  type WorkloadGoal,
} from "../engines/advisor";
import { localeSetting, resolvedLocale, setLocaleSetting, t, type LocaleSetting } from "../i18n";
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
  pinned: boolean;
  keepAliveS: number | null;
  ttlRemainingSeconds: number | null;
}

export interface ModelTtlConfig {
  autoUnload: boolean;
  ttlSeconds: number;
}
export interface ModelConfig {
  goal: WorkloadGoal;
  tuning: TuningConfig;
  ttl: ModelTtlConfig;
}
export const TTL_PRESET_SECONDS = [60, 300, 900, 3600, 21600, 86400, 604800];
export const MAX_TTL_SECONDS = 31_536_000;
export type WorkspaceTab = "speed" | "config" | "bench";

export interface DaemonMemoryMetrics {
  memoryUsedBytes: number;
  memoryBudgetBytes: number;
  released: boolean;
  restoring: boolean;
  totalActiveRequests: number;
}

export interface ModelMetrics {
  lastLatencyMs: number;
  lastCompletedCount: number;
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
  activeModelId: string | null;
  resultsByModel: Record<string, BenchmarkMeasurement[]>;
  errorByModel: Record<string, string>;
}

export const STORAGE_KEY_V2 = "tensamo.settings.v2";
export const BENCH_KEY_V2 = "tensamo.benchmarks.v2";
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

const EMPTY_MEMORY: DaemonMemoryMetrics = {
  memoryUsedBytes: 0,
  memoryBudgetBytes: 0,
  released: false,
  restoring: false,
  totalActiveRequests: 0,
};
const EMPTY_METRICS: ModelMetrics = {
  lastLatencyMs: 0,
  lastCompletedCount: 0,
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
const workspaceTabSig = signal<WorkspaceTab>("speed");
const modelConfigsSig = signal<Record<string, ModelConfig>>({});
const memoryBudgetGibSig = signal(0);
const defaultTtlSig = signal<ModelTtlConfig>({ autoUnload: true, ttlSeconds: 600 });
const lazyLoadSig = signal<boolean>(true);
const dirtyModelIdsSig = signal<string[]>([]);
const offlineSig = signal<boolean>(false);
const downloadSourceSig = signal<DownloadSource>("modelscope");
const customMirrorUrlSig = signal<string>("https://hf-mirror.com");
const themeSig = signal<ThemeSetting>("system");
const launchAtLoginSig = signal<boolean>(false);
const globalSettingsDirtySig = signal<boolean>(false);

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
const daemonMemorySig = signal<DaemonMemoryMetrics>(EMPTY_MEMORY);
const modelMetricsMapSig = signal<Record<string, ModelMetrics>>({});
const logsSig = signal<string[]>([]);
const noticeSig = signal<string>("");
const benchSig = signal<BenchmarkState>({
  running: false,
  step: 0,
  total: 0,
  currentLabel: "",
  activeModelId: null,
  resultsByModel: {},
  errorByModel: {},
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
let generation = 0;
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
export const workspaceTab = () => workspaceTabSig();
export const setWorkspaceTab = (tab: WorkspaceTab) => workspaceTabSig.set(tab);
export const globalMemoryBudgetGib = () => memoryBudgetGibSig();
export const globalSettingsDirty = () => globalSettingsDirtySig();
export const isSelectedModelDirty = () => dirtyModelIdsSig().includes(selectedModel().id);
export const workloadGoal = () => selectedModelConfig().goal;
export const activeTuning = () => selectedModelConfig().tuning;
export const lazyLoadEnabled = () => lazyLoadSig();
export const autoUnloadEnabled = () => selectedModelConfig().ttl.autoUnload;
export const ttlSeconds = () => selectedModelConfig().ttl.ttlSeconds;
export const effectiveTtlSeconds = () => effectiveModelTtlSeconds(selectedModel().id);
export const offlineMode = () => offlineSig();
export const downloadSource = () => downloadSourceSig();
export const customMirrorUrl = () => customMirrorUrlSig();
export const themeSetting = () => themeSig();
export const launchAtLogin = () => launchAtLoginSig();
export const settingsDirty = () => globalSettingsDirtySig() || dirtyModelIdsSig().length > 0;

export const supervisor = () => supervisorSig();
export const daemonMemory = () => daemonMemorySig();
export const selectedModelMetrics = () => modelMetricsMapSig()[selectedModel().id] ?? EMPTY_METRICS;
export type LiveMetrics = ModelMetrics &
  DaemonMemoryMetrics & { ttlRemainingSeconds: number | null };
export const liveMetrics = (): LiveMetrics => ({
  ...daemonMemory(),
  ...selectedModelMetrics(),
  ttlRemainingSeconds: selectedModelRuntimeState()?.ttlRemainingSeconds ?? null,
});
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

export const selectedModelConfig = computed(() => getModelConfig(selectedModel().id));

export const selectedModelRuntimeState = computed<LoadedModelStatus | null>(() => {
  const id = selectedModel().id;
  return runtimeModelsSig().find((m) => m.id === id) ?? null;
});

export const recommendation = computed<RecommendationReport>(() =>
  recommendForHardware(hardwareSig(), selectedModel(), workloadGoal(), activeTuning()),
);

export const derivedPhase = computed<DerivedPhase>(() => {
  const sup = supervisorSig();
  const m = daemonMemory();
  if (sup.phase === "stopped") return "stopped";
  if (sup.phase === "loading") return "loading";
  if (sup.phase === "stopping") return "stopping";
  if (sup.phase === "error") return "error";
  if (m.restoring) return "restoring";
  if (m.released) return "released";
  if (m.totalActiveRequests > 0) return "generating";
  return "ready";
});

export const isServerRunning = computed<boolean>(() => {
  const p = derivedPhase();
  return p === "ready" || p === "generating" || p === "released" || p === "restoring";
});

/** Model identifier exposed through Magpie's unified gateway (`tensamo/<model>`). */
export const magpieModelSlug = computed<string>(() => `tensamo/${selectedModel().id}`);

export const currentModelBenchmarks = computed<BenchmarkMeasurement[]>(() => {
  return (benchSig().resultsByModel[selectedModel().id] ?? [])
    .slice()
    .sort((a, b) => b.score - a.score);
});
export const currentModelBenchError = () => benchSig().errorByModel[selectedModel().id] ?? "";

function normalizeTtl(ttl: ModelTtlConfig): ModelTtlConfig {
  const seconds = Number.isFinite(ttl.ttlSeconds) ? Math.floor(ttl.ttlSeconds) : 600;
  return {
    autoUnload: ttl.autoUnload,
    ttlSeconds: Math.min(MAX_TTL_SECONDS, Math.max(1, seconds)),
  };
}

function descriptor(id: string) {
  return modelsSig().find((m) => m.id === id) ?? createCustomModelDescriptor(id);
}

export function getModelConfig(id: string): ModelConfig {
  const saved = modelConfigsSig()[id];
  const goal = saved?.goal ?? "solo";
  const model = descriptor(id);
  const tuning = {
    ...defaultTuningForHardware(hardwareSig(), model, goal),
    ...saved?.tuning,
    memoryBudgetGib: memoryBudgetGibSig(),
  };
  tuning.maxContext = Math.max(0, Math.min(model.maxContext, tuning.maxContext));
  return { goal, tuning, ttl: normalizeTtl(saved?.ttl ?? defaultTtlSig()) };
}

export function effectiveModelTtlSeconds(id: string) {
  const ttl = getModelConfig(id).ttl;
  return ttl.autoUnload ? ttl.ttlSeconds : 0;
}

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
    const current = await Storage.getItem(STORAGE_KEY_V2);
    const raw = current ?? (await Storage.getItem(STORAGE_KEY));
    needsPersistMigration = !current && !!raw;
    if (raw) {
      const saved = JSON.parse(raw) as Partial<{
        autoStart: boolean;
        magpieAutoSync: boolean;
        modelId: string;
        customModels: string[];
        goal: WorkloadGoal;
        tuning: TuningConfig;
        defaultTtl: ModelTtlConfig;
        memoryBudgetGib: number;
        modelConfigs: Record<string, ModelConfig>;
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
      if (typeof saved.lazyLoad === "boolean") lazyLoadSig.set(saved.lazyLoad);
      memoryBudgetGibSig.set(saved.memoryBudgetGib ?? saved.tuning?.memoryBudgetGib ?? 0);
      defaultTtlSig.set(
        normalizeTtl(
          saved.defaultTtl ?? {
            autoUnload:
              saved.autoUnload ?? (saved.idleMinutes === undefined || saved.idleMinutes > 0),
            ttlSeconds: saved.ttlSeconds ?? ((saved.idleMinutes ?? 10) * 60 || 600),
          },
        ),
      );
      if (current) {
        modelConfigsSig.set(saved.modelConfigs ?? {});
      } else if (saved.modelId) {
        const goal = saved.goal ?? "solo";
        const tuning = defaultTuningForHardware(hardware(), descriptor(saved.modelId), goal);
        modelConfigsSig.set({
          [saved.modelId]: {
            goal,
            tuning: { ...tuning, ...saved.tuning },
            ttl: defaultTtlSig(),
          },
        });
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
    const current = await Storage.getItem(BENCH_KEY_V2);
    const rawBench = current ?? (await Storage.getItem(BENCH_KEY));
    if (rawBench) {
      const saved = JSON.parse(rawBench) as
        | BenchmarkMeasurement[]
        | BenchmarkState["resultsByModel"];
      const grouped = groupBenchmarks(Array.isArray(saved) ? saved : Object.values(saved).flat());
      benchSig.update((b) => ({ ...b, resultsByModel: grouped }));
      if (!current) persistBenchmarks(grouped);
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
    memoryBudgetGib: memoryBudgetGibSig(),
    defaultTtl: defaultTtlSig(),
    modelConfigs: modelConfigsSig(),
    lazyLoad: lazyLoadSig(),
    offline: offlineSig(),
    downloadSource: downloadSourceSig(),
    customMirrorUrl: customMirrorUrlSig(),
    theme: themeSig(),
    locale: localeSetting(),
  };
  void Storage.setItem(STORAGE_KEY_V2, JSON.stringify(payload)).catch(() => {});
}

export function groupBenchmarks(rows: BenchmarkMeasurement[]): BenchmarkState["resultsByModel"] {
  const grouped: BenchmarkState["resultsByModel"] = {};
  for (const row of rows) {
    if (row.engine !== "tensa" || !row.modelId) continue;
    const list = (grouped[row.modelId] ??= []);
    if (list.length < 12) list.push(row);
  }
  return grouped;
}

function persistBenchmarks(results: BenchmarkState["resultsByModel"]) {
  void Storage.setItem(BENCH_KEY_V2, JSON.stringify(results)).catch(() => {});
}

// --- Settings mutators ---
export function setAutoStartEnabled(enabled: boolean) {
  autoStartSig.set(enabled);
  persistSettings();
}

export function setMagpieAutoSync(enabled: boolean) {
  magpieAutoSyncSig.set(enabled);
  if (isServerRunning()) globalSettingsDirtySig.set(true);
  persistSettings();
}

export function selectModel(modelId: string) {
  selectedModelIdSig.set(modelId);
  const m = selectedModel();
  persistSettings();
  // In multi-model daemon mode, switching between already-registered local models does NOT restart the daemon.
  if (
    isServerRunning() &&
    m.supportedEngines.includes("tensa") &&
    !supervisorSig().registeredModels.includes(modelId) &&
    m.isLocal
  ) {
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

function markDirty(id: string) {
  dirtyModelIdsSig.update((ids) => (ids.includes(id) ? ids : [...ids, id]));
}

function saveConfig(id: string, config: ModelConfig, loadTime = true) {
  modelConfigsSig.update((all) => ({ ...all, [id]: config }));
  if (loadTime && isServerRunning() && supervisor().registeredModels.includes(id)) markDirty(id);
  persistSettings();
}

export function setModelGoal(id: string, goal: WorkloadGoal) {
  const tuning = defaultTuningForHardware(hardware(), descriptor(id), goal);
  tuning.memoryBudgetGib = globalMemoryBudgetGib();
  saveConfig(id, { ...getModelConfig(id), goal, tuning });
}
export const setWorkloadGoal = (goal: WorkloadGoal) => setModelGoal(selectedModel().id, goal);

export function updateModelTuning(id: string, patch: Partial<TuningConfig>) {
  const config = getModelConfig(id);
  if (patch.tensaMtp !== undefined && patch.tensaMtp !== config.tuning.tensaMtp) animateLayout();
  const tuning = { ...config.tuning, ...patch, memoryBudgetGib: globalMemoryBudgetGib() };
  saveConfig(id, { ...config, tuning });
}
export const updateTuning = (patch: Partial<TuningConfig>) =>
  updateModelTuning(selectedModel().id, patch);

export function applyRecommendedConfig() {
  updateTuning(recommendation().tensa.tuning);
  showNotice(t("noticeAppliedRec"));
}

export function applyBestMeasuredConfig() {
  const best = currentModelBenchmarks()[0];
  if (!best || !getModelCapabilities(selectedModel()).isChat) return;
  updateTuning(best.tuning);
  showNotice(t("noticeAppliedBest", { decode: best.decodeTps.toFixed(1) }));
}

export function setGlobalMemoryBudgetGib(value: number) {
  if (!Number.isFinite(value) || value < 0 || value === globalMemoryBudgetGib()) return;
  memoryBudgetGibSig.set(value);
  modelConfigsSig.update((configs) =>
    Object.fromEntries(
      Object.entries(configs).map(([id, config]) => [
        id,
        { ...config, tuning: { ...config.tuning, memoryBudgetGib: value } },
      ]),
    ),
  );
  if (isServerRunning()) globalSettingsDirtySig.set(true);
  persistSettings();
}

export function setLazyLoadEnabled(enabled: boolean) {
  lazyLoadSig.set(enabled);
  if (isServerRunning()) globalSettingsDirtySig.set(true);
  persistSettings();
}

export async function setModelTtl(id: string, ttl: ModelTtlConfig) {
  saveConfig(id, { ...getModelConfig(id), ttl: normalizeTtl(ttl) }, false);
  if (!isServerRunning() || !supervisor().registeredModels.includes(id)) return;
  const seconds = effectiveModelTtlSeconds(id);
  const epoch = generation;
  let applied = false;
  try {
    applied = Engines.setModelTtl(id, seconds);
  } catch {}
  if (epoch !== generation || effectiveModelTtlSeconds(id) !== seconds) return;
  if (applied) await pollTick();
  else markDirty(id);
}

export const setAutoUnloadEnabled = (autoUnload: boolean) =>
  setModelTtl(selectedModel().id, { autoUnload, ttlSeconds: ttlSeconds() });
export const setTtlSeconds = (seconds: number) =>
  setModelTtl(selectedModel().id, { autoUnload: true, ttlSeconds: seconds });

export function setOfflineMode(val: boolean) {
  offlineSig.set(val);
  if (isServerRunning()) globalSettingsDirtySig.set(true);
  persistSettings();
}

export function setDownloadSource(next: DownloadSource) {
  const cur = downloadSourceSig();
  if (cur !== next && (cur === "custom" || next === "custom")) {
    animateLayout();
  }
  downloadSourceSig.set(next);
  if (isServerRunning()) globalSettingsDirtySig.set(true);
  persistSettings();
}

export function setCustomMirrorUrl(url: string) {
  customMirrorUrlSig.set(url);
  if (isServerRunning()) globalSettingsDirtySig.set(true);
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
export function buildStartConfig(
  overrideTuning?: TuningConfig,
  syncOverride?: boolean,
  lazyLoadOverride?: boolean,
  model = selectedModel(),
): Parameters<typeof Engines.start>[0] {
  const lazy = lazyLoadOverride ?? lazyLoadSig();
  const targets = [model, ...localRunnableModels().filter((m) => m.id !== model.id)];
  const modelConfigs = targets.map((m) => {
    const config = getModelConfig(m.id);
    const { memoryBudgetGib: _budget, ...knobs } =
      m.id === model.id && overrideTuning ? overrideTuning : config.tuning;
    return {
      modelId: m.id,
      ...knobs,
      idleReleaseS: effectiveModelTtlSeconds(m.id),
      effectiveContext: estimateMemory(hardware(), m, {
        ...knobs,
        memoryBudgetGib: globalMemoryBudgetGib(),
      }).effectiveContext,
    } satisfies ModelRuntimeConfig;
  });
  const fallbackTtl = defaultTtlSig().autoUnload ? defaultTtlSig().ttlSeconds : 0;
  return {
    ...modelConfigs[0],
    modelConfigs,
    idleReleaseS: fallbackTtl,
    syncMagpie: syncOverride ?? magpieAutoSyncSig(),
    modelId: model.id,
    modelName: model.name,
    modelVariant: model.variant,
    hasVision: model.hasVision,
    modelPath: model.localPath ?? null,
    lazyLoad: lazy,
    offline: offlineSig(),
    downloadSource: downloadSourceSig(),
    customMirrorUrl: customMirrorUrlSig(),
    memoryBudgetGib: globalMemoryBudgetGib(),
  } satisfies Parameters<typeof Engines.start>[0];
}

export function startServer(
  overrideTuning?: TuningConfig,
  syncOverride?: boolean,
  lazyLoadOverride?: boolean,
  model = selectedModel(),
): boolean {
  if (!model.supportedEngines.includes("tensa")) {
    showNotice(model.compatibilityNote || availabilitySig().tensaNote);
    return false;
  }
  const lazy = lazyLoadOverride ?? lazyLoadSig();
  try {
    const config = buildStartConfig(overrideTuning, syncOverride, lazyLoadOverride, model);
    const snap = Engines.start(config);
    supervisorSig.set(snap);
    resetRuntime();
    daemonMemorySig.set({
      ...EMPTY_MEMORY,
      released: lazy,
      memoryBudgetBytes:
        globalMemoryBudgetGib() * 1024 ** 3 || hardware().recommendedWorkingSetBytes,
    });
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
    resetRuntime();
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
  resetRuntime();
}

function resetRuntime() {
  generation++;
  runtimeModelsSig.set([]);
  daemonMemorySig.set(EMPTY_MEMORY);
  modelMetricsMapSig.set({});
  lastLoadError = "";
  dirtyModelIdsSig.set([]);
  globalSettingsDirtySig.set(false);
}

export async function restartServer(overrideTuning?: TuningConfig, syncOverride?: boolean) {
  const target = selectedModel();
  shutdownForQuit(2000);
  await delay(60);
  startServer(overrideTuning, syncOverride, undefined, target);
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
  const ttl = effectiveModelTtlSeconds(modelId);
  const epoch = generation;
  daemonMemorySig.update((m) => ({ ...m, restoring: true }));
  try {
    const res = await fetch(`${internalBaseUrl()}/v1/runtime/models/load`, {
      method: "POST",
      headers: internalHeaders(true),
      body: JSON.stringify({
        modelId,
        pin: false,
        ...(ttl > 0 ? { keepAliveS: ttl } : {}),
      }),
    });
    if (!res.ok) {
      const body = await res.text().catch(() => "");
      if (epoch !== generation) return;
      const msg = `Load failed: HTTP ${res.status}${body ? ` · ${body.slice(0, 120)}` : ""}`;
      lastLoadError = msg;
      supervisorSig.update((s) => ({ ...s, lastError: msg }));
      showNotice(msg);
    } else if (epoch === generation) {
      if (ttl === 0 && effectiveModelTtlSeconds(modelId) === 0) {
        try {
          if (!Engines.setModelTtl(modelId, 0)) markDirty(modelId);
        } catch {
          markDirty(modelId);
        }
      }
      lastLoadError = "";
      supervisorSig.update((s) => (s.lastError ? { ...s, lastError: "" } : s));
    }
  } catch (e) {
    if (epoch !== generation) return;
    const msg = e instanceof Error ? e.message : String(e);
    lastLoadError = msg;
    supervisorSig.update((s) => ({ ...s, lastError: msg }));
    showNotice(msg);
  } finally {
    if (epoch === generation) daemonMemorySig.update((m) => ({ ...m, restoring: false }));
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
async function probeAsr(id: string) {
  const epoch = generation;
  const { contentType, body } = buildAsrProbeMultipart(id);
  const started = Date.now();
  const res = await fetch(internalBaseUrl() + "/v1/audio/transcriptions", {
    method: "POST",
    headers: { ...internalHeaders(), "Content-Type": contentType },
    body,
  });
  if (!res.ok) throw new Error("ASR HTTP " + res.status);
  await res.text();
  const latency = Math.max(1, Date.now() - started);
  if (epoch !== generation) throw new Error(t("phaseStopped"));
  const previous = modelMetricsMapSig()[id] ?? EMPTY_METRICS;
  recordMetrics(id, { lastLatencyMs: latency, completedRequests: previous.completedRequests + 1 });
  return latency;
}

export async function runAsrBenchmark(id: string) {
  const samples: number[] = [];
  for (let i = 1; i <= 3; i++) {
    benchSig.update((b) => ({ ...b, step: i }));
    samples.push(await probeAsr(id));
  }
  return samples.sort((a, b) => a - b)[1];
}

export async function sendTestPrompt() {
  const model = selectedModel();
  if (!getModelCapabilities(model).supportsTestPrompt) return;
  if (!model.supportedEngines.includes("tensa")) {
    showNotice(model.compatibilityNote || availabilitySig().tensaNote);
    return;
  }
  try {
    if (!isServerRunning() || !supervisorSig().registeredModels.includes(model.id)) {
      if (isServerRunning()) shutdownForQuit(2000);
      if (!startServer()) return;
      await waitUntilReady(120_000);
    }
    const epoch = generation;
    const started = Date.now();
    if (isAsrModel(model)) {
      await probeAsr(model.id);
      await pollTick();
      refreshLogs();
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
            content:
              "Explain Apple Silicon unified memory bandwidth for LLM decoding in two sentences.",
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
        const ttftMs =
          typeof data.x_tensa_ttft_secs === "number" && Number.isFinite(data.x_tensa_ttft_secs)
            ? data.x_tensa_ttft_secs * 1000
            : data.timings?.ttft_ms;
        if (epoch === generation)
          recordMetrics(
            model.id,
            {
              ...(positiveOrZero(decodeTps) ? { liveDecodeTps: decodeTps } : {}),
              ...(positiveOrZero(ttftMs) ? { ttftMs } : {}),
            },
            false,
          );
      } catch {}
      await pollTick();
      refreshLogs();
    } else {
      showNotice(`HTTP ${res.status}`);
    }
  } catch (e) {
    showNotice(String(e));
  }
}

function beginBench(id: string, total: number, currentLabel = "") {
  benchSig.update((b) => ({
    ...b,
    running: true,
    activeModelId: id,
    step: 1,
    total,
    currentLabel,
    errorByModel: { ...b.errorByModel, [id]: "" },
  }));
}

function finishBench(id: string, rows: BenchmarkMeasurement[], error = "") {
  const state = benchSig();
  const previous = state.resultsByModel[id] ?? [];
  const resultsByModel = { ...state.resultsByModel, [id]: [...rows, ...previous].slice(0, 12) };
  if (rows.length) persistBenchmarks(resultsByModel);
  benchSig.set({
    ...state,
    running: false,
    activeModelId: null,
    currentLabel: "",
    resultsByModel,
    errorByModel: { ...state.errorByModel, [id]: error },
  });
}

async function measure(
  model: ModelDescriptor,
  tuning: TuningConfig,
  goal: WorkloadGoal,
  label: string,
): Promise<BenchmarkMeasurement> {
  const epoch = generation;
  const latencyMs = isAsrModel(model) ? await runAsrBenchmark(model.id) : undefined;
  const result =
    latencyMs === undefined
      ? await runHttpBenchmark(
          internalBaseUrl(),
          Engines.internalToken() || null,
          model.id,
          Math.min(4, tuning.maxConcurrency),
        )
      : { decodeTps: 0, prefillTps: 0, aggregateTps: 0, ttftMs: 0 };
  if (epoch !== generation) throw new Error(t("phaseStopped"));
  if (!latencyMs)
    recordMetrics(
      model.id,
      {
        liveDecodeTps: result.decodeTps,
        prefillTps: result.prefillTps,
        ttftMs: result.ttftMs,
      },
      true,
    );
  await pollTick();
  const memoryBytes =
    runtimeModels().find((m) => m.id === model.id)?.allocatedBytes ||
    estimateMemory(hardware(), model, tuning).totalBytes;
  return {
    id: "tensa-" + Date.now(),
    label,
    modelId: model.id,
    engine: "tensa",
    tuning,
    ...result,
    memoryBytes,
    latencyMs,
    measuredAtMs: Date.now(),
    score: latencyMs ? 1000 / latencyMs : scoreMeasurement(result, goal),
  };
}

export async function runMeasureBenchmark() {
  const model = selectedModel();
  const caps = getModelCapabilities(model);
  if (benchSig().running || !(caps.supportsChatBench || caps.supportsAsrBench)) return;
  if (!model.supportedEngines.includes("tensa")) {
    showNotice(model.compatibilityNote || availabilitySig().tensaNote);
    return;
  }
  const { tuning, goal } = getModelConfig(model.id);
  const label = caps.isAsr
    ? "ASR · 3 × 0.5 s"
    : recommendation().active.summaryPills.slice(0, 3).join(" · ");
  beginBench(model.id, caps.isAsr ? 3 : 1, label);
  try {
    if (
      !isServerRunning() ||
      !supervisor().registeredModels.includes(model.id) ||
      isSelectedModelDirty()
    ) {
      if (isServerRunning()) shutdownForQuit(2000);
      if (!startServer(tuning, undefined, false, model))
        throw new Error(supervisor().lastError || t("phaseError"));
    }
    await waitUntilReady(180_000);
    if (!runtimeModels().some((m) => m.id === model.id && m.state === "ready"))
      await loadWeights(model.id);
    finishBench(model.id, [await measure(model, tuning, goal, label)]);
  } catch (err) {
    finishBench(model.id, [], String(err));
  }
}

export async function runAutoTuneSweep() {
  const model = selectedModel();
  if (benchSig().running || !getModelCapabilities(model).supportsAutoTune) return;
  const wasRunning = isServerRunning();
  const prevConfig = getModelConfig(model.id);
  const candidates = buildAutoTuneCandidates(hardware(), model, prevConfig.tuning);
  beginBench(model.id, candidates.length);
  const measured: BenchmarkMeasurement[] = [];
  let error = "";
  for (const [i, candidate] of candidates.entries()) {
    benchSig.update((b) => ({ ...b, step: i + 1, currentLabel: candidate.label }));
    try {
      shutdownForQuit(2000);
      await delay(60);
      if (!startServer(candidate.tuning, false, false, model))
        throw new Error(supervisor().lastError || t("phaseError"));
      await waitUntilReady(180_000);
      measured.push(await measure(model, candidate.tuning, prevConfig.goal, candidate.label));
    } catch (err) {
      error = String(err);
    }
  }
  const winner = measured.sort((a, b) => b.score - a.score)[0];
  shutdownForQuit(2000);
  if (winner) updateModelTuning(model.id, winner.tuning);
  if (winner || wasRunning) {
    await delay(60);
    if (!startServer(winner?.tuning ?? prevConfig.tuning, magpieAutoSyncSig(), undefined, model)) {
      finishBench(model.id, measured, supervisor().lastError || t("phaseError"));
      return;
    }
  }
  finishBench(model.id, measured, winner ? "" : error || t("phaseError"));
  if (winner && selectedModel().id === model.id)
    showNotice(t("noticeAppliedBest", { decode: winner.decodeTps.toFixed(1) }));
}

// --- Background 1s poller ---
let tickCount = 0;
let lastAppliedTick = 0;
async function pollTick() {
  const tick = ++tickCount;
  const epoch = generation;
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
            pinned?: boolean;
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
          item.state === "ready" ? "ready" : item.state === "loading" ? "loading" : "unloaded";
        const finiteKeepAlive =
          typeof item.keepAliveS === "number" &&
          item.keepAliveS > 0 &&
          item.keepAliveS < 1_000_000_000
            ? item.keepAliveS
            : null;
        const ttlRem =
          state === "ready" && finiteKeepAlive !== null
            ? typeof item.idleSeconds === "number"
              ? Math.max(0, Math.floor(finiteKeepAlive - item.idleSeconds))
              : Math.floor(finiteKeepAlive)
            : null;
        return {
          id: item.descriptor!.id!,
          state,
          allocatedBytes: Number(item.allocatedBytes ?? 0),
          activeLeases: Number(item.activeLeases ?? 0),
          pinned: !!item.pinned,
          keepAliveS: finiteKeepAlive,
          ttlRemainingSeconds: item.pinned ? null : ttlRem,
        };
      });
    const chatIds = sup.registeredModels.filter(
      (id) => getModelCapabilities(descriptor(id)).isChat,
    );
    const byModel = parsePrometheusByModel(mRes.ok ? await mRes.text() : "", chatIds);
    if (epoch !== generation || tick < lastAppliedTick) return;
    lastAppliedTick = tick;
    runtimeModelsSig.set(parsedModels);
    const readyList = parsedModels.filter((item) => item.state === "ready");
    const loadingList = parsedModels.filter((item) => item.state === "loading");
    const loadedCount = rt.loadedModels ?? rt.loaded_models ?? readyList.length;
    const restoring = loadingList.length > 0 || Boolean(rt.restoring);
    const released = readyList.length === 0 && loadedCount === 0;
    if (!released && !restoring && (lastLoadError || supervisorSig().lastError)) {
      lastLoadError = "";
      supervisorSig.update((s) => (s.lastError ? { ...s, lastError: "" } : s));
    }

    let totalActiveRequests = 0;
    const next = { ...modelMetricsMapSig() };
    const ids = new Set([...sup.registeredModels, ...parsedModels.map((m) => m.id)]);
    for (const id of ids) {
      const previous = next[id] ?? EMPTY_METRICS;
      const runtime = parsedModels.find((m) => m.id === id);
      const p = byModel[id] ?? {};
      const activeRequests = Math.max(runtime?.activeLeases ?? 0, p.in_flight_requests ?? 0);
      totalActiveRequests += activeRequests;
      const completedRequests = p.requests_total ?? previous.completedRequests;
      const streaming = activeRequests > 0 ? positiveOrZero(p.live_decode_tok_per_sec) : 0;
      const recent =
        positiveOrZero(p.last_decode_tok_per_sec) || positiveOrZero(p.decode_tok_per_sec);
      const ttft =
        positiveOrZero(p.last_ttft_seconds) ||
        (completedRequests > 0 ? positiveOrZero(p.ttft_seconds_total) / completedRequests : 0);
      next[id] = sampleMetrics(
        previous,
        {
          activeRequests,
          completedRequests,
          queuedRequests: p.queued_requests ?? 0,
          liveDecodeTps: streaming || recent || previous.liveDecodeTps,
          prefillTps: positiveOrZero(p.prefill_tok_per_sec) || previous.prefillTps,
          ttftMs: ttft * 1000 || previous.ttftMs,
          draftAcceptRate: p.mtp_acceptance_ratio ?? previous.draftAcceptRate,
        },
        !!streaming,
      );
    }
    modelMetricsMapSig.set(next);
    daemonMemorySig.set({
      memoryUsedBytes: released
        ? 0
        : (rt.deviceAllocatedBytes ??
          rt.device_allocated_bytes ??
          rt.trackedModelBytes ??
          readyList.reduce((sum, item) => sum + item.allocatedBytes, 0)),
      memoryBudgetBytes:
        rt.memoryBudgetBytes ?? rt.memory_budget_bytes ?? hardware().recommendedWorkingSetBytes,
      released,
      restoring,
      totalActiveRequests,
    });
  } catch {
    // Daemon warming up or transient poll failure
  }
}

function positiveOrZero(v: number | undefined): number {
  return typeof v === "number" && Number.isFinite(v) && v > 0 ? v : 0;
}

function sampleMetrics(
  previous: ModelMetrics,
  patch: Partial<ModelMetrics>,
  record: boolean,
): ModelMetrics {
  const next = { ...previous, ...patch };
  let history = next.completedRequests < previous.lastCompletedCount ? [] : previous.history;
  if ((record || next.completedRequests > previous.lastCompletedCount) && next.liveDecodeTps > 0) {
    const index = (history[history.length - 1]?.index ?? 0) + 1;
    history = [...history, { index, tps: next.liveDecodeTps }].slice(-20);
  }
  const recent = history.slice(-10);
  const avgDecodeTps = recent.length
    ? recent.reduce((sum, point) => sum + point.tps, 0) / recent.length
    : next.liveDecodeTps;
  return { ...next, lastCompletedCount: next.completedRequests, history, avgDecodeTps };
}

function recordMetrics(id: string, patch: Partial<ModelMetrics>, record = false) {
  modelMetricsMapSig.update((all) => ({
    ...all,
    [id]: sampleMetrics(all[id] ?? EMPTY_METRICS, patch, record),
  }));
}

export function parsePrometheusByModel(
  text: string,
  registeredChatModelIds: string[],
): Record<string, Record<string, number>> {
  const out: Record<string, Record<string, number>> = Object.create(null);
  const fallback: Record<string, number> = {};
  for (const line of text.split("\n")) {
    const match = /^\s*(\w+)(?:\{(.*)\})?\s+(\S+)/.exec(line);
    if (!match) continue;
    const value = Number(match[3]);
    if (!Number.isFinite(value)) continue;
    const family = /(?:^|,)\s*family="(\w+)"/.exec(match[2] ?? "")?.[1];
    const metric = match[1].replace(/^tensa_/, "");
    const name =
      family && metric.startsWith(family + "_")
        ? metric.slice(family.length + 1)
        : metric.replace(/^(?:gemma\d*|qwen\d*|llama\d*|cohere_asr|mistral\d*)_/, "");
    const label = /(?:^|,)\s*model\s*=\s*"((?:\\.|[^"\\])*)"/.exec(match[2] ?? "");
    if (label) {
      const id = label[1].replace(/\\(["\\])/g, "$1");
      (out[id] ??= {})[name] = value;
    } else if (registeredChatModelIds.length === 1 && !match[2]) {
      fallback[name] = Math.max(fallback[name] ?? value, value);
    }
  }
  if (registeredChatModelIds.length === 1 && Object.keys(fallback).length) {
    const id = registeredChatModelIds[0];
    out[id] = { ...fallback, ...out[id] };
  }
  return out;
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
      if (snap.phase === "error") throw new Error("Engine failed to start " + snap.lastError);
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
      (err instanceof Error && err.name === "AbortError") || String(err).includes("ABORT_ERR");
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
