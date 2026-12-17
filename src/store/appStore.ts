import { Clipboard, Storage, computed, setColorScheme, signal } from "nsh";
import { Application } from "nsh/desktop";
import {
  Agents,
  Engines,
  Hardware,
  Keychain,
  Models,
  type EngineAvailability,
  type HardwareProfile,
  type LiveHardwareStatus,
  type SupervisorSnapshot,
  type TerminalApp,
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
export type AccessMode = "local" | "network";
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

const EMPTY_METRICS: LiveMetrics = {
  memoryUsedBytes: 0,
  memoryBudgetBytes: 0,
  diskUsedBytes: 0,
  diskLimitBytes: 0,
  released: false,
  restoring: false,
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
  lanIp: null,
});
const availabilitySig = signal<EngineAvailability>(DEFAULT_AVAIL);
const modelsSig = signal<ModelDescriptor[]>(CURATED_MODELS);
const terminalsSig = signal<TerminalApp[]>([]);

// User settings
const engineSig = signal<EngineId>("splash");
const simulatedSig = signal<boolean>(true);
const selectedModelIdSig = signal<string>(CURATED_MODELS[0].id);
const goalSig = signal<WorkloadGoal>("solo");
const tuningSig = signal<TuningConfig>(
  defaultTuningForHardware(DEFAULT_HW, "splash", CURATED_MODELS[0], "solo"),
);
const accessSig = signal<AccessMode>("local");
const portSig = signal<number>(8000);
const idleMinutesSig = signal<number>(10);
const offlineSig = signal<boolean>(true);
const themeSig = signal<ThemeSetting>("system");
const terminalIdSig = signal<string>("com.apple.Terminal");
const launchAtLoginSig = signal<boolean>(false);
const apiKeyMaskSig = signal<string>("");
const settingsDirtySig = signal<boolean>(false);

// Runtime & telemetry
const supervisorSig = signal<SupervisorSnapshot>({
  phase: "stopped",
  engine: "splash",
  modelId: "",
  simulated: true,
  host: "127.0.0.1",
  port: 8000,
  pid: 0,
  loadStage: "",
  loadProgress: 0,
  startedAtMs: 0,
  lastError: "",
  logCount: 0,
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
let cachedApiKey: string | null = null;
let lastCompletedCount = 0;

// --- Exported read accessors ---
export const currentScreen = () => screenSig();
export const setScreen = (s: ScreenId) => {
  screenSig.set(s);
  if (s === "logs") refreshLogs();
};

export const hardware = () => hardwareSig();
export const liveHardware = () => liveHwSig();
export const engineAvailability = () => availabilitySig();
export const models = () => modelsSig();
export const terminals = () => terminalsSig();

export const activeEngine = () => engineSig();
export const simulatedMode = () => simulatedSig();
export const selectedModelId = () => selectedModelIdSig();
export const workloadGoal = () => goalSig();
export const activeTuning = () => tuningSig();
export const accessMode = () => accessSig();
export const serverPort = () => portSig();
export const idleUnloadMinutes = () => idleMinutesSig();
export const offlineMode = () => offlineSig();
export const themeSetting = () => themeSig();
export const preferredTerminalId = () => terminalIdSig();
export const launchAtLogin = () => launchAtLoginSig();
export const apiKeyMask = () => apiKeyMaskSig();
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

export const serverAddress = computed<string>(() => {
  const sup = supervisorSig();
  const port = isServerRunning() ? sup.port : portSig();
  if (accessSig() === "network") {
    const ip = liveHwSig().lanIp;
    if (ip) return `${ip}:${port}`;
  }
  return `127.0.0.1:${port}`;
});

export const serverBaseUrl = computed<string>(() => {
  const sup = supervisorSig();
  const port = isServerRunning() ? sup.port : portSig();
  return `http://127.0.0.1:${port}`;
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

// --- Initialization & persistence ---
export function initStore() {
  if (initialized) return;
  initialized = true;

  refreshHardwareAndModels();
  void loadPersistedState();
  void syncKeychainMask();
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
    const hw = Hardware.probe();
    hardwareSig.set(hw);
  } catch {}
  try {
    liveHwSig.set(Hardware.liveStatus());
  } catch {}
  try {
    availabilitySig.set(Engines.availability());
  } catch {}
  try {
    const local = Models.scanLocal();
    const merged = mergeLocalAndCatalog(local);
    modelsSig.set(merged);
    // Keep current selection if still valid; else default to first model
    if (!merged.some((m) => m.id === selectedModelIdSig())) {
      const preferred =
        merged.find((m) => m.id.includes("Qwen4")) ?? merged[0];
      if (preferred) selectedModelIdSig.set(preferred.id);
    }
  } catch {}
  try {
    terminalsSig.set(Agents.listTerminals());
  } catch {}
  try {
    supervisorSig.set(Engines.status());
  } catch {}
}

async function loadPersistedState() {
  try {
    const raw = await Storage.getItem(STORAGE_KEY);
    if (raw) {
      const saved = JSON.parse(raw) as Partial<{
        engine: EngineId;
        simulated: boolean;
        modelId: string;
        goal: WorkloadGoal;
        tuning: TuningConfig;
        access: AccessMode;
        port: number;
        idleMinutes: number;
        offline: boolean;
        theme: ThemeSetting;
        locale: LocaleSetting;
        terminalId: string;
      }>;
      if (saved.engine === "tensa" || saved.engine === "splash") engineSig.set(saved.engine);
      if (typeof saved.simulated === "boolean") simulatedSig.set(saved.simulated);
      if (saved.modelId && modelsSig().some((m) => m.id === saved.modelId)) {
        selectedModelIdSig.set(saved.modelId);
      }
      if (saved.goal) goalSig.set(saved.goal);
      if (saved.tuning) tuningSig.set({ ...tuningSig(), ...saved.tuning });
      if (saved.access === "local" || saved.access === "network") accessSig.set(saved.access);
      if (typeof saved.port === "number" && saved.port >= 1024) portSig.set(saved.port);
      if (typeof saved.idleMinutes === "number") idleMinutesSig.set(saved.idleMinutes);
      if (typeof saved.offline === "boolean") offlineSig.set(saved.offline);
      if (saved.theme) {
        themeSig.set(saved.theme);
        setColorScheme(saved.theme);
      }
      if (saved.locale) setLocaleSetting(saved.locale);
      if (saved.terminalId) terminalIdSig.set(saved.terminalId);
    }
  } catch {}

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
    modelId: selectedModelIdSig(),
    goal: goalSig(),
    tuning: tuningSig(),
    access: accessSig(),
    port: portSig(),
    idleMinutes: idleMinutesSig(),
    offline: offlineSig(),
    theme: themeSig(),
    locale: localeSetting(),
    terminalId: terminalIdSig(),
  };
  void Storage.setItem(STORAGE_KEY, JSON.stringify(payload)).catch(() => {});
}

function persistBenchmarks(results: BenchmarkMeasurement[]) {
  void Storage.setItem(BENCH_KEY, JSON.stringify(results.slice(0, 30))).catch(() => {});
}

async function syncKeychainMask() {
  try {
    const key = Keychain.getApiKey();
    cachedApiKey = key;
    apiKeyMaskSig.set(key ? maskKey(key) : "");
  } catch {
    cachedApiKey = null;
    apiKeyMaskSig.set("");
  }
}

function maskKey(k: string): string {
  if (k.length <= 8) return "sk-••••";
  return `${k.slice(0, 3)}••••${k.slice(-4)}`;
}

// --- Settings mutators ---
export function selectEngine(next: EngineId) {
  if (engineSig() === next) return;
  const wasRunning = isServerRunning();
  if (wasRunning) {
    stopServer(false);
  }
  engineSig.set(next);
  // Adjust default port when switching between Tensa (8420) and Splash (8000) if at default
  if (next === "tensa" && portSig() === 8000) portSig.set(8420);
  if (next === "splash" && portSig() === 8420) portSig.set(8000);
  // Recalculate optimal defaults for this engine on this Mac
  tuningSig.set(defaultTuningForHardware(hardwareSig(), next, selectedModel(), goalSig()));
  settingsDirtySig.set(false);
  persistSettings();
}

export function setSimulatedMode(enabled: boolean) {
  simulatedSig.set(enabled);
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function selectModel(modelId: string) {
  selectedModelIdSig.set(modelId);
  const m = selectedModel();
  // Auto-align engine recommendation when a model only supports one engine natively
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
    if (rec.winner === "tensa" && portSig() === 8000) portSig.set(8420);
    if (rec.winner === "splash" && portSig() === 8420) portSig.set(8000);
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

export function setAccessMode(mode: AccessMode) {
  accessSig.set(mode);
  if (mode === "network" && !cachedApiKey) {
    rotateApiKey();
  }
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function setServerPort(port: number) {
  if (!Number.isFinite(port) || port < 1024 || port > 65535) return;
  portSig.set(Math.floor(port));
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function setIdleUnloadMinutes(min: number) {
  idleMinutesSig.set(min);
  if (isServerRunning()) settingsDirtySig.set(true);
  persistSettings();
}

export function setOfflineMode(val: boolean) {
  offlineSig.set(val);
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

export function setPreferredTerminal(id: string) {
  terminalIdSig.set(id);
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

export function rotateApiKey() {
  try {
    const key = Keychain.generateApiKey();
    cachedApiKey = key;
    apiKeyMaskSig.set(maskKey(key));
    showNotice(t("noticeKeyCreated"));
  } catch (e) {
    showNotice(String(e));
  }
}

export function copyApiKey() {
  if (!cachedApiKey) return;
  void Clipboard.writeText(cachedApiKey).then(() => showNotice(t("noticeCopiedKey")));
}

export function copyServerUrl() {
  const url = `http://${serverAddress()}/v1`;
  void Clipboard.writeText(url).then(() => showNotice(t("noticeCopiedUrl")));
}

// --- Engine lifecycle ---
export function startServer(overrideTuning?: TuningConfig): boolean {
  const model = selectedModel();
  const tuning = overrideTuning ?? tuningSig();
  const eng = engineSig();
  const sim = simulatedSig();
  const host = accessSig() === "network" ? "0.0.0.0" : "127.0.0.1";
  const apiKey = accessSig() === "network" ? cachedApiKey : null;

  try {
    const snap = Engines.start({
      engine: eng,
      simulated: sim,
      modelId: model.id,
      modelPath: model.localPath ?? null,
      host,
      port: portSig(),
      maxContext: tuning.maxContext,
      idleReleaseS: idleMinutesSig() * 60,
      noVision: tuning.noVision,
      offline: offlineSig(),
      apiKey,
      allowedHosts: [],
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
    metricsSig.set({
      ...EMPTY_METRICS,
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
    metricsSig.update((m) => ({ ...m, released: true, memoryUsedBytes: 0 }));
    return;
  }
  const url =
    sup.engine === "tensa"
      ? `${serverBaseUrl()}/v1/runtime/models/unload`
      : `${serverBaseUrl()}/v1/memory/release`;
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (accessSig() === "network" && cachedApiKey) {
    headers.Authorization = `Bearer ${cachedApiKey}`;
  }
  try {
    await fetch(url, {
      method: "POST",
      headers,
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
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (accessSig() === "network" && cachedApiKey) {
    headers.Authorization = `Bearer ${cachedApiKey}`;
  }
  try {
    if (sup.engine === "tensa") {
      await fetch(`${serverBaseUrl()}/v1/runtime/models/load`, {
        method: "POST",
        headers,
        body: JSON.stringify({ model_id: sup.modelId }),
      });
    } else {
      await fetch(`${serverBaseUrl()}/v1/completions`, {
        method: "POST",
        headers,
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
    await waitUntilReady(5000);
  }
  const headers: Record<string, string> = { "Content-Type": "application/json" };
  if (accessSig() === "network" && cachedApiKey) {
    headers.Authorization = `Bearer ${cachedApiKey}`;
  }
  try {
    const res = await fetch(`${serverBaseUrl()}/v1/chat/completions`, {
      method: "POST",
      headers,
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
      if (!ok) throw new Error("Failed to start server");
    }
    await waitUntilReady(8000);

    const key = accessSig() === "network" ? cachedApiKey : null;
    const res = await runHttpBenchmark(
      serverBaseUrl(),
      key,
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
      const next = [measurement, ...b.results.filter((x) => x.label !== measurement.label || x.modelId !== model.id)].slice(0, 24);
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
  const key = accessSig() === "network" ? cachedApiKey : null;

  try {
    for (let i = 0; i < candidates.length; i++) {
      const cand = candidates[i];
      benchSig.update((b) => ({
        ...b,
        step: i + 1,
        currentLabel: cand.label,
      }));

      stopServer(false);
      await delay(140);
      const ok = startServer(cand.tuning);
      if (!ok) continue;
      await waitUntilReady(8000);

      const res = await runHttpBenchmark(
        serverBaseUrl(),
        key,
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

    // Restart with the winning configuration automatically!
    if (measured[0]) {
      tuningSig.set({ ...measured[0].tuning });
      persistSettings();
      stopServer(false);
      await delay(120);
      startServer(measured[0].tuning);
      showNotice(t("noticeAppliedBest", { decode: measured[0].decodeTps.toFixed(1) }));
    }
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    benchSig.update((b) => ({ ...b, running: false, error: msg }));
    showNotice(msg);
  }
}

export async function launchCodingAgent(agent: "claude" | "codex" | "opencode" | "pi") {
  if (!isServerRunning()) {
    const ok = startServer();
    if (!ok) {
      showNotice(t("agentNeedServer", { agent }));
      return;
    }
    await waitUntilReady(6000);
  }
  const ctx = recommendation().active.memory.effectiveContext;
  try {
    const term = Agents.launch({
      agent,
      baseUrl: serverBaseUrl(),
      modelId: selectedModel().id,
      contextTokens: ctx,
      useKeychainKey: accessSig() === "network",
      terminalId: terminalIdSig(),
    });
    showNotice(t("agentLaunched", { agent, term }));
  } catch (e) {
    showNotice(String(e));
  }
}

// --- Background 1s poller ---
async function pollTick() {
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
  if (screenSig() === "logs") {
    refreshLogs();
  }
  if (sup.phase !== "ready") return;

  const base = `http://127.0.0.1:${sup.port}`;
  const headers: Record<string, string> = {};
  if (accessSig() === "network" && cachedApiKey) {
    headers.Authorization = `Bearer ${cachedApiKey}`;
  }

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
          })
        : {};
      const prom = mRes.ok ? parsePrometheus(await mRes.text()) : {};
      const completed = prom.qwen4_requests_total ?? 0;
      const liveDecode = prom.qwen4_decode_tok_per_sec ?? 0;
      const prefill = prom.qwen4_prefill_tok_per_sec ?? 0;
      const ttftSum = prom.qwen4_ttft_seconds_total ?? 0;
      const ttftMs = completed > 0 ? (ttftSum / completed) * 1000 : 0;

      updateMetricsSample({
        memoryUsedBytes: rt.device_allocated_bytes ?? prom.qwen4_gpu_memory_bytes ?? 0,
        memoryBudgetBytes:
          rt.memory_budget_bytes ??
          prom.qwen4_gpu_budget_bytes ??
          hardwareSig().recommendedWorkingSetBytes,
        diskUsedBytes: 0,
        diskLimitBytes: 0,
        released: (rt.loaded_models ?? 1) === 0,
        restoring: false,
        activeRequests: prom.qwen4_in_flight_requests ?? 0,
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
            weights?: { released?: boolean; restoring?: boolean };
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

      updateMetricsSample({
        memoryUsedBytes:
          prom.splash_memory_current_bytes ?? st.memory_actual?.current_bytes ?? 0,
        memoryBudgetBytes:
          prom.splash_memory_limit_bytes ??
          st.memory_plan?.budget?.hard_budget_bytes ??
          hardwareSig().recommendedWorkingSetBytes,
        diskUsedBytes: prom.splash_disk_used_bytes ?? st.disk?.used_bytes ?? 0,
        diskLimitBytes: prom.splash_disk_limit_bytes ?? st.disk?.limit_bytes ?? 0,
        released: Boolean(st.weights?.released),
        restoring: Boolean(st.weights?.restoring),
        activeRequests:
          (prom.splash_scheduler_decoding ?? 0) + (prom.splash_scheduler_prefilling ?? 0),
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
    // Server still warming up or transient poll failure
  }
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
