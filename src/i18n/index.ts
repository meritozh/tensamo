import { signal } from "nsh";

export type LocaleSetting = "system" | "zh-Hans" | "en";
export type ResolvedLocale = "zh-Hans" | "en";

const STRINGS = {
  en: {
    appName: "Tensamo",
    tagline: "Local Model Runner · Performance First",
    simulatedBadge: "Simulated",
    nativeBadge: "Native",
    tensaName: "Tensa",
    splashName: "Splash",
    tensaSub: "Rust Library Host · Metal 4 NAX",
    splashSub: "Bundled Runtime · DFlash2 + ANE",

    // Phases
    phaseStopped: "Stopped",
    phaseLoading: "Loading",
    phaseReady: "Ready",
    phaseGenerating: "Generating",
    phaseReleased: "Unloaded",
    phaseRestoring: "Restoring",
    phaseError: "Error",
    phaseStopping: "Stopping",

    subNotRunning: "Server not running",
    subStarting: "Starting engine…",
    subRunningFor: "Running for {d}",

    // Controls
    btnStart: "Start",
    btnStop: "Stop",
    btnCancel: "Cancel",
    btnRestart: "Restart",
    btnUnload: "Unload",
    btnLoad: "Load",
    btnApplyBest: "Apply Best",
    btnApplyRec: "Apply Recommended",
    btnMeasure: "Measure",
    btnAutoTune: "Auto-Tune",
    btnRunningBench: "Benchmarking…",
    btnTestPrompt: "Test Prompt",
    btnCopy: "Copy",
    btnCopied: "Copied",
    btnRefresh: "Refresh",
    btnClear: "Clear",
    btnBack: "Back",
    btnQuit: "Quit Tensamo",

    // Sections
    secHardware: "Hardware",
    secModel: "Model",
    secPerf: "Performance & Tuning",
    secMemory: "Memory",
    secSpeed: "Generation speed",
    secAgents: "Launch agent",
    secSettings: "Settings",
    secLogs: "Engine Logs",

    // Hardware
    hwSummary: "{chip} · {gpu} GPU · {ram} GB · {bw} GB/s",
    hwBudget: "GPU budget ~{budget}",
    thermalNominal: "Cool",
    thermalFair: "Warm",
    thermalSerious: "Hot",
    thermalCritical: "Thermal Throttle",

    // Model card
    localTag: "On this Mac",
    catalogTag: "Catalog",
    simOnlyTag: "Sim only",
    contextAuto: "Auto",
    contextLabel: "Context",
    fitsOk: "Fits comfortably ({need} / {budget})",
    fitsTight: "Tight fit ({need} / {budget})",
    fitsShorter: "Shortens context to fit ({need} / {budget})",
    fitsOver: "Exceeds GPU budget ({need} > {budget})",

    // Performance & Tuning
    goalSolo: "Solo Speed",
    goalBalanced: "Balanced",
    goalContext: "Max Context",
    goalThroughput: "Throughput",
    recWinner: "Recommended: {engine} ({chip})",
    recEst: "Est. {decode} tok/s · Prefill {prefill} tok/s · TTFT {ttft} ms",
    measuredTitle: "Measured on this Mac",
    noBenchYet: "Run Measure to benchmark live speed, or Auto-Tune to sweep launch settings.",
    benchProgress: "Testing {i}/{total}: {label}",
    benchWinnerTag: "Fastest",
    colConfig: "Config",
    colDecode: "Decode",
    colPrefill: "Prefill",
    colTtft: "TTFT",
    colMem: "Mem",

    // Memory card
    memOfBudget: "of {budget}",
    memUnloaded: "Weights unloaded from GPU",
    memIdleNote: "Unloads after {m} min idle",
    memIdleOff: "Stays loaded",
    diskCache: "Prefix cache on disk",
    memPressureWarn: "Memory pressure rising",
    memPressureCrit: "High memory pressure",

    // Speed card
    speedEmpty: "No requests yet — click Test Prompt or Measure to see live tok/s",
    speedLiveNow: "now · avg {avg}",
    speedAvg: "on average",
    speedFirstToken: "First token {s} s",
    speedPrefill: "Prefill {v} tok/s",
    speedDraftAcc: "Spec accept {pct}%",
    speedQueued: "{n} queued",

    // Agents
    agentNeedCtx: "{agent} works best with ≥ {need}K context",
    agentLaunched: "Opened {agent} in {term}",
    agentNeedServer: "Start the server first to launch {agent}",

    // Settings
    setRestartBanner: "Changes take effect after restarting the server",
    setEngineGroup: "Engine & Runtime",
    setSimMode: "Simulated engine mode (Dev)",
    setSimModeDesc: "Run built-in local HTTP simulator without downloading model weights",
    setEngineReady: "Ready",
    setEngineMissing: "Not built/bundled",
    setTuningGroup: "Engine Performance Knobs",
    setServerGroup: "Server & Access",
    setAccessLocal: "This Mac",
    setAccessNetwork: "Network",
    setPort: "Port",
    setPortBusy: "Port {port} is busy (suggested {free})",
    setApiKey: "Network API Key (Keychain)",
    setNewKey: "New Key",
    setIdleUnload: "Idle unload",
    setIdleNever: "Never",
    setGeneralGroup: "General",
    setLanguage: "Language",
    setTheme: "Appearance",
    setThemeSystem: "System",
    setThemeLight: "Light",
    setThemeDark: "Dark",
    setTerminal: "Agent terminal",
    setLaunchLogin: "Launch at login",
    setOffline: "Offline mode (no Hub requests)",
    setNoVision: "Text only (skip vision projector)",
    setMaxConc: "Max concurrent lanes",

    // Tensa knobs
    tensaProfile: "Runtime profile",
    tensaMtp: "Lightning MTP speculative decode",
    tensaMtpDepth: "MTP draft depth (K)",
    tensaDenseBits: "Dense layer precision",
    tensaPleRes: "Keep PLE table in GPU memory",

    // Splash knobs
    splashKvFmt: "KV cache format",
    splashStateFmt: "Recurrent state format",
    splashWeights: "Weight quantization policy",
    splashPleMem: "PLE n-gram table memory",
    splashPleCache: "PLE OS file cache",
    splashDisableAne: "Disable Neural Engine prefill",
    splashPersistCache: "Persistent SSD prefix cache",
    splashGpuShare: "GPU duty cycle (%)",

    // Notices
    noticeCopiedUrl: "Copied server URL",
    noticeCopiedKey: "Copied API key",
    noticeAppliedRec: "Applied hardware-recommended settings",
    noticeAppliedBest: "Applied fastest measured config ({decode} tok/s)",
    noticeKeyCreated: "Saved new API key in macOS Keychain",
    logsEmpty: "No engine output yet.",
  },
  "zh-Hans": {
    appName: "Tensamo",
    tagline: "本地模型运行器 · 极致性能优先",
    simulatedBadge: "模拟模式",
    nativeBadge: "原生引擎",
    tensaName: "Tensa",
    splashName: "Splash",
    tensaSub: "Rust 库直连 · Metal 4 NAX",
    splashSub: "应用内嵌运行时 · DFlash2 + ANE",

    // Phases
    phaseStopped: "已停止",
    phaseLoading: "加载中",
    phaseReady: "就绪",
    phaseGenerating: "生成中",
    phaseReleased: "已卸载",
    phaseRestoring: "恢复中",
    phaseError: "异常",
    phaseStopping: "停止中",

    subNotRunning: "服务未运行",
    subStarting: "正在启动引擎…",
    subRunningFor: "已运行 {d}",

    // Controls
    btnStart: "启动",
    btnStop: "停止",
    btnCancel: "取消",
    btnRestart: "重启",
    btnUnload: "卸载显存",
    btnLoad: "重新加载",
    btnApplyBest: "应用最优配置",
    btnApplyRec: "应用硬件推荐",
    btnMeasure: "实测性能",
    btnAutoTune: "自动调优",
    btnRunningBench: "测速中…",
    btnTestPrompt: "发送测试",
    btnCopy: "复制",
    btnCopied: "已复制",
    btnRefresh: "刷新",
    btnClear: "清空",
    btnBack: "返回",
    btnQuit: "退出 Tensamo",

    // Sections
    secHardware: "硬件环境",
    secModel: "模型",
    secPerf: "性能推荐与调优",
    secMemory: "统一内存",
    secSpeed: "生成速度",
    secAgents: "启动编码代理",
    secSettings: "设置",
    secLogs: "引擎日志",

    // Hardware
    hwSummary: "{chip} · {gpu} 核 GPU · {ram} GB · {bw} GB/s",
    hwBudget: "GPU 预算约 {budget}",
    thermalNominal: "温度正常",
    thermalFair: "轻度发热",
    thermalSerious: "机身较热",
    thermalCritical: "高温降频",

    // Model card
    localTag: "本机已有",
    catalogTag: "模型目录",
    simOnlyTag: "仅模拟",
    contextAuto: "自动",
    contextLabel: "上下文",
    fitsOk: "内存充裕 ({need} / {budget})",
    fitsTight: "内存偏紧 ({need} / {budget})",
    fitsShorter: "需缩短上下文以适配 ({need} / {budget})",
    fitsOver: "超出 GPU 预算 ({need} > {budget})",

    // Performance & Tuning
    goalSolo: "单流极速",
    goalBalanced: "均衡模式",
    goalContext: "超长上下文",
    goalThroughput: "高并发吞吐",
    recWinner: "本机推荐引擎：{engine}（{chip}）",
    recEst: "预估 {decode} tok/s · Prefill {prefill} tok/s · 首字 {ttft} ms",
    measuredTitle: "本机实测结果",
    noBenchYet: "点击「实测性能」测量当前配置，或「自动调优」遍历参数找出本机最快组合。",
    benchProgress: "正在实测 {i}/{total}：{label}",
    benchWinnerTag: "最快",
    colConfig: "配置",
    colDecode: "解码",
    colPrefill: "预填充",
    colTtft: "首字",
    colMem: "内存",

    // Memory card
    memOfBudget: "上限 {budget}",
    memUnloaded: "权重已从 GPU 内存释放",
    memIdleNote: "空闲 {m} 分钟自动卸载",
    memIdleOff: "常驻内存",
    diskCache: "磁盘前缀缓存",
    memPressureWarn: "内存压力偏高",
    memPressureCrit: "内存压力告急",

    // Speed card
    speedEmpty: "暂无请求 — 点击「发送测试」或「实测性能」查看实时 tok/s",
    speedLiveNow: "实时 · 均值 {avg}",
    speedAvg: "平均速度",
    speedFirstToken: "首字延迟 {s} s",
    speedPrefill: "预填充 {v} tok/s",
    speedDraftAcc: "投机接受率 {pct}%",
    speedQueued: "{n} 排队",

    // Agents
    agentNeedCtx: "{agent} 建议上下文 ≥ {need}K",
    agentLaunched: "已在 {term} 中启动 {agent}",
    agentNeedServer: "请先启动服务再运行 {agent}",

    // Settings
    setRestartBanner: "配置已更改，重启服务后生效",
    setEngineGroup: "引擎与运行时",
    setSimMode: "模拟引擎模式（开发期）",
    setSimModeDesc: "内置本地 HTTP 引擎模拟器，无需下载数十 GB 模型权重即可完整体验与测速",
    setEngineReady: "已就绪",
    setEngineMissing: "未编译/打包",
    setTuningGroup: "引擎性能参数",
    setServerGroup: "服务与访问",
    setAccessLocal: "仅本机",
    setAccessNetwork: "局域网",
    setPort: "端口",
    setPortBusy: "端口 {port} 已被占用（建议 {free}）",
    setApiKey: "局域网 API Key（钥匙串）",
    setNewKey: "重新生成",
    setIdleUnload: "空闲卸载",
    setIdleNever: "永不卸载",
    setGeneralGroup: "通用",
    setLanguage: "界面语言",
    setTheme: "外观主题",
    setThemeSystem: "跟随系统",
    setThemeLight: "浅色",
    setThemeDark: "深色",
    setTerminal: "代理终端",
    setLaunchLogin: "开机自启",
    setOffline: "离线启动（不访问 HF）",
    setNoVision: "纯文本（关闭视觉投影器省内存）",
    setMaxConc: "最大并发通道",

    // Tensa knobs
    tensaProfile: "运行配置档",
    tensaMtp: "Lightning MTP 投机解码",
    tensaMtpDepth: "MTP 预测深度 (K)",
    tensaDenseBits: "稠密层权重精度",
    tensaPleRes: "PLE 表常驻 GPU 内存",

    // Splash knobs
    splashKvFmt: "KV 缓存格式",
    splashStateFmt: "循环状态精度",
    splashWeights: "权重加载量化策略",
    splashPleMem: "PLE n-gram 表内存策略",
    splashPleCache: "PLE 系统文件缓存",
    splashDisableAne: "禁用神经引擎 (ANE) 预填充",
    splashPersistCache: "持久化 SSD 前缀缓存",
    splashGpuShare: "GPU 占空比 (%)",

    // Notices
    noticeCopiedUrl: "已复制服务地址",
    noticeCopiedKey: "已复制 API Key",
    noticeAppliedRec: "已应用本机硬件推荐参数",
    noticeAppliedBest: "已应用实测最快配置 ({decode} tok/s)",
    noticeKeyCreated: "新 API Key 已存入 macOS 钥匙串",
    logsEmpty: "暂无引擎日志输出。",
  },
} as const;

export type I18nKey = keyof typeof STRINGS.en;

const localeSettingSig = signal<LocaleSetting>("zh-Hans");

export function localeSetting(): LocaleSetting {
  return localeSettingSig();
}

export function setLocaleSetting(next: LocaleSetting) {
  localeSettingSig.set(next);
}

export function resolvedLocale(): ResolvedLocale {
  const s = localeSettingSig();
  if (s === "en" || s === "zh-Hans") return s;
  return "zh-Hans";
}

export function toggleLocale() {
  setLocaleSetting(resolvedLocale() === "zh-Hans" ? "en" : "zh-Hans");
}

export function t(key: I18nKey, vars?: Record<string, string | number>): string {
  const dict = STRINGS[resolvedLocale()];
  let out: string = dict[key] ?? STRINGS.en[key] ?? key;
  if (vars) {
    for (const [k, v] of Object.entries(vars)) {
      out = out.replaceAll(`{${k}}`, String(v));
    }
  }
  return out;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 GB";
  const gb = bytes / 1e9;
  if (gb >= 10) return `${gb.toFixed(1)} GB`;
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  return `${Math.round(bytes / 1e6)} MB`;
}

export function formatDuration(ms: number): string {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (resolvedLocale() === "zh-Hans") {
    if (h > 0) return `${h} 小时 ${m} 分`;
    if (m > 0) return `${m} 分 ${s} 秒`;
    return `${s} 秒`;
  }
  if (h > 0) return `${h} h ${m} min`;
  if (m > 0) return `${m} min ${s} s`;
  return `${s} s`;
}
