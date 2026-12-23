import { signal } from "nsh";

export type LocaleSetting = "system" | "zh-Hans" | "en";
export type ResolvedLocale = "zh-Hans" | "en";

const STRINGS = {
  en: {
    appName: "Tensamo",
    tagline: "Local Model Runner · Performance First",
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
    phaseReleased: "Standby",
    phaseRestoring: "Restoring",
    phaseError: "Error",
    phaseStopping: "Stopping",

    subNotRunning: "Server not running",
    subStarting: "Starting engine…",
    subRunningFor: "Running for {d}",

    // Controls
    btnStart: "Start",
    btnDownloadStart: "Download & Start",
    btnStop: "Stop",
    btnUseModel: "Use",
    trayShow: "Show Tensamo",
    trayHide: "Hide Tensamo",
    trayCheckUpdate: "Check for Updates…",
    trayUpdateReady: "Update Available (v{v})…",
    btnCancel: "Cancel",
    btnRestart: "Restart",
    btnUnload: "Unload",
    btnLoad: "Load Weights",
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
    secMagpie: "Magpie Gateway",
    secPerf: "Performance & Tuning",
    secMemory: "Memory",
    secSpeed: "Generation speed",
    secSettings: "Settings",
    secLogs: "Engine Logs",

    // Magpie
    magpieConnected: "Synced",
    magpieStandby: "Magpie Running",
    magpiePluginReady: "Plugin Ready",
    magpiePluginMissing: "Plugin Not Installed",
    magpieOffline: "Magpie Stopped",
    magpieMissing: "Not Installed",
    magpieSync: "Retry Sync",
    magpieInstallPlugin: "Install Magpie Plugin",
    magpieInstallingPlugin: "Installing…",
    magpieReinstallPlugin: "Reinstall Plugin",
    magpieUninstallPlugin: "Uninstall",
    magpiePluginStatus: "Magpie plugin",
    magpieSubNeedPlugin: "One-click install the built-in Tensamo plugin to expose local models in Magpie",
    magpieSubRunning: "Plugin connected via {url} · dynamic runtime.json routing",
    magpieSubStopped: "Magpie running ({url}) · start Tensamo engine to sync",
    magpieSubNotRunning: "Start Magpie so agents can reach tensamo/*",
    magpieSubMissing: "Install Magpie.app to expose a unified API gateway",

    // Hardware
    hwSummary: "{chip} · {gpu} GPU · {ram} GB · {bw} GB/s",
    hwBudget: "GPU budget ~{budget}",
    thermalNominal: "Cool",
    thermalFair: "Warm",
    thermalSerious: "Hot",
    thermalCritical: "Thermal Throttle",

    // Model card
    localTag: "On this Mac",
    customTag: "Custom",
    catalogTag: "Recommended",
    customModelPlaceholder: "Select model or enter owner/repo, HF / ModelScope URL",
    customUseOption: "Use custom model · HF / ModelScope",
    modelSearchEmpty: "No matching models — enter owner/repo or HF / ModelScope URL",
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
    memUnloaded: "Standby · auto-loads on request",
    memAutoLoading: "Auto-loading weights…",
    memUnloadsIn: "Unloads in {d}",
    memIdleNote: "TTL {d}",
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

    // Settings
    setRestartBanner: "Changes take effect after restarting the server",
    setEngineGroup: "Engine & Runtime",
    setEngineReady: "Ready",
    setEngineMissing: "Not built/bundled",
    setTuningGroup: "Engine Performance Knobs",
    setMagpieGroup: "Magpie Gateway & Lifecycle",
    setMagpieAutoSync: "Auto-connect to Magpie",
    setMagpieAutoSyncDesc: "Publish live loopback endpoint via runtime.json to the Magpie plugin on start and clear on stop",
    setLazyLoad: "Auto-load on first request",
    setLazyLoadDesc: "Start at 0 GB GPU memory in standby and load weights automatically when a request arrives",
    setAutoUnload: "Auto-unload after idle TTL",
    setAutoUnloadDesc: "Automatically free GPU memory back to 0 GB once idle longer than TTL",
    setIdleUnload: "Idle TTL preset",
    setTtlCustom: "Custom TTL (sec)",
    setTtlCustomTag: "Custom",
    setIdleNever: "Never",
    setGeneralGroup: "General",
    setUpdateGroup: "Software Updates",
    setCurrentVersion: "Version v{v}",
    btnCheckUpdate: "Check for Updates",
    btnCheckingUpdate: "Checking…",
    btnUpdateRestart: "Update & Restart",
    btnInstallOnQuit: "Install on Quit",
    btnOpenDownload: "Open Download",
    updateAvailable: "v{v} available",
    updateDownloading: "Downloading update… {pct}%",
    updateQueuedOnQuit: "Ready — installs when Tensamo quits",
    setDownloadGroup: "Model Download & Mirror",
    setDownloadSource: "Download source",
    sourceModelScope: "ModelScope",
    sourceHuggingFace: "Hugging Face",
    sourceCustom: "Custom Mirror",
    sourceModelScopeDesc: "Accelerate downloads via modelscope.cn using the built-in local HF adapter (works for both Splash & Tensa)",
    sourceHuggingFaceDesc: "Download model checkpoints directly from official huggingface.co",
    sourceCustomDesc: "Use a custom Hugging Face-compatible mirror endpoint (e.g. https://hf-mirror.com)",
    setCustomMirrorUrl: "Mirror endpoint URL",
    setLanguage: "Language",
    setTheme: "Appearance",
    setThemeSystem: "System",
    setThemeLight: "Light",
    setThemeDark: "Dark",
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
    noticeCopiedSlug: "Copied {slug}",
    noticeMagpieSynced: "Synced {slug} to Magpie",
    noticePluginInstalled: "Installed and connected Tensamo plugin in Magpie",
    noticePluginUninstalled: "Removed Tensamo plugin from Magpie",
    noticeAppliedRec: "Applied hardware-recommended settings",
    noticeAppliedBest: "Applied fastest measured config ({decode} tok/s)",
    noticeAutoTuneRestored: "Auto-Tune failed ({error}); restarted engine with previous config",
    noticeInvalidModelId: "Enter a valid owner/repo name or Hugging Face / ModelScope URL",
    noticeUseCustomModel: "Added {id} (source: {source})",
    noticeUpToDate: "Tensamo is up to date",
    noticeUpdateFound: "Update v{v} is available",
    noticeUpdateCheckFailed: "Update check failed: {error}",
    noticeUpdateDownloadFailed: "Update download failed: {error}",
    noticeUpdateInstallOnQuit: "Update downloaded — will install when Tensamo quits",
    logsEmpty: "No engine output yet.",
  },
  "zh-Hans": {
    appName: "Tensamo",
    tagline: "本地模型运行器 · 极致性能优先",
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
    phaseReleased: "待命",
    phaseRestoring: "恢复中",
    phaseError: "异常",
    phaseStopping: "停止中",

    subNotRunning: "服务未运行",
    subStarting: "正在启动引擎…",
    subRunningFor: "已运行 {d}",

    // Controls
    btnStart: "启动",
    btnDownloadStart: "下载并启动",
    btnStop: "停止",
    btnUseModel: "启用",
    trayShow: "显示 Tensamo",
    trayHide: "隐藏 Tensamo",
    trayCheckUpdate: "检查更新…",
    trayUpdateReady: "发现新版本 (v{v})…",
    btnCancel: "取消",
    btnRestart: "重启",
    btnUnload: "卸载显存",
    btnLoad: "加载权重",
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
    secMagpie: "Magpie 统一网关",
    secPerf: "性能推荐与调优",
    secMemory: "统一内存",
    secSpeed: "生成速度",
    secSettings: "设置",
    secLogs: "引擎日志",

    // Magpie
    magpieConnected: "已接入",
    magpieStandby: "Magpie 运行中",
    magpiePluginReady: "插件已就绪",
    magpiePluginMissing: "未安装插件",
    magpieOffline: "Magpie 未运行",
    magpieMissing: "未安装",
    magpieSync: "重试同步",
    magpieInstallPlugin: "一键安装 Magpie 插件",
    magpieInstallingPlugin: "正在安装…",
    magpieReinstallPlugin: "更新插件",
    magpieUninstallPlugin: "卸载插件",
    magpiePluginStatus: "Magpie 插件",
    magpieSubNeedPlugin: "一键安装内置 Tensamo 插件到 Magpie，无需手动配置端口与密钥",
    magpieSubRunning: "已通过插件接入 {url} · runtime.json 动态路由",
    magpieSubStopped: "Magpie 运行中 ({url}) · 启动本地引擎后自动接入",
    magpieSubNotRunning: "请启动 Magpie，让所有代理通过统一网关调用 tensamo/*",
    magpieSubMissing: "未检测到 /Applications/magpie.app",

    // Hardware
    hwSummary: "{chip} · {gpu} 核 GPU · {ram} GB · {bw} GB/s",
    hwBudget: "GPU 预算约 {budget}",
    thermalNominal: "温度正常",
    thermalFair: "轻度发热",
    thermalSerious: "机身较热",
    thermalCritical: "高温降频",

    // Model card
    localTag: "本机已有",
    customTag: "自定义",
    catalogTag: "内置推荐",
    customModelPlaceholder: "选择模型或输入 owner/repo、HF / ModelScope 链接",
    customUseOption: "使用自定义模型 · 支持 HF / ModelScope",
    modelSearchEmpty: "未找到匹配模型，可输入 owner/repo 或 HF / ModelScope 链接",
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
    memUnloaded: "待命 · 收到请求时自动加载",
    memAutoLoading: "正在按需自动加载权重…",
    memUnloadsIn: "{d} 后自动卸载",
    memIdleNote: "空闲 TTL {d}",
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

    // Settings
    setRestartBanner: "配置已更改，重启引擎后生效",
    setEngineGroup: "引擎与运行时",
    setEngineReady: "已就绪",
    setEngineMissing: "未编译/打包",
    setTuningGroup: "引擎性能参数",
    setMagpieGroup: "Magpie 网关与生命周期",
    setMagpieAutoSync: "自动接入 Magpie",
    setMagpieAutoSyncDesc: "启动时写入 runtime.json 动态通知 Magpie 插件，停止时自动清除；Tensamo 自身不对外暴露端口",
    setLazyLoad: "按需自动加载（Auto-Load）",
    setLazyLoadDesc: "启动时保持 0 GB 显存待命，收到首个推理请求时自动加载模型权重",
    setAutoUnload: "空闲自动卸载（Auto-Unload）",
    setAutoUnloadDesc: "无请求超过设定 TTL 后自动释放 GPU 显存归零，下次请求再自动加载",
    setIdleUnload: "TTL 预设",
    setTtlCustom: "自定义 TTL（秒）",
    setTtlCustomTag: "自定义",
    setIdleNever: "永不卸载",
    setGeneralGroup: "通用",
    setUpdateGroup: "软件更新",
    setCurrentVersion: "当前版本 v{v}",
    btnCheckUpdate: "检查更新",
    btnCheckingUpdate: "检查中…",
    btnUpdateRestart: "更新并重启",
    btnInstallOnQuit: "退出时安装",
    btnOpenDownload: "打开下载页",
    updateAvailable: "发现新版本 v{v}",
    updateDownloading: "正在下载更新… {pct}%",
    updateQueuedOnQuit: "更新已就绪，退出 Tensamo 时自动安装",
    setDownloadGroup: "模型下载源与镜像",
    setDownloadSource: "下载源",
    sourceModelScope: "ModelScope 魔搭",
    sourceHuggingFace: "Hugging Face",
    sourceCustom: "自定义镜像",
    sourceModelScopeDesc: "通过 modelscope.cn 镜像加速下载（内置本地 HF 适配层，Splash 与 Tensa 均可直接使用）",
    sourceHuggingFaceDesc: "直接从官方 huggingface.co 下载模型权重",
    sourceCustomDesc: "使用自定义 Hugging Face 镜像地址（如 https://hf-mirror.com）",
    setCustomMirrorUrl: "镜像地址 URL",
    setLanguage: "界面语言",
    setTheme: "外观主题",
    setThemeSystem: "跟随系统",
    setThemeLight: "浅色",
    setThemeDark: "深色",
    setLaunchLogin: "开机自启",
    setOffline: "离线启动（不访问远程源）",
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
    noticeCopiedSlug: "已复制 {slug}",
    noticeMagpieSynced: "已同步 {slug} 到 Magpie",
    noticePluginInstalled: "已一键安装并接入 Magpie 插件",
    noticePluginUninstalled: "已从 Magpie 卸载 Tensamo 插件",
    noticeAppliedRec: "已应用本机硬件推荐参数",
    noticeAppliedBest: "已应用实测最快配置 ({decode} tok/s)",
    noticeAutoTuneRestored: "自动调优失败（{error}），已自动重启原配置",
    noticeInvalidModelId: "请输入有效的 owner/repo 名称，或 Hugging Face / ModelScope 链接",
    noticeUseCustomModel: "已添加 {id}（下载源：{source}）",
    noticeUpToDate: "Tensamo 已是最新版本",
    noticeUpdateFound: "发现新版本 v{v}",
    noticeUpdateCheckFailed: "检查更新失败：{error}",
    noticeUpdateDownloadFailed: "下载更新失败：{error}",
    noticeUpdateInstallOnQuit: "更新已下载，退出 Tensamo 时将自动安装",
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

export function formatTtl(seconds: number): string {
  const s = Math.max(0, Math.floor(seconds));
  const zh = resolvedLocale() === "zh-Hans";
  if (s >= 3600 && s % 3600 === 0) {
    return zh ? `${s / 3600} 小时` : `${s / 3600} h`;
  }
  if (s >= 60 && s % 60 === 0) {
    return zh ? `${s / 60} 分钟` : `${s / 60} min`;
  }
  if (s >= 60) {
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return zh ? `${m} 分 ${rem} 秒` : `${m}m ${rem}s`;
  }
  return zh ? `${s} 秒` : `${s}s`;
}
