import { Scroll, Text, View, colorScheme } from "nsh";
import { Application } from "nsh/desktop";
import { Button as BaseButton, Progress } from "nsh/base";
import {
  Badge,
  Button,
  Card,
  Icon,
  IconButton,
  SegmentedBar,
  SegmentedControl,
  Select,
  SpeedChart,
  type BadgeTone,
  type SelectOption,
} from "../ui";
import {
  activeEngine,
  activeTuning,
  applyBestMeasuredConfig,
  applyRecommendedConfig,
  benchmarkState,
  copyServerUrl,
  currentModelBenchmarks,
  cycleTheme,
  derivedPhase,
  hardware,
  idleUnloadMinutes,
  isServerRunning,
  launchCodingAgent,
  liveHardware,
  liveMetrics,
  loadWeights,
  models,
  noticeText,
  nowTick,
  recommendation,
  runAutoTuneSweep,
  runMeasureBenchmark,
  selectEngine,
  selectModel,
  selectedModel,
  sendTestPrompt,
  serverAddress,
  setScreen,
  setWorkloadGoal,
  simulatedMode,
  startServer,
  stopServer,
  supervisor,
  unloadWeights,
  workloadGoal,
  accessMode,
} from "../store/appStore";
import type { EngineId } from "../engines/catalog";
import type { WorkloadGoal } from "../engines/advisor";
import { formatBytes, formatDuration, resolvedLocale, t, toggleLocale } from "../i18n";

export function MainPanel() {
  const hw = () => hardware();
  const lhw = () => liveHardware();
  const phase = () => derivedPhase();
  const sup = () => supervisor();
  const m = () => liveMetrics();
  const rec = () => recommendation();
  const bench = () => benchmarkState();
  const measured = () => currentModelBenchmarks();

  const phaseMeta = (): { label: string; tone: BadgeTone } => {
    switch (phase()) {
      case "ready":
        return { label: t("phaseReady"), tone: "success" };
      case "generating":
        return { label: t("phaseGenerating"), tone: "info" };
      case "loading":
        return { label: t("phaseLoading"), tone: "warning" };
      case "restoring":
        return { label: t("phaseRestoring"), tone: "warning" };
      case "released":
        return { label: t("phaseReleased"), tone: "neutral" };
      case "stopping":
        return { label: t("phaseStopping"), tone: "neutral" };
      case "error":
        return { label: t("phaseError"), tone: "danger" };
      default:
        return { label: t("phaseStopped"), tone: "neutral" };
    }
  };

  const subtitle = () => {
    const p = phase();
    if (p === "stopped" || p === "error") return t("subNotRunning");
    if (p === "loading") return sup().loadStage || t("subStarting");
    const elapsed = Math.max(0, nowTick() - sup().startedAtMs);
    return t("subRunningFor", { d: formatDuration(elapsed) });
  };

  const engineOptions = (): SelectOption[] => [
    { value: "splash", label: `${t("splashName")} · ${t("splashSub")}` },
    { value: "tensa", label: `${t("tensaName")} · ${t("tensaSub")}` },
  ];

  const modelOptions = (): SelectOption[] =>
    models().map((md) => ({
      value: md.id,
      label: `${md.name} · ${md.variant}`,
      group: md.isLocal ? t("localTag") : t("catalogTag"),
    }));

  const contextChipText = () => {
    const ctx = activeTuning().maxContext;
    if (ctx <= 0) return `↔ ${t("contextAuto")}`;
    return `↔ ${Math.round(ctx / 1024)}K`;
  };

  const thermalMeta = (): { label: string; tone: BadgeTone } => {
    switch (lhw().thermalState) {
      case "fair":
        return { label: t("thermalFair"), tone: "info" };
      case "serious":
        return { label: t("thermalSerious"), tone: "warning" };
      case "critical":
        return { label: t("thermalCritical"), tone: "danger" };
      default:
        return { label: t("thermalNominal"), tone: "success" };
    }
  };

  const memFitNote = () => {
    const mem = rec().active.memory;
    const vars = {
      need: formatBytes(mem.totalBytes),
      budget: formatBytes(mem.budgetBytes),
    };
    if (mem.status === "overflow") return { text: t("fitsOver", vars), tone: "danger" as const };
    if (mem.status === "shorter") return { text: t("fitsShorter", vars), tone: "warning" as const };
    if (mem.status === "tight") return { text: t("fitsTight", vars), tone: "warning" as const };
    return { text: t("fitsOk", vars), tone: "success" as const };
  };

  const liveMemRatio = () => {
    const budget = m().memoryBudgetBytes || hw().recommendedWorkingSetBytes || 1;
    return Math.min(1, m().memoryUsedBytes / budget);
  };

  const liveMemTone = () => {
    const p = lhw().memoryPressure;
    if (p === "critical" || liveMemRatio() >= 0.9) return "danger" as const;
    if (p === "warning" || liveMemRatio() >= 0.8) return "warning" as const;
    return "normal" as const;
  };

  const goalOptions = (): { value: WorkloadGoal; label: string }[] => [
    { value: "solo", label: t("goalSolo") },
    { value: "balanced", label: t("goalBalanced") },
    { value: "context", label: t("goalContext") },
    { value: "throughput", label: t("goalThroughput") },
  ];

  const mainAction = () => {
    const p = phase();
    if (p === "loading") {
      return { label: t("btnCancel"), variant: "outline" as const, onPress: () => stopServer(true) };
    }
    if (p === "ready" || p === "generating" || p === "released" || p === "restoring") {
      return { label: t("btnStop"), variant: "outline" as const, onPress: () => stopServer(false) };
    }
    if (p === "stopping") {
      return { label: t("phaseStopping"), variant: "secondary" as const, onPress: () => {} };
    }
    return { label: t("btnStart"), variant: "primary" as const, onPress: () => startServer() };
  };

  return (
    <View class="flex-1 bg-background">
      {/* Header (Syntha-style compact top bar) */}
      <View class="flex-row items-center justify-between gap-2 px-3 pt-2.5 pb-2 border-b border-border bg-card">
        <View class="flex-row items-center gap-2 flex-1">
          <View class="size-7 items-center justify-center rounded-lg bg-primary">
            <Icon name="spark" size="sm" tone="primary" />
          </View>
          <View class="flex-1 gap-0.5">
            <View class="flex-row items-center gap-1.5">
              <Text class="text-[13.5px] font-semibold text-foreground">
                {activeEngine() === "tensa" ? t("tensaName") : t("splashName")}
              </Text>
              <Badge
                label={simulatedMode() ? t("simulatedBadge") : t("nativeBadge")}
                tone={simulatedMode() ? "info" : "success"}
              />
            </View>
            <Text class="truncate text-[10.5px] text-muted-foreground">
              {subtitle()}
            </Text>
          </View>
        </View>

        <View class="flex-row items-center gap-0.5">
          <BaseButton
            testID="locale-toggle"
            accessibilityLabel="Toggle language"
            onPress={() => toggleLocale()}
            class="h-7 px-1.5 items-center justify-center rounded-md hover:bg-secondary"
          >
            <Text class="text-[10.5px] font-semibold text-muted-foreground">
              {resolvedLocale() === "zh-Hans" ? "EN" : "中"}
            </Text>
          </BaseButton>
          <IconButton
            icon="file-text"
            testID="open-logs"
            accessibilityLabel={t("secLogs")}
            tooltip={t("secLogs")}
            onPress={() => setScreen("logs")}
          />
          <IconButton
            icon="settings"
            testID="open-settings"
            accessibilityLabel={t("secSettings")}
            tooltip={t("secSettings")}
            onPress={() => setScreen("settings")}
          />
          <IconButton
            icon={colorScheme() === "dark" ? "sun" : "moon"}
            testID="toggle-theme"
            accessibilityLabel={t("setTheme")}
            tooltip={t("setTheme")}
            onPress={() => cycleTheme()}
          />
          <IconButton
            icon="power"
            testID="quit-app"
            accessibilityLabel={t("btnQuit")}
            tooltip={t("btnQuit")}
            onPress={() => {
              stopServer(false);
              Application.quit();
            }}
          />
        </View>
      </View>

      <Scroll class="flex-1" contentClass="p-2.5 gap-2">
        {/* Ephemeral notice */}
        <If when={noticeText()}>
          {(msg) => (
            <View class="rounded-(--radius-control) bg-info-soft px-2.5 py-1.5 border border-info/30">
              <Text class="text-[11px] font-medium text-info">{msg()}</Text>
            </View>
          )}
        </If>

        {/* Hardware Strip */}
        <View class="flex-row items-center justify-between gap-2 rounded-(--radius-control) bg-card border border-border px-2.5 py-1.5">
          <View class="flex-row items-center gap-1.5 flex-1">
            <Icon name="cpu" size="xs" tone="muted" />
            <Text class="truncate text-[11px] font-medium text-foreground tabular-nums">
              {t("hwSummary", {
                chip: hw().chipName,
                gpu: hw().gpuCores,
                ram: Math.round(hw().totalMemoryBytes / (1024 * 1024 * 1024)),
                bw: Math.round(hw().bandwidthGbps),
              })}
            </Text>
          </View>
          <Badge label={thermalMeta().label} tone={thermalMeta().tone} dot />
        </View>

        {/* Engine & Model Server Card */}
        <Card>
          <View class="flex-row items-center justify-between gap-2">
            <View class="flex-1">
              <Select
                testID="engine-select"
                accessibilityLabel={t("setEngineGroup")}
                value={activeEngine()}
                options={engineOptions()}
                onChange={(v) => selectEngine(v as EngineId)}
              />
            </View>
            <Badge label={phaseMeta().label} tone={phaseMeta().tone} dot />
          </View>

          <View class="gap-1">
            <Select
              testID="model-select"
              accessibilityLabel={t("secModel")}
              value={selectedModel().id}
              options={modelOptions()}
              onChange={(v) => selectModel(v)}
            />
            <View class="flex-row items-center justify-between gap-2 px-0.5">
              <Text class="truncate text-[10.5px] text-muted-foreground">
                {`${selectedModel().owner} · ${selectedModel().paramsLabel}`}
              </Text>
              <Text
                class="text-[10.5px] font-medium tabular-nums"
                classList={{
                  "text-success": memFitNote().tone === "success",
                  "text-warning": memFitNote().tone === "warning",
                  "text-danger": memFitNote().tone === "danger",
                }}
              >
                {memFitNote().text}
              </Text>
            </View>
          </View>

          {/* Local compatibility note (e.g. Gemma 4 local model) */}
          <If when={selectedModel().compatibilityNote}>
            {(note) => (
              <View class="rounded-md bg-warning-soft px-2 py-1.5">
                <Text class="text-[10.5px] text-warning">{note()}</Text>
              </View>
            )}
          </If>

          {/* Loading progress */}
          <If when={phase() === "loading"}>
            <View class="gap-1">
              <Progress
                value={Math.round(sup().loadProgress * 100)}
                accessibilityLabel="Loading model"
                trackClass="h-1.5 overflow-hidden rounded-full bg-muted"
                indicatorClass="h-full rounded-full bg-primary"
              />
              <Text class="text-[10.5px] text-muted-foreground">{sup().loadStage}</Text>
            </View>
          </If>

          {/* Error banner */}
          <If when={phase() === "error" && sup().lastError}>
            <View class="rounded-md bg-danger-soft px-2.5 py-2 gap-1">
              <Text class="text-[11px] font-mono text-danger">{sup().lastError}</Text>
            </View>
          </If>

          {/* Controls row (Syntha: Address chip + Context chip + Main Start/Stop button) */}
          <View class="flex-row items-center gap-1.5 pt-0.5">
            <BaseButton
              testID="copy-address"
              accessibilityLabel={t("btnCopy")}
              onPress={() => copyServerUrl()}
              class="h-8 flex-1 flex-row items-center gap-1.5 rounded-(--radius-control) bg-secondary px-2.5 hover:bg-accent"
            >
              <If when={accessMode() === "network"}>
                <Icon name="lock" size="xs" tone="muted" />
              </If>
              <Text class="flex-1 truncate text-[11px] font-mono text-foreground">
                {serverAddress()}
              </Text>
              <Icon name="copy" size="xs" tone="muted" />
            </BaseButton>

            <BaseButton
              testID="context-chip"
              accessibilityLabel={t("contextLabel")}
              onPress={() => setScreen("settings")}
              class="h-8 items-center justify-center rounded-(--radius-control) bg-secondary px-2 hover:bg-accent"
            >
              <Text class="text-[11px] font-medium text-foreground tabular-nums">
                {contextChipText()}
              </Text>
            </BaseButton>

            <Button
              testID="main-action-btn"
              label={mainAction().label}
              variant={mainAction().variant}
              size="md"
              disabled={phase() === "stopping"}
              onPress={mainAction().onPress}
            />
          </View>
        </Card>

        {/* Performance Recommendation & Auto-Tune Card */}
        <Card
          title={t("secPerf")}
          right={
            <Button
              testID="apply-recommended-btn"
              label={t("btnApplyRec")}
              variant="ghost"
              size="xs"
              icon="zap"
              onPress={() => applyRecommendedConfig()}
            />
          }
        >
          <SegmentedControl
            value={workloadGoal()}
            options={goalOptions()}
            onChange={(g) => setWorkloadGoal(g)}
          />

          {/* Hardware recommendation banner */}
          <View class="rounded-(--radius-control) bg-secondary/70 p-2 gap-1">
            <View class="flex-row items-center justify-between gap-2">
              <Text class="truncate text-[11.5px] font-semibold text-foreground flex-1">
                {t("recWinner", {
                  model: selectedModel().name,
                  chip: hw().chipName,
                  engine: rec().winner === "tensa" ? t("tensaName") : t("splashName"),
                })}
              </Text>
              <Badge
                label={`${rec().active.decodeTps.toFixed(0)} tok/s`}
                tone="success"
              />
            </View>
            <Text class="text-[10.5px] text-muted-foreground tabular-nums">
              {t("recEst", {
                decode: rec().active.decodeTps.toFixed(1),
                prefill: rec().active.prefillTps,
                ttft: rec().active.ttftMs,
              })}
            </Text>

            {/* Active tuning pills */}
            <View class="flex-row flex-wrap gap-1 pt-0.5">
              <Each of={rec().active.summaryPills}>
                {(pill) => (
                  <View class="rounded bg-card border border-border px-1.5 py-0.5">
                    <Text class="text-[10px] font-mono text-muted-foreground">{pill()}</Text>
                  </View>
                )}
              </Each>
            </View>
          </View>

          {/* Measure + Auto-Tune action row */}
          <View class="flex-row items-center gap-1.5">
            <Button
              testID="measure-btn"
              label={bench().running ? t("btnRunningBench") : t("btnMeasure")}
              icon="gauge"
              variant="outline"
              size="sm"
              fullWidth
              disabled={bench().running}
              onPress={() => void runMeasureBenchmark()}
            />
            <Button
              testID="autotune-btn"
              label={t("btnAutoTune")}
              icon="zap"
              variant="secondary"
              size="sm"
              fullWidth
              disabled={bench().running}
              onPress={() => void runAutoTuneSweep()}
            />
          </View>

          {/* Benchmark progress */}
          <If when={bench().running}>
            <View class="gap-1">
              <Progress
                value={bench().total > 0 ? Math.round((bench().step / bench().total) * 100) : 20}
                accessibilityLabel="Benchmark progress"
                trackClass="h-1.5 overflow-hidden rounded-full bg-muted"
                indicatorClass="h-full rounded-full bg-info"
              />
              <Text class="text-[10.5px] text-muted-foreground">
                {t("benchProgress", {
                  i: bench().step,
                  total: bench().total,
                  label: bench().currentLabel,
                })}
              </Text>
            </View>
          </If>

          {/* Measured results table */}
          <If
            when={measured().length > 0}
            else={
              <Text class="text-[10.5px] text-muted-foreground">{t("noBenchYet")}</Text>
            }
          >
            <View class="gap-1.5 pt-0.5">
              <View class="flex-row items-center justify-between">
                <Text class="text-[11px] font-semibold text-foreground">{t("measuredTitle")}</Text>
                <Button
                  testID="apply-best-btn"
                  label={t("btnApplyBest")}
                  variant="ghost"
                  size="xs"
                  icon="check"
                  onPress={() => applyBestMeasuredConfig()}
                />
              </View>
              <Each of={measured().slice(0, 3)}>
                {(item, idx) => (
                  <View
                    class="rounded-(--radius-control) border border-border px-2 py-1.5 gap-0.5"
                    classList={{ "bg-success-soft/40 border-success/40": idx() === 0 }}
                  >
                    <View class="flex-row items-center justify-between gap-1.5">
                      <Text class="truncate text-[11px] font-medium text-foreground flex-1">
                        {`${item().engine.toUpperCase()} · ${item().label}`}
                      </Text>
                      <If when={idx() === 0}>
                        <Badge label={t("benchWinnerTag")} tone="success" />
                      </If>
                    </View>
                    <View class="flex-row items-center justify-between">
                      <Text class="text-[11px] font-semibold text-success tabular-nums">
                        {`${item().decodeTps.toFixed(1)} tok/s`}
                      </Text>
                      <Text class="text-[10.5px] text-muted-foreground tabular-nums">
                        {`${t("colPrefill")} ${item().prefillTps} · ${t("colTtft")} ${item().ttftMs}ms · ${formatBytes(item().memoryBytes)}`}
                      </Text>
                    </View>
                  </View>
                )}
              </Each>
            </View>
          </If>
        </Card>

        {/* Memory Card (shown when server is running, matching Syntha) */}
        <If when={isServerRunning()}>
          <Card
            title={t("secMemory")}
            right={
              <Text class="text-[10.5px] text-muted-foreground">
                {idleUnloadMinutes() > 0
                  ? t("memIdleNote", { m: idleUnloadMinutes() })
                  : t("memIdleOff")}
              </Text>
            }
          >
            <SegmentedBar ratio={m().released ? 0 : liveMemRatio()} tone={liveMemTone()} />

            <View class="flex-row items-center justify-between gap-2">
              <View class="flex-row items-baseline gap-1.5">
                <Text class="text-[16px] font-semibold text-foreground tabular-nums">
                  {m().released ? "0 GB" : formatBytes(m().memoryUsedBytes)}
                </Text>
                <Text class="text-[11px] text-muted-foreground tabular-nums">
                  {m().released
                    ? t("memUnloaded")
                    : t("memOfBudget", {
                        budget: formatBytes(m().memoryBudgetBytes || hw().recommendedWorkingSetBytes),
                      })}
                </Text>
              </View>

              <Button
                testID="unload-load-btn"
                label={m().released ? t("btnLoad") : t("btnUnload")}
                variant="outline"
                size="xs"
                disabled={m().restoring}
                onPress={() => {
                  if (m().released) void loadWeights();
                  else void unloadWeights();
                }}
              />
            </View>

            {/* Splash Disk Prefix Cache sub-bar */}
            <If when={m().diskLimitBytes > 0}>
              <View class="gap-1 pt-1 border-t border-border">
                <View class="flex-row items-center justify-between">
                  <Text class="text-[10.5px] text-muted-foreground">{t("diskCache")}</Text>
                  <Text class="text-[10.5px] text-muted-foreground tabular-nums">
                    {`${formatBytes(m().diskUsedBytes)} / ${formatBytes(m().diskLimitBytes)}`}
                  </Text>
                </View>
                <SegmentedBar
                  ratio={Math.min(1, m().diskUsedBytes / Math.max(1, m().diskLimitBytes))}
                  tone="info"
                  thin
                />
              </View>
            </If>
          </Card>
        </If>

        {/* Generation Speed Card (shown when server is running, matching Syntha) */}
        <If when={isServerRunning()}>
          <Card
            title={t("secSpeed")}
            right={
              <View class="flex-row items-center gap-1.5">
                <If when={m().queuedRequests > 0}>
                  <Badge label={t("speedQueued", { n: m().queuedRequests })} tone="warning" />
                </If>
                <Button
                  testID="test-prompt-btn"
                  label={t("btnTestPrompt")}
                  icon="play"
                  variant="ghost"
                  size="xs"
                  onPress={() => void sendTestPrompt()}
                />
              </View>
            }
          >
            <If
              when={m().completedRequests > 0 || m().liveDecodeTps > 0}
              else={
                <Text class="text-[11px] text-muted-foreground">{t("speedEmpty")}</Text>
              }
            >
              <View class="flex-row items-end justify-between gap-2">
                <View class="gap-0.5">
                  <Text class="text-[19px] font-semibold text-success tabular-nums">
                    {`${(m().liveDecodeTps || m().avgDecodeTps).toFixed(1)} tok/s`}
                  </Text>
                  <Text class="text-[10.5px] text-muted-foreground tabular-nums">
                    {m().activeRequests > 0
                      ? t("speedLiveNow", { avg: m().avgDecodeTps.toFixed(1) })
                      : t("speedAvg")}
                  </Text>
                </View>
                <View class="items-end gap-0.5">
                  <If when={m().ttftMs > 0}>
                    <Text class="text-[10.5px] text-muted-foreground tabular-nums">
                      {t("speedFirstToken", { s: (m().ttftMs / 1000).toFixed(2) })}
                    </Text>
                  </If>
                  <If when={m().prefillTps > 0}>
                    <Text class="text-[10.5px] text-muted-foreground tabular-nums">
                      {t("speedPrefill", { v: Math.round(m().prefillTps) })}
                    </Text>
                  </If>
                  <If when={m().draftAcceptRate > 0}>
                    <Text class="text-[10.5px] text-muted-foreground tabular-nums">
                      {t("speedDraftAcc", { pct: Math.round(m().draftAcceptRate * 100) })}
                    </Text>
                  </If>
                </View>
              </View>
              <SpeedChart points={m().history} accessibilityLabel={t("secSpeed")} />
            </If>
          </Card>
        </If>

        {/* Launch Agent Card (Syntha-style Claude, Codex, OpenCode, Pi chips) */}
        <Card title={t("secAgents")} compact>
          <View class="flex-row gap-1.5">
            <BaseButton
              testID="agent-claude"
              accessibilityLabel="Claude"
              onPress={() => void launchCodingAgent("claude")}
              class="flex-1 h-8 flex-row items-center justify-center gap-1 rounded-(--radius-control) border border-border bg-secondary hover:bg-accent"
            >
              <Icon name="terminal" size="xs" tone="claude" />
              <Text class="text-[11px] font-semibold text-claude">Claude</Text>
            </BaseButton>
            <BaseButton
              testID="agent-codex"
              accessibilityLabel="Codex"
              onPress={() => void launchCodingAgent("codex")}
              class="flex-1 h-8 flex-row items-center justify-center gap-1 rounded-(--radius-control) border border-border bg-secondary hover:bg-accent"
            >
              <Icon name="terminal" size="xs" tone="default" />
              <Text class="text-[11px] font-medium text-foreground">Codex</Text>
            </BaseButton>
            <BaseButton
              testID="agent-opencode"
              accessibilityLabel="OpenCode"
              onPress={() => void launchCodingAgent("opencode")}
              class="flex-1 h-8 flex-row items-center justify-center gap-1 rounded-(--radius-control) border border-border bg-secondary hover:bg-accent"
            >
              <Icon name="terminal" size="xs" tone="default" />
              <Text class="text-[11px] font-medium text-foreground">OpenCode</Text>
            </BaseButton>
            <BaseButton
              testID="agent-pi"
              accessibilityLabel="Pi"
              onPress={() => void launchCodingAgent("pi")}
              class="flex-1 h-8 flex-row items-center justify-center gap-1 rounded-(--radius-control) border border-border bg-secondary hover:bg-accent"
            >
              <Icon name="terminal" size="xs" tone="default" />
              <Text class="text-[11px] font-medium text-foreground">Pi</Text>
            </BaseButton>
          </View>
        </Card>
      </Scroll>
    </View>
  );
}
