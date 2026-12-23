import { Scroll, Text, View, colorScheme, signal } from "nsh";
import { Application } from "nsh/desktop";
import { Button as BaseButton, Progress } from "nsh/base";
import {
  Badge,
  Button,
  Card,
  Combobox,
  Icon,
  IconButton,
  MOTION,
  SPRING,
  SegmentedBar,
  SegmentedControl,
  SpeedChart,
  type BadgeTone,
  type ComboboxOption,
} from "../ui";
import {
  activeTuning,
  applyBestMeasuredConfig,
  applyRecommendedConfig,
  availableLocalModelCount,
  benchmarkState,
  copyMagpieModelSlug,
  currentModelBenchmarks,
  cycleTheme,
  derivedPhase,
  effectiveTtlSeconds,
  hardware,
  installMagpiePlugin,
  isServerRunning,
  liveHardware,
  liveMetrics,
  loadWeights,
  loadedRuntimeModels,
  magpieBusy,
  magpieModelSlug,
  magpieStatus,
  models,
  nowTick,
  recommendation,
  runAutoTuneSweep,
  runMeasureBenchmark,
  selectModel,
  selectedModel,
  selectedModelRuntimeState,
  sendTestPrompt,
  setScreen,
  setWorkloadGoal,
  showNotice,
  shutdownForQuit,
  startServer,
  stopServer,
  supervisor,
  syncMagpieNow,
  unloadModel,
  unloadWeights,
  useCustomModel,
  workloadGoal,
} from "../store/appStore";
import { normalizeCustomModelId } from "../engines/catalog";
import type { WorkloadGoal } from "../engines/advisor";
import { formatBytes, formatDuration, formatTtl, resolvedLocale, t, toggleLocale } from "../i18n";

function shortModelLabel(id: string): string {
  const slash = id.lastIndexOf("/");
  return slash >= 0 ? id.slice(slash + 1) : id;
}

export function MainPanel() {
  const hw = () => hardware();
  const lhw = () => liveHardware();
  const phase = () => derivedPhase();
  const sup = () => supervisor();
  const m = () => liveMetrics();
  const rec = () => recommendation();
  const bench = () => benchmarkState();
  const measured = () => currentModelBenchmarks();
  const mp = () => magpieStatus();
  const loadedList = () => loadedRuntimeModels();
  const localCount = () => availableLocalModelCount();
  const modelDraft = signal<string | null>(null);
  const isFilteringModels = signal(false);

  const displayedModelQuery = () => modelDraft() ?? selectedModel().id;

  const handleModelSelect = (val: string) => {
    isFilteringModels.set(false);
    modelDraft.set(null);
    if (models().some((md) => md.id === val)) {
      if (val !== selectedModel().id) selectModel(val);
    } else {
      useCustomModel(val, false);
    }
  };

  const handleModelOpenChange = (open: boolean, reason: string) => {
    if (open) {
      if (reason === "triggerPress") {
        isFilteringModels.set(false);
      }
      return;
    }
    isFilteringModels.set(false);
    if (reason === "cancel" || reason === "select") {
      modelDraft.set(null);
      return;
    }
    if (reason === "pressOutside") {
      const raw = modelDraft();
      if (raw !== null) {
        const trimmed = raw.trim();
        if (!trimmed) {
          modelDraft.set(null);
        } else {
          const normalized = normalizeCustomModelId(trimmed);
          if (normalized) {
            if (models().some((md) => md.id === normalized)) {
              if (normalized !== selectedModel().id) selectModel(normalized);
            } else {
              useCustomModel(normalized, false);
            }
            modelDraft.set(null);
          }
        }
      }
    }
  };

  const handleStartAction = () => {
    const raw = modelDraft();
    if (raw !== null) {
      const trimmed = raw.trim();
      if (trimmed && trimmed !== selectedModel().id) {
        const normalized = normalizeCustomModelId(trimmed);
        if (!normalized) {
          showNotice(t("noticeInvalidModelId"));
          return;
        }
        if (models().some((md) => md.id === normalized)) {
          if (normalized !== selectedModel().id) selectModel(normalized);
        } else if (!useCustomModel(normalized, false)) {
          return;
        }
      }
      modelDraft.set(null);
      isFilteringModels.set(false);
    }
    startServer();
  };

  const isTargetModelLocal = () => {
    const raw = modelDraft();
    if (raw === null) return selectedModel().isLocal;
    const trimmed = raw.trim();
    if (!trimmed || trimmed === selectedModel().id) return selectedModel().isLocal;
    const normalized = normalizeCustomModelId(trimmed);
    if (!normalized) return selectedModel().isLocal;
    return models().find((md) => md.id === normalized)?.isLocal ?? false;
  };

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
        return { label: t("phaseReleased"), tone: "info" };
      case "stopping":
        return { label: t("phaseStopping"), tone: "neutral" };
      case "error":
        return { label: t("phaseError"), tone: "danger" };
      default:
        return { label: t("phaseStopped"), tone: "neutral" };
    }
  };

  const magpieBadge = (): { label: string; tone: BadgeTone } => {
    if (!mp().installed) return { label: t("magpieMissing"), tone: "danger" };
    if (!mp().pluginInstalled || !mp().pluginConnected) {
      return { label: t("magpiePluginMissing"), tone: "warning" };
    }
    if (!mp().running) return { label: t("magpieOffline"), tone: "warning" };
    if (isServerRunning() && sup().magpieSynced) {
      return { label: t("magpieConnected"), tone: "success" };
    }
    return { label: t("magpiePluginReady"), tone: "info" };
  };

  const magpieSubtext = () => {
    if (!mp().installed) return t("magpieSubMissing");
    if (!mp().pluginInstalled || !mp().pluginConnected) {
      return t("magpieSubNeedPlugin");
    }
    if (!mp().running) return t("magpieSubNotRunning");
    const url = mp().gatewayUrl || "http://127.0.0.1:3425";
    if (isServerRunning() && sup().magpieSynced) {
      return t("magpieSubRunning", { url, n: localCount() });
    }
    return t("magpieSubStopped", { url });
  };

  const subtitle = () => {
    const p = phase();
    if (p === "stopped" || p === "error") return t("subNotRunning");
    if (p === "loading") return sup().loadStage || t("subStarting");
    const elapsed = Math.max(0, nowTick() - sup().startedAtMs);
    return t("subRunningFor", { d: formatDuration(elapsed), n: localCount() });
  };

  const modelOptions = (): ComboboxOption[] => {
    const all = models();
    const raw = isFilteringModels() ? (modelDraft() ?? "").trim() : "";
    const normalized = raw ? normalizeCustomModelId(raw) : null;
    const needle = raw.toLowerCase();

    const filtered = !raw
      ? all
      : all.filter((md) => {
          const hay =
            `${md.id} ${md.name} ${md.owner} ${md.variant} ${md.architecture}`.toLowerCase();
          return (
            hay.includes(needle) ||
            (normalized !== null && md.id.toLowerCase().includes(normalized.toLowerCase()))
          );
        });

    const opts: ComboboxOption[] = [];
    if (normalized && !all.some((md) => md.id === normalized)) {
      opts.push({
        value: normalized,
        label: normalized,
        subtitle: t("customUseOption"),
        group: t("customTag"),
      });
    }

    for (const md of filtered) {
      opts.push({
        value: md.id,
        label: `${md.name} · ${md.variant}`,
        subtitle: md.id,
        group: md.isLocal ? t("localTag") : md.isCustom ? t("customTag") : t("catalogTag"),
      });
    }
    return opts;
  };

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

  const goalOptions = (): { value: WorkloadGoal; label: string; testID: string }[] => [
    { value: "solo", label: t("goalSolo"), testID: "goal-solo" },
    { value: "balanced", label: t("goalBalanced"), testID: "goal-balanced" },
    { value: "context", label: t("goalContext"), testID: "goal-context" },
    { value: "throughput", label: t("goalThroughput"), testID: "goal-throughput" },
  ];

  const mainAction = () => {
    const p = phase();
    if (p === "loading") {
      return { label: t("btnCancel"), variant: "outline" as const, onPress: () => stopServer(true) };
    }
    if (p === "ready" || p === "generating" || p === "released" || p === "restoring") {
      if (!isTargetModelLocal()) {
        return {
          label: t("btnDownloadStart"),
          variant: "primary" as const,
          onPress: () => handleStartAction(),
        };
      }
      return { label: t("btnStop"), variant: "outline" as const, onPress: () => stopServer(false) };
    }
    if (p === "stopping") {
      return { label: t("phaseStopping"), variant: "secondary" as const, onPress: () => {} };
    }
    return {
      label: isTargetModelLocal() ? t("btnStart") : t("btnDownloadStart"),
      variant: "primary" as const,
      onPress: () => handleStartAction(),
    };
  };

  const isSelectedLoaded = () => selectedModelRuntimeState()?.state === "ready";

  return (
    <View class="flex-1 bg-background">
      {/* Header */}
      <View class="flex-row items-center justify-between gap-2 px-3 pt-2.5 pb-2 border-b border-border bg-card">
        <View class="min-w-0 flex-1 flex-row items-center gap-2">
          <View class="size-7 shrink-0 items-center justify-center rounded-lg bg-primary">
            <Icon name="spark" size="sm" tone="primary" />
          </View>
          <View class="min-w-0 flex-1 gap-0.5">
            <View class="flex-row items-center gap-1.5">
              <Text class="min-w-0 truncate text-[13.5px] font-semibold text-foreground">
                {t("tensaName")}
              </Text>
              <Badge label={t("nativeBadge")} tone="success" />
            </View>
            <Text class="truncate text-[10.5px] text-muted-foreground">{subtitle()}</Text>
          </View>
        </View>

        <View class="shrink-0 flex-row items-center gap-0.5">
          <BaseButton
            testID="locale-toggle"
            accessibilityLabel="Toggle language"
            onPress={() => toggleLocale()}
            class={`h-7 px-1.5 items-center justify-center rounded-md hover:bg-secondary ${MOTION.pressClass}`}
            style={{ transitionTimingFunction: SPRING.snappy }}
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
              shutdownForQuit();
              Application.quit();
            }}
          />
        </View>
      </View>

      <Scroll class="flex-1" contentClass="p-2.5 gap-2">
        {/* Hardware Strip */}
        <View class="flex-row items-center justify-between gap-2 rounded-(--radius-control) bg-card border border-border px-2.5 py-1.5">
          <View class="min-w-0 flex-1 flex-row items-center gap-1.5">
            <View class="shrink-0">
              <Icon name="cpu" size="xs" tone="muted" />
            </View>
            <Text class="min-w-0 flex-1 truncate text-[11px] font-medium text-foreground tabular-nums">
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

        {/* Tensa Multi-Model Daemon & Model Card */}
        <Card>
          <View class="flex-row items-center justify-between gap-2">
            <View class="min-w-0 flex-1 flex-row items-center gap-1.5">
              <Text class="min-w-0 truncate text-[12px] font-semibold text-foreground">
                {t("daemonTitle")}
              </Text>
              <Badge label={t("daemonLocalCount", { n: localCount() })} tone="neutral" />
            </View>
            <Badge
              label={phaseMeta().label}
              tone={phaseMeta().tone}
              dot
              pulse={
                phase() === "loading" ||
                phase() === "restoring" ||
                phase() === "generating"
              }
            />
          </View>

          <View class="gap-1.5">
            <Combobox
              testID="model-select"
              inputTestID="model-input"
              accessibilityLabel={t("secModel")}
              value={selectedModel().id}
              query={displayedModelQuery()}
              options={modelOptions()}
              placeholder={t("customModelPlaceholder")}
              emptyText={t("modelSearchEmpty")}
              monospace
              onQueryChange={(q) => {
                modelDraft.set(q);
                isFilteringModels.set(true);
              }}
              onSelect={handleModelSelect}
              onOpenChange={handleModelOpenChange}
            />
            <View class="flex-row items-center justify-between gap-2 px-0.5">
              <Text class="min-w-0 flex-1 truncate text-[10.5px] text-muted-foreground">
                {`${selectedModel().owner} · ${selectedModel().paramsLabel}`}
              </Text>
              <Text
                class="shrink-0 text-[10.5px] font-medium tabular-nums transition-colors duration-200 motion-reduce:transition-none"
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

          <If
            when={
              selectedModel().compatibilityNote &&
              !selectedModel().supportedEngines.includes("tensa")
            }
          >
            {(note) => (
              <View class="rounded-md bg-warning-soft px-2 py-1.5">
                <Text class="text-[10.5px] text-warning">{note()}</Text>
              </View>
            )}
          </If>

          <If when={phase() === "loading"}>
            <View class="gap-1">
              <Progress
                value={Math.round(sup().loadProgress * 100)}
                accessibilityLabel="Loading model"
                trackClass="h-1.5 overflow-hidden rounded-full bg-muted"
                indicatorClass="h-full rounded-full bg-primary transition-all duration-300 motion-reduce:transition-none"
              />
              <Text class="truncate text-[10.5px] text-muted-foreground">{sup().loadStage}</Text>
            </View>
          </If>

          <If when={sup().lastError}>
            <View class="rounded-md bg-danger-soft px-2.5 py-2 gap-1">
              <Text class="text-[11px] font-mono text-danger">{sup().lastError}</Text>
            </View>
          </If>

          {/* Controls row: Magpie Model Slug + Context chip + Main Start/Stop */}
          <View class="flex-row items-center gap-1.5 pt-0.5">
            <BaseButton
              testID="copy-magpie-slug"
              accessibilityLabel={t("btnCopy")}
              onPress={() => copyMagpieModelSlug()}
              class={`h-8 min-w-0 flex-1 flex-row items-center gap-1.5 rounded-(--radius-control) bg-secondary px-2.5 hover:bg-accent ${MOTION.pressClass}`}
              style={{ transitionTimingFunction: SPRING.snappy }}
            >
              <View class="shrink-0">
                <Icon name="globe" size="xs" tone="muted" />
              </View>
              <Text class="min-w-0 flex-1 truncate text-[11px] font-mono text-foreground">
                {magpieModelSlug()}
              </Text>
              <View class="shrink-0">
                <Icon name="copy" size="xs" tone="muted" />
              </View>
            </BaseButton>

            <BaseButton
              testID="context-chip"
              accessibilityLabel={t("contextLabel")}
              onPress={() => setScreen("settings")}
              class={`h-8 shrink-0 items-center justify-center rounded-(--radius-control) bg-secondary px-2 hover:bg-accent ${MOTION.pressClass}`}
              style={{ transitionTimingFunction: SPRING.snappy }}
            >
              <Text class="text-[11px] font-medium text-foreground tabular-nums">
                {contextChipText()}
              </Text>
            </BaseButton>

            <View class="shrink-0">
              <Button
                testID="main-action-btn"
                label={mainAction().label}
                variant={mainAction().variant}
                size="md"
                disabled={phase() === "stopping"}
                onPress={mainAction().onPress}
              />
            </View>
          </View>
        </Card>

        {/* Magpie Unified Gateway Status Card */}
        <Card
          title={t("secMagpie")}
          subtitle={magpieSubtext()}
          right={<Badge label={magpieBadge().label} tone={magpieBadge().tone} dot />}
          compact
        >
          <If when={sup().magpieError}>
            {(err) => (
              <View class="rounded-md bg-warning-soft px-2 py-1">
                <Text class="text-[10.5px] text-warning">{err()}</Text>
              </View>
            )}
          </If>

          <If when={mp().installed && (!mp().pluginInstalled || !mp().pluginConnected)}>
            <Button
              testID="install-magpie-plugin-btn"
              label={magpieBusy() ? t("magpieInstallingPlugin") : t("magpieInstallPlugin")}
              icon="zap"
              variant="primary"
              size="xs"
              fullWidth
              disabled={magpieBusy()}
              onPress={() => void installMagpiePlugin()}
            />
          </If>

          <If
            when={
              Boolean(sup().magpieError) &&
              mp().pluginInstalled &&
              mp().pluginConnected &&
              mp().running &&
              isServerRunning()
            }
          >
            <Button
              testID="sync-magpie-btn"
              label={t("magpieSync")}
              icon="refresh"
              variant="outline"
              size="xs"
              fullWidth
              onPress={() => syncMagpieNow()}
            />
          </If>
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

          <View class="rounded-(--radius-control) bg-secondary/70 p-2 gap-1 transition-colors duration-200 motion-reduce:transition-none">
            <View class="flex-row items-center justify-between gap-2">
              <Text class="min-w-0 flex-1 truncate text-[11.5px] font-semibold text-foreground">
                {t("recWinner", {
                  model: selectedModel().name,
                  chip: hw().chipName,
                  engine: t("tensaName"),
                })}
              </Text>
              <Badge label={`${rec().active.decodeTps.toFixed(0)} tok/s`} tone="success" />
            </View>
            <Text class="text-[10.5px] text-muted-foreground tabular-nums">
              {t("recEst", {
                decode: rec().active.decodeTps.toFixed(1),
                prefill: rec().active.prefillTps,
                ttft: rec().active.ttftMs,
              })}
            </Text>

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

          <If when={bench().running}>
            <View class="gap-1">
              <Progress
                value={bench().total > 0 ? Math.round((bench().step / bench().total) * 100) : 20}
                accessibilityLabel="Benchmark progress"
                trackClass="h-1.5 overflow-hidden rounded-full bg-muted"
                indicatorClass="h-full rounded-full bg-info transition-all duration-300 motion-reduce:transition-none"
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

          <If
            when={measured().length > 0}
            else={<Text class="text-[10.5px] text-muted-foreground">{t("noBenchYet")}</Text>}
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
                    class="rounded-(--radius-control) border border-border px-2 py-1.5 gap-0.5 transition-colors duration-200 motion-reduce:transition-none"
                    classList={{ "bg-success-soft/40 border-success/40": idx() === 0 }}
                  >
                    <View class="flex-row items-center justify-between gap-1.5">
                      <Text class="min-w-0 flex-1 truncate text-[11px] font-medium text-foreground">
                        {`TENSA · ${item().label}`}
                      </Text>
                      <If when={idx() === 0}>
                        <Badge label={t("benchWinnerTag")} tone="success" />
                      </If>
                    </View>
                    <View class="flex-row items-center justify-between gap-2">
                      <Text class="shrink-0 text-[11px] font-semibold text-success tabular-nums">
                        {`${item().decodeTps.toFixed(1)} tok/s`}
                      </Text>
                      <Text class="min-w-0 flex-1 truncate text-right text-[10.5px] text-muted-foreground tabular-nums">
                        {`${t("colPrefill")} ${item().prefillTps} · ${t("colTtft")} ${item().ttftMs}ms · ${formatBytes(item().memoryBytes)}`}
                      </Text>
                    </View>
                  </View>
                )}
              </Each>
            </View>
          </If>
        </Card>

        {/* Memory Card (aggregate GPU memory across all resident models + per-model TTL & unload) */}
        <If when={isServerRunning()}>
          <Card
            title={t("secMemory")}
            right={
              <BaseButton
                testID="memory-ttl-chip"
                accessibilityLabel={t("setIdleUnload")}
                onPress={() => setScreen("settings")}
                class={`rounded px-1.5 py-0.5 hover:bg-secondary ${MOTION.pressClass}`}
                style={{ transitionTimingFunction: SPRING.snappy }}
              >
                <Text class="text-[10.5px] text-muted-foreground tabular-nums">
                  {m().restoring
                    ? t("memAutoLoading")
                    : !m().released && m().ttlRemainingSeconds !== null
                      ? t("memUnloadsIn", { d: formatTtl(m().ttlRemainingSeconds!) })
                      : effectiveTtlSeconds() > 0
                        ? t("memIdleNote", { d: formatTtl(effectiveTtlSeconds()) })
                        : t("memIdleOff")}
                </Text>
              </BaseButton>
            }
          >
            <SegmentedBar ratio={m().released ? 0 : liveMemRatio()} tone={liveMemTone()} />

            <View class="flex-row items-center justify-between gap-2">
              <View class="min-w-0 flex-1 flex-row items-baseline gap-1.5">
                <Text class="shrink-0 text-[16px] font-semibold text-foreground tabular-nums">
                  {m().released ? "0 GB" : formatBytes(m().memoryUsedBytes)}
                </Text>
                <Text class="min-w-0 flex-1 truncate text-[11px] text-muted-foreground tabular-nums">
                  {m().restoring
                    ? t("memAutoLoading")
                    : m().released
                      ? t("memUnloaded")
                      : t("memOfBudget", {
                          budget: formatBytes(
                            m().memoryBudgetBytes || hw().recommendedWorkingSetBytes,
                          ),
                        })}
                </Text>
              </View>

              <View class="shrink-0 flex-row items-center gap-1">
                <If when={!isSelectedLoaded() && !m().restoring && selectedModel().isLocal}>
                  <Button
                    testID="unload-load-btn"
                    label={t("btnLoad")}
                    variant="outline"
                    size="xs"
                    disabled={m().restoring}
                    onPress={() => void loadWeights(selectedModel().id)}
                  />
                </If>
                <If when={!m().released}>
                  <Button
                    testID={isSelectedLoaded() ? "unload-load-btn" : "unload-all-btn"}
                    label={loadedList().length > 1 ? t("btnUnloadAll") : t("btnUnload")}
                    variant="outline"
                    size="xs"
                    disabled={m().restoring}
                    onPress={() => void unloadWeights()}
                  />
                </If>
              </View>
            </View>

            <If when={loadedList().length > 0}>
              <View class="gap-1 pt-1.5 border-t border-border">
                <Text class="text-[10.5px] font-medium text-muted-foreground">
                  {t("memLoadedModels", { n: loadedList().length })}
                </Text>
                <Each of={loadedList()}>
                  {(rm) => (
                    <View class="flex-row items-center justify-between gap-1.5 rounded bg-secondary/60 px-2 py-1">
                      <Text class="min-w-0 flex-1 truncate text-[10.5px] font-mono text-foreground">
                        {shortModelLabel(rm().id)}
                      </Text>
                      <Text class="shrink-0 text-[10px] text-muted-foreground tabular-nums">
                        {rm().state === "loading"
                          ? t("memModelLoading")
                          : `${formatBytes(rm().allocatedBytes)}${
                              rm().ttlRemainingSeconds !== null
                                ? ` · ${formatTtl(rm().ttlRemainingSeconds!)}`
                                : ""
                            }`}
                      </Text>
                      <If when={rm().state === "ready"}>
                        <Button
                          label={t("btnUnload")}
                          variant="ghost"
                          size="xs"
                          onPress={() => void unloadModel(rm().id)}
                        />
                      </If>
                    </View>
                  )}
                </Each>
              </View>
            </If>
          </Card>
        </If>

        {/* Generation Speed Card */}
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
              else={<Text class="text-[11px] text-muted-foreground">{t("speedEmpty")}</Text>}
            >
              <View class="flex-row items-end justify-between gap-2">
                <View class="shrink-0 gap-0.5">
                  <Text class="text-[19px] font-semibold text-success tabular-nums">
                    {`${(m().liveDecodeTps || m().avgDecodeTps).toFixed(1)} tok/s`}
                  </Text>
                  <Text class="text-[10.5px] text-muted-foreground tabular-nums">
                    {m().activeRequests > 0
                      ? t("speedLiveNow", { avg: m().avgDecodeTps.toFixed(1) })
                      : t("speedAvg")}
                  </Text>
                </View>
                <View class="min-w-0 flex-1 items-end gap-0.5">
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
      </Scroll>
    </View>
  );
}
