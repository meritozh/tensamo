import { Scroll, Text, View, colorScheme, signal } from "nsh";
import { Application } from "nsh/desktop";
import { Button as BaseButton, Progress } from "nsh/base";
import {
  Badge,
  Button,
  Combobox,
  Icon,
  IconButton,
  MOTION,
  SPRING,
  SegmentedBar,
  SegmentedControl,
  type BadgeTone,
  type ComboboxOption,
} from "../ui";
import {
  availableLocalModelCount,
  copyMagpieModelSlug,
  cycleTheme,
  derivedPhase,
  hardware,
  installMagpiePlugin,
  isServerRunning,
  liveHardware,
  daemonMemory,
  workspaceTab,
  setWorkspaceTab,
  isSelectedModelDirty,
  type WorkspaceTab,
  type LoadedModelStatus,
  loadWeights,
  loadedRuntimeModels,
  magpieBusy,
  magpieModelSlug,
  magpieStatus,
  models,
  selectModel,
  selectedModel,
  selectedModelRuntimeState,
  setScreen,
  showNotice,
  shutdownForQuit,
  startServer,
  stopServer,
  supervisor,
  syncMagpieNow,
  unloadModel,
  unloadWeights,
  useCustomModel,
} from "../store/appStore";
import { normalizeCustomModelId } from "../engines/catalog";
import { SpeedTab } from "./tabs/SpeedTab";
import { ConfigTab } from "./tabs/ConfigTab";
import { BenchTab } from "./tabs/BenchTab";
import { formatBytes, formatTtl, resolvedLocale, t, toggleLocale } from "../i18n";

function shortModelLabel(id: string): string {
  const slash = id.lastIndexOf("/");
  return slash >= 0 ? id.slice(slash + 1) : id;
}

export function MainPanel() {
  const hw = () => hardware();
  const lhw = () => liveHardware();
  const phase = () => derivedPhase();
  const sup = () => supervisor();
  const m = () => daemonMemory();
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
        subtitle: loadedList().some((r) => r.id === md.id && r.state === "ready")
          ? "● " + t("modelLoaded") + " · " + md.id
          : md.id,
        group: md.isLocal ? t("localTag") : md.isCustom ? t("customTag") : t("catalogTag"),
      });
    }
    return opts;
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

  const mainAction = () => {
    const p = phase();
    if (p === "loading") {
      return {
        label: t("btnCancel"),
        variant: "outline" as const,
        onPress: () => stopServer(true),
      };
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
  const status = (rm: LoadedModelStatus | null) => {
    if (rm?.state === "loading") return t("memModelLoading");
    if (rm?.state === "ready") {
      const ttl =
        rm.pinned || rm.keepAliveS === null
          ? "∞"
          : formatTtl(rm.ttlRemainingSeconds ?? Math.floor(rm.keepAliveS));
      return formatBytes(rm.allocatedBytes) + " · " + ttl;
    }
    if (!selectedModel().isLocal) return t("modelRemote");
    return isServerRunning() ? t("phaseReleased") : t("modelLocal");
  };
  const tabs = (): { value: WorkspaceTab; label: string; testID: string }[] => [
    { value: "speed", label: t("tabSpeed"), testID: "tab-speed" },
    {
      value: "config",
      label: t("tabConfig") + (isSelectedModelDirty() ? " •" : ""),
      testID: "tab-config",
    },
    { value: "bench", label: t("tabBench"), testID: "tab-bench" },
  ];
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
                {t("appName")}
              </Text>
              <Badge label={t("nativeBadge")} tone="success" />
            </View>
            <View class="flex-row min-w-0 items-center gap-1">
              <View
                accessibilityLabel={thermalMeta().label}
                class="size-1.5 rounded-full"
                classList={{
                  "bg-success": thermalMeta().tone === "success",
                  "bg-info": thermalMeta().tone === "info",
                  "bg-warning": thermalMeta().tone === "warning",
                  "bg-danger": thermalMeta().tone === "danger",
                }}
              />
              <Text class="flex-1 min-w-0 truncate text-[10.5px] text-muted-foreground tabular-nums">
                {hw().chipName.replace(/^Apple /, "") +
                  " · " +
                  hw().gpuCores +
                  " GPU · " +
                  Math.round(hw().totalMemoryBytes / 1024 ** 3) +
                  " GB"}
              </Text>
            </View>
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
      <View class="bg-card border-b border-border px-3 py-2 gap-1.5">
        <View class="flex-row items-center min-w-0 gap-1.5">
          <View testID="daemon-phase-badge">
            <Badge
              label={phaseMeta().label}
              tone={phaseMeta().tone}
              dot
              pulse={phase() === "loading" || phase() === "restoring" || phase() === "generating"}
            />
          </View>
          <Text class="min-w-0 flex-1 truncate text-[11px] text-muted-foreground tabular-nums">
            {t("daemonLocalCount", { n: localCount() })}
          </Text>
          <View testID="magpie-pill" accessibilityLabel={magpieBadge().label}>
            <If
              when={mp().installed && (!mp().pluginInstalled || !mp().pluginConnected)}
              else={
                <If
                  when={!!sup().magpieError && mp().running && isServerRunning()}
                  else={<Badge label="Magpie" dot tone={magpieBadge().tone} />}
                >
                  <Button
                    testID="sync-magpie-btn"
                    label={t("magpieSync")}
                    size="xs"
                    onPress={syncMagpieNow}
                  />
                </If>
              }
            >
              <Button
                testID="install-magpie-plugin-btn"
                label="+ Magpie"
                size="xs"
                disabled={magpieBusy()}
                onPress={() => void installMagpiePlugin()}
              />
            </If>
          </View>
          <Button
            testID="main-action-btn"
            size="xs"
            variant={mainAction().variant}
            label={mainAction().label}
            onPress={mainAction().onPress}
            disabled={phase() === "stopping"}
          />
        </View>
        <If when={isServerRunning()}>
          <View class="flex-row min-w-0 items-center gap-2">
            <View class="min-w-0 flex-1">
              <SegmentedBar thin ratio={liveMemRatio()} tone={liveMemTone()} />
            </View>
            <Text
              testID="daemon-memory-text"
              class="text-[10.5px] tabular-nums text-muted-foreground"
            >
              {m().released
                ? "0 GB · " + t("phaseReleased")
                : formatBytes(m().memoryUsedBytes) + " / " + formatBytes(m().memoryBudgetBytes)}
            </Text>
            <If when={loadedList().length > 1}>
              <Button
                testID="unload-all-btn"
                label={t("btnUnloadAll")}
                variant="ghost"
                size="xs"
                onPress={() => void unloadWeights()}
              />
            </If>
          </View>
        </If>
        <If when={loadedList().length > 0}>
          <Scroll class="max-h-24" contentClass="flex-row flex-wrap gap-1">
            <Each of={loadedList()}>
              {(rm) => (
                <View class="max-w-full min-w-0 flex-row items-center rounded-full bg-secondary pl-2">
                  <BaseButton
                    testID={"loaded-model-pill-" + rm().id}
                    class="min-w-0 shrink flex-row gap-1 py-1 items-center"
                    onPress={() => handleModelSelect(rm().id)}
                  >
                    <Text class="min-w-0 truncate text-[10px] font-medium text-foreground">
                      {shortModelLabel(rm().id).slice(0, 16)}
                    </Text>
                    <Text class="text-[10px] tabular-nums text-muted-foreground">
                      {"· " + status(rm())}
                    </Text>
                  </BaseButton>
                  <Button
                    testID={"unload-model-btn-" + rm().id}
                    size="xs"
                    variant="ghost"
                    label="×"
                    accessibilityLabel={t("btnUnload") + " " + rm().id}
                    disabled={rm().state === "loading"}
                    onPress={() => void unloadModel(rm().id)}
                  />
                </View>
              )}
            </Each>
          </Scroll>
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
            <Text class="truncate text-[11px] font-mono text-danger">{sup().lastError}</Text>
          </View>
        </If>
        <If when={sup().magpieError}>
          <Text class="rounded bg-warning-soft p-1 truncate text-[11px] text-warning">
            {sup().magpieError}
          </Text>
        </If>
      </View>
      <View class="px-3 pt-2.5 gap-2">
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
            <View testID="model-runtime-badge">
              <Badge
                tone={isSelectedLoaded() ? "success" : "neutral"}
                label={
                  (isSelectedLoaded() ? t("modelLoaded") + " · " : "") +
                  status(selectedModelRuntimeState())
                }
              />
            </View>
          </View>
        </View>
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
          <If when={isServerRunning() && sup().registeredModels.includes(selectedModel().id)}>
            <Button
              testID="model-load-unload-btn"
              size="sm"
              variant="outline"
              label={isSelectedLoaded() ? t("btnUnload") : t("btnLoad")}
              disabled={selectedModelRuntimeState()?.state === "loading"}
              onPress={() =>
                void (isSelectedLoaded() ? unloadModel(selectedModel().id) : loadWeights())
              }
            />
          </If>
        </View>
        <If
          when={
            !selectedModel().supportedEngines.includes("tensa") && selectedModel().compatibilityNote
          }
        >
          {(note) => (
            <View class="rounded-md bg-warning-soft px-2 py-1.5">
              <Text class="text-[10.5px] text-warning">{note()}</Text>
            </View>
          )}
        </If>
        <SegmentedControl options={tabs()} value={workspaceTab()} onChange={setWorkspaceTab} />
      </View>
      <Scroll class="flex-1" contentClass="p-3 gap-2.5">
        <If when={workspaceTab() === "speed"}>
          <SpeedTab />
        </If>
        <If when={workspaceTab() === "config"}>
          <ConfigTab />
        </If>
        <If when={workspaceTab() === "bench"}>
          <BenchTab />
        </If>
      </Scroll>
    </View>
  );
}
