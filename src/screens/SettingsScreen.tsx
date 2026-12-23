import { Scroll, Text, View, signal } from "nsh";
import { Button as BaseButton, Progress } from "nsh/base";
import {
  Badge,
  Button,
  Card,
  IconButton,
  Input,
  MOTION,
  SPRING,
  SegmentedBar,
  SegmentedControl,
  Select,
  Switch,
  type SelectOption,
} from "../ui";
import {
  activeEngine,
  activeTuning,
  appVersion,
  autoUnloadEnabled,
  availableUpdate,
  cancelUpdateDownload,
  checkForAppUpdate,
  checkingUpdate,
  customMirrorUrl,
  downloadAndInstallUpdate,
  downloadSource,
  downloadingUpdate,
  engineAvailability,
  hardware,
  installMagpiePlugin,
  isServerRunning,
  launchAtLogin,
  lazyLoadEnabled,
  magpieAutoSync,
  magpieBusy,
  magpieStatus,
  offlineMode,
  openUpdateDownloadUrl,
  recommendation,
  refreshHardwareAndModels,
  restartServer,
  selectEngine,
  selectedModel,
  setAppLocale,
  setAutoUnloadEnabled,
  setCustomMirrorUrl,
  setDownloadSource,
  setLazyLoadEnabled,
  setMagpieAutoSync,
  setOfflineMode,
  setScreen,
  setTheme,
  setTtlSeconds,
  settingsDirty,
  themeSetting,
  toggleLaunchAtLogin,
  ttlSeconds,
  uninstallMagpiePlugin,
  updateDownloadPct,
  updateInstallQueued,
  updateTuning,
  type DownloadSource,
  type ThemeSetting,
} from "../store/appStore";
import { formatBytes, formatTtl, localeSetting, t, type LocaleSetting } from "../i18n";

export function SettingsScreen() {
  const avail = () => engineAvailability();
  const tuning = () => activeTuning();
  const mem = () => recommendation().active.memory;
  const mp = () => magpieStatus();

  const contextOptions = (): SelectOption[] => {
    const maxC = selectedModel().maxContext;
    const steps = [0, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576].filter(
      (v) => v === 0 || v <= maxC,
    );
    return steps.map((v) => ({
      value: String(v),
      label: v === 0 ? t("contextAuto") : `${Math.round(v / 1024)}K`,
    }));
  };

  const TTL_PRESETS = [30, 60, 300, 600, 1800, 3600];
  const ttlDraft = signal(String(ttlSeconds()));

  const ttlPresetValue = () => {
    const cur = ttlSeconds();
    return TTL_PRESETS.includes(cur) ? String(cur) : "custom";
  };

  const ttlOptions = (): SelectOption[] => [
    ...TTL_PRESETS.map((s) => ({ value: String(s), label: formatTtl(s) })),
    { value: "custom", label: t("setTtlCustomTag") },
  ];

  const handleTtlPreset = (val: string) => {
    if (val === "custom") return;
    const secs = Number(val);
    if (Number.isFinite(secs) && secs >= 1) {
      ttlDraft.set(String(secs));
      setTtlSeconds(secs);
    }
  };

  const handleCustomTtl = (raw: string) => {
    ttlDraft.set(raw);
    const secs = Number.parseInt(raw, 10);
    if (Number.isFinite(secs) && secs >= 1) {
      setTtlSeconds(secs);
    }
  };

  const concurrencyOptions: SelectOption[] = [1, 2, 4, 8].map((n) => ({
    value: String(n),
    label: String(n),
  }));

  const localeOptions: SelectOption[] = [
    { value: "zh-Hans", label: "简体中文" },
    { value: "en", label: "English" },
    { value: "system", label: "System" },
  ];

  const themeOptions = (): { value: ThemeSetting; label: string }[] => [
    { value: "system", label: t("setThemeSystem") },
    { value: "light", label: t("setThemeLight") },
    { value: "dark", label: t("setThemeDark") },
  ];

  const downloadSourceOptions = (): {
    value: DownloadSource;
    label: string;
    testID: string;
  }[] => [
    { value: "modelscope", label: t("sourceModelScope"), testID: "source-modelscope" },
    { value: "huggingface", label: t("sourceHuggingFace"), testID: "source-huggingface" },
    { value: "custom", label: t("sourceCustom"), testID: "source-custom" },
  ];

  const downloadSourceDesc = () => {
    const src = downloadSource();
    if (src === "huggingface") return t("sourceHuggingFaceDesc");
    if (src === "custom") return t("sourceCustomDesc");
    return t("sourceModelScopeDesc");
  };

  const activeSourceHost = () => {
    const src = downloadSource();
    if (src === "huggingface") return "huggingface.co";
    if (src === "custom") return customMirrorUrl().trim() || "hf-mirror.com";
    return "modelscope.cn";
  };

  return (
    <View class="flex-1 bg-background">
      {/* Header */}
      <View class="flex-row items-center justify-between gap-2 px-3 py-2.5 border-b border-border bg-card">
        <View class="flex-row items-center gap-2">
          <IconButton
            icon="arrow-left"
            testID="settings-back"
            accessibilityLabel={t("btnBack")}
            onPress={() => setScreen("main")}
          />
          <Text class="text-[13.5px] font-semibold text-foreground">{t("secSettings")}</Text>
        </View>
        <IconButton
          icon="refresh"
          accessibilityLabel={t("btnRefresh")}
          tooltip={t("btnRefresh")}
          onPress={() => refreshHardwareAndModels()}
        />
      </View>

      <Scroll class="flex-1" contentClass="p-2.5 gap-2.5">
        {/* Restart needed banner */}
        <If when={settingsDirty() && isServerRunning()}>
          <View class="flex-row items-center justify-between gap-2 rounded-(--radius-control) bg-warning-soft border border-warning/40 px-2.5 py-2 transition-colors duration-200 motion-reduce:transition-none">
            <Text class="flex-1 text-[11px] font-medium text-warning">
              {t("setRestartBanner")}
            </Text>
            <Button
              label={t("btnRestart")}
              variant="primary"
              size="xs"
              onPress={() => void restartServer()}
            />
          </View>
        </If>

        {/* Engine & Runtime */}
        <Card title={t("setEngineGroup")}>
          <View class="gap-1.5">
            <BaseButton
              testID="pick-engine-splash"
              accessibilityLabel="Select Splash"
              onPress={() => selectEngine("splash")}
              class={`rounded-(--radius-control) border border-border p-2.5 gap-1 hover:bg-secondary ${MOTION.subtlePressClass}`}
              classList={{ "border-primary bg-secondary/70": activeEngine() === "splash" }}
              style={{ transitionTimingFunction: SPRING.snappy }}
            >
              <View class="flex-row items-center justify-between">
                <Text class="text-[12px] font-semibold text-foreground">
                  {`${t("splashName")} ${avail().splashVersion}`}
                </Text>
                <Badge
                  label={avail().splashReady ? t("setEngineReady") : t("setEngineMissing")}
                  tone={avail().splashReady ? "success" : "warning"}
                />
              </View>
              <Text class="text-[10.5px] text-muted-foreground">{t("splashSub")}</Text>
              <If when={avail().splashNote}>
                <Text class="text-[10px] text-muted-foreground">{avail().splashNote}</Text>
              </If>
            </BaseButton>

            <BaseButton
              testID="pick-engine-tensa"
              accessibilityLabel="Select Tensa"
              onPress={() => selectEngine("tensa")}
              class={`rounded-(--radius-control) border border-border p-2.5 gap-1 hover:bg-secondary ${MOTION.subtlePressClass}`}
              classList={{ "border-primary bg-secondary/70": activeEngine() === "tensa" }}
              style={{ transitionTimingFunction: SPRING.snappy }}
            >
              <View class="flex-row items-center justify-between">
                <Text class="text-[12px] font-semibold text-foreground">
                  {`${t("tensaName")} ${avail().tensaVersion}`}
                </Text>
                <Badge
                  label={avail().tensaReady ? t("setEngineReady") : t("setEngineMissing")}
                  tone={avail().tensaReady ? "success" : "warning"}
                />
              </View>
              <Text class="text-[10.5px] text-muted-foreground">{t("tensaSub")}</Text>
              <If when={avail().tensaNote}>
                <Text class="text-[10px] text-muted-foreground">{avail().tensaNote}</Text>
              </If>
            </BaseButton>
          </View>
        </Card>

        {/* Engine Performance Knobs */}
        <Card
          title={`${t("setTuningGroup")} · ${selectedModel().name}`}
          subtitle={`${formatBytes(mem().totalBytes)} / ${formatBytes(mem().budgetBytes)}`}
        >
          <SegmentedBar
            ratio={Math.min(1, mem().ratio)}
            tone={
              mem().status === "overflow"
                ? "danger"
                : mem().status === "tight" || mem().status === "shorter"
                  ? "warning"
                  : "normal"
            }
            thin
          />

          <View class="flex-row items-center justify-between gap-2">
            <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("contextLabel")}</Text>
            <View class="w-32 shrink-0">
              <Select
                testID="context-select"
                value={String(tuning().maxContext)}
                options={contextOptions()}
                onChange={(v) => updateTuning({ maxContext: Number(v) })}
              />
            </View>
          </View>

          <View class="flex-row items-center justify-between gap-2">
            <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("setMaxConc")}</Text>
            <View class="w-24 shrink-0">
              <Select
                value={String(tuning().maxConcurrency)}
                options={concurrencyOptions}
                onChange={(v) => updateTuning({ maxConcurrency: Number(v) })}
              />
            </View>
          </View>

          <Switch
            checked={tuning().noVision}
            label={t("setNoVision")}
            onChange={(c) => updateTuning({ noVision: c })}
          />

          {/* Tensa-specific tuning controls */}
          <If when={activeEngine() === "tensa"}>
            <View class="gap-2 pt-2 border-t border-border">
              <View class="flex-row items-center justify-between gap-2">
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("tensaProfile")}</Text>
                <View class="w-32 shrink-0">
                  <Select
                    value={tuning().tensaProfile}
                    options={[
                      { value: "fast", label: "fast" },
                      { value: "balanced", label: "balanced" },
                      { value: "native", label: "native" },
                      { value: "compact", label: "compact" },
                    ]}
                    onChange={(v) => {
                      const profile = v as "fast" | "balanced" | "native" | "compact";
                      const ramGb = hardware().totalMemoryBytes / 1e9;
                      updateTuning({
                        tensaProfile: profile,
                        tensaDenseBits:
                          profile === "native" ? "native" : profile === "balanced" ? "6" : "4",
                        tensaPleResident: profile === "native" && ramGb >= 64,
                      });
                    }}
                  />
                </View>
              </View>

              <Switch
                checked={tuning().tensaMtp}
                label={t("tensaMtp")}
                onChange={(c) => updateTuning({ tensaMtp: c })}
              />

              <If when={tuning().tensaMtp}>
                <View class="flex-row items-center justify-between gap-2">
                  <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("tensaMtpDepth")}</Text>
                  <View class="w-24 shrink-0">
                    <Select
                      value={String(tuning().tensaMtpDepth)}
                      options={[
                        { value: "1", label: "K = 1" },
                        { value: "2", label: "K = 2" },
                        { value: "3", label: "K = 3" },
                      ]}
                      onChange={(v) =>
                        updateTuning({ tensaMtpDepth: Number(v) as 1 | 2 | 3 })
                      }
                    />
                  </View>
                </View>
              </If>

              <View class="flex-row items-center justify-between gap-2">
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("tensaDenseBits")}</Text>
                <View class="w-36 shrink-0">
                  <Select
                    value={tuning().tensaDenseBits}
                    options={[
                      { value: "native", label: "native (8b)" },
                      { value: "6", label: "6-bit" },
                      { value: "4", label: "4-bit" },
                    ]}
                    onChange={(v) =>
                      updateTuning({ tensaDenseBits: v as "native" | "6" | "4" })
                    }
                  />
                </View>
              </View>

              <Switch
                checked={tuning().tensaPleResident}
                label={t("tensaPleRes")}
                onChange={(c) => updateTuning({ tensaPleResident: c })}
              />
            </View>
          </If>

          {/* Splash-specific tuning controls */}
          <If when={activeEngine() === "splash"}>
            <View class="gap-2 pt-2 border-t border-border">
              <View class="flex-row items-center justify-between gap-2">
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("splashKvFmt")}</Text>
                <View class="w-36 shrink-0">
                  <Select
                    value={tuning().splashKvFormat}
                    options={[
                      { value: "int8", label: "int8" },
                      { value: "nvfp4", label: "nvfp4" },
                      { value: "bf16", label: "bf16" },
                    ]}
                    onChange={(v) =>
                      updateTuning({ splashKvFormat: v as "int8" | "nvfp4" | "bf16" })
                    }
                  />
                </View>
              </View>

              <View class="flex-row items-center justify-between gap-2">
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("splashStateFmt")}</Text>
                <View class="w-36 shrink-0">
                  <Select
                    value={tuning().splashStateFormat}
                    options={[
                      { value: "bf16", label: "bf16" },
                      { value: "fp32", label: "fp32" },
                    ]}
                    onChange={(v) =>
                      updateTuning({ splashStateFormat: v as "bf16" | "fp32" })
                    }
                  />
                </View>
              </View>

              <View class="flex-row items-center justify-between gap-2">
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("splashWeights")}</Text>
                <View class="w-36 shrink-0">
                  <Select
                    value={tuning().splashWeights}
                    options={[
                      { value: "auto", label: "auto (Q8)" },
                      { value: "original", label: "original" },
                    ]}
                    onChange={(v) =>
                      updateTuning({ splashWeights: v as "auto" | "original" })
                    }
                  />
                </View>
              </View>

              <View class="flex-row items-center justify-between gap-2">
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("splashPleMem")}</Text>
                <View class="w-36 shrink-0">
                  <Select
                    value={tuning().splashPleMemory}
                    options={[
                      { value: "auto", label: "auto (stream)" },
                      { value: "off", label: "off (resident)" },
                    ]}
                    onChange={(v) =>
                      updateTuning({ splashPleMemory: v as "auto" | "off" })
                    }
                  />
                </View>
              </View>

              <View class="flex-row items-center justify-between gap-2">
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("splashPleCache")}</Text>
                <View class="w-36 shrink-0">
                  <Select
                    value={tuning().splashPleFileCache}
                    options={[
                      { value: "auto", label: "auto" },
                      { value: "on", label: "on" },
                      { value: "off", label: "off" },
                    ]}
                    onChange={(v) =>
                      updateTuning({ splashPleFileCache: v as "auto" | "on" | "off" })
                    }
                  />
                </View>
              </View>

              <Switch
                checked={tuning().splashDisableAne}
                label={t("splashDisableAne")}
                onChange={(c) => updateTuning({ splashDisableAne: c })}
              />

              <Switch
                checked={tuning().splashPersistentCache}
                label={t("splashPersistCache")}
                onChange={(c) => updateTuning({ splashPersistentCache: c })}
              />
            </View>
          </If>
        </Card>

        {/* Magpie Gateway & Lifecycle (zero external ports, zero Keychain) */}
        <Card title={t("setMagpieGroup")}>
          <Switch
            testID="magpie-auto-sync-switch"
            checked={magpieAutoSync()}
            label={t("setMagpieAutoSync")}
            description={t("setMagpieAutoSyncDesc")}
            onChange={(c) => setMagpieAutoSync(c)}
          />

          <If when={mp().installed}>
            <View class="pt-2 border-t border-border gap-1.5">
              <View class="flex-row items-center justify-between gap-2">
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("magpiePluginStatus")}</Text>
                <Badge
                  label={
                    mp().pluginInstalled && mp().pluginConnected
                      ? t("magpiePluginReady")
                      : t("magpiePluginMissing")
                  }
                  tone={mp().pluginInstalled && mp().pluginConnected ? "success" : "warning"}
                  dot
                />
              </View>
              <View class="flex-row items-center gap-1.5">
                <Button
                  testID="settings-install-magpie-plugin-btn"
                  label={
                    magpieBusy()
                      ? t("magpieInstallingPlugin")
                      : mp().pluginInstalled && mp().pluginConnected
                        ? t("magpieReinstallPlugin")
                        : t("magpieInstallPlugin")
                  }
                  variant={mp().pluginInstalled && mp().pluginConnected ? "outline" : "primary"}
                  size="xs"
                  fullWidth
                  disabled={magpieBusy()}
                  onPress={() => void installMagpiePlugin()}
                />
                <If when={mp().pluginInstalled}>
                  <Button
                    testID="settings-uninstall-magpie-plugin-btn"
                    label={t("magpieUninstallPlugin")}
                    variant="ghost"
                    size="xs"
                    disabled={magpieBusy()}
                    onPress={() => void uninstallMagpiePlugin()}
                  />
                </If>
              </View>
            </View>
          </If>

          <View class="pt-2 border-t border-border gap-2">
            <Switch
              testID="lazy-load-switch"
              checked={lazyLoadEnabled()}
              label={t("setLazyLoad")}
              description={t("setLazyLoadDesc")}
              onChange={(c) => setLazyLoadEnabled(c)}
            />

            <Switch
              testID="auto-unload-switch"
              checked={autoUnloadEnabled()}
              label={t("setAutoUnload")}
              description={t("setAutoUnloadDesc")}
              onChange={(c) => setAutoUnloadEnabled(c)}
            />

            <If when={autoUnloadEnabled()}>
              <View class="gap-1.5 pl-1">
                <View class="flex-row items-center justify-between gap-2">
                  <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("setIdleUnload")}</Text>
                  <View class="w-32 shrink-0">
                    <Select
                      testID="ttl-preset-select"
                      value={ttlPresetValue()}
                      options={ttlOptions()}
                      onChange={handleTtlPreset}
                    />
                  </View>
                </View>

                <View class="flex-row items-center justify-between gap-2">
                  <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("setTtlCustom")}</Text>
                  <View class="w-24 shrink-0">
                    <Input
                      testID="ttl-seconds-input"
                      value={ttlDraft()}
                      monospace
                      accessibilityLabel={t("setTtlCustom")}
                      onChange={handleCustomTtl}
                    />
                  </View>
                </View>
              </View>
            </If>
          </View>
        </Card>

        {/* Model Download & Mirror */}
        <Card
          title={t("setDownloadGroup")}
          right={
            <Badge
              label={activeSourceHost()}
              tone={downloadSource() === "modelscope" ? "success" : "info"}
            />
          }
        >
          <View class="gap-1.5">
            <Text class="text-[11.5px] text-foreground">{t("setDownloadSource")}</Text>
            <SegmentedControl
              value={downloadSource()}
              options={downloadSourceOptions()}
              onChange={(src) => setDownloadSource(src)}
            />
            <Text class="text-[10.5px] text-muted-foreground">{downloadSourceDesc()}</Text>
          </View>

          <If when={downloadSource() === "custom"}>
            <View class="gap-1">
              <Text class="text-[11px] text-foreground">{t("setCustomMirrorUrl")}</Text>
              <Input
                testID="custom-mirror-input"
                value={customMirrorUrl()}
                placeholder="https://hf-mirror.com"
                monospace
                accessibilityLabel={t("setCustomMirrorUrl")}
                onChange={(v) => setCustomMirrorUrl(v)}
              />
            </View>
          </If>

          <View class="pt-1 border-t border-border">
            <Switch
              testID="offline-mode-switch"
              checked={offlineMode()}
              label={t("setOffline")}
              onChange={(c) => setOfflineMode(c)}
            />
          </View>
        </Card>

        {/* General */}
        <Card title={t("setGeneralGroup")}>
          <View class="flex-row items-center justify-between gap-2">
            <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("setLanguage")}</Text>
            <View class="w-32 shrink-0">
              <Select
                testID="language-select"
                value={localeSetting()}
                options={localeOptions}
                onChange={(v) => setAppLocale(v as LocaleSetting)}
              />
            </View>
          </View>

          <View class="gap-1">
            <Text class="text-[11.5px] text-foreground">{t("setTheme")}</Text>
            <SegmentedControl
              value={themeSetting()}
              options={themeOptions()}
              onChange={(th) => setTheme(th)}
            />
          </View>

          <Switch
            checked={launchAtLogin()}
            label={t("setLaunchLogin")}
            onChange={(c) => void toggleLaunchAtLogin(c)}
          />
        </Card>

        {/* Software Updates */}
        <Card
          title={t("setUpdateGroup")}
          right={
            <Badge
              label={
                availableUpdate()
                  ? t("updateAvailable", { v: availableUpdate()!.version })
                  : `v${appVersion()}`
              }
              tone={availableUpdate() ? "info" : "neutral"}
              dot={Boolean(availableUpdate())}
            />
          }
        >
          <View class="flex-row items-center justify-between gap-2">
            <Text class="min-w-0 flex-1 text-[11.5px] text-muted-foreground">
              {t("setCurrentVersion", { v: appVersion() })}
            </Text>
            <Button
              testID="check-update-btn"
              label={checkingUpdate() ? t("btnCheckingUpdate") : t("btnCheckUpdate")}
              variant="outline"
              size="xs"
              disabled={checkingUpdate() || downloadingUpdate()}
              onPress={() => void checkForAppUpdate(false)}
            />
          </View>

          <If when={availableUpdate()}>
            <View class="gap-2 pt-2 border-t border-border">
              <If when={availableUpdate()?.notes}>
                <Text class="line-clamp-4 text-[10.5px] text-muted-foreground">
                  {availableUpdate()?.notes ?? ""}
                </Text>
              </If>

              <If when={downloadingUpdate()}>
                <View class="gap-1.5">
                  <View class="flex-row items-center justify-between gap-2">
                    <Text class="text-[11px] text-muted-foreground">
                      {t("updateDownloading", { pct: updateDownloadPct() })}
                    </Text>
                    <Button
                      testID="cancel-update-btn"
                      label={t("btnCancel")}
                      variant="ghost"
                      size="xs"
                      onPress={() => cancelUpdateDownload()}
                    />
                  </View>
                  <Progress
                    value={updateDownloadPct()}
                    accessibilityLabel={t("setUpdateGroup")}
                    trackClass="h-1.5 overflow-hidden rounded-full bg-muted"
                    indicatorClass="h-full rounded-full bg-primary transition-all duration-300 motion-reduce:transition-none"
                  />
                </View>
              </If>

              <If when={!downloadingUpdate() && updateInstallQueued()}>
                <View class="gap-1.5">
                  <Text class="text-[11px] text-success">{t("updateQueuedOnQuit")}</Text>
                  <Button
                    testID="update-restart-btn"
                    label={t("btnUpdateRestart")}
                    variant="primary"
                    size="xs"
                    fullWidth
                    onPress={() => void downloadAndInstallUpdate(false)}
                  />
                </View>
              </If>

              <If when={!downloadingUpdate() && !updateInstallQueued() && availableUpdate()?.canInstall}>
                <View class="flex-row items-center gap-1.5">
                  <Button
                    testID="update-restart-btn"
                    label={t("btnUpdateRestart")}
                    variant="primary"
                    size="xs"
                    fullWidth
                    onPress={() => void downloadAndInstallUpdate(false)}
                  />
                  <Button
                    testID="update-on-quit-btn"
                    label={t("btnInstallOnQuit")}
                    variant="outline"
                    size="xs"
                    onPress={() => void downloadAndInstallUpdate(true)}
                  />
                </View>
              </If>

              <If when={!downloadingUpdate() && availableUpdate() && !availableUpdate()?.canInstall}>
                <Button
                  testID="open-update-url-btn"
                  label={t("btnOpenDownload")}
                  variant="primary"
                  size="xs"
                  fullWidth
                  onPress={() => void openUpdateDownloadUrl()}
                />
              </If>
            </View>
          </If>
        </Card>
      </Scroll>
    </View>
  );
}
