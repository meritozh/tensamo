import { Scroll, Text, View } from "nsh";
import { Progress } from "nsh/base";
import {
  Badge,
  Button,
  Card,
  IconButton,
  Input,
  SegmentedControl,
  Select,
  Switch,
  type SelectOption,
} from "../ui";
import {
  appVersion,
  autoStartEnabled,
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
  refreshHardwareAndModels,
  restartServer,
  setAppLocale,
  setAutoStartEnabled,
  setCustomMirrorUrl,
  setDownloadSource,
  setLazyLoadEnabled,
  setMagpieAutoSync,
  setOfflineMode,
  setScreen,
  setTheme,
  globalSettingsDirty,
  globalMemoryBudgetGib,
  setGlobalMemoryBudgetGib,
  themeSetting,
  toggleLaunchAtLogin,
  uninstallMagpiePlugin,
  updateDownloadPct,
  updateInstallQueued,
  type DownloadSource,
  type ThemeSetting,
} from "../store/appStore";
import { localeSetting, t, type LocaleSetting } from "../i18n";

export function SettingsScreen() {
  const avail = () => engineAvailability();
  const mp = () => magpieStatus();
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
        <If when={globalSettingsDirty() && isServerRunning()}>
          <View class="flex-row items-center justify-between gap-2 rounded-(--radius-control) bg-warning-soft border border-warning/40 px-2.5 py-2 transition-colors duration-200 motion-reduce:transition-none">
            <Text class="flex-1 text-[11px] font-medium text-warning">{t("setRestartBanner")}</Text>
            <Button
              label={t("btnRestart")}
              variant="primary"
              size="xs"
              onPress={() => void restartServer()}
            />
          </View>
        </If>

        {/* Tensa Runtime Status */}
        <Card title={t("setEngineGroup")}>
          <View
            testID="tensa-runtime-card"
            class="rounded-(--radius-control) border border-primary bg-secondary/70 p-2.5 gap-1"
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
          </View>
        </Card>

        {/* Resident Daemon & Magpie Gateway */}
        <Card title={t("setMagpieGroup")}>
          <Switch
            testID="auto-start-switch"
            checked={autoStartEnabled()}
            label={t("setAutoStart")}
            description={t("setAutoStartDesc")}
            onChange={(c) => setAutoStartEnabled(c)}
          />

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
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">
                  {t("magpiePluginStatus")}
                </Text>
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

            <View class="flex-row items-center gap-2">
              <Text class="flex-1 min-w-0 text-[11.5px] text-foreground">{t("gpuBudget")}</Text>
              <View class="w-32">
                <Select
                  testID="memory-budget-select"
                  value={String(globalMemoryBudgetGib())}
                  options={[0, 4, 8, 12, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 384, 512]
                    .filter((n) => n * 1024 ** 3 <= hardware().totalMemoryBytes)
                    .map((n) => ({ value: String(n), label: n ? n + " GiB" : t("contextAuto") }))}
                  onChange={(v) => setGlobalMemoryBudgetGib(Number(v))}
                />
              </View>
            </View>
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
            <Text class="text-[11px] text-foreground">{t("setTheme")}</Text>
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

              <If
                when={
                  !downloadingUpdate() && !updateInstallQueued() && availableUpdate()?.canInstall
                }
              >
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

              <If
                when={!downloadingUpdate() && availableUpdate() && !availableUpdate()?.canInstall}
              >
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
