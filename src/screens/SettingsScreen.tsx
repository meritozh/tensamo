import { Scroll, Text, View, signal } from "nsh";
import { Button as BaseButton } from "nsh/base";
import { Engines } from "tensamo-native";
import {
  Badge,
  Button,
  Card,
  Icon,
  IconButton,
  Input,
  SegmentedBar,
  SegmentedControl,
  Select,
  Switch,
  type SelectOption,
} from "../ui";
import {
  accessMode,
  activeEngine,
  activeTuning,
  apiKeyMask,
  copyApiKey,
  engineAvailability,
  idleUnloadMinutes,
  isServerRunning,
  launchAtLogin,
  offlineMode,
  preferredTerminalId,
  recommendation,
  refreshHardwareAndModels,
  restartServer,
  rotateApiKey,
  selectEngine,
  selectedModel,
  serverPort,
  setAccessMode,
  setAppLocale,
  setIdleUnloadMinutes,
  setOfflineMode,
  setPreferredTerminal,
  setScreen,
  setServerPort,
  setSimulatedMode,
  setTheme,
  settingsDirty,
  simulatedMode,
  terminals,
  themeSetting,
  toggleLaunchAtLogin,
  updateTuning,
  type AccessMode,
  type ThemeSetting,
} from "../store/appStore";
import { formatBytes, localeSetting, t, type LocaleSetting } from "../i18n";

export function SettingsScreen() {
  const portDraft = signal(String(serverPort()));
  const portBusyHint = signal("");

  const avail = () => engineAvailability();
  const tuning = () => activeTuning();
  const mem = () => recommendation().active.memory;

  const checkAndSetPort = (raw: string) => {
    portDraft.set(raw);
    const num = Number.parseInt(raw, 10);
    if (!Number.isFinite(num) || num < 1024 || num > 65535) return;
    setServerPort(num);
    try {
      const check = Engines.probePort(num);
      if (!check.available && !isServerRunning()) {
        portBusyHint.set(t("setPortBusy", { port: num, free: check.suggestedPort }));
      } else {
        portBusyHint.set("");
      }
    } catch {
      portBusyHint.set("");
    }
  };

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

  const idleOptions = (): SelectOption[] => [
    { value: "5", label: "5 min" },
    { value: "10", label: "10 min" },
    { value: "30", label: "30 min" },
    { value: "0", label: t("setIdleNever") },
  ];

  const concurrencyOptions: SelectOption[] = [1, 2, 4, 8].map((n) => ({
    value: String(n),
    label: String(n),
  }));

  const terminalOptions = (): SelectOption[] => {
    const list = terminals();
    if (list.length === 0) return [{ value: "com.apple.Terminal", label: "Terminal" }];
    return list.map((term) => ({ value: term.id, label: term.name }));
  };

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

  const accessOptions = (): { value: AccessMode; label: string }[] => [
    { value: "local", label: t("setAccessLocal") },
    { value: "network", label: t("setAccessNetwork") },
  ];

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
          <View class="flex-row items-center justify-between gap-2 rounded-(--radius-control) bg-warning-soft border border-warning/40 px-2.5 py-2">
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
              class="rounded-(--radius-control) border border-border p-2.5 gap-1 hover:bg-secondary"
              classList={{ "border-primary bg-secondary/70": activeEngine() === "splash" }}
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
              class="rounded-(--radius-control) border border-border p-2.5 gap-1 hover:bg-secondary"
              classList={{ "border-primary bg-secondary/70": activeEngine() === "tensa" }}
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

          <View class="pt-1 border-t border-border">
            <Switch
              testID="simulated-mode-switch"
              checked={simulatedMode()}
              label={t("setSimMode")}
              description={t("setSimModeDesc")}
              onChange={(c) => setSimulatedMode(c)}
            />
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
            <Text class="text-[11.5px] text-foreground">{t("contextLabel")}</Text>
            <View class="w-32">
              <Select
                testID="context-select"
                value={String(tuning().maxContext)}
                options={contextOptions()}
                onChange={(v) => updateTuning({ maxContext: Number(v) })}
              />
            </View>
          </View>

          <View class="flex-row items-center justify-between gap-2">
            <Text class="text-[11.5px] text-foreground">{t("setMaxConc")}</Text>
            <View class="w-24">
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
                <Text class="text-[11.5px] text-foreground">{t("tensaProfile")}</Text>
                <View class="w-32">
                  <Select
                    value={tuning().tensaProfile}
                    options={[
                      { value: "fast", label: "fast" },
                      { value: "balanced", label: "balanced" },
                      { value: "native", label: "native" },
                      { value: "compact", label: "compact" },
                    ]}
                    onChange={(v) =>
                      updateTuning({
                        tensaProfile: v as "fast" | "balanced" | "native" | "compact",
                      })
                    }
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
                  <Text class="text-[11.5px] text-foreground">{t("tensaMtpDepth")}</Text>
                  <View class="w-24">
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
                <Text class="text-[11.5px] text-foreground">{t("tensaDenseBits")}</Text>
                <View class="w-36">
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
                <Text class="text-[11.5px] text-foreground">{t("splashKvFmt")}</Text>
                <View class="w-36">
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
                <Text class="text-[11.5px] text-foreground">{t("splashStateFmt")}</Text>
                <View class="w-36">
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
                <Text class="text-[11.5px] text-foreground">{t("splashWeights")}</Text>
                <View class="w-36">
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
                <Text class="text-[11.5px] text-foreground">{t("splashPleMem")}</Text>
                <View class="w-36">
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
                <Text class="text-[11.5px] text-foreground">{t("splashPleCache")}</Text>
                <View class="w-36">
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

        {/* Server & Access */}
        <Card title={t("setServerGroup")}>
          <SegmentedControl
            value={accessMode()}
            options={accessOptions()}
            onChange={(m) => setAccessMode(m)}
          />

          <View class="flex-row items-center justify-between gap-2">
            <Text class="text-[11.5px] text-foreground">{t("setPort")}</Text>
            <View class="w-24">
              <Input
                value={portDraft()}
                monospace
                accessibilityLabel={t("setPort")}
                onChange={(v) => checkAndSetPort(v)}
              />
            </View>
          </View>

          <If when={portBusyHint()}>
            {(hint) => <Text class="text-[10.5px] text-warning">{hint()}</Text>}
          </If>

          <If when={accessMode() === "network"}>
            <View class="rounded-(--radius-control) bg-secondary p-2 gap-1.5">
              <View class="flex-row items-center justify-between">
                <View class="flex-row items-center gap-1.5">
                  <Icon name="lock" size="xs" tone="muted" />
                  <Text class="text-[11px] font-medium text-foreground">{t("setApiKey")}</Text>
                </View>
                <Text class="text-[11px] font-mono text-muted-foreground">
                  {apiKeyMask() || "—"}
                </Text>
              </View>
              <View class="flex-row gap-1.5">
                <Button
                  label={t("btnCopy")}
                  variant="outline"
                  size="xs"
                  fullWidth
                  onPress={() => copyApiKey()}
                />
                <Button
                  label={t("setNewKey")}
                  variant="outline"
                  size="xs"
                  fullWidth
                  onPress={() => rotateApiKey()}
                />
              </View>
            </View>
          </If>

          <View class="flex-row items-center justify-between gap-2">
            <Text class="text-[11.5px] text-foreground">{t("setIdleUnload")}</Text>
            <View class="w-36">
              <Select
                value={String(idleUnloadMinutes())}
                options={idleOptions()}
                onChange={(v) => setIdleUnloadMinutes(Number(v))}
              />
            </View>
          </View>

          <Switch
            checked={offlineMode()}
            label={t("setOffline")}
            onChange={(c) => setOfflineMode(c)}
          />
        </Card>

        {/* General */}
        <Card title={t("setGeneralGroup")}>
          <View class="flex-row items-center justify-between gap-2">
            <Text class="text-[11.5px] text-foreground">{t("setLanguage")}</Text>
            <View class="w-32">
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

          <View class="flex-row items-center justify-between gap-2">
            <Text class="text-[11.5px] text-foreground">{t("setTerminal")}</Text>
            <View class="w-32">
              <Select
                value={preferredTerminalId()}
                options={terminalOptions()}
                onChange={(v) => setPreferredTerminal(v)}
              />
            </View>
          </View>

          <Switch
            checked={launchAtLogin()}
            label={t("setLaunchLogin")}
            onChange={(c) => void toggleLaunchAtLogin(c)}
          />
        </Card>
      </Scroll>
    </View>
  );
}
