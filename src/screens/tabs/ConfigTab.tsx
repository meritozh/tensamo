import { Text, View, signal } from "nsh";
import {
  Badge,
  Button,
  Card,
  Input,
  Select,
  Switch,
  SegmentedControl,
  SegmentedBar,
  type SelectOption,
} from "../../ui";
import {
  activeTuning,
  hardware,
  recommendation,
  selectedModel,
  setWorkloadGoal,
  workloadGoal,
  updateTuning,
  applyRecommendedConfig,
  restartServer,
  isSelectedModelDirty,
  effectiveTtlSeconds,
  TTL_PRESET_SECONDS,
  MAX_TTL_SECONDS,
  setModelTtl,
  ttlSeconds,
} from "../../store/appStore";
import { getModelCapabilities } from "../../engines/catalog";
import type { WorkloadGoal } from "../../engines/advisor";
import { formatBytes, formatTtl, t } from "../../i18n";

const factors = { s: 1, m: 60, h: 3600, d: 86400 };
type Unit = keyof typeof factors;

function TtlEditor() {
  const draft = signal<{ seq: number; id: string; value: string; unit: Unit } | null>(null);
  let lastModelId = selectedModel().id;
  let modelSeq = 0;
  const current = () => {
    const id = selectedModel().id;
    if (id !== lastModelId) {
      lastModelId = id;
      modelSeq += 1;
    }
    const d = draft();
    return d && d.seq === modelSeq && d.id === id ? d : null;
  };
  const preset = () =>
    current()
      ? "custom"
      : !effectiveTtlSeconds()
        ? "0"
        : TTL_PRESET_SECONDS.includes(effectiveTtlSeconds())
          ? String(effectiveTtlSeconds())
          : "custom";
  const unit = () =>
    current()?.unit ??
    (["d", "h", "m", "s"] as const).find((u) => ttlSeconds() % factors[u] === 0) ??
    "s";
  const value = () => current()?.value ?? String(ttlSeconds() / factors[unit()]);
  const apply = (seconds: number) =>
    void setModelTtl(selectedModel().id, {
      autoUnload: seconds > 0,
      ttlSeconds: seconds || ttlSeconds(),
    });
  const custom = (v: string, u: Unit) => {
    if (!/^\d*$/.test(v)) return;
    const bounded = Math.min(Math.max(1, Number(v)), Math.floor(MAX_TTL_SECONDS / factors[u]));
    draft.set({ seq: modelSeq, id: selectedModel().id, unit: u, value: v ? String(bounded) : "" });
    if (v) apply(Math.max(1, bounded * factors[u]));
  };
  return (
    <Card
      title={t("ttlTitle")}
      right={
        <Badge
          tone="info"
          label={
            effectiveTtlSeconds()
              ? t("memIdleNote", { d: formatTtl(effectiveTtlSeconds()) })
              : t("pinned")
          }
        />
      }
    >
      <Select
        testID="model-ttl-preset-select"
        value={preset()}
        options={[
          ...TTL_PRESET_SECONDS.map((n) => ({ value: String(n), label: formatTtl(n) })),
          { value: "0", label: t("neverPin") },
          { value: "custom", label: t("setTtlCustomTag") + "…" },
        ]}
        onChange={(v) => {
          if (v === "custom") {
            const u = unit();
            const val = value();
            draft.set({ seq: modelSeq, id: selectedModel().id, unit: u, value: val });
            if (!effectiveTtlSeconds()) apply(ttlSeconds());
          } else {
            draft.set(null);
            apply(Number(v));
          }
        }}
      />
      <If when={preset() === "custom"}>
        <View class="flex-row gap-2 items-center">
          <View class="min-w-0 flex-1">
            <Input
              testID="model-ttl-custom-value"
              accessibilityLabel={t("ttlTitle")}
              value={value()}
              onChange={(v) => custom(v, unit())}
            />
          </View>
          <View class="w-20">
            <Select
              testID="model-ttl-custom-unit"
              value={unit()}
              options={[
                { value: "s", label: t("unitSec") },
                { value: "m", label: t("unitMin") },
                { value: "h", label: t("unitHr") },
                { value: "d", label: t("unitDay") },
              ]}
              onChange={(u) => custom(value(), u as Unit)}
            />
          </View>
        </View>
      </If>
      <Text class="text-[10.5px] text-muted-foreground">{t("ttlHint")}</Text>
    </Card>
  );
}

export function ConfigTab() {
  const caps = () => getModelCapabilities(selectedModel());
  const rec = recommendation;
  const tuning = () => activeTuning();
  const mem = () => recommendation().active.memory;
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

  const concurrencyOptions: SelectOption[] = [1, 2, 4, 8].map((n) => ({
    value: String(n),
    label: String(n),
  }));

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

  const goalOptions = (): { value: WorkloadGoal; label: string; testID: string }[] => [
    { value: "solo", label: t("goalSolo"), testID: "goal-solo" },
    { value: "balanced", label: t("goalBalanced"), testID: "goal-balanced" },
    { value: "context", label: t("goalContext"), testID: "goal-context" },
    { value: "throughput", label: t("goalThroughput"), testID: "goal-throughput" },
  ];

  return (
    <View class="gap-2.5">
      <If when={isSelectedModelDirty()}>
        <View class="flex-row gap-2 items-center rounded-lg bg-warning-soft p-2">
          <Text class="flex-1 min-w-0 text-[11px] text-warning">{t("configDirty")}</Text>
          <Button
            testID="model-config-apply-btn"
            size="xs"
            label={t("applyRestart")}
            onPress={() => void restartServer()}
          />
        </View>
      </If>
      <If when={caps().isChat}>
        <Card
          title={t("workload")}
          right={
            <Button
              testID="apply-recommended-btn"
              size="xs"
              variant="ghost"
              label={t("btnApplyRec")}
              onPress={applyRecommendedConfig}
            />
          }
        >
          <SegmentedControl
            value={workloadGoal()}
            options={goalOptions()}
            onChange={setWorkloadGoal}
          />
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
          <Text
            class="text-[11px] tabular-nums text-muted-foreground"
            classList={{
              "text-warning": memFitNote().tone === "warning",
              "text-danger": memFitNote().tone === "danger",
            }}
          >
            {memFitNote().text}
          </Text>
          <Text class="text-[11px] tabular-nums text-foreground">
            {t("recEst", {
              decode: rec().active.decodeTps,
              prefill: rec().active.prefillTps,
              ttft: rec().active.ttftMs,
            })}
          </Text>
        </Card>
      </If>
      <If when={caps().supportsContext}>
        <Card title={t("parameters")}>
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

          <If when={caps().supportsConcurrency}>
            <View class="flex-row items-center justify-between gap-2">
              <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">{t("setMaxConc")}</Text>
              <View class="w-24 shrink-0">
                <Select
                  testID="concurrency-select"
                  value={String(tuning().maxConcurrency)}
                  options={concurrencyOptions}
                  onChange={(v) => updateTuning({ maxConcurrency: Number(v) })}
                />
              </View>
            </View>
          </If>
          <If when={caps().supportsVisionToggle}>
            <Switch
              testID="no-vision-switch"
              checked={tuning().noVision}
              label={t("setNoVision")}
              onChange={(c) => updateTuning({ noVision: c })}
            />
          </If>
          <If when={caps().supportsQwenKnobs}>
            <View class="gap-2 pt-2 border-t border-border">
              <View class="flex-row items-center justify-between gap-2">
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">
                  {t("tensaProfile")}
                </Text>
                <View class="w-32 shrink-0">
                  <Select
                    testID="tensa-profile-select"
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
                        tensaPleResident:
                          caps().supportsPleResident && profile === "native" && ramGb >= 64,
                      });
                    }}
                  />
                </View>
              </View>

              <Switch
                testID="tensa-mtp-switch"
                checked={tuning().tensaMtp}
                label={t("tensaMtp")}
                onChange={(c) => updateTuning({ tensaMtp: c })}
              />

              <If when={tuning().tensaMtp}>
                <View class="flex-row items-center justify-between gap-2">
                  <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">
                    {t("tensaMtpDepth")}
                  </Text>
                  <View class="w-24 shrink-0">
                    <Select
                      testID="tensa-mtp-depth-select"
                      value={String(tuning().tensaMtpDepth)}
                      options={[
                        { value: "1", label: "K = 1" },
                        { value: "2", label: "K = 2" },
                        { value: "3", label: "K = 3" },
                      ]}
                      onChange={(v) => updateTuning({ tensaMtpDepth: Number(v) as 1 | 2 | 3 })}
                    />
                  </View>
                </View>
              </If>

              <View class="flex-row items-center justify-between gap-2">
                <Text class="min-w-0 flex-1 text-[11.5px] text-foreground">
                  {t("tensaDenseBits")}
                </Text>
                <View class="w-36 shrink-0">
                  <Select
                    testID="tensa-dense-bits-select"
                    value={tuning().tensaDenseBits}
                    options={[
                      { value: "native", label: "native (8b)" },
                      { value: "6", label: "6-bit" },
                      { value: "4", label: "4-bit" },
                    ]}
                    onChange={(v) => updateTuning({ tensaDenseBits: v as "native" | "6" | "4" })}
                  />
                </View>
              </View>

              <If when={caps().supportsPleResident}>
                <Switch
                  testID="tensa-ple-switch"
                  checked={tuning().tensaPleResident}
                  label={t("tensaPleRes")}
                  onChange={(c) => updateTuning({ tensaPleResident: c })}
                />
              </If>
            </View>
          </If>
        </Card>
      </If>
      <TtlEditor />
    </View>
  );
}
