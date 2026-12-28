import { Text, View } from "nsh";
import { Badge, Button, Card, SpeedChart } from "../../ui";
import {
  activeTuning,
  selectedModelMetrics,
  selectedModel,
  selectedModelRuntimeState,
  isServerRunning,
  sendTestPrompt,
  effectiveTtlSeconds,
  setWorkspaceTab,
} from "../../store/appStore";
import { getModelCapabilities } from "../../engines/catalog";
import { formatBytes, formatTtl, t } from "../../i18n";

export function SpeedTab() {
  const m = selectedModelMetrics;
  const caps = () => getModelCapabilities(selectedModel());
  const summary = () => {
    const tuning = activeTuning();
    const parts = caps().isChat
      ? [
          tuning.maxContext ? Math.round(tuning.maxContext / 1024) + "K" : t("contextAuto"),
          ...(caps().supportsQwenKnobs ? [tuning.tensaProfile] : []),
        ]
      : [selectedModel().variant];
    if (caps().supportsMtp && tuning.tensaMtp) parts.push("MTP K=" + tuning.tensaMtpDepth);
    parts.push(
      effectiveTtlSeconds()
        ? t("memIdleNote", { d: formatTtl(effectiveTtlSeconds()) })
        : t("pinned"),
    );
    return parts;
  };
  return (
    <View class="gap-2.5">
      <Card
        title={caps().isAsr ? t("asrSpeed") : t("secSpeed")}
        right={
          <If when={caps().supportsTestPrompt}>
            <Button
              testID="test-prompt-btn"
              label={caps().isAsr ? t("testAsr") : t("btnTestPrompt")}
              icon="play"
              variant="ghost"
              size="xs"
              onPress={() => void sendTestPrompt()}
            />
          </If>
        }
      >
        <If
          when={isServerRunning()}
          else={<Text class="py-3 text-[11.5px] text-muted-foreground">{t("speedStopped")}</Text>}
        >
          <If when={caps().isChat}>
            <If
              when={m().completedRequests > 0 || m().liveDecodeTps > 0}
              else={<Text class="text-[11px] text-muted-foreground">{t("speedEmpty")}</Text>}
            >
              <View class="flex-row items-end justify-between gap-2">
                <View class="shrink-0 gap-0.5">
                  <Text class="text-[26px] font-semibold text-success tabular-nums">
                    {`${(m().liveDecodeTps || m().avgDecodeTps).toFixed(1)} tok/s`}
                  </Text>
                  <Text class="text-[10.5px] text-muted-foreground tabular-nums">
                    {m().activeRequests > 0
                      ? t("speedLiveNow", { avg: m().avgDecodeTps.toFixed(1) })
                      : t("recentAvg", { avg: m().avgDecodeTps.toFixed(1) })}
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
                  <If when={caps().supportsMtp && m().draftAcceptRate > 0}>
                    <Text class="text-[10.5px] text-muted-foreground tabular-nums">
                      {t("speedDraftAcc", { pct: Math.round(m().draftAcceptRate * 100) })}
                    </Text>
                  </If>
                </View>
              </View>
              <SpeedChart points={m().history} accessibilityLabel={t("secSpeed")} />
            </If>
          </If>
          <If when={caps().isAsr}>
            <View class="flex-row items-center gap-2">
              <Text class="min-w-0 flex-1 text-[24px] font-semibold text-success tabular-nums">
                {m().lastLatencyMs ? m().lastLatencyMs + " ms" : "—"}
              </Text>
              <Badge label={t("leases", { n: m().activeRequests })} tone="info" />
            </View>
            <If when={!m().lastLatencyMs}>
              <Text class="text-[11px] text-muted-foreground">{t("speedAsrEmpty")}</Text>
            </If>
          </If>
          <If
            when={caps().supportsTestPrompt}
            else={<Text class="text-[11px] text-muted-foreground">{t("speedNonChatNote")}</Text>}
          >
            <Text class="text-[11px] text-muted-foreground tabular-nums">
              {t("completed", { n: m().completedRequests }) +
                " · GPU " +
                formatBytes(selectedModelRuntimeState()?.allocatedBytes ?? 0)}
            </Text>
          </If>
        </If>
      </Card>
      <Card
        compact
        title={t("modelConfig")}
        right={
          <Button
            label={t("configure")}
            variant="ghost"
            size="xs"
            onPress={() => setWorkspaceTab("config")}
          />
        }
      >
        <View class="flex-row flex-wrap gap-1">
          <Each of={summary()}>
            {(pill) => (
              <View class="max-w-full rounded bg-secondary px-2 py-1">
                <Text class="truncate text-[11px] text-foreground tabular-nums">{pill()}</Text>
              </View>
            )}
          </Each>
        </View>
      </Card>
    </View>
  );
}
