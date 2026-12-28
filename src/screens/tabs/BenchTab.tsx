import { Text, View } from "nsh";
import { Progress } from "nsh/base";
import { Badge, Button, Card } from "../../ui";
import {
  benchmarkState,
  currentModelBenchmarks,
  currentModelBenchError,
  selectedModel,
  recommendation,
  runMeasureBenchmark,
  runAutoTuneSweep,
  applyBestMeasuredConfig,
} from "../../store/appStore";
import { getModelCapabilities } from "../../engines/catalog";
import { formatBytes, t } from "../../i18n";
export function BenchTab() {
  const bench = benchmarkState;
  const measured = currentModelBenchmarks;
  const caps = () => getModelCapabilities(selectedModel());
  const running = () => bench().running && bench().activeModelId === selectedModel().id;
  const est = () => recommendation().active;
  return (
    <View class="gap-2.5">
      <Card title={caps().isAsr ? t("asrBench") : t("estimated")}>
        <Text class="text-[11px] text-muted-foreground tabular-nums">
          {caps().isChat
            ? t("recEst", {
                decode: est().decodeTps,
                prefill: est().prefillTps,
                ttft: est().ttftMs,
              })
            : caps().isAsr
              ? t("asrMedian", { memory: formatBytes(est().memory.totalBytes) })
              : t("speedNonChatNote")}
        </Text>
        <If when={caps().supportsChatBench || caps().supportsAsrBench}>
          <View class="flex-row items-center gap-1.5">
            <Button
              testID="measure-btn"
              label={running() ? t("btnRunningBench") : t("btnMeasure")}
              icon="gauge"
              variant="outline"
              size="sm"
              fullWidth
              disabled={bench().running}
              onPress={() => void runMeasureBenchmark()}
            />
            <If when={caps().supportsAutoTune}>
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
            </If>
          </View>
        </If>
        <If when={running()}>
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
        <If when={bench().running && !running()}>
          <Text testID="bench-other-running" class="text-[11px] text-muted-foreground truncate">
            {t("otherRunning", { id: bench().activeModelId ?? "" })}
          </Text>
        </If>
        <If when={currentModelBenchError()}>
          <Text
            testID="bench-error-banner"
            class="text-[11px] text-danger bg-danger-soft p-2 rounded"
          >
            {currentModelBenchError()}
          </Text>
        </If>
      </Card>
      <Card
        title={t("measuredTitle")}
        right={
          <If when={caps().isChat && measured().length > 0}>
            <Button
              testID="apply-best-btn"
              label={t("btnApplyBest")}
              variant="ghost"
              size="xs"
              icon="check"
              onPress={() => applyBestMeasuredConfig()}
            />
          </If>
        }
      >
        <If when={!measured().length}>
          <Text class="text-[11px] text-muted-foreground">{t("noResults")}</Text>
        </If>
        <Each of={measured().slice(0, 6)}>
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
                  {caps().isAsr
                    ? (item().latencyMs ?? item().ttftMs) + " ms"
                    : `${item().decodeTps.toFixed(1)} tok/s`}
                </Text>
                <Text class="min-w-0 flex-1 truncate text-right text-[10.5px] text-muted-foreground tabular-nums">
                  {caps().isAsr
                    ? formatBytes(item().memoryBytes)
                    : `${t("colPrefill")} ${item().prefillTps} · ${t("colTtft")} ${item().ttftMs}ms · ${formatBytes(item().memoryBytes)}`}
                </Text>
              </View>
            </View>
          )}
        </Each>
      </Card>
    </View>
  );
}
