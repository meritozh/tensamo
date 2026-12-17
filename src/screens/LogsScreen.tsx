import { Clipboard, Scroll, Text, View } from "nsh";
import { Button, IconButton } from "../ui";
import {
  clearLogs,
  engineLogs,
  refreshLogs,
  setScreen,
  showNotice,
} from "../store/appStore";
import { t } from "../i18n";

export function LogsScreen() {
  const copyAll = () => {
    const text = engineLogs().join("\n");
    if (!text) return;
    void Clipboard.writeText(text).then(() => showNotice(t("btnCopied")));
  };

  return (
    <View class="flex-1 bg-background">
      <View class="flex-row items-center justify-between gap-2 px-3 py-2.5 border-b border-border bg-card">
        <View class="flex-row items-center gap-2">
          <IconButton
            icon="arrow-left"
            testID="logs-back"
            accessibilityLabel={t("btnBack")}
            onPress={() => setScreen("main")}
          />
          <Text class="text-[13.5px] font-semibold text-foreground">{t("secLogs")}</Text>
        </View>
        <View class="flex-row items-center gap-1">
          <Button label={t("btnCopy")} variant="ghost" size="xs" onPress={copyAll} />
          <Button label={t("btnRefresh")} variant="ghost" size="xs" onPress={() => refreshLogs()} />
          <Button label={t("btnClear")} variant="ghost" size="xs" onPress={() => clearLogs()} />
        </View>
      </View>

      <Scroll class="flex-1" contentClass="p-2.5 gap-1">
        <If
          when={engineLogs().length > 0}
          else={
            <View class="p-4 items-center">
              <Text class="text-xs text-muted-foreground">{t("logsEmpty")}</Text>
            </View>
          }
        >
          <View class="rounded-(--radius-card) border border-border bg-card p-2.5 gap-1">
            <Each of={engineLogs()}>
              {(line) => (
                <Text class="text-[10.5px] font-mono text-foreground">{line()}</Text>
              )}
            </Each>
          </View>
        </If>
      </Scroll>
    </View>
  );
}
