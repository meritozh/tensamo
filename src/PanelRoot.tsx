import { Text, View } from "nsh";
import { MainPanel } from "./screens/MainPanel";
import { SettingsScreen } from "./screens/SettingsScreen";
import { LogsScreen } from "./screens/LogsScreen";
import { currentScreen, initStore, noticeText } from "./store/appStore";

export interface PanelRootProps {
  onDismiss?: () => void;
}

export function PanelRoot(props: PanelRootProps) {
  initStore();
  return (
    <View
      class="relative flex-1 overflow-hidden rounded-xl border border-border bg-background"
      onKeyDown={(e) => {
        if (e.key === "Escape") props.onDismiss?.();
      }}
    >
      <If when={currentScreen() === "main"}>
        <MainPanel />
      </If>
      <If when={currentScreen() === "settings"}>
        <SettingsScreen />
      </If>
      <If when={currentScreen() === "logs"}>
        <LogsScreen />
      </If>

      <If when={noticeText()}>
        {(msg) => (
          <View
            testID="floating-toast"
            style={{
              position: "absolute",
              top: 52,
              left: 10,
              right: 10,
              zIndex: 100,
              pointerEvents: "none",
              alignItems: "center",
            }}
          >
            <View
              class="max-w-full rounded-(--radius-control) border border-info/40 bg-popover px-3 py-1.5"
              style={{ boxShadow: "0 6px 18px rgb(0 0 0 / 0.18)" }}
            >
              <Text class="text-[11px] font-medium text-info">{msg()}</Text>
            </View>
          </View>
        )}
      </If>
    </View>
  );
}
