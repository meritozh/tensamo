import { View } from "nsh";
import { MainPanel } from "./screens/MainPanel";
import { SettingsScreen } from "./screens/SettingsScreen";
import { LogsScreen } from "./screens/LogsScreen";
import { currentScreen, initStore } from "./store/appStore";

export function PanelRoot() {
  initStore();
  return (
    <View class="flex-1 bg-background">
      <If when={currentScreen() === "main"}>
        <MainPanel />
      </If>
      <If when={currentScreen() === "settings"}>
        <SettingsScreen />
      </If>
      <If when={currentScreen() === "logs"}>
        <LogsScreen />
      </If>
    </View>
  );
}
