import { View, effect } from "nsh";
import { NavPage, NavStack, createNavStack } from "nsh/base";
import { MainPanel } from "./screens/MainPanel";
import { SettingsScreen } from "./screens/SettingsScreen";
import { LogsScreen } from "./screens/LogsScreen";
import { FloatingToast } from "./ui";
import {
  currentScreen,
  initStore,
  noticeText,
  setScreen,
  type ScreenId,
} from "./store/appStore";

export interface PanelRootProps {
  onDismiss?: () => void;
}

export function PanelRoot(props: PanelRootProps) {
  initStore();

  const initial = currentScreen();
  const nav = createNavStack<ScreenId>(
    initial === "main" ? ["main"] : ["main", initial],
  );
  let prevDepth = nav.routes().length;
  let lastPopAt = 0;

  effect(() => {
    const target = currentScreen();
    const routes = nav.routes();
    const top = routes[routes.length - 1] ?? "main";
    if (target === top) return;
    if (target === "main") {
      if (routes.length > 1) nav.popToRoot();
    } else if (routes.length === 1) {
      nav.push(target);
    } else {
      nav.replace(target);
    }
  });

  const renderScreen = (route: ScreenId) => {
    if (route === "settings") return <SettingsScreen />;
    if (route === "logs") return <LogsScreen />;
    return <MainPanel />;
  };

  return (
    <View
      class="relative flex-1 overflow-hidden rounded-xl border border-border bg-background"
      onKeyDown={(e) => {
        if (
          e.key === "Escape" &&
          currentScreen() === "main" &&
          Date.now() - lastPopAt > 120
        ) {
          props.onDismiss?.();
        }
      }}
    >
      <NavStack
        state={nav}
        testID="panel-nav"
        class="flex-1"
        onChange={({ routes }) => {
          if (routes.length < prevDepth) {
            lastPopAt = Date.now();
          }
          prevDepth = routes.length;
          const top = routes[routes.length - 1] ?? "main";
          if (top !== currentScreen()) {
            setScreen(top);
          }
        }}
      >
        {(route) => (
          <NavPage
            testID={`page-${route}`}
            animation="slide"
            contentBackground={false}
            class="flex-1 bg-background"
          >
            {renderScreen(route)}
          </NavPage>
        )}
      </NavStack>

      <FloatingToast message={noticeText()} />
    </View>
  );
}
