import {
  type Bounds,
  type Point,
  type Size,
  cleanup,
  colorScheme,
  effect,
  mount,
} from "nsh";
import { Application, Tray, Window, currentWindow, displays } from "nsh/desktop";
import trayIcon from "./assets/tray.svg";
import { PanelRoot } from "./src/PanelRoot";
import {
  activeEngine,
  availableUpdate,
  initStore,
  isServerRunning,
  launchAtLogin,
  promptAppUpdate,
  refreshHardwareAndModels,
  shutdownForQuit,
  startServer,
  stopServer,
  toggleLaunchAtLogin,
} from "./src/store/appStore";
import { resolvedLocale, t } from "./src/i18n";

const PANEL_SIZE: Size = { width: 396, height: 680 };

function anchorTopRight(size: Size): Point {
  const all = displays();
  const display = all.find((d) => d.primary) ?? all[0];
  if (!display) return { x: 12, y: 32 };
  const vis = display.visibleBounds;
  return {
    x: Math.max(vis.origin.x + 8, Math.round(vis.origin.x + vis.size.width - size.width - 12)),
    y: Math.round(vis.origin.y + 6),
  };
}

function anchorBelowIcon(iconBounds: Bounds, size: Size): Point {
  const all = displays();
  const display =
    all.find(
      (d) =>
        iconBounds.origin.x >= d.bounds.origin.x &&
        iconBounds.origin.x < d.bounds.origin.x + d.bounds.size.width,
    ) ?? all[0];

  const rawX = Math.round(iconBounds.origin.x + iconBounds.size.width / 2 - size.width / 2);
  const rawY = Math.round(iconBounds.origin.y + iconBounds.size.height + 6);
  if (!display) return { x: rawX, y: rawY };

  const vis = display.visibleBounds;
  const minX = vis.origin.x + 8;
  const maxX = vis.origin.x + vis.size.width - size.width - 8;
  const maxY = vis.origin.y + vis.size.height - size.height - 8;
  return {
    x: Math.max(minX, Math.min(rawX, maxX)),
    y: Math.max(vis.origin.y + 4, Math.min(rawY, maxY)),
  };
}

function AppShell() {
  initStore();
  const win = currentWindow();
  let lastTrayBounds: Bounds | null = null;
  let lastHideAt = 0;

  win.setBounds({ origin: anchorTopRight(PANEL_SIZE), size: PANEL_SIZE });

  const hidePanel = () => {
    lastHideAt = Date.now();
    win.hide();
  };

  const showPanelAt = (bounds: Bounds | null) => {
    if (bounds) lastTrayBounds = bounds;
    refreshHardwareAndModels();
    const target = lastTrayBounds
      ? anchorBelowIcon(lastTrayBounds, PANEL_SIZE)
      : anchorTopRight(PANEL_SIZE);
    win.setBounds({ origin: target, size: PANEL_SIZE });
    win.show();
    win.focus();
  };

  // True tray popover behavior: hide on close press or losing focus (clicking outside).
  win.on("closePress", hidePanel);
  win.on("focusChange", ({ focused }) => {
    if (!focused) hidePanel();
  });
  Application.on("reopen", () => showPanelAt(lastTrayBounds));

  // Clicking the tray toggles the panel directly under the menu-bar icon.
  const toggleFromTray = (bounds: Bounds | null) => {
    if (bounds) lastTrayBounds = bounds;
    const st = win.state();
    const visible = Boolean(st?.visible);
    if (visible) {
      hidePanel();
      return;
    }
    if (Date.now() - lastHideAt < 250) return;
    showPanelAt(bounds);
  };

  effect(() => {
    // Track theme & locale so menu-bar tooltip and context menu labels stay reactive.
    colorScheme();
    resolvedLocale();

    const running = isServerRunning();
    const eng = activeEngine() === "tensa" ? t("tensaName") : t("splashName");
    const visible = Boolean(win.state()?.visible);
    const pendingUpdate = availableUpdate();

    Tray.set({
      icon: trayIcon,
      tooltip: t("appName"),
      title: [],
      onClick: ({ bounds }) => toggleFromTray(bounds),
      menu: [
        {
          label: visible ? t("trayHide") : t("trayShow"),
          onSelect: () => toggleFromTray(null),
        },
        {
          label: running ? `${t("btnStop")} ${eng}` : `${t("btnStart")} ${eng}`,
          onSelect: () => (running ? stopServer(false) : startServer()),
        },
        { type: "separator" },
        {
          label: pendingUpdate
            ? t("trayUpdateReady", { v: pendingUpdate.version })
            : t("trayCheckUpdate"),
          onSelect: () => void promptAppUpdate(false),
        },
        {
          label: t("setLaunchLogin"),
          checked: launchAtLogin(),
          onSelect: () => void toggleLaunchAtLogin(!launchAtLogin()),
        },
        {
          label: t("btnQuit"),
          onSelect: () => {
            shutdownForQuit();
            Application.quit();
          },
        },
      ],
    });
  });

  cleanup(() => Tray.set(null));

  return <PanelRoot onDismiss={hidePanel} />;
}

mount(() => (
  <Window
    id="main"
    title="Tensamo"
    kind="popup"
    frame="none"
    transparent={true}
    defaultSize={PANEL_SIZE}
    resizable={false}
    movable={false}
    minimizable={false}
    maximizable={false}
    closable={false}
    closeOnPress={false}
    closeOnEscape={false}
    closeOnBlur={false}
    level="floating"
    taskbar={false}
    workspaces="all"
    shadow={true}
  >
    {AppShell}
  </Window>
));
