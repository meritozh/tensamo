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
  derivedPhase,
  initStore,
  isServerRunning,
  launchAtLogin,
  liveMetrics,
  refreshHardwareAndModels,
  runMeasureBenchmark,
  selectedModel,
  startServer,
  stopServer,
  toggleLaunchAtLogin,
} from "./src/store/appStore";
import { resolvedLocale, t } from "./src/i18n";

const PANEL_SIZE: Size = { width: 396, height: 680 };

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
  let lastHideAt = 0;

  // Closing hides back to the menu bar instead of quitting.
  win.on("closePress", () => {
    lastHideAt = Date.now();
    win.hide();
  });

  // Clicking the tray toggles the panel under the menu-bar icon cleanly.
  const toggleFromTray = (bounds: Bounds | null) => {
    const st = win.state();
    const visible = Boolean(st?.visible);
    if (visible) {
      lastHideAt = Date.now();
      win.hide();
      return;
    }
    if (Date.now() - lastHideAt < 250) return;
    refreshHardwareAndModels();
    if (bounds) {
      win.setBounds({ origin: anchorBelowIcon(bounds, PANEL_SIZE) });
    }
    win.show();
    win.focus();
  };

  effect(() => {
    // Track theme & locale so menu-bar title and menu labels stay reactive.
    colorScheme();
    resolvedLocale();

    const phase = derivedPhase();
    const running = isServerRunning();
    const m = liveMetrics();
    const eng = activeEngine() === "tensa" ? t("tensaName") : t("splashName");
    const liveSpeed = m.liveDecodeTps > 0 ? m.liveDecodeTps : m.avgDecodeTps;
    const titleRuns =
      running && liveSpeed > 0
        ? [{ text: `${Math.round(liveSpeed)} tok/s` }]
        : phase === "loading"
          ? [{ text: "…" }]
          : [];

    const tooltip = running
      ? `${t("appName")} — ${eng} · ${selectedModel().name}${
          liveSpeed > 0 ? ` (${liveSpeed.toFixed(1)} tok/s)` : ""
        }`
      : `${t("appName")} — ${eng} (${t("phaseStopped")})`;

    Tray.set({
      icon: trayIcon,
      tooltip,
      title: titleRuns,
      titlePlacement: "right",
      onClick: ({ bounds }) => toggleFromTray(bounds),
      menu: [
        {
          label: win.state()?.visible ? "Hide Tensamo" : "Show Tensamo",
          onSelect: () => toggleFromTray(null),
        },
        {
          label: running ? `${t("btnStop")} ${eng}` : `${t("btnStart")} ${eng}`,
          onSelect: () => (running ? stopServer(false) : startServer()),
        },
        {
          label: t("btnMeasure"),
          disabled: !running,
          onSelect: () => void runMeasureBenchmark(),
        },
        { type: "separator" },
        {
          label: t("setLaunchLogin"),
          checked: launchAtLogin(),
          onSelect: () => void toggleLaunchAtLogin(!launchAtLogin()),
        },
        {
          label: t("btnQuit"),
          onSelect: () => {
            stopServer(false);
            Application.quit();
          },
        },
      ],
    });
  });

  cleanup(() => Tray.set(null));

  return <PanelRoot />;
}

mount(() => (
  <Window
    id="main"
    title="Tensamo"
    defaultSize={PANEL_SIZE}
    resizable={false}
    maximizable={false}
    closeOnPress={false}
    level="floating"
  >
    {AppShell}
  </Window>
));
