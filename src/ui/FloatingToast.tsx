import { Text, View, cleanup, createMotion, effect, signal } from "nsh";
import { MOTION, SPRING } from "./motion";

export interface FloatingToastProps {
  message: string;
}

/** Floating top toast overlay that animates in and out without shifting layout. */
export function FloatingToast(props: FloatingToastProps) {
  const visibleText = signal("");
  const toastMotion = createMotion({
    initial: { opacity: 0, translateY: -10, scale: 0.96 },
  });

  let toastGen = 0;
  let shown = false;

  effect(() => {
    const msg = props.message;
    if (msg) {
      const wasVisible = shown;
      toastGen += 1;
      shown = true;
      visibleText.set(msg);

      if (wasVisible) {
        toastMotion.translateY.set(-4);
        toastMotion.scale.set(0.98);
        void toastMotion.play({
          keyframes: {
            opacity: [0.85, 1],
            translateY: [-4, 0],
            scale: [0.98, 1],
          },
          spring: SPRING.toast,
        });
      } else {
        toastMotion.opacity.set(0);
        toastMotion.translateY.set(-10);
        toastMotion.scale.set(0.96);
        void toastMotion.play({
          keyframes: {
            opacity: [0, 1],
            translateY: [-10, 0],
            scale: [0.96, 1],
          },
          spring: SPRING.toast,
        });
      }
      return;
    }

    if (shown) {
      const gen = ++toastGen;
      void toastMotion
        .play({
          keyframes: {
            opacity: [1, 0],
            translateY: [0, -8],
            scale: [1, 0.96],
          },
          duration: MOTION.instant + 30,
          easing: "easeIn",
        })
        .then(() => {
          if (gen === toastGen) {
            shown = false;
            visibleText.set("");
          }
        });
    }
  });

  cleanup(() => toastMotion.stop());

  return (
    <If when={visibleText()}>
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
            style={{
              ...toastMotion.style,
              boxShadow: "0 6px 18px rgb(0 0 0 / 0.18)",
            }}
          >
            <Text class="text-[11px] font-medium text-info">{msg()}</Text>
          </View>
        </View>
      )}
    </If>
  );
}
