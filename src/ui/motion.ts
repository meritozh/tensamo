import { LayoutAnimation, reduceMotion } from "nsh";

/** Spring physics presets shared across Tensamo controls and overlays. */
export const SPRING = {
  snappy: "spring(480, 32)",
  switchThumb: "spring(460, 30)",
  chevron: "spring(380, 28)",
  toast: { stiffness: 420, damping: 30 },
} as const;

/** Cubic-bezier easing curves for fades, tracks, and popups. */
export const EASE = {
  out: "cubic-bezier(0.22, 1, 0.36, 1)",
  inOut: "cubic-bezier(0.4, 0, 0.2, 1)",
} as const;

/** Motion tokens shared across Tensamo controls and screens. */
export const MOTION = {
  instant: 120,
  fast: 180,
  base: 240,
  slow: 360,
  pressClass:
    "transition duration-150 active:scale-[0.97] motion-reduce:transition-none motion-reduce:active:scale-100",
  subtlePressClass:
    "transition duration-150 active:scale-[0.985] motion-reduce:transition-none motion-reduce:active:scale-100",
  colorClass: "transition-colors duration-200 motion-reduce:transition-none",
  cardEnterClass: "transition duration-200 motion-reduce:transition-none",
} as const;

/** Smoothly animates conditional layout insertions, removals, and frame shifts. */
export function animateLayout() {
  if (reduceMotion()) return;
  try {
    LayoutAnimation.configureNext({
      duration: MOTION.base,
      create: { type: "easeOut", property: "opacity", duration: MOTION.fast },
      update: { type: "spring", stiffness: 360, damping: 32 },
      delete: { type: "easeIn", property: "opacity", duration: MOTION.instant },
    });
  } catch {}
}
