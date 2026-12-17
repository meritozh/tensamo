/** Motion tokens shared across Tensamo controls and screens. */
export const MOTION = {
  instant: 120,
  fast: 180,
  base: 240,
  slow: 360,
  pressClass: "transition duration-150 active:scale-[0.97] motion-reduce:active:scale-100",
  cardEnterClass: "transition duration-200",
} as const;
