import { View } from "nsh";

export type BarTone = "normal" | "warning" | "danger" | "info";

const FILLED_CLASS: Record<BarTone, string> = {
  normal: "bg-primary",
  warning: "bg-warning",
  danger: "bg-danger",
  info: "bg-info",
};

const SEGMENTS = Array.from({ length: 30 }, (_, i) => i);

export interface SegmentedBarProps {
  /** Fraction from 0 to 1. */
  ratio: number;
  tone?: BarTone;
  thin?: boolean;
}

/** Syntha-style 30-segment bar for GPU memory and disk cache residency. */
export function SegmentedBar(props: SegmentedBarProps) {
  const filledCount = () =>
    Math.max(0, Math.min(30, Math.round(Math.max(0, Math.min(1, props.ratio)) * 30)));
  const tone = () => props.tone ?? "normal";

  return (
    <View class="flex-row items-center gap-[2px]">
      <Each of={SEGMENTS}>
        {(idx) => (
          <View
            class={`flex-1 rounded-[2px] transition-colors duration-200 motion-reduce:transition-none ${
              idx() < filledCount() ? FILLED_CLASS[tone()] : "bg-muted"
            }`}
            classList={{
              "h-2.5": !props.thin,
              "h-1.5": Boolean(props.thin),
            }}
          />
        )}
      </Each>
    </View>
  );
}
