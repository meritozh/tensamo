import { Text, View, reduceMotion } from "nsh";

export type BadgeTone = "neutral" | "success" | "warning" | "danger" | "info";

const BG: Record<BadgeTone, string> = {
  neutral: "bg-secondary",
  success: "bg-success-soft",
  warning: "bg-warning-soft",
  danger: "bg-danger-soft",
  info: "bg-info-soft",
};

const FG: Record<BadgeTone, string> = {
  neutral: "text-muted-foreground",
  success: "text-success",
  warning: "text-warning",
  danger: "text-danger",
  info: "text-info",
};

const DOT: Record<BadgeTone, string> = {
  neutral: "bg-muted-foreground",
  success: "bg-success",
  warning: "bg-warning",
  danger: "bg-danger",
  info: "bg-info",
};

export interface BadgeProps {
  label: string;
  tone?: BadgeTone;
  dot?: boolean;
  pulse?: boolean;
}

export function Badge(props: BadgeProps) {
  const tone = () => props.tone ?? "neutral";
  return (
    <View
      class={`shrink-0 flex-row items-center gap-1.5 rounded-full px-2 py-0.5 transition-colors duration-200 motion-reduce:transition-none ${BG[tone()]}`}
    >
      <If when={props.dot}>
        <View
          class={`size-1.5 rounded-full transition-colors duration-200 motion-reduce:transition-none ${DOT[tone()]}`}
          style={
            props.pulse && !reduceMotion()
              ? {
                  animationName: "pulse",
                  animationDuration: 1200,
                  animationIterationCount: "infinite",
                }
              : undefined
          }
        />
      </If>
      <Text
        class={`text-[10.5px] font-semibold tabular-nums transition-colors duration-200 motion-reduce:transition-none ${FG[tone()]}`}
      >
        {props.label}
      </Text>
    </View>
  );
}
