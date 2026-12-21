import { type JSX, Text, View } from "nsh";

export interface CardProps {
  title?: string;
  subtitle?: string;
  right?: JSX.Element;
  compact?: boolean;
  children?: JSX.Element;
}

export function Card(props: CardProps) {
  return (
    <View
      class="overflow-hidden rounded-(--radius-card) border border-border bg-card"
      classList={{
        "p-3 gap-2.5": !props.compact,
        "p-2.5 gap-2": Boolean(props.compact),
      }}
    >
      <If when={props.title || props.right}>
        <View class="flex-row items-center justify-between gap-2">
          <View class="min-w-0 flex-1 gap-0.5">
            <If when={props.title}>
              {(t) => <Text class="text-[12px] font-semibold text-foreground">{t()}</Text>}
            </If>
            <If when={props.subtitle}>
              {(s) => <Text class="text-[11px] text-muted-foreground">{s()}</Text>}
            </If>
          </View>
          <If when={props.right}>{(r) => <View class="shrink-0">{r()}</View>}</If>
        </View>
      </If>
      {props.children}
    </View>
  );
}
