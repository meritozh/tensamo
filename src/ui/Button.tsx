import { Text } from "nsh";
import { Button as BaseButton, Tooltip } from "nsh/base";
import { Icon, type IconName, type IconTone } from "./Icon";
import { EASE, MOTION, SPRING } from "./motion";

export type ButtonVariant = "primary" | "secondary" | "outline" | "ghost" | "danger";
export type ButtonSize = "xs" | "sm" | "md";

export interface ButtonProps {
  label?: string;
  icon?: IconName;
  variant?: ButtonVariant;
  size?: ButtonSize;
  disabled?: boolean;
  busy?: boolean;
  fullWidth?: boolean;
  tooltip?: string;
  testID?: string;
  accessibilityLabel?: string;
  onPress?: () => void;
}

const VARIANT_BG: Record<ButtonVariant, string> = {
  primary: "bg-primary hover:opacity-90",
  secondary: "bg-secondary hover:bg-accent",
  outline: "bg-card border border-border hover:bg-secondary",
  ghost: "bg-transparent hover:bg-secondary",
  danger: "bg-destructive hover:opacity-90",
};

const VARIANT_TEXT: Record<ButtonVariant, string> = {
  primary: "text-primary-foreground",
  secondary: "text-secondary-foreground",
  outline: "text-foreground",
  ghost: "text-foreground",
  danger: "text-destructive-foreground",
};

const VARIANT_ICON_TONE: Record<ButtonVariant, IconTone> = {
  primary: "primary",
  secondary: "default",
  outline: "default",
  ghost: "default",
  danger: "primary",
};

const SIZE_STYLE: Record<ButtonSize, string> = {
  xs: "h-6 px-2 gap-1 rounded-(--radius-control)",
  sm: "h-7 px-2.5 gap-1.5 rounded-(--radius-control)",
  md: "h-8 px-3 gap-1.5 rounded-(--radius-control)",
};

const TEXT_SIZE: Record<ButtonSize, string> = {
  xs: "text-[11px] font-medium",
  sm: "text-xs font-medium",
  md: "text-[12.5px] font-semibold",
};

function renderTooltip(text: string) {
  return (
    <Tooltip
      class="rounded-md border border-border bg-popover px-2 py-1 transition duration-150 motion-reduce:transition-none"
      style={{
        boxShadow: "0 4px 12px rgb(0 0 0 / 0.16)",
        transitionTimingFunction: EASE.out,
      }}
      startingClass="opacity-0 scale-95 translate-y-0.5"
      endingClass="opacity-0 scale-95"
    >
      <Text class="text-[11px] text-popover-foreground">{text}</Text>
    </Tooltip>
  );
}

export function Button(props: ButtonProps) {
  const variant = () => props.variant ?? "secondary";
  const size = () => props.size ?? "md";
  return (
    <BaseButton
      disabled={props.disabled}
      busy={props.busy}
      testID={props.testID}
      accessibilityLabel={props.accessibilityLabel ?? props.label}
      tooltip={props.tooltip ? renderTooltip(props.tooltip) : undefined}
      onPress={() => props.onPress?.()}
      class={`flex-row items-center justify-center ${VARIANT_BG[variant()]} ${SIZE_STYLE[size()]} ${MOTION.pressClass} disabled:opacity-45`}
      classList={{ "min-w-0 flex-1": Boolean(props.fullWidth) }}
      style={{ transitionTimingFunction: SPRING.snappy }}
    >
      <If when={props.icon}>
        {(name) => <Icon name={name()} size={size() === "xs" ? "xs" : "sm"} tone={VARIANT_ICON_TONE[variant()]} />}
      </If>
      <If when={props.label}>
        {(lbl) => <Text class={`${TEXT_SIZE[size()]} ${VARIANT_TEXT[variant()]}`}>{lbl()}</Text>}
      </If>
    </BaseButton>
  );
}

export interface IconButtonProps {
  icon: IconName;
  tooltip?: string;
  active?: boolean;
  disabled?: boolean;
  tone?: IconTone;
  testID?: string;
  accessibilityLabel: string;
  onPress?: () => void;
}

export function IconButton(props: IconButtonProps) {
  return (
    <BaseButton
      disabled={props.disabled}
      testID={props.testID}
      accessibilityLabel={props.accessibilityLabel}
      tooltip={props.tooltip ? renderTooltip(props.tooltip) : undefined}
      onPress={() => props.onPress?.()}
      class={`size-7 items-center justify-center rounded-full hover:bg-secondary ${MOTION.pressClass} disabled:opacity-40`}
      classList={{ "bg-secondary": Boolean(props.active) }}
      style={{ transitionTimingFunction: SPRING.snappy }}
    >
      <Icon name={props.icon} size="sm" tone={props.tone ?? "muted"} />
    </BaseButton>
  );
}
