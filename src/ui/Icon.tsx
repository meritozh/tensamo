import { Image } from "nsh";
import spark from "../../assets/icons/spark.svg";
import chevronDown from "../../assets/icons/chevron-down.svg";
import arrowLeft from "../../assets/icons/arrow-left.svg";
import settings from "../../assets/icons/settings.svg";
import sun from "../../assets/icons/sun.svg";
import moon from "../../assets/icons/moon.svg";
import fileText from "../../assets/icons/file-text.svg";
import gauge from "../../assets/icons/gauge.svg";
import power from "../../assets/icons/power.svg";
import cpu from "../../assets/icons/cpu.svg";
import zap from "../../assets/icons/zap.svg";
import copy from "../../assets/icons/copy.svg";
import check from "../../assets/icons/check.svg";
import lock from "../../assets/icons/lock.svg";
import terminal from "../../assets/icons/terminal.svg";
import refresh from "../../assets/icons/refresh.svg";
import play from "../../assets/icons/play.svg";
import square from "../../assets/icons/square.svg";
import flame from "../../assets/icons/flame.svg";
import globe from "../../assets/icons/globe.svg";
import hardDrive from "../../assets/icons/hard-drive.svg";
import alert from "../../assets/icons/alert.svg";

const ICONS = {
  spark,
  "chevron-down": chevronDown,
  "arrow-left": arrowLeft,
  settings,
  sun,
  moon,
  "file-text": fileText,
  gauge,
  power,
  cpu,
  zap,
  copy,
  check,
  lock,
  terminal,
  refresh,
  play,
  square,
  flame,
  globe,
  "hard-drive": hardDrive,
  alert,
} as const;

export type IconName = keyof typeof ICONS;

export type IconTone =
  | "default"
  | "muted"
  | "primary"
  | "success"
  | "warning"
  | "danger"
  | "info"
  | "claude";

const TONE_CLASS: Record<IconTone, string> = {
  default: "tint-foreground",
  muted: "tint-muted-foreground",
  primary: "tint-primary-foreground",
  success: "tint-success",
  warning: "tint-warning",
  danger: "tint-danger",
  info: "tint-info",
  claude: "tint-claude",
};

const SIZE_CLASS: Record<"xs" | "sm" | "md" | "lg", string> = {
  xs: "size-3",
  sm: "size-3.5",
  md: "size-4",
  lg: "size-5",
};

export interface IconProps {
  name: IconName;
  size?: "xs" | "sm" | "md" | "lg";
  tone?: IconTone;
}

export function Icon(props: IconProps) {
  return (
    <Image
      src={ICONS[props.name]}
      class={`${SIZE_CLASS[props.size ?? "md"]} ${TONE_CLASS[props.tone ?? "default"]}`}
    />
  );
}
