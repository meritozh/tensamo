import { Text, View } from "nsh";
import { Select as BaseSelect, type SelectItem } from "nsh/base";
import { Icon } from "./Icon";

export interface SelectOption {
  value: string;
  label: string;
  group?: string;
  disabled?: boolean;
}

export interface SelectProps {
  value: string;
  options: SelectOption[];
  placeholder?: string;
  disabled?: boolean;
  testID?: string;
  accessibilityLabel?: string;
  onChange: (value: string) => void;
}

export function Select(props: SelectProps) {
  const items = (): SelectItem[] =>
    props.options.map((o) => ({
      value: o.value,
      title: o.label,
      group: o.group,
      disabled: o.disabled,
    }));

  const currentLabel = () =>
    props.options.find((o) => o.value === props.value)?.label ??
    props.placeholder ??
    props.value;

  return (
    <BaseSelect
      items={items()}
      value={props.value}
      disabled={props.disabled}
      testID={props.testID}
      accessibilityLabel={props.accessibilityLabel ?? props.placeholder ?? "Select"}
      onChange={({ value }) => {
        if (value !== null) props.onChange(value);
      }}
      popupClass="max-h-60 rounded-(--radius-card) border border-border bg-popover p-1"
      listClass="gap-0.5"
      itemClass="rounded-md px-2.5 py-1.5 text-xs text-popover-foreground hover:bg-secondary selected:bg-secondary selected:font-semibold"
      groupClass="px-2 pt-1.5 pb-0.5 text-[10px] font-semibold text-muted-foreground"
      trigger={
        <View class="h-7 w-full flex-row items-center justify-between gap-2 rounded-(--radius-control) border border-border bg-card px-2.5 hover:bg-secondary">
          <Text class="min-w-0 flex-1 truncate text-[11.5px] font-medium text-foreground">
            {currentLabel()}
          </Text>
          <View class="shrink-0">
            <Icon name="chevron-down" size="xs" tone="muted" />
          </View>
        </View>
      }
    />
  );
}
