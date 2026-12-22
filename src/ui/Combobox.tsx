import { Text, View, signal } from "nsh";
import {
  Combobox as BaseCombobox,
  type OpenChangeReason,
  type SelectEntry,
  type SelectItem,
} from "nsh/base";
import { Icon } from "./Icon";
import { EASE, SPRING } from "./motion";

export interface ComboboxOption {
  value: string;
  label: string;
  subtitle?: string;
  group?: string;
  disabled?: boolean;
}

export interface ComboboxProps {
  value: string;
  query: string;
  options: ComboboxOption[];
  placeholder?: string;
  disabled?: boolean;
  monospace?: boolean;
  emptyText?: string;
  testID?: string;
  inputTestID?: string;
  accessibilityLabel?: string;
  onQueryChange: (query: string) => void;
  onSelect: (value: string) => void;
  onOpenChange?: (open: boolean, reason: OpenChangeReason) => void;
}

export function Combobox(props: ComboboxProps) {
  const isOpen = signal(false);

  const items = (): SelectItem[] =>
    props.options.map((o) => ({
      value: o.value,
      title: o.label,
      group: o.group,
      disabled: o.disabled,
    }));

  const subtitleByValue = (val: string) =>
    props.options.find((o) => o.value === val)?.subtitle;

  return (
    <BaseCombobox
      items={items()}
      value={props.value ? [props.value] : []}
      query={props.query}
      filterable={false}
      placeholder={props.placeholder}
      disabled={props.disabled}
      testID={props.testID}
      inputTestID={props.inputTestID}
      accessibilityLabel={props.accessibilityLabel ?? props.placeholder ?? "Combobox"}
      onQueryChange={({ query }) => props.onQueryChange(query)}
      onChange={({ value }) => {
        const picked = value[0];
        if (picked !== undefined) {
          props.onSelect(picked);
        }
      }}
      onOpenChange={({ open, reason }) => {
        isOpen.set(open);
        props.onOpenChange?.(open, reason);
      }}
      class="h-8 w-full flex-row items-center rounded-(--radius-control) border border-border bg-card pl-2.5 pr-1 gap-1 transition-colors duration-150 motion-reduce:transition-none"
      classList={{ "border-ring": isOpen() }}
      inputClass={`min-w-0 flex-1 h-full bg-transparent text-[11.5px] font-medium text-foreground${props.monospace ? " font-mono" : ""}`}
      popupClass="max-h-64 rounded-(--radius-card) border border-border bg-popover p-1 origin-top transition duration-150 motion-reduce:transition-none"
      popupStyle={{
        boxShadow: "0 10px 28px rgb(0 0 0 / 0.18)",
        transitionTimingFunction: EASE.out,
      }}
      popupStartingClass="opacity-0 scale-95 -translate-y-1"
      popupEndingClass="opacity-0 scale-95 -translate-y-1"
      listClass="gap-0.5"
      itemClass="group rounded-md px-2.5 py-1.5 text-popover-foreground transition-colors duration-100 hover:bg-secondary focus:bg-secondary selected:bg-secondary motion-reduce:transition-none"
      groupClass="px-2 pt-1.5 pb-0.5 text-[10px] font-semibold text-muted-foreground"
      renderItem={(entry: SelectEntry) => {
        const sub = subtitleByValue(entry.value);
        return (
          <View class="min-w-0 gap-0.5">
            <Text class="truncate text-[11.5px] font-medium text-popover-foreground group-selected:font-semibold">
              {entry.title}
            </Text>
            <If when={sub}>
              {(s) => (
                <Text class="truncate text-[10px] font-mono text-muted-foreground">{s()}</Text>
              )}
            </If>
          </View>
        );
      }}
      empty={
        <If when={props.emptyText}>
          {(msg) => (
            <View class="px-2.5 py-2">
              <Text class="text-[11px] text-muted-foreground">{msg()}</Text>
            </View>
          )}
        </If>
      }
      triggerButton={
        <View
          testID={props.testID ? `${props.testID}-trigger` : undefined}
          class="size-6 shrink-0 items-center justify-center rounded-md hover:bg-secondary"
        >
          <View
            class="transition duration-200 motion-reduce:transition-none"
            style={{
              rotate: isOpen() ? "180deg" : "0deg",
              transitionTimingFunction: SPRING.chevron,
            }}
          >
            <Icon name="chevron-down" size="xs" tone="muted" />
          </View>
        </View>
      }
    />
  );
}
