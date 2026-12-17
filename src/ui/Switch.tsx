import { Text, View } from "nsh";
import { Switch as BaseSwitch } from "nsh/base";

export interface SwitchProps {
  checked: boolean;
  disabled?: boolean;
  label?: string;
  description?: string;
  testID?: string;
  onChange: (checked: boolean) => void;
}

export function Switch(props: SwitchProps) {
  return (
    <View class="flex-row items-center justify-between gap-3">
      <If when={props.label}>
        <View class="flex-1 gap-0.5">
          <Text class="text-[12px] font-medium text-foreground">{props.label}</Text>
          <If when={props.description}>
            {(d) => <Text class="text-[10.5px] text-muted-foreground">{d()}</Text>}
          </If>
        </View>
      </If>
      <BaseSwitch
        checked={props.checked}
        disabled={props.disabled}
        testID={props.testID}
        accessibilityLabel={props.label ?? "Toggle"}
        onChange={({ checked }) => props.onChange(checked)}
        trackClass="h-5 w-9 rounded-full bg-input p-0.5 checked:bg-primary disabled:opacity-45"
        thumbClass="size-4 rounded-full bg-card"
      />
    </View>
  );
}
