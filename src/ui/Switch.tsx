import { Text, View } from "nsh";
import { Switch as BaseSwitch } from "nsh/base";
import { EASE, SPRING } from "./motion";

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
    <BaseSwitch
      checked={props.checked}
      disabled={props.disabled}
      testID={props.testID}
      hitSlop={6}
      accessibilityLabel={props.label ?? "Toggle"}
      onChange={({ checked }) => props.onChange(checked)}
      class="w-full flex-row-reverse items-center justify-between gap-3"
      trackClass="h-5 w-9 shrink-0 justify-center rounded-full bg-input p-0.5 transition-colors duration-200 hover:bg-input/80 checked:bg-primary checked:hover:opacity-90 disabled:opacity-45 motion-reduce:transition-none"
      trackStyle={{ transitionTimingFunction: EASE.out }}
      thumbClass="size-4 rounded-full bg-white shadow-sm transition duration-200 origin-left active:scale-x-125 checked:translate-x-4 checked:bg-primary-foreground checked:origin-right motion-reduce:transition-none"
      thumbStyle={{ transitionTimingFunction: SPRING.switchThumb }}
    >
      <If when={props.label}>
        <View class="min-w-0 flex-1 gap-0.5">
          <Text class="text-[12px] font-medium text-foreground">{props.label}</Text>
          <If when={props.description}>
            {(d) => <Text class="text-[10.5px] text-muted-foreground">{d()}</Text>}
          </If>
        </View>
      </If>
    </BaseSwitch>
  );
}
