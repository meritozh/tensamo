import { Text } from "nsh";
import { Tab, Tabs } from "nsh/base";

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  disabled?: boolean;
  testID?: string;
}

export interface SegmentedControlProps<T extends string> {
  value: T;
  options: SegmentedOption<T>[];
  onChange: (value: T) => void;
}

export function SegmentedControl<T extends string>(props: SegmentedControlProps<T>) {
  return (
    <Tabs
      orientation="horizontal"
      class="flex-row rounded-(--radius-control) bg-muted p-0.5 gap-0.5"
      indicatorClass="inset-y-0.5 rounded-[6px] bg-card"
      indicatorStyle={{ boxShadow: "0 1px 2px rgb(0 0 0 / 0.08)" }}
    >
      <Each of={props.options}>
        {(opt) => (
          <Tab
            testID={opt().testID}
            selected={props.value === opt().value}
            disabled={opt().disabled}
            onPress={() => props.onChange(opt().value)}
            class="group min-w-0 flex-1 items-center justify-center rounded-[6px] py-1 px-1.5 transition duration-150 hover:bg-foreground/[0.04] active:scale-[0.97] motion-reduce:transition-none motion-reduce:active:scale-100"
          >
            <Text
              class="max-w-full truncate text-[11px] font-medium text-muted-foreground transition-colors duration-150 motion-reduce:transition-none"
              classList={{
                "text-foreground font-semibold": props.value === opt().value,
              }}
            >
              {opt().label}
            </Text>
          </Tab>
        )}
      </Each>
    </Tabs>
  );
}
