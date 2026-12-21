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
      class="flex-row rounded-(--radius-control) bg-muted p-0.5 gap-0.5"
      indicatorClass="rounded-[6px] bg-card"
    >
      <Each of={props.options}>
        {(opt) => (
          <Tab
            testID={opt().testID}
            selected={props.value === opt().value}
            disabled={opt().disabled}
            onPress={() => props.onChange(opt().value)}
            class="min-w-0 flex-1 items-center justify-center rounded-[6px] py-1 px-1.5 selected:bg-card"
          >
            <Text
              class="max-w-full truncate text-[11px] font-medium text-muted-foreground"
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
