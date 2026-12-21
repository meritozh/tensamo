import { Input as BaseInput } from "nsh/base";

export interface InputProps {
  value: string;
  placeholder?: string;
  disabled?: boolean;
  readonly?: boolean;
  masked?: boolean;
  monospace?: boolean;
  testID?: string;
  accessibilityLabel?: string;
  onChange?: (value: string) => void;
  onSubmit?: (text: string) => void;
}

export function Input(props: InputProps) {
  return (
    <BaseInput
      value={props.value}
      placeholder={props.placeholder}
      disabled={props.disabled}
      readonly={props.readonly}
      masked={props.masked}
      testID={props.testID}
      accessibilityLabel={props.accessibilityLabel ?? props.placeholder}
      onChange={({ value }) => props.onChange?.(value)}
      onSubmit={({ text }) => props.onSubmit?.(text)}
      class="h-7 w-full rounded-(--radius-control) border border-border bg-card px-2.5 text-[12px] text-foreground transition-colors duration-150 focus:border-ring motion-reduce:transition-none"
      classList={{ "font-mono": Boolean(props.monospace) }}
    />
  );
}
