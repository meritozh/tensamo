import { View } from "nsh";
import { Area, Line, Plot } from "nsh/base/plot";

export interface SpeedPoint {
  index: number;
  tps: number;
}

export interface SpeedChartProps {
  points: SpeedPoint[];
  accessibilityLabel?: string;
}

export function SpeedChart(props: SpeedChartProps) {
  const series = () => {
    if (props.points.length >= 2) return props.points;
    if (props.points.length === 1) {
      return [
        { index: 0, tps: props.points[0].tps },
        { index: 1, tps: props.points[0].tps },
      ];
    }
    return [
      { index: 0, tps: 0 },
      { index: 1, tps: 0 },
    ];
  };

  return (
    <View class="h-[52px] w-full overflow-hidden rounded-(--radius-control) bg-secondary/50">
      <Plot
        data={series()}
        x="index"
        y="tps"
        interactive={false}
        yScale={{ type: "linear" }}
        motion={{ update: { duration: 180 } }}
        accessibilityLabel={props.accessibilityLabel ?? "Generation speed history"}
        class="h-full w-full"
      >
        <Area class="fill-chart-1/20" />
        <Line curve="natural" class="stroke-chart-1 stroke-2" />
      </Plot>
    </View>
  );
}
