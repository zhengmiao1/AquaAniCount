import type { EChartsOption } from "echarts";
import { useEcharts } from "./useEcharts";
import type { Confidence } from "./api";

const INK2 = "#c3c2b7";
const MUTED = "#898781";
const GRID = "#2c2c2a";
const BRAND = "#3987e5";

// Confidence histogram — single series (magnitude), so no legend; blue slot.
export function ConfidenceChart({ conf }: { conf: Confidence | null }) {
  const option: EChartsOption | null = conf
    ? {
        grid: { left: 44, right: 16, top: 18, bottom: 34 },
        tooltip: {
          trigger: "axis",
          backgroundColor: "#1f1f1d",
          borderColor: GRID,
          textStyle: { color: "#fff" },
          formatter: (p: any) =>
            `conf ≈ ${p[0].axisValue}<br/><b>${p[0].data}</b> boxes`,
        },
        xAxis: {
          type: "category",
          data: conf.bins.map((b) => b.toFixed(2)),
          axisLabel: { color: MUTED, fontSize: 10, interval: 3 },
          axisLine: { lineStyle: { color: "#383835" } },
          axisTick: { show: false },
          name: "confidence",
          nameLocation: "middle",
          nameGap: 24,
          nameTextStyle: { color: MUTED, fontSize: 11 },
        },
        yAxis: {
          type: "value",
          splitLine: { lineStyle: { color: GRID } },
          axisLabel: { color: MUTED, fontSize: 10 },
        },
        series: [
          {
            type: "bar",
            data: conf.counts,
            itemStyle: { color: BRAND, borderRadius: [3, 3, 0, 0] },
            barMaxWidth: 22,
          },
        ],
      }
    : null;
  const ref = useEcharts(option);
  return <div ref={ref} className="h-full w-full min-h-0" />;
}

// Density gauge — single KPI meter (fish per megapixel).
export function DensityGauge({ value }: { value: number | null }) {
  const v = value ?? 0;
  const max = Math.max(120, Math.ceil((v * 1.25) / 20) * 20);
  const option: EChartsOption | null = {
    series: [
      {
        type: "gauge",
        min: 0,
        max,
        radius: "92%",
        center: ["50%", "58%"],
        progress: { show: true, width: 12, itemStyle: { color: BRAND } },
        axisLine: { lineStyle: { width: 12, color: [[1, "#2c2c2a"]] } },
        axisTick: { show: false },
        splitLine: { length: 10, lineStyle: { color: "#383835" } },
        axisLabel: { color: MUTED, fontSize: 9, distance: 12 },
        pointer: { width: 4, itemStyle: { color: "#fff" } },
        anchor: { show: true, size: 8, itemStyle: { color: "#fff" } },
        detail: {
          valueAnimation: true,
          formatter: (x: number) => `${x.toFixed(0)}`,
          color: "#fff",
          fontSize: 26,
          offsetCenter: [0, "36%"],
        },
        title: { color: INK2, fontSize: 11, offsetCenter: [0, "68%"] },
        data: [{ value: v, name: "fish / megapixel" }],
      },
    ],
  };
  const ref = useEcharts(option);
  return <div ref={ref} className="h-full w-full min-h-0" />;
}
