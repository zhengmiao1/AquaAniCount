import { useEffect, useRef } from "react";
import * as echarts from "echarts";

// Minimal ECharts binding: mounts one instance per div, updates options on
// change, and resizes with the container. Avoids an extra wrapper dependency.
export function useEcharts(option: echarts.EChartsOption | null) {
  const ref = useRef<HTMLDivElement | null>(null);
  const chart = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    if (!ref.current) return;
    chart.current = echarts.init(ref.current, undefined, { renderer: "canvas" });
    const ro = new ResizeObserver(() => chart.current?.resize());
    ro.observe(ref.current);
    return () => {
      ro.disconnect();
      chart.current?.dispose();
      chart.current = null;
    };
  }, []);

  useEffect(() => {
    if (chart.current && option) {
      chart.current.setOption(option, true);
    }
  }, [option]);

  return ref;
}
