// Thin API client for the FastAPI backend. Same-origin in production
// (served by StaticFiles); proxied to :8000 in `npm run dev`.

export interface Confidence {
  mean: number;
  median: number;
  bins: number[];
  counts: number[];
}

export interface Spatial {
  dispersion: number;
  pattern: string;
  coverage_pct: number;
  occupied: number;
  cells: number;
  grid_n: number;
  grid: number[][];
}

export interface PredictResult {
  count: number;
  count_full: number;
  crop_triggered: boolean;
  latency_ms: number;
  image_size: [number, number];
  density_per_mpx: number;
  spatial: Spatial;
  confidence: Confidence;
  original_png: string;
  heatmap_png: string;
  detection_png: string;
  metrics_note: string;
}

export interface PenMeta {
  idx: number;
  label: string;
  unit: string;
  filename: string;
  thumb: string;
}

export interface Scenario {
  id: string;
  name: string;
  unit: string;
  pens: PenMeta[];
}

export interface Health {
  status: string;
  model_loaded: boolean;
  device: string;
  gpu_name: string;
  last_latency_ms: number;
  uptime_s: number;
}

async function jsonOrThrow(r: Response) {
  if (!r.ok) {
    let msg = `${r.status}`;
    try {
      const d = await r.json();
      msg = d.detail || msg;
    } catch {
      /* ignore */
    }
    throw new Error(msg);
  }
  return r.json();
}

export async function predict(file: File): Promise<PredictResult> {
  const fd = new FormData();
  fd.append("file", file);
  return jsonOrThrow(await fetch("/api/predict", { method: "POST", body: fd }));
}

export async function getHealth(): Promise<Health> {
  return jsonOrThrow(await fetch("/api/health"));
}

export async function getScenarios(): Promise<Scenario[]> {
  return jsonOrThrow(await fetch("/api/scenarios"));
}

// Fetch a scenario's seed pen image as a File, so it flows through the same
// predict path as a user upload.
export async function penImageAsFile(sid: string, idx: number, name: string): Promise<File> {
  const r = await fetch(`/api/scenario/${sid}/image/${idx}`);
  if (!r.ok) throw new Error(`pen image ${sid}/${idx}`);
  const blob = await r.blob();
  return new File([blob], name, { type: blob.type || "image/jpeg" });
}
