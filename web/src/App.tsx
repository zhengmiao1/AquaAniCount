import { useCallback, useEffect, useRef, useState } from "react";
import { predict, getHealth, getScenarios, penImageAsFile, type PredictResult, type Scenario, type Health } from "./api";
import { Clock, Bulletin, type Feed } from "./extras";
import ucdavisWordmark from "./assets/ucdavis-wordmark-white.png";

const PLATFORM = "AquaVision";
const PLATFORM_SUFFIX = "Platform";
const TAGLINE = "Smart Aquatic Animal Counting";   // sits with the platform name
const OWNER = "Aquaculture Engineering Lab";   // institution line, on its own — UC Davis identity carried by the wordmark
const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
const now = () => new Date().toLocaleTimeString([], { hour12: false });
const shortName = (n: string) => n.replace(/^Scenario \d+ · /, "");

type Pen = { idx: number; label: string; unit: string; filename: string; thumb: string; imgUrl: string; hasServer: boolean; file?: File; result: PredictResult | null; loading: boolean };
type Scene = { id: string; name: string; unit: string };

/* ------------------------------------------------------------------ marks */
/* Official UC Davis expanded wordmark (Strategic Communications, reversed/white
   variant for dark surfaces) — unaltered, per brand guide. */
function UCDavisMark({ className = "h-12" }: { className?: string }) {
  return <img src={ucdavisWordmark} alt="UC Davis" className={`${className} w-auto flex-none object-contain`} />;
}

/* --------------------------------------------------------------- primitives */
function Panel({ title, className = "", bodyClass = "", children }: { title?: string; className?: string; bodyClass?: string; children: React.ReactNode }) {
  return (
    <div className={`card flex min-h-0 flex-col overflow-hidden ${className}`}>
      {title ? (
        <div className="flex-none border-b border-hairline px-4 py-2.5">
          <span className="text-base font-semibold uppercase tracking-wider text-ink2">{title}</span>
        </div>
      ) : null}
      <div className={`min-h-0 flex-1 ${bodyClass}`}>{children}</div>
    </div>
  );
}

function HealthPill() {
  const [h, setH] = useState<Health | null>(null);
  useEffect(() => {
    let alive = true;
    const tick = () => getHealth().then((x) => alive && setH(x)).catch(() => alive && setH(null));
    tick();
    const id = setInterval(tick, 5000);
    return () => { alive = false; clearInterval(id); };
  }, []);
  const ok = h?.model_loaded;
  return (
    <div className="flex items-center gap-2.5 rounded-full border border-hairline bg-surface/70 px-4 py-2 text-sm">
      <span className={`live-dot inline-block h-2.5 w-2.5 rounded-full ${ok ? "bg-good" : "bg-warn"}`} />
      <span className="text-ink2">{ok ? "Online" : "Loading…"}</span>
    </div>
  );
}

function Lightbox({ img, onClose }: { img: { src: string; title: string } | null; onClose: () => void }) {
  if (!img) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/90 p-4" onClick={onClose}>
      <div className="max-h-full max-w-6xl"><div className="mb-2 text-center text-base text-ink2">{img.title} — tap to close</div><img src={img.src} alt={img.title} className="max-h-[85vh] w-auto rounded-lg" /></div>
    </div>
  );
}

function AboutModal({ open, onClose }: { open: boolean; onClose: () => void }) {
  if (!open) return null;
  const rows: [string, string][] = [
    ["Owner", OWNER],
    ["Model", "CountGD — GroundingDINO Swin-B + DETR decoder, decoder-only ca_text LoRA"],
    ["Task", "Open-vocabulary counting via the prompt “fish”; count = detected instances (soft-round)"],
    ["Scenarios", "Scenario 1 · Marine (open-water) and Scenario 2 · Fishery (culture tanks); add more at runtime"],
    ["Activation", "CountGD det-map (a Gaussian blob per detected fish), JET colormap — not a Grad-CAM"],
  ];
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4" onClick={onClose}>
      <div className="card max-h-[85vh] w-full max-w-2xl overflow-auto p-6" onClick={(e) => e.stopPropagation()}>
        <div className="mb-4 flex items-center gap-3">
          <UCDavisMark className="h-7" />
          <div className="h-7 w-px flex-none bg-white/15" />
          <div>
            <div className="font-serif text-xl font-semibold text-ink">{PLATFORM} <span className="italic text-brand">{PLATFORM_SUFFIX}</span> <span className="font-sans text-xs font-semibold uppercase tracking-[0.16em] text-ink2">{TAGLINE}</span></div>
            <div className="text-sm text-muted">{OWNER}</div>
          </div>
          <button onClick={onClose} className="ml-auto rounded-md px-2 text-xl text-muted hover:text-ink">✕</button>
        </div>
        <dl className="divide-y divide-hairline">
          {rows.map(([k, v]) => (<div key={k} className="grid grid-cols-1 gap-1 py-3 sm:grid-cols-[150px_1fr]"><dt className="stat-label pt-0.5">{k}</dt><dd className="text-base text-ink2">{v}</dd></div>))}
        </dl>
        <div className="mt-4 rounded-xl border border-hairline bg-surface2/50 p-4">
          <div className="mb-2 flex items-center gap-2 text-base font-medium text-warn"><span>⚠︎</span> Limitations</div>
          <ul className="list-disc space-y-1 pl-5 text-sm leading-relaxed text-muted">
            <li>Counts are <b className="text-ink2">estimates</b>, not exact tallies.</li>
            <li>The model is tuned on culture tanks; on the marine scenario it runs <b className="text-ink2">cross-domain</b>, so reliability is lower.</li>
            <li>Uploaded images have <b className="text-ink2">no ground truth</b>, so no per-image accuracy is claimed.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}

/* --------------------------------------------------------------- pen row */
/* One pictogram per result type, so the column name carries its meaning
   without a color-swatch legend: a photo for the raw frame, a heat glyph for
   the det-map, a crosshair for point detections. */
const ICON_PROPS = { viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.6, strokeLinecap: "round" as const, strokeLinejoin: "round" as const };
function IconOriginal() {
  return <svg {...ICON_PROPS} className="h-4 w-4"><rect x="3" y="4" width="18" height="16" rx="2" /><circle cx="8.5" cy="9.5" r="1.4" /><path d="M21 15l-5-5-9 9" /></svg>;
}
function IconActivation() {
  return <svg {...ICON_PROPS} className="h-4 w-4"><path d="M12 3c1 3-3 4-3 7a3 3 0 0 0 6 0c0-1-1-2-1-3 2 1 3 3 3 5a5 5 0 0 1-10 0c0-4 3-6 5-9z" /></svg>;
}
function IconDetection() {
  return <svg {...ICON_PROPS} className="h-4 w-4"><circle cx="12" cy="12" r="7" /><circle cx="12" cy="12" r="1.3" fill="currentColor" stroke="none" /><path d="M12 2v3M12 19v3M2 12h3M19 12h3" /></svg>;
}

function ImgCell({ label, icon, src, onZoom }: { label: string; icon: React.ReactNode; src?: string; onZoom: (s: string, t: string) => void }) {
  return (
    <div className="flex min-w-0 flex-1 flex-col">
      <div className="mb-1.5 flex items-center justify-center gap-1.5 text-center text-sm font-medium text-ink2">{icon}{label}</div>
      <div className="flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-lg border border-hairline bg-black/40 p-1">
        {src ? <img src={src} alt={label} onClick={() => onZoom(src, label)} className="max-h-full max-w-full cursor-zoom-in object-contain" /> : <span className="text-sm text-muted">—</span>}
      </div>
    </div>
  );
}

function MetricLine({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between">
      <span className="text-sm text-muted">{label}</span>
      <span className="text-base font-semibold text-ink">{value}</span>
    </div>
  );
}

function PenRow({ pen, sceneName, onRun, onUpload, onZoom }: { pen: Pen; sceneName: string; onRun: (p: Pen) => void; onUpload: (p: Pen, f: File) => void; onZoom: (s: string, t: string) => void }) {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const r = pen.result;
  const canRun = pen.hasServer || !!pen.file;
  return (
    <div className="card flex min-h-[210px] flex-1 items-stretch gap-4 p-4">
      {/* left: sample identity + actions */}
      <div className="flex w-[196px] flex-none flex-col justify-between">
        <div className="min-w-0">
          <div className="stat-label truncate text-[11px]">{sceneName} · Sample</div>
          <div className="mt-1 text-3xl font-semibold leading-none text-ink">{pen.label}</div>
          <div className="mt-1.5 truncate text-sm text-muted">{pen.file ? "uploaded" : pen.filename}</div>
        </div>
        <div className="flex gap-2">
          <button onClick={() => fileRef.current?.click()} className="flex-1 rounded-lg bg-brand px-3 py-2 text-sm font-semibold text-white">⇪ Upload</button>
          <button onClick={() => onRun(pen)} disabled={pen.loading || !canRun} className="flex-1 rounded-lg border border-hairline bg-surface2 px-3 py-2 text-sm font-medium text-ink2 hover:text-ink disabled:opacity-40">{pen.loading ? "…" : "↻ Re-run"}</button>
          <input ref={fileRef} type="file" accept="image/*" capture="environment" className="hidden" onChange={(e) => { const f = e.target.files?.[0]; if (f) onUpload(pen, f); e.currentTarget.value = ""; }} />
        </div>
      </div>

      {/* middle: image cells (each with its own small title) */}
      <ImgCell label="Original" icon={<IconOriginal />} src={r?.original_png ?? (pen.imgUrl || undefined)} onZoom={onZoom} />
      <ImgCell label="Activation" icon={<IconActivation />} src={r?.heatmap_png} onZoom={onZoom} />
      <ImgCell label="Detection" icon={<IconDetection />} src={r?.detection_png} onZoom={onZoom} />

      {/* right: readout */}
      <div className="flex w-[188px] flex-none flex-col justify-between">
        <div>
          <div className="stat-label text-[11px]">Readout · Count (est.)</div>
          <div className="mt-1 text-5xl font-semibold leading-none text-ink">{r ? r.count : pen.loading ? "…" : "—"}</div>
        </div>
        <div className="space-y-2">
          <MetricLine label="Confidence" value={r ? pct(r.confidence.mean) : "—"} />
          <MetricLine label="Tiling" value={r ? (r.crop_triggered ? "on" : "off") : "—"} />
          <MetricLine label="Latency" value={r ? `${(r.latency_ms / 1000).toFixed(2)}s` : "—"} />
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------- app */
export default function App() {
  const [scenes, setScenes] = useState<Scene[]>([]);
  const [activeSid, setActiveSid] = useState<string>("");
  const [penState, setPenState] = useState<Record<string, Pen[]>>({});
  const [feed, setFeed] = useState<Feed[]>([]);
  const [zoom, setZoom] = useState<{ src: string; title: string } | null>(null);
  const [about, setAbout] = useState(false);
  const sceneRef = useRef<Scene[]>([]);
  const penRef = useRef<Record<string, Pen[]>>({});
  const started = useRef(false);
  const fid = useRef(1);
  const customN = useRef(0);

  const push = useCallback((e: Omit<Feed, "id" | "time">) => setFeed((f) => [{ id: fid.current++, time: now(), ...e }, ...f].slice(0, 40)), []);
  const applyScenes = useCallback((next: Scene[]) => { sceneRef.current = next; setScenes(next); }, []);
  const applyPens = useCallback((sid: string, arr: Pen[]) => { const next = { ...penRef.current, [sid]: arr }; penRef.current = next; setPenState(next); }, []);
  const patchPen = useCallback((sid: string, idx: number, patch: Partial<Pen>) => applyPens(sid, (penRef.current[sid] || []).map((p) => (p.idx === idx ? { ...p, ...patch } : p))), [applyPens]);

  const runPen = useCallback(async (sid: string, idx: number) => {
    const pen = penRef.current[sid]?.[idx];
    if (!pen || (!pen.hasServer && !pen.file)) return;
    patchPen(sid, idx, { loading: true });
    try {
      const file = pen.file ?? (await penImageAsFile(sid, idx, pen.filename));
      const r = await predict(file);
      patchPen(sid, idx, { result: r, loading: false });
      push({ kind: "analysis", title: `${r.count} fish · ${pen.label}`, detail: `${r.spatial.pattern} · conf ${pct(r.confidence.mean)} · ${(r.latency_ms / 1000).toFixed(2)}s` });
    } catch (e: any) {
      patchPen(sid, idx, { loading: false });
      push({ kind: "error", title: `${pen.label} failed`, detail: String(e?.message || e) });
    }
  }, [patchPen, push]);

  const analyzeScene = useCallback(async (sid: string) => { for (const p of penRef.current[sid] || []) if (p.hasServer || p.file) await runPen(sid, p.idx); }, [runPen]);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    getScenarios().then(async (scs: Scenario[]) => {
      applyScenes(scs.map((s) => ({ id: s.id, name: s.name, unit: s.unit })));
      scs.forEach((s) => { penRef.current[s.id] = s.pens.map((pm) => ({ idx: pm.idx, label: pm.label, unit: pm.unit, filename: pm.filename, thumb: pm.thumb, imgUrl: pm.thumb, hasServer: true, result: null, loading: false })); });
      setPenState({ ...penRef.current });
      const first = scs[0]?.id ?? "";
      setActiveSid(first);
      push({ kind: "system", title: "Console online", detail: `${scs.length} scenarios · model warm` });
      if (first) await analyzeScene(first);
    }).catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const switchScene = (sid: string) => {
    setActiveSid(sid);
    const pens = penRef.current[sid] || [];
    if (pens.some((p) => p.hasServer || p.file) && pens.every((p) => !p.result && !p.loading)) analyzeScene(sid);
  };
  const addTank = (sid: string) => {
    const arr = penRef.current[sid] || [];
    const nextIdx = arr.length ? Math.max(...arr.map((p) => p.idx)) + 1 : 0;
    const unit = sceneRef.current.find((s) => s.id === sid)?.unit || "Sample";
    applyPens(sid, [...arr, { idx: nextIdx, label: `${unit} ${String(nextIdx + 1).padStart(2, "0")}`, unit, filename: "upload", thumb: "", imgUrl: "", hasServer: false, result: null, loading: false }]);
  };
  const addScene = () => {
    customN.current += 1;
    const sid = `custom-${customN.current}`;
    applyScenes([...sceneRef.current, { id: sid, name: `Scenario ${sceneRef.current.length + 1} · Custom`, unit: "Sample" }]);
    applyPens(sid, [{ idx: 0, label: "Sample 01", unit: "Sample", filename: "upload", thumb: "", imgUrl: "", hasServer: false, result: null, loading: false }]);
    setActiveSid(sid);
  };
  const uploadPen = (sid: string, pen: Pen, file: File) => { patchPen(sid, pen.idx, { file, imgUrl: URL.createObjectURL(file), filename: file.name }); runPen(sid, pen.idx); };
  const zoomFn = (s: string, t: string) => setZoom({ src: s, title: t });

  const activeScene = scenes.find((s) => s.id === activeSid);
  const pens = penState[activeSid] || [];
  const analyzed = pens.filter((p) => p.result).length;
  const total = pens.reduce((s, p) => s + (p.result?.count ?? 0), 0);
  const avgConf = analyzed ? pens.reduce((s, p) => s + (p.result?.confidence.mean ?? 0), 0) / analyzed : 0;
  const anyLoading = pens.some((p) => p.loading);

  return (
    <div className="flex h-screen w-screen flex-col gap-3 overflow-hidden p-4">
      {/* header */}
      <header className="flex flex-none items-center justify-between gap-4">
        <div className="flex min-w-0 items-center gap-4">
          <UCDavisMark />
          <div className="h-11 w-px flex-none bg-white/15" />
          <div className="min-w-0">
            <h1 className="flex min-w-0 items-baseline gap-3 truncate font-serif text-3xl font-semibold tracking-tight text-ink">
              <span className="flex-none">{PLATFORM} <span className="italic text-brand">{PLATFORM_SUFFIX}</span></span>
              <span className="truncate font-sans text-sm font-semibold uppercase tracking-[0.16em] text-ink2">{TAGLINE}</span>
            </h1>
            <div className="truncate text-sm text-muted">{OWNER}</div>
          </div>
        </div>
        <div className="flex flex-none items-center gap-3"><Clock /><HealthPill /><button onClick={() => setAbout(true)} className="rounded-full border border-hairline bg-surface/70 px-4 py-2 text-sm text-ink2 hover:text-ink">ⓘ About</button></div>
      </header>

      {/* board */}
      <main className="grid min-h-0 flex-1 grid-cols-12 gap-3">
        {/* left sidebar */}
        <div className="col-span-12 flex min-h-0 flex-col gap-3 lg:col-span-3">
          <div className="card flex-none p-5">
            <div className="stat-label">Total Count (est.) · {shortName(activeScene?.name ?? "")}</div>
            <div className="mt-1 text-5xl font-semibold leading-none text-ink">{total}</div>
            <div className="mt-2 text-base text-muted">{analyzed}/{pens.length} samples · avg conf {analyzed ? pct(avgConf) : "—"}</div>
          </div>
          <Panel title="Session Log" className="flex-1" bodyClass="p-3"><Bulletin feed={feed} /></Panel>
        </div>

        {/* pen wall */}
        <div className="col-span-12 flex min-h-0 flex-col overflow-hidden lg:col-span-9">
          <div className="card flex min-h-0 flex-1 flex-col overflow-hidden">
            {/* header: scenario tabs + add-scenario + analyze-all */}
            <div className="flex flex-none items-center justify-between gap-3 border-b border-hairline px-3 py-2.5">
              <div className="flex items-center gap-2">
                <div className="flex gap-1 rounded-lg border border-hairline bg-surface2/70 p-1">
                  {scenes.map((s) => (
                    <button key={s.id} onClick={() => switchScene(s.id)} className={`rounded-md px-4 py-2 text-sm font-semibold transition ${s.id === activeSid ? "bg-brand text-white" : "text-ink2 hover:text-ink"}`}>{s.name}</button>
                  ))}
                </div>
                <button onClick={addScene} title="Add a scenario" className="rounded-lg border border-dashed border-hairline px-3 py-2 text-sm font-medium text-ink2 hover:border-brand hover:text-ink">+ Scenario</button>
              </div>
              <div className="flex items-center gap-2">
                <button onClick={() => addTank(activeSid)} className="rounded-lg border border-hairline bg-surface2 px-3 py-2 text-sm font-medium text-ink2 hover:text-ink">+ {activeScene?.unit ?? "Sample"}</button>
                <button onClick={() => analyzeScene(activeSid)} disabled={anyLoading} className="rounded-lg bg-brand px-4 py-2 text-sm font-semibold text-white disabled:opacity-50">{anyLoading ? "Analyzing…" : "↻ Analyze all"}</button>
              </div>
            </div>
            {/* sample wall — the scroll container IS the flex column, so the rows
                split its height exactly (fills the board). It only scrolls once
                more samples are added than fit at their min height. */}
            <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3">
              {pens.length === 0 ? <div className="p-10 text-center text-base text-muted">No samples — add one with “+ {activeScene?.unit ?? "Sample"}”.</div> : pens.map((p) => <PenRow key={p.idx} pen={p} sceneName={shortName(activeScene?.name ?? "")} onRun={(pen) => runPen(activeSid, pen.idx)} onUpload={(pen, f) => uploadPen(activeSid, pen, f)} onZoom={zoomFn} />)}
            </div>
          </div>
        </div>
      </main>

      <AboutModal open={about} onClose={() => setAbout(false)} />
      <Lightbox img={zoom} onClose={() => setZoom(null)} />
    </div>
  );
}
