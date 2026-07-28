import { useEffect, useState } from "react";

/* ------------------------------------------------------------------- clock */
export function Clock() {
  const [t, setT] = useState<Date | null>(null);
  useEffect(() => {
    setT(new Date());
    const id = setInterval(() => setT(new Date()), 1000);
    return () => clearInterval(id);
  }, []);
  return (
    <div className="text-right leading-tight">
      <div className="tabnum text-base font-semibold text-ink2">{t ? t.toLocaleTimeString([], { hour12: false }) : "--:--:--"}</div>
      <div className="text-[11px] text-muted">{t ? t.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : ""}</div>
    </div>
  );
}

/* --------------------------------------------------------------- session log */
export type Feed = {
  id: number;
  kind: "system" | "analysis" | "error";
  time: string;
  title: string;
  detail?: string;
};

const KIND_COLOR: Record<Feed["kind"], string> = {
  system: "#199e70",
  analysis: "#3987e5",
  error: "#d03b3b",
};

export function Bulletin({ feed }: { feed: Feed[] }) {
  const runs = feed.filter((e) => e.kind === "analysis").length;
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex-none px-0.5 pb-2 text-sm text-muted">{runs} run{runs === 1 ? "" : "s"} this session</div>
      <div className="min-h-0 flex-1 overflow-y-auto pr-1">
        {feed.length === 0 ? (
          <div className="px-2 py-8 text-center text-base leading-relaxed text-muted">No runs yet.</div>
        ) : (
          <ul className="space-y-2.5">
            {feed.map((e) => (
              <li key={e.id} className="flex items-start gap-2.5 rounded-lg border border-hairline bg-surface2/40 px-3 py-2.5">
                <span className="mt-2 h-2.5 w-2.5 flex-none rounded-full" style={{ background: KIND_COLOR[e.kind] }} />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-base font-semibold text-ink">{e.title}</div>
                  {e.detail ? <div className="truncate text-sm text-muted">{e.detail}</div> : null}
                </div>
                <span className="tabnum flex-none text-xs text-muted">{e.time}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
