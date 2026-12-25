import { AlertOctagon, AlertTriangle, CheckCircle2, Flame, WifiOff, Clock } from "lucide-react";

interface StageMeta {
  label: string;
  sublabel: string;
  bg: string;
  border: string;
  text: string;
  barColor: string;
  Icon: typeof CheckCircle2;
}

export function getStageMeta(stageName: string | null | undefined, stale: boolean, disconnected: boolean): StageMeta {
  if (disconnected) {
    return {
      label: "Disconnected",
      sublabel: "Cannot verify current risk — do NOT assume safe",
      bg: "bg-slate-200 dark:bg-slate-800",
      border: "border-slate-500 dark:border-slate-500",
      text: "text-slate-900 dark:text-slate-100",
      barColor: "#64748b",
      Icon: WifiOff,
    };
  }
  if (stale || !stageName) {
    return {
      label: stale ? "Data Stale — Status Unknown" : "Waiting for Telemetry",
      sublabel: "No recent sensor reading — never assume safe when data is stale",
      bg: "bg-slate-100 dark:bg-slate-800/80",
      border: "border-slate-400 dark:border-slate-600",
      text: "text-slate-900 dark:text-slate-100",
      barColor: "#64748b",
      Icon: Clock,
    };
  }
  switch (stageName) {
    case "STAGE_3_SOS":
      return {
        label: "Stage 3 — SOS Emergency",
        sublabel: "Critical heat-stroke risk or fall detected",
        bg: "bg-red-100 dark:bg-red-950/70",
        border: "border-red-700 dark:border-red-500",
        text: "text-red-950 dark:text-red-100",
        barColor: "#b91c1c",
        Icon: AlertOctagon,
      };
    case "STAGE_2_HIGH":
      return {
        label: "Stage 2 — High Risk",
        sublabel: "Stop exertion immediately, seek shade and cooling",
        bg: "bg-orange-100 dark:bg-orange-950/70",
        border: "border-orange-700 dark:border-orange-500",
        text: "text-orange-950 dark:text-orange-100",
        barColor: "#c2410c",
        Icon: Flame,
      };
    case "STAGE_1_CAUTION":
      return {
        label: "Stage 1 — Caution",
        sublabel: "Hydrate and reduce workload",
        bg: "bg-amber-100 dark:bg-amber-950/70",
        border: "border-amber-700 dark:border-amber-500",
        text: "text-amber-950 dark:text-amber-100",
        barColor: "#b45309",
        Icon: AlertTriangle,
      };
    default:
      return {
        label: "Stage 0 — Normal",
        sublabel: "Within synthetic prototype normal range (not medical advice)",
        bg: "bg-emerald-50 dark:bg-emerald-950/50",
        border: "border-emerald-700 dark:border-emerald-500",
        text: "text-emerald-950 dark:text-emerald-100",
        barColor: "#047857",
        Icon: CheckCircle2,
      };
  }
}

export function StageBanner({
  stageName,
  stale,
  disconnected,
  cloudOffline,
}: {
  stageName: string | null | undefined;
  stale: boolean;
  disconnected: boolean;
  cloudOffline?: boolean;
}) {
  const meta = getStageMeta(stageName, stale, disconnected);
  const { Icon } = meta;
  return (
    <div
      role="status"
      aria-live="polite"
      className={`flex flex-wrap items-center gap-3 rounded-2xl border-2 px-5 py-4 ${meta.bg} ${meta.border} ${meta.text}`}
    >
      <Icon className="h-8 w-8 shrink-0" aria-hidden="true" />
      <div className="min-w-0 flex-1">
        <div className="text-lg font-bold tracking-tight sm:text-xl">{meta.label}</div>
        <div className="text-sm font-medium opacity-90">{meta.sublabel}</div>
      </div>
      {cloudOffline && !disconnected && (
        <span className="inline-flex items-center gap-1.5 rounded-full border border-amber-700 bg-amber-200 px-3 py-1 text-xs font-bold text-amber-950 dark:border-amber-400 dark:bg-amber-900 dark:text-amber-100">
          <WifiOff className="h-3.5 w-3.5" aria-hidden="true" />
          Edge fallback (Cloud offline)
        </span>
      )}
    </div>
  );
}
