import { getStageMeta } from "./StageBanner";

export function RiskGauge({
  value,
  stageName,
  stale,
  disconnected,
  label = "Fused Risk (SFinal)",
}: {
  value: number | null;
  stageName: string | null | undefined;
  stale: boolean;
  disconnected: boolean;
  label?: string;
}) {
  const meta = getStageMeta(stageName, stale, disconnected);
  const pct = value !== null && !stale && !disconnected ? Math.max(0, Math.min(1, value)) : null;
  const r = 82;
  const circ = Math.PI * r; // semicircle
  const dashOffset = pct !== null ? circ * (1 - pct) : circ;

  return (
    <div className="flex flex-col items-center justify-center rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
      <div className="mb-1 text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400">
        {label}
      </div>
      <svg
        viewBox="0 0 200 118"
        className="w-full max-w-[260px]"
        role="img"
        aria-label={pct !== null ? `${label} ${(pct * 100).toFixed(1)} percent` : `${label} unavailable`}
      >
        {/* Background track */}
        <path
          d="M 18 100 A 82 82 0 0 1 182 100"
          fill="none"
          stroke="currentColor"
          strokeWidth="16"
          strokeLinecap="round"
          className="text-slate-200 dark:text-slate-800"
        />
        {/* Active arc */}
        {pct !== null && (
          <path
            d="M 18 100 A 82 82 0 0 1 182 100"
            fill="none"
            stroke={meta.barColor}
            strokeWidth="16"
            strokeLinecap="round"
            strokeDasharray={circ}
            strokeDashoffset={dashOffset}
            style={{ transition: "stroke-dashoffset 300ms ease" }}
          />
        )}
        <text
          x="100"
          y="88"
          textAnchor="middle"
          className="fill-slate-900 text-3xl font-extrabold tabular-nums dark:fill-slate-50"
        >
          {pct !== null ? `${(pct * 100).toFixed(1)}%` : "—"}
        </text>
        <text
          x="100"
          y="108"
          textAnchor="middle"
          className="fill-slate-600 text-[11px] font-semibold dark:fill-slate-400"
        >
          {disconnected ? "OFFLINE" : stale ? "STALE" : value !== null ? `Score ${value.toFixed(3)}` : "NO DATA"}
        </text>
      </svg>
    </div>
  );
}
