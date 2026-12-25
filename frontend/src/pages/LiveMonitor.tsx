import { Activity, HeartPulse, ShieldAlert, Thermometer, Wind } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  ReferenceLine,
} from "recharts";
import { RiskGauge } from "../components/RiskGauge";
import { SimpleCheckCard } from "../components/SimpleCheckCard";
import { StageBanner } from "../components/StageBanner";
import { DisconnectedState, EmptyState } from "../components/StateViews";
import type { HistoryEntry, PredictResponse } from "../types";

export interface LivePoint {
  timeLabel: string;
  sfinal: number;
  p_edge: number;
  p_cloud: number | null;
  body_temp_c: number;
  heart_rate_bpm: number;
  ambient_temp_c: number;
}

export function LiveMonitor({
  userId,
  latest,
  latestHistory,
  series,
  connected,
  stale,
  ageSec,
  error,
  onCancelSos,
  cancelling,
  onGoSimulator,
}: {
  userId: string;
  latest: PredictResponse | null;
  latestHistory: HistoryEntry | null;
  series: LivePoint[];
  connected: boolean;
  stale: boolean;
  ageSec: number | null;
  error: string;
  onCancelSos: () => void;
  cancelling: boolean;
  onGoSimulator: () => void;
}) {
  const alert = latest?.alert ?? latestHistory?.data?.alert ?? null;
  const inputs = latestHistory?.data?.inputs ?? null;
  const bodyTemp = inputs?.body_temp_c ?? null;
  const hr = inputs?.heart_rate_bpm ?? null;
  const ambTemp = inputs?.ambient_temp_c ?? null;
  const sfinal = alert?.sfinal ?? null;
  const stageName = alert?.stage_name ?? null;
  const deadman = alert?.deadman_active ?? false;
  const deadmanRem = alert?.deadman_remaining_sec ?? 0;

  return (
    <div className="space-y-4">
      {!connected && (
        <DisconnectedState
          message={error || "Live connection to backend is offline. Status cannot be verified as safe."}
        />
      )}

      <StageBanner
        stageName={stageName}
        stale={stale}
        disconnected={!connected}
        cloudOffline={alert?.cloud_offline}
      />

      <SimpleCheckCard />

      {deadman && !stale && connected && (
        <div
          role="alertdialog"
          aria-live="assertive"
          className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border-2 border-red-700 bg-red-600 p-5 text-white shadow-md dark:border-red-400"
        >
          <div className="flex items-center gap-3">
            <ShieldAlert className="h-9 w-9 shrink-0" aria-hidden="true" />
            <div>
              <div className="text-lg font-extrabold tracking-tight">
                SOS Countdown Active: {deadmanRem.toFixed(1)} s remaining
              </div>
              <div className="text-sm text-red-50">
                Press Cancel immediately if you are safe to abort emergency dispatch.
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onCancelSos}
            disabled={cancelling}
            className="min-h-[48px] rounded-xl bg-white px-6 py-3 text-base font-extrabold text-red-800 shadow hover:bg-red-50 disabled:opacity-60"
          >
            {cancelling ? "Cancelling..." : "Cancel SOS"}
          </button>
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-3">
        <RiskGauge
          value={sfinal}
          stageName={stageName}
          stale={stale}
          disconnected={!connected}
        />

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 md:col-span-2">
          <div className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400">
              <Thermometer className="h-4 w-4 text-rose-700 dark:text-rose-400" aria-hidden="true" />
              Body Temp
            </div>
            <div className="mt-2 text-3xl font-extrabold tabular-nums text-slate-900 dark:text-slate-50">
              {bodyTemp !== null && !stale ? `${bodyTemp.toFixed(2)} °C` : "—"}
            </div>
            <div className="mt-1 text-xs text-slate-600 dark:text-slate-400">
              Core estimate (not skin temp)
            </div>
          </div>

          <div className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400">
              <HeartPulse className="h-4 w-4 text-red-700 dark:text-red-400" aria-hidden="true" />
              Heart Rate
            </div>
            <div className="mt-2 text-3xl font-extrabold tabular-nums text-slate-900 dark:text-slate-50">
              {hr !== null && !stale ? `${hr.toFixed(0)} bpm` : "—"}
            </div>
            <div className="mt-1 text-xs text-slate-600 dark:text-slate-400">
              PPG / live telemetry
            </div>
          </div>

          <div className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-600 dark:text-slate-400">
              <Wind className="h-4 w-4 text-sky-700 dark:text-sky-400" aria-hidden="true" />
              Ambient Temp
            </div>
            <div className="mt-2 text-3xl font-extrabold tabular-nums text-slate-900 dark:text-slate-50">
              {ambTemp !== null && !stale ? `${ambTemp.toFixed(1)} °C` : "—"}
            </div>
            <div className="mt-1 text-xs text-slate-600 dark:text-slate-400">
              {ageSec !== null ? `Updated ${Math.floor(ageSec)}s ago` : `User: ${userId}`}
            </div>
          </div>
        </div>
      </div>

      {latest?.missing_sensor_warning && (
        <div
          role="note"
          className="rounded-xl border border-amber-600 bg-amber-50 px-4 py-3 text-sm text-amber-950 dark:border-amber-500 dark:bg-amber-950/50 dark:text-amber-100"
        >
          <strong>Missing sensor imputed:</strong> {latest.imputed_features.join(", ")} filled with train-only median.
        </div>
      )}

      {latest?.alert?.sos_triggered && latest.alert.sos_packet_hex && (
        <div className="rounded-xl border-2 border-red-700 bg-red-50 p-4 text-sm text-red-950 dark:border-red-500 dark:bg-red-950/50 dark:text-red-100">
          <div className="font-bold">Simulated 26-byte CRC-16 SOS packet emitted</div>
          <code className="mt-1 block break-all font-mono text-xs">{latest.alert.sos_packet_hex}</code>
        </div>
      )}

      <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-base font-bold text-slate-900 dark:text-slate-100">
            <Activity className="h-5 w-5 text-blue-700 dark:text-blue-400" aria-hidden="true" />
            Live Risk Score Trend (SFinal, Edge, Cloud)
          </h2>
          <span className="text-xs font-medium text-slate-600 dark:text-slate-400">
            {series.length} live point(s)
          </span>
        </div>

        {series.length === 0 ? (
          <EmptyState
            title="No live telemetry received yet"
            description="Send telemetry over WebSocket/API or step through a held-out test user in the Simulator tab to see live readings."
          />
        ) : (
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={series} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.3} />
                <XAxis dataKey="timeLabel" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <ReferenceLine y={0.4} stroke="#b45309" strokeDasharray="4 4" />
                <ReferenceLine y={0.65} stroke="#c2410c" strokeDasharray="4 4" />
                <ReferenceLine y={0.85} stroke="#b91c1c" strokeDasharray="4 4" />
                <Line type="monotone" dataKey="sfinal" name="SFinal" stroke="#1d4ed8" strokeWidth={3} dot={false} />
                <Line type="monotone" dataKey="p_edge" name="P_edge" stroke="#0f766e" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="p_cloud" name="P_cloud" stroke="#7c3aed" strokeWidth={2} strokeDasharray="5 3" dot={false} connectNulls={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}

        <div className="mt-4 flex flex-wrap gap-2">
          <button
            type="button"
            onClick={onGoSimulator}
            className="min-h-[44px] rounded-xl bg-blue-700 px-4 py-2 text-sm font-semibold text-white hover:bg-blue-800 dark:bg-blue-600 dark:hover:bg-blue-500"
          >
            Open Simulator
          </button>
        </div>
      </section>
    </div>
  );
}
