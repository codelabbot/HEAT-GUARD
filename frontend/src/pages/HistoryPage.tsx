import { RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { EmptyState, ErrorState, LoadingState } from "../components/StateViews";
import type { HistoryEntry } from "../types";

export function HistoryPage({ userId, apiKey }: { userId: string; apiKey?: string }) {
  const [rows, setRows] = useState<HistoryEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [sourceFilter, setSourceFilter] = useState("all");

  async function load() {
    setLoading(true);
    setError("");
    try {
      const res = await api.getHistory(userId, 150, apiKey);
      setRows(res.history);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load history");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void load();
  }, [userId, apiKey]);

  const filtered = sourceFilter === "all" ? rows : rows.filter((r) => r.source === sourceFilter);
  const chartData = [...rows]
    .reverse()
    .filter((r) => r.data.inputs && r.data.alert)
    .map((r) => ({
      time: new Date(r.recorded_at_utc).toLocaleTimeString(),
      body_temp_c: r.data.inputs!.body_temp_c,
      heart_rate_bpm: r.data.inputs!.heart_rate_bpm,
      sfinal: r.data.alert!.sfinal,
    }));

  if (loading) return <LoadingState text="Loading persisted history from SQLite..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-900 dark:text-slate-100">History &amp; Trends</h2>
          <p className="text-sm text-slate-600 dark:text-slate-400">
            Persisted backend records for <strong>{userId}</strong> ({rows.length} events loaded)
          </p>
        </div>
        <div className="flex items-center gap-2">
          <label className="sr-only" htmlFor="history-filter">Filter by source</label>
          <select
            id="history-filter"
            value={sourceFilter}
            onChange={(e) => setSourceFilter(e.target.value)}
            className="min-h-[42px] rounded-lg border border-slate-300 bg-white px-3 text-sm dark:border-slate-700 dark:bg-slate-900"
          >
            <option value="all">All sources</option>
            <option value="http">HTTP /predict</option>
            <option value="ws">WebSocket</option>
            <option value="mqtt">MQTT</option>
            <option value="calibrate">Calibration</option>
            <option value="feedback">Feedback</option>
          </select>
          <button
            type="button"
            onClick={load}
            className="inline-flex min-h-[42px] items-center gap-2 rounded-lg border border-slate-300 bg-white px-3 text-sm font-semibold text-slate-900 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:bg-slate-800"
          >
            <RefreshCw className="h-4 w-4" aria-hidden="true" />
            Refresh
          </button>
        </div>
      </div>

      {rows.length === 0 ? (
        <EmptyState
          title="No history recorded yet"
          description="Predictions, calibrations, and feedback events for this user will appear here once submitted to the backend."
        />
      ) : (
        <>
          {chartData.length > 0 && (
            <div className="grid gap-4 lg:grid-cols-2">
              <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
                <h3 className="mb-3 text-sm font-bold text-slate-900 dark:text-slate-100">
                  Risk Score Trend (SFinal)
                </h3>
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.3} />
                      <XAxis dataKey="time" tick={{ fontSize: 10 }} />
                      <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Line type="monotone" dataKey="sfinal" stroke="#1d4ed8" strokeWidth={2.5} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
                <h3 className="mb-3 text-sm font-bold text-slate-900 dark:text-slate-100">
                  Body Temperature (°C) &amp; Heart Rate (bpm)
                </h3>
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.3} />
                      <XAxis dataKey="time" tick={{ fontSize: 10 }} />
                      <YAxis yAxisId="temp" domain={[35, 43]} tick={{ fontSize: 11 }} />
                      <YAxis yAxisId="hr" orientation="right" domain={[40, 210]} tick={{ fontSize: 11 }} />
                      <Tooltip />
                      <Line yAxisId="temp" type="monotone" dataKey="body_temp_c" name="Body Temp (°C)" stroke="#be123c" strokeWidth={2} dot={false} />
                      <Line yAxisId="hr" type="monotone" dataKey="heart_rate_bpm" name="Heart Rate (bpm)" stroke="#0f766e" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </section>
            </div>
          )}

          <div className="overflow-x-auto rounded-2xl border border-slate-300 bg-white shadow-sm dark:border-slate-700 dark:bg-slate-900">
            <table className="min-w-full text-left text-sm">
              <thead className="border-b border-slate-300 bg-slate-100 text-xs uppercase tracking-wider text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
                <tr>
                  <th className="px-4 py-3">Time</th>
                  <th className="px-4 py-3">Source</th>
                  <th className="px-4 py-3">Stage / Action</th>
                  <th className="px-4 py-3">SFinal</th>
                  <th className="px-4 py-3">Body Temp</th>
                  <th className="px-4 py-3">HR</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {filtered.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/50">
                    <td className="whitespace-nowrap px-4 py-2.5 tabular-nums text-xs">
                      {new Date(r.recorded_at_utc).toLocaleString()}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-xs">{r.source}</td>
                    <td className="px-4 py-2.5 font-semibold">
                      {r.data.alert?.stage_name || r.data.action || r.data.user_feedback || "—"}
                    </td>
                    <td className="px-4 py-2.5 tabular-nums">
                      {r.data.alert ? `${(r.data.alert.sfinal * 100).toFixed(1)}%` : "—"}
                    </td>
                    <td className="px-4 py-2.5 tabular-nums">
                      {r.data.inputs ? `${r.data.inputs.body_temp_c.toFixed(2)} °C` : "—"}
                    </td>
                    <td className="px-4 py-2.5 tabular-nums">
                      {r.data.inputs ? `${r.data.inputs.heart_rate_bpm.toFixed(0)} bpm` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
