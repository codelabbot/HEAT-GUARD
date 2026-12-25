import { useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { ErrorState, LoadingState } from "../components/StateViews";
import type { ModelInfoResponse } from "../types";

export function ModelInfoPage({ apiKey }: { apiKey?: string }) {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function load() {
    setLoading(true);
    setError("");
    try {
      setInfo(await api.modelInfo(apiKey));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load model info");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void load();
  }, [apiKey]);

  if (loading) return <LoadingState text="Loading real metrics from backend reports..." />;
  if (error || !info) return <ErrorState message={error || "Model info unavailable"} onRetry={load} />;

  const shapData = Object.entries(info.exact_shapley.mean_abs).map(([feature, val]) => ({
    feature,
    value: Number(val.toFixed(4)),
  }));

  return (
    <div className="space-y-4">
      <div className="rounded-2xl border-2 border-amber-700 bg-amber-50 p-5 text-amber-950 dark:border-amber-500 dark:bg-amber-950/50 dark:text-amber-100">
        <div className="text-sm font-extrabold uppercase tracking-wide">Synthetic Dataset &amp; Limitations</div>
        <p className="mt-1 text-sm">{info.disclaimer}</p>
        <p className="mt-1 text-sm">{info.patent_note}</p>
        {info.time_gap_summary && (
          <p className="mt-1 text-sm">
            <strong>No &ldquo;10 minutes ahead&rdquo; claim:</strong> median per-user gap ={" "}
            {info.time_gap_summary.median_min.toFixed(1)} min ({info.time_gap_summary.pct_le_10_min.toFixed(2)}% ≤ 10 min).
          </p>
        )}
      </div>

      <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
        <h2 className="text-lg font-bold text-slate-900 dark:text-slate-100">
          Model Inputs &amp; Outputs (In Simple Words)
        </h2>
        <div className="mt-3 grid gap-4 md:grid-cols-2">
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-400">
              5 Inputs the AI Reads
            </h3>
            <ul className="mt-2 space-y-1.5 text-sm">
              <li><strong>Body Temperature (`body_temp_c`):</strong> Estimated core temperature in °C (not raw skin temp).</li>
              <li><strong>Outside Temperature (`ambient_temp_c`):</strong> Air temperature around the person in °C.</li>
              <li><strong>Temperature Rising Speed (`temp_rise_rate_c_per_min`):</strong> How fast body temp is climbing each minute.</li>
              <li><strong>Heart Rate (`heart_rate_bpm`):</strong> Current pulse in beats per minute.</li>
              <li><strong>Extra Pulse Above Rest (`hr_delta_bpm`):</strong> Current pulse minus calm resting pulse.</li>
            </ul>
          </div>
          <div>
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-600 dark:text-slate-400">
              Simple Outputs the AI Gives
            </h3>
            <ul className="mt-2 space-y-1.5 text-sm">
              <li><strong>Heat-Stroke Risk Chance (`0%–100%`):</strong> How likely elevated heat risk is right now (synthetic demo).</li>
              <li><strong>Device AI vs. Cloud AI:</strong> Combines the tiny band model (`568 B` INT8) with the cloud model.</li>
              <li><strong>Warning Stage (`0–3`):</strong> Normal → Caution → High Risk → SOS Emergency.</li>
              <li><strong>Simple Action / SOS:</strong> Drink water, rest in shade, or 15 s SOS countdown with Cancel.</li>
            </ul>
          </div>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
        <h2 className="text-lg font-bold text-slate-900 dark:text-slate-100">
          Selected Model: <span className="font-mono text-blue-700 dark:text-blue-400">{info.selected_best_model}</span>
        </h2>
        <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">
          Dev users: {info.dev_users.length} ({info.dev_rows} rows) · Untouched test users: {info.test_users.join(", ")} ({info.test_rows} rows) · LightGBM installed: {String(info.lgbm_available)}
        </p>

        <div className="mt-4 overflow-x-auto">
          <table className="min-w-full text-left text-sm">
            <thead className="border-b border-slate-300 bg-slate-100 text-xs uppercase tracking-wider dark:border-slate-700 dark:bg-slate-800">
              <tr>
                <th className="px-3 py-2">Model</th>
                <th className="px-3 py-2">Test Recall</th>
                <th className="px-3 py-2">Test F1</th>
                <th className="px-3 py-2">Test PR-AUC</th>
                <th className="px-3 py-2">Test FPR</th>
                <th className="px-3 py-2">Test Brier</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
              {Object.entries(info.test_results).map(([name, m]) => (
                <tr key={name} className={name === info.selected_best_model ? "bg-blue-50/70 font-semibold dark:bg-blue-950/30" : ""}>
                  <td className="px-3 py-2 font-mono text-xs">{name}</td>
                  <td className="px-3 py-2 tabular-nums">{m.recall.toFixed(4)}</td>
                  <td className="px-3 py-2 tabular-nums">{m.f1.toFixed(4)}</td>
                  <td className="px-3 py-2 tabular-nums">{m.pr_auc.toFixed(4)}</td>
                  <td className="px-3 py-2 tabular-nums">{m.fpr.toFixed(4)}</td>
                  <td className="px-3 py-2 tabular-nums">{m.brier.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <div className="grid gap-4 lg:grid-cols-2">
        <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
          <h3 className="mb-3 text-base font-bold text-slate-900 dark:text-slate-100">
            Exact Shapley Importance ({info.exact_shapley.model})
          </h3>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={shapData} layout="vertical" margin={{ left: 28, right: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.3} />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="feature" width={145} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="value" fill="#1d4ed8" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        {info.noise_stress_test && (
          <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
            <h3 className="mb-3 text-base font-bold text-slate-900 dark:text-slate-100">
              Noise Stress Test (Held-Out Test Users)
            </h3>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={info.noise_stress_test}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.3} />
                  <XAxis dataKey="noise_level" tick={{ fontSize: 11 }} />
                  <YAxis domain={[0.7, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Line type="monotone" dataKey="cloud_f1" name="Cloud F1" stroke="#1d4ed8" strokeWidth={2.5} />
                  <Line type="monotone" dataKey="edge_f1" name="Edge F1" stroke="#0f766e" strokeWidth={2.5} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>
        )}
      </div>

      {info.skin_temp_failure && (
        <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
          <h3 className="text-base font-bold text-slate-900 dark:text-slate-100">
            Skin Temp Stand-In Failure Audit
          </h3>
          <p className="mt-1 text-sm text-rose-800 dark:text-rose-300">{info.skin_temp_failure.warning}</p>
          <div className="mt-3 overflow-x-auto">
            <table className="min-w-full text-left text-sm">
              <thead className="border-b border-slate-300 bg-slate-100 text-xs uppercase dark:border-slate-700 dark:bg-slate-800">
                <tr>
                  <th className="px-3 py-2">Skin − Core Offset</th>
                  <th className="px-3 py-2">Recall</th>
                  <th className="px-3 py-2">F1</th>
                  <th className="px-3 py-2">Missed (FN)</th>
                  <th className="px-3 py-2">Brier</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800">
                {info.skin_temp_failure.heldout_offset_simulation.map((r) => (
                  <tr key={r.skin_minus_core_offset_c}>
                    <td className="px-3 py-2 tabular-nums">{r.skin_minus_core_offset_c.toFixed(1)} °C</td>
                    <td className="px-3 py-2 tabular-nums">{r.recall.toFixed(4)}</td>
                    <td className="px-3 py-2 tabular-nums">{r.f1.toFixed(4)}</td>
                    <td className="px-3 py-2 tabular-nums">{r.fn}</td>
                    <td className="px-3 py-2 tabular-nums">{r.brier.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
        <h3 className="text-base font-bold text-slate-900 dark:text-slate-100">Edge INT8 Export Verification</h3>
        <div className="mt-2 grid gap-2 text-sm sm:grid-cols-2">
          <div>Parameters: <strong>{info.edge_export.n_parameters}</strong></div>
          <div>Raw INT8 size: <strong>{info.edge_export.raw_quantized_bytes} B</strong></div>
          <div>Float32 vs INT8 agreement: <strong>{info.edge_export.prediction_agreement_pct.toFixed(2)}%</strong></div>
          <div>Max |p_float − p_int8|: <strong>{info.edge_export.max_abs_prob_diff.toFixed(5)}</strong></div>
          <div className="sm:col-span-2">TFLM tensor arena: <strong>{info.edge_export.tflm_tensor_arena_status}</strong></div>
        </div>
      </section>
    </div>
  );
}
