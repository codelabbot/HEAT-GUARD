import { useEffect, useState } from "react";
import { ShieldCheck } from "lucide-react";
import { api } from "../api";
import { ErrorState, LoadingState } from "../components/StateViews";
import type { CalibrateResponse, FeedbackResponse, SosDecodeResponse, UserStateResponse } from "../types";

export function CalibrationFeedbackPage({ userId, apiKey }: { userId: string; apiKey?: string }) {
  const [userState, setUserState] = useState<UserStateResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [actionErr, setActionErr] = useState("");
  const [tsSec, setTsSec] = useState(0);
  const [bodyTemp, setBodyTemp] = useState(36.7);
  const [ambTemp, setAmbTemp] = useState(25.0);
  const [hr, setHr] = useState(64);
  const [activity, setActivity] = useState("Resting");
  const [calOut, setCalOut] = useState<CalibrateResponse | null>(null);
  const [fbLabel, setFbLabel] = useState("confirmed_fine");
  const [fbOut, setFbOut] = useState<FeedbackResponse | null>(null);
  const [sosHex, setSosHex] = useState("");
  const [sosOut, setSosOut] = useState<SosDecodeResponse | null>(null);

  async function refresh() {
    setLoading(true);
    setError("");
    try {
      setUserState(await api.getUser(userId, apiKey));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load user profile");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    void refresh();
  }, [userId, apiKey]);

  async function sendCalibration() {
    setActionErr("");
    try {
      const res = await api.calibrate(
        {
          user_id: userId,
          timestamp_sec: tsSec,
          body_temp_c: bodyTemp,
          ambient_temp_c: ambTemp,
          temp_rise_rate_c_per_min: 0.0,
          heart_rate_bpm: hr,
          imu_std_g: activity === "Resting" ? 0.02 : 0.22,
          gps_speed_kmh: activity === "Resting" ? 0.0 : 4.0,
          activity_state: activity,
        },
        apiKey
      );
      setCalOut(res);
      setTsSec((t) => t + 10);
      setUserState(await api.getUser(userId, apiKey));
    } catch (e) {
      setActionErr(e instanceof Error ? e.message : "Calibration request failed");
    }
  }

  async function sendFeedback() {
    setActionErr("");
    try {
      const res = await api.feedback(
        {
          user_id: userId,
          timestamp_sec: tsSec,
          body_temp_c: bodyTemp,
          ambient_temp_c: ambTemp,
          temp_rise_rate_c_per_min: 0.0,
          heart_rate_bpm: hr,
          activity_state: activity,
          model_pred_class: 0,
          label_source: "human_verified",
          user_feedback: fbLabel,
        },
        apiKey
      );
      setFbOut(res);
      setUserState(await api.getUser(userId, apiKey));
    } catch (e) {
      setActionErr(e instanceof Error ? e.message : "Feedback submission failed");
    }
  }

  async function resetProfile() {
    setActionErr("");
    try {
      await api.resetUser(userId, apiKey);
      setCalOut(null);
      setFbOut(null);
      setTsSec(0);
      await refresh();
    } catch (e) {
      setActionErr(e instanceof Error ? e.message : "Reset failed");
    }
  }

  async function decodeSos() {
    setActionErr("");
    try {
      setSosOut(await api.decodeSos(sosHex.trim(), apiKey));
    } catch (e) {
      setActionErr(e instanceof Error ? e.message : "SOS decode failed");
    }
  }

  if (loading) return <LoadingState text="Loading calibration profile & safety floors..." />;
  if (error || !userState) return <ErrorState message={error || "User state unavailable"} onRetry={refresh} />;

  return (
    <div className="space-y-4">
      {actionErr && <ErrorState message={actionErr} />}

      <div className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-xl font-bold text-slate-900 dark:text-slate-100">
              Personal Calibration — {userId}
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-400">
              State: <strong>{userState.profile.state}</strong> · Baseline HR:{" "}
              <strong>{userState.profile.hr_baseline_bpm ?? "Not locked yet"}</strong> · Valid rest collected:{" "}
              <strong>{userState.profile.valid_rest_sec_collected.toFixed(0)} s</strong> · Verified feedback:{" "}
              <strong>{userState.eligible_feedback_count}</strong> / {userState.feedback_count}
            </p>
          </div>
          <button
            type="button"
            onClick={resetProfile}
            className="min-h-[42px] rounded-lg border border-slate-400 bg-white px-4 text-sm font-semibold text-slate-900 hover:bg-slate-100 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100"
          >
            Reset profile
          </button>
        </div>

        <div className="mt-4 flex items-center gap-2 rounded-xl border border-emerald-700 bg-emerald-50 px-4 py-3 text-sm text-emerald-950 dark:border-emerald-500 dark:bg-emerald-950/40 dark:text-emerald-100">
          <ShieldCheck className="h-5 w-5 shrink-0" aria-hidden="true" />
          <span>
            Fixed safety floors (feedback cannot weaken): Stage 1 ≥ {userState.safety_floors.stage_1_prob}, Stage 2 ≥{" "}
            {userState.safety_floors.stage_2_prob}, Stage 3 ≥ {userState.safety_floors.stage_3_prob}, SOS temp ≥{" "}
            {userState.safety_floors.body_temp_sos_c} °C, resting HR ≥ {userState.safety_floors.hr_resting_sos_bpm} bpm (PROVISIONAL).
          </span>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        <section className="min-w-0 rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
          <h3 className="mb-3 text-base font-bold text-slate-900 dark:text-slate-100">Send Calibration Sample</h3>
          <div className="grid grid-cols-2 gap-3">
            <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">
              Timestamp (s)
              <input type="number" value={tsSec} onChange={(e) => setTsSec(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950" />
            </label>
            <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">
              Activity
              <select value={activity} onChange={(e) => setActivity(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950">
                <option value="Resting">Resting</option>
                <option value="Walking">Walking</option>
                <option value="Outdoor_Work">Outdoor_Work</option>
                <option value="Running">Running</option>
              </select>
            </label>
            <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">
              Body temp (°C)
              <input type="number" step="0.1" value={bodyTemp} onChange={(e) => setBodyTemp(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950" />
            </label>
            <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">
              Ambient temp (°C)
              <input type="number" step="0.5" value={ambTemp} onChange={(e) => setAmbTemp(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950" />
            </label>
            <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">
              Heart rate (bpm)
              <input type="number" value={hr} onChange={(e) => setHr(Number(e.target.value))} className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950" />
            </label>
          </div>
          <button type="button" onClick={sendCalibration} className="mt-4 min-h-[44px] w-full rounded-xl bg-blue-700 px-4 text-sm font-semibold text-white hover:bg-blue-800 dark:bg-blue-600">
            Ingest sample (/calibrate)
          </button>
          {calOut && (
            <pre className="mt-3 max-h-48 overflow-auto rounded-lg bg-slate-950 p-3 text-xs text-slate-100">
              {JSON.stringify(calOut, null, 2)}
            </pre>
          )}
        </section>

        <section className="min-w-0 space-y-4 rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
          <div>
            <h3 className="mb-3 text-base font-bold text-slate-900 dark:text-slate-100">Human-Verified Feedback</h3>
            <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">
              Label
              <select value={fbLabel} onChange={(e) => setFbLabel(e.target.value)} className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm dark:border-slate-700 dark:bg-slate-950">
                <option value="confirmed_fine">confirmed_fine</option>
                <option value="false_alarm">false_alarm</option>
                <option value="mild_heat_discomfort">mild_heat_discomfort</option>
                <option value="confirmed_heat_exhaustion">confirmed_heat_exhaustion</option>
                <option value="confirmed_heat_stroke">confirmed_heat_stroke</option>
              </select>
            </label>
            <button type="button" onClick={sendFeedback} className="mt-3 min-h-[44px] w-full rounded-xl bg-emerald-700 px-4 text-sm font-semibold text-white hover:bg-emerald-800">
              Submit verified feedback (/feedback)
            </button>
            {fbOut && (
              <pre className="mt-3 max-h-40 overflow-auto rounded-lg bg-slate-950 p-3 text-xs text-slate-100">
                {JSON.stringify(fbOut, null, 2)}
              </pre>
            )}
          </div>

          <div className="border-t border-slate-200 pt-4 dark:border-slate-800">
            <h3 className="mb-2 text-base font-bold text-slate-900 dark:text-slate-100">Decode 26-Byte SOS Packet</h3>
            <div className="flex flex-wrap gap-2">
              <input
                value={sosHex}
                onChange={(e) => setSosHex(e.target.value)}
                placeholder="52-char hex (CRC-16)"
                aria-label="SOS packet hex"
                className="min-w-0 flex-1 rounded-lg border border-slate-300 bg-white px-3 py-2 font-mono text-xs dark:border-slate-700 dark:bg-slate-950"
              />
              <button type="button" onClick={decodeSos} className="min-h-[42px] rounded-lg bg-slate-900 px-4 text-sm font-semibold text-white hover:bg-slate-700 dark:bg-slate-100 dark:text-slate-900">
                Decode
              </button>
            </div>
            {sosOut && (
              <pre className="mt-3 max-h-40 overflow-auto rounded-lg bg-slate-950 p-3 text-xs text-slate-100">
                {JSON.stringify(sosOut, null, 2)}
              </pre>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
