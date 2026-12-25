import { AlertOctagon, AlertTriangle, CheckCircle2, Flame, Sparkles } from "lucide-react";
import { useState } from "react";
import { api } from "../api";
import type { PredictResponse } from "../types";

function describeChance(prob: number): {
  word: string;
  advice: string;
  box: string;
  Icon: typeof CheckCircle2;
} {
  if (prob >= 0.85) {
    return {
      word: "Very High Risk (Danger)",
      advice: "Stop immediately, move to cool shade/AC, start active cooling, and get emergency help.",
      box: "border-red-700 bg-red-100 text-red-950 dark:border-red-500 dark:bg-red-950/70 dark:text-red-100",
      Icon: AlertOctagon,
    };
  }
  if (prob >= 0.65) {
    return {
      word: "High Risk",
      advice: "Stop activity right away, rest in a cool place, drink cool water, and watch symptoms closely.",
      box: "border-orange-700 bg-orange-100 text-orange-950 dark:border-orange-500 dark:bg-orange-950/70 dark:text-orange-100",
      Icon: Flame,
    };
  }
  if (prob >= 0.4) {
    return {
      word: "Medium Risk (Caution)",
      advice: "Slow down, take a shaded break, and drink water before symptoms get worse.",
      box: "border-amber-700 bg-amber-100 text-amber-950 dark:border-amber-500 dark:bg-amber-950/70 dark:text-amber-100",
      Icon: AlertTriangle,
    };
  }
  return {
    word: "Low Risk",
    advice: "Readings look calm in this synthetic demo. Stay hydrated and keep checking in heat.",
    box: "border-emerald-700 bg-emerald-50 text-emerald-950 dark:border-emerald-500 dark:bg-emerald-950/50 dark:text-emerald-100",
    Icon: CheckCircle2,
  };
}

export function SimpleCheckCard({
  apiKey,
  onResult,
}: {
  apiKey?: string;
  onResult?: (res: PredictResponse) => void;
}) {
  const [bodyTemp, setBodyTemp] = useState(37.0);
  const [ambientTemp, setAmbientTemp] = useState(29.0);
  const [riseRate, setRiseRate] = useState(0.01);
  const [heartRate, setHeartRate] = useState(80);
  const [hrExtra, setHrExtra] = useState(12);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<PredictResponse | null>(null);

  async function checkChance() {
    setLoading(true);
    setError("");
    try {
      const res = await api.predict(
        {
          device_id: "SIMPLE_CHECK",
          user_id: "SIMPLE_CHECK",
          body_temp_c: bodyTemp,
          ambient_temp_c: ambientTemp,
          temp_rise_rate_c_per_min: riseRate,
          heart_rate_bpm: heartRate,
          hr_delta_bpm: hrExtra,
        },
        apiKey
      );
      setResult(res);
      onResult?.(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not check risk");
    } finally {
      setLoading(false);
    }
  }

  function applyPreset(name: "normal" | "warm" | "danger") {
    if (name === "normal") {
      setBodyTemp(36.8);
      setAmbientTemp(28.0);
      setRiseRate(0.0);
      setHeartRate(74);
      setHrExtra(8);
    } else if (name === "warm") {
      setBodyTemp(38.45);
      setAmbientTemp(38.0);
      setRiseRate(0.05);
      setHeartRate(125);
      setHrExtra(58);
    } else {
      setBodyTemp(40.6);
      setAmbientTemp(44.0);
      setRiseRate(0.2);
      setHeartRate(165);
      setHrExtra(98);
    }
  }

  const chanceInfo = result ? describeChance(result.probability) : null;
  const Icon = chanceInfo?.Icon;

  return (
    <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="flex items-center gap-2 text-lg font-bold text-slate-900 dark:text-slate-100">
            <Sparkles className="h-5 w-5 text-blue-700 dark:text-blue-400" aria-hidden="true" />
            Simple Check: Temperature → Heat-Stroke Chance
          </h2>
          <p className="text-sm text-slate-600 dark:text-slate-400">
            Enter 5 simple numbers below to ask the real backend model what the heat-stroke chance is.
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <button type="button" onClick={() => applyPreset("normal")} className="rounded-lg border border-emerald-600 px-2.5 py-1 text-xs font-semibold text-emerald-800 hover:bg-emerald-50 dark:text-emerald-300 dark:hover:bg-emerald-950/40">
            Example: Normal
          </button>
          <button type="button" onClick={() => applyPreset("warm")} className="rounded-lg border border-amber-600 px-2.5 py-1 text-xs font-semibold text-amber-800 hover:bg-amber-50 dark:text-amber-300 dark:hover:bg-amber-950/40">
            Example: Caution
          </button>
          <button type="button" onClick={() => applyPreset("danger")} className="rounded-lg border border-red-600 px-2.5 py-1 text-xs font-semibold text-red-800 hover:bg-red-50 dark:text-red-300 dark:hover:bg-red-950/40">
            Example: High Danger
          </button>
        </div>
      </div>

      <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        <label className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs font-semibold text-slate-800 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-200">
          Body Temperature (°C)
          <input
            type="number"
            min={35}
            max={43}
            step={0.1}
            value={bodyTemp}
            onChange={(e) => setBodyTemp(Number(e.target.value))}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-base font-bold tabular-nums dark:border-slate-600 dark:bg-slate-950"
          />
          <span className="mt-1 block text-[11px] font-normal text-slate-600 dark:text-slate-400">
            Normal ~37°C · Danger ≥39.5°C
          </span>
        </label>

        <label className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs font-semibold text-slate-800 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-200">
          Outside / Room Temp (°C)
          <input
            type="number"
            min={15}
            max={55}
            step={0.5}
            value={ambientTemp}
            onChange={(e) => setAmbientTemp(Number(e.target.value))}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-base font-bold tabular-nums dark:border-slate-600 dark:bg-slate-950"
          />
          <span className="mt-1 block text-[11px] font-normal text-slate-600 dark:text-slate-400">
            How hot the air is
          </span>
        </label>

        <label className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs font-semibold text-slate-800 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-200">
          Temp Rising Speed (°C/min)
          <input
            type="number"
            min={-0.2}
            max={0.5}
            step={0.01}
            value={riseRate}
            onChange={(e) => setRiseRate(Number(e.target.value))}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-base font-bold tabular-nums dark:border-slate-600 dark:bg-slate-950"
          />
          <span className="mt-1 block text-[11px] font-normal text-slate-600 dark:text-slate-400">
            0 = steady · 0.2 = rising fast
          </span>
        </label>

        <label className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs font-semibold text-slate-800 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-200">
          Heart Rate (bpm)
          <input
            type="number"
            min={40}
            max={220}
            step={1}
            value={heartRate}
            onChange={(e) => setHeartRate(Number(e.target.value))}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-base font-bold tabular-nums dark:border-slate-600 dark:bg-slate-950"
          />
          <span className="mt-1 block text-[11px] font-normal text-slate-600 dark:text-slate-400">
            Your current pulse
          </span>
        </label>

        <label className="rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs font-semibold text-slate-800 dark:border-slate-700 dark:bg-slate-800/60 dark:text-slate-200">
          Extra Pulse Above Rest
          <input
            type="number"
            min={-30}
            max={160}
            step={1}
            value={hrExtra}
            onChange={(e) => setHrExtra(Number(e.target.value))}
            className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-base font-bold tabular-nums dark:border-slate-600 dark:bg-slate-950"
          />
          <span className="mt-1 block text-[11px] font-normal text-slate-600 dark:text-slate-400">
            Current pulse minus rest pulse
          </span>
        </label>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={checkChance}
          disabled={loading}
          className="min-h-[46px] rounded-xl bg-blue-700 px-6 py-2.5 text-sm font-bold text-white shadow-sm hover:bg-blue-800 disabled:opacity-60 dark:bg-blue-600 dark:hover:bg-blue-500"
        >
          {loading ? "Checking..." : "Check Heat-Stroke Chance"}
        </button>
        {error && <span className="text-sm font-semibold text-red-700 dark:text-red-400">{error}</span>}
      </div>

      {result && chanceInfo && Icon && (
        <div className={`mt-4 rounded-2xl border-2 p-4 ${chanceInfo.box}`} role="status" aria-live="polite">
          <div className="flex flex-wrap items-center gap-3">
            <Icon className="h-9 w-9 shrink-0" aria-hidden="true" />
            <div className="min-w-0 flex-1">
              <div className="text-sm font-semibold uppercase tracking-wide opacity-80">
                Heat-Stroke / Elevated Risk Chance
              </div>
              <div className="text-2xl font-extrabold tabular-nums sm:text-3xl">
                {(result.probability * 100).toFixed(1)}% — {chanceInfo.word}
              </div>
              <p className="mt-1 text-sm font-medium">{chanceInfo.advice}</p>
            </div>
          </div>

          <div className="mt-3 grid gap-2 border-t border-current/20 pt-3 text-xs sm:grid-cols-3">
            <div>
              <strong>Device AI (Edge INT8):</strong> {(result.p_edge * 100).toFixed(1)}%
            </div>
            <div>
              <strong>Cloud AI ({result.cloud_model}):</strong>{" "}
              {result.p_cloud !== null ? `${(result.p_cloud * 100).toFixed(1)}%` : "Offline"}
            </div>
            <div>
              <strong>Alert Level:</strong> {result.alert.candidate_stage_name}
            </div>
          </div>
          <p className="mt-2 text-[11px] opacity-80">
            Demo output from synthetic dataset — NOT medical advice. Do not substitute raw wrist skin temperature for core body temperature.
          </p>
        </div>
      )}
    </section>
  );
}
