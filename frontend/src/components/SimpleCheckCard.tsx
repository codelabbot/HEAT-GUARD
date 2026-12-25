import { AlertOctagon, AlertTriangle, CheckCircle2, Flame, ShieldAlert, Sparkles } from "lucide-react";
import { useState } from "react";
import { api } from "../api";
import type { PredictResponse, SosDecodeResponse } from "../types";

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
  const [fallDetected, setFallDetected] = useState(false);
  const [gpsFix, setGpsFix] = useState(true);
  const [batteryPct, setBatteryPct] = useState(80);
  const [loading, setLoading] = useState(false);
  const [sosBusy, setSosBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [sosLog, setSosLog] = useState<Array<{ t: number; stage: string; dm: number; sos: boolean }>>([]);
  const [sosHex, setSosHex] = useState("");
  const [sosDecoded, setSosDecoded] = useState<SosDecodeResponse | null>(null);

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
          fall_detected: fallDetected,
          gps_fix: gpsFix,
          latitude: gpsFix ? 22.5726 : null,
          longitude: gpsFix ? 88.3639 : null,
          satellites: gpsFix ? 8 : 0,
          battery_pct: batteryPct,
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

  function applyPreset(name: "normal" | "warm" | "high" | "danger") {
    if (name === "normal") {
      setBodyTemp(36.8);
      setAmbientTemp(28.0);
      setRiseRate(0.0);
      setHeartRate(74);
      setHrExtra(8);
      setFallDetected(false);
    } else if (name === "warm") {
      setBodyTemp(38.45);
      setAmbientTemp(38.0);
      setRiseRate(0.05);
      setHeartRate(125);
      setHrExtra(58);
      setFallDetected(false);
    } else if (name === "high") {
      setBodyTemp(38.5);
      setAmbientTemp(38.0);
      setRiseRate(0.05);
      setHeartRate(125);
      setHrExtra(58);
      setFallDetected(false);
    } else {
      setBodyTemp(40.6);
      setAmbientTemp(44.0);
      setRiseRate(0.2);
      setHeartRate(165);
      setHrExtra(98);
      setFallDetected(true);
    }
  }

  async function runSosDemo(useCustom: boolean) {
    setSosBusy(true);
    setError("");
    setSosLog([]);
    setSosHex("");
    setSosDecoded(null);
    const demoUser = useCustom ? "CUSTOM_SOS_USER" : "SOS_DEMO_USER";
    const payloadBase = useCustom
      ? {
          body_temp_c: bodyTemp,
          ambient_temp_c: ambientTemp,
          temp_rise_rate_c_per_min: riseRate,
          heart_rate_bpm: heartRate,
          hr_delta_bpm: hrExtra,
          fall_detected: fallDetected,
          gps_fix: gpsFix,
          latitude: gpsFix ? 22.5726 : null,
          longitude: gpsFix ? 88.3639 : null,
          satellites: gpsFix ? 8 : 0,
          battery_pct: batteryPct,
        }
      : {
          body_temp_c: 40.6,
          ambient_temp_c: 44.0,
          temp_rise_rate_c_per_min: 0.2,
          heart_rate_bpm: 165,
          hr_delta_bpm: 98,
          fall_detected: true,
          gps_fix: true,
          latitude: 22.5726,
          longitude: 88.3639,
          satellites: 8,
          battery_pct: 80,
        };
    try {
      await api.resetUser(demoUser, apiKey);
      const steps: Array<{ t: number; stage: string; dm: number; sos: boolean }> = [];
      let emittedHex = "";
      let lastRes: PredictResponse | null = null;
      for (let t = 0; t <= 26; t += 2) {
        const res = await api.predict(
          {
            device_id: demoUser,
            user_id: demoUser,
            timestamp_sec: t,
            ...payloadBase,
          },
          apiKey
        );
        lastRes = res;
        steps.push({
          t,
          stage: res.alert.stage_name,
          dm: res.alert.deadman_remaining_sec,
          sos: res.alert.sos_triggered,
        });
        if (res.alert.sos_triggered && res.alert.sos_packet_hex) {
          emittedHex = res.alert.sos_packet_hex;
          break;
        }
      }
      setSosLog(steps);
      if (lastRes) {
        setResult(lastRes);
        onResult?.(lastRes);
      }
      if (emittedHex) {
        setSosHex(emittedHex);
        setSosDecoded(await api.decodeSos(emittedHex, apiKey));
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "SOS demo failed");
    } finally {
      setSosBusy(false);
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
            Set 0: Normal
          </button>
          <button type="button" onClick={() => applyPreset("warm")} className="rounded-lg border border-amber-600 px-2.5 py-1 text-xs font-semibold text-amber-800 hover:bg-amber-50 dark:text-amber-300 dark:hover:bg-amber-950/40">
            Set 1: Caution
          </button>
          <button type="button" onClick={() => applyPreset("high")} className="rounded-lg border border-orange-600 px-2.5 py-1 text-xs font-semibold text-orange-800 hover:bg-orange-50 dark:text-orange-300 dark:hover:bg-orange-950/40">
            Set 2: High Risk
          </button>
          <button type="button" onClick={() => applyPreset("danger")} className="rounded-lg border border-red-600 px-2.5 py-1 text-xs font-semibold text-red-800 hover:bg-red-50 dark:text-red-300 dark:hover:bg-red-950/40">
            Set 3: SOS Danger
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

      <div className="mt-3 flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-slate-50 px-3 py-2.5 text-xs dark:border-slate-700 dark:bg-slate-800/60">
        <span className="font-bold text-slate-800 dark:text-slate-200">Custom SOS Options:</span>
        <label className="inline-flex cursor-pointer items-center gap-1.5 font-semibold">
          <input
            type="checkbox"
            checked={fallDetected}
            onChange={(e) => setFallDetected(e.target.checked)}
            className="h-4 w-4 rounded"
          />
          Fall detected
        </label>
        <label className="inline-flex cursor-pointer items-center gap-1.5 font-semibold">
          <input
            type="checkbox"
            checked={gpsFix}
            onChange={(e) => setGpsFix(e.target.checked)}
            className="h-4 w-4 rounded"
          />
          GPS fix
        </label>
        <label className="inline-flex items-center gap-1.5 font-semibold">
          Battery %
          <input
            type="number"
            min={0}
            max={100}
            value={batteryPct}
            onChange={(e) => setBatteryPct(Math.max(0, Math.min(100, Number(e.target.value))))}
            className="w-16 rounded border border-slate-300 bg-white px-2 py-0.5 tabular-nums dark:border-slate-600 dark:bg-slate-950"
          />
        </label>
      </div>

      <div className="mt-4 flex flex-wrap items-center gap-3">
        <button
          type="button"
          onClick={checkChance}
          disabled={loading || sosBusy}
          className="min-h-[46px] rounded-xl bg-blue-700 px-6 py-2.5 text-sm font-bold text-white shadow-sm hover:bg-blue-800 disabled:opacity-60 dark:bg-blue-600 dark:hover:bg-blue-500"
        >
          {loading ? "Checking..." : "Check Heat-Stroke Chance"}
        </button>
        <button
          type="button"
          onClick={() => runSosDemo(true)}
          disabled={loading || sosBusy}
          className="inline-flex min-h-[46px] items-center gap-2 rounded-xl bg-orange-700 px-5 py-2.5 text-sm font-bold text-white shadow-sm hover:bg-orange-800 disabled:opacity-60"
        >
          <ShieldAlert className="h-4 w-4" aria-hidden="true" />
          {sosBusy ? "Running..." : "Run Custom SOS Set"}
        </button>
        <button
          type="button"
          onClick={() => runSosDemo(false)}
          disabled={loading || sosBusy}
          className="inline-flex min-h-[46px] items-center gap-2 rounded-xl bg-red-700 px-5 py-2.5 text-sm font-bold text-white shadow-sm hover:bg-red-800 disabled:opacity-60"
        >
          <ShieldAlert className="h-4 w-4" aria-hidden="true" />
          {sosBusy ? "Running..." : "Run Preset Emergency SOS"}
        </button>
        {error && <span className="text-sm font-semibold text-red-700 dark:text-red-400">{error}</span>}
      </div>

      {sosLog.length > 0 && (
        <div className="mt-4 rounded-2xl border border-red-300 bg-red-50/70 p-4 text-xs dark:border-red-800 dark:bg-red-950/30">
          <div className="font-bold text-red-950 dark:text-red-100">
            Full SOS Sequence Log (MOCK — no real SMS sent)
          </div>
          <div className="mt-2 grid gap-1 font-mono sm:grid-cols-2 lg:grid-cols-3">
            {sosLog.map((s) => (
              <div key={s.t} className={`rounded px-2 py-1 ${s.sos ? "bg-red-700 font-bold text-white" : "bg-white/80 dark:bg-slate-900"}`}>
                t={s.t}s → {s.stage}{s.dm > 0 ? ` (dm=${s.dm.toFixed(0)}s)` : ""}{s.sos ? " · SOS PACKET!" : ""}
              </div>
            ))}
          </div>
          {sosHex && (
            <div className="mt-3 space-y-1">
              <div className="font-semibold text-red-950 dark:text-red-100">
                26-Byte SOS Packet Hex (CRC-16 valid: {String(sosDecoded?.crc_valid ?? false)}):
              </div>
              <code className="block break-all rounded bg-slate-950 p-2 font-mono text-[11px] text-emerald-300">
                {sosHex}
              </code>
              {sosDecoded && (
                <div className="text-[11px] text-slate-800 dark:text-slate-200">
                  Decoded: Stage {sosDecoded.stage} · Temp {sosDecoded.core_temp_c.toFixed(2)}°C · HR {sosDecoded.heart_rate_bpm} bpm · Fall: {String(sosDecoded.fall_detected)} · Battery {sosDecoded.battery_pct}%
                </div>
              )}
            </div>
          )}
        </div>
      )}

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
