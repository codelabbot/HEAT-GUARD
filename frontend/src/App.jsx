import { useEffect, useState } from "react";
import { api } from "./api.js";

const INITIAL_TELEMETRY = {
  user_id: "DEMO_USER_01",
  timestamp_sec: 0,
  body_temp_c: 36.8,
  ambient_temp_c: 29.0,
  temp_rise_rate_c_per_min: 0.01,
  heart_rate_bpm: 78,
  hr_delta_bpm: 10,
  wifi_connected: true,
  fall_detected: false,
};

export default function App() {
  const [health, setHealth] = useState(null);
  const [healthErr, setHealthErr] = useState("");
  const [form, setForm] = useState(INITIAL_TELEMETRY);
  const [predictOut, setPredictOut] = useState(null);
  const [calibrateOut, setCalibrateOut] = useState(null);
  const [sosHex, setSosHex] = useState("");
  const [sosOut, setSosOut] = useState(null);
  const [feedbackLabel, setFeedbackLabel] = useState("confirmed_fine");
  const [feedbackOut, setFeedbackOut] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    api.health().then(setHealth).catch((e) => setHealthErr(e.message));
  }, []);

  const updateNum = (key) => (e) => setForm((prev) => ({ ...prev, [key]: Number(e.target.value) }));

  async function runPredict() {
    setError("");
    try {
      const data = await api.predict({
        device_id: form.user_id,
        user_id: form.user_id,
        timestamp_sec: form.timestamp_sec,
        body_temp_c: form.body_temp_c,
        ambient_temp_c: form.ambient_temp_c,
        temp_rise_rate_c_per_min: form.temp_rise_rate_c_per_min,
        heart_rate_bpm: form.heart_rate_bpm,
        hr_delta_bpm: form.hr_delta_bpm,
        wifi_connected: form.wifi_connected,
        fall_detected: form.fall_detected,
      });
      setPredictOut(data);
      if (data.alert?.sos_packet_hex) setSosHex(data.alert.sos_packet_hex);
      setForm((prev) => ({ ...prev, timestamp_sec: prev.timestamp_sec + 2 }));
    } catch (e) {
      setError(e.message);
    }
  }

  async function runCalibrate() {
    setError("");
    try {
      const data = await api.calibrate({
        user_id: form.user_id,
        timestamp_sec: form.timestamp_sec,
        body_temp_c: form.body_temp_c,
        ambient_temp_c: form.ambient_temp_c,
        temp_rise_rate_c_per_min: form.temp_rise_rate_c_per_min,
        heart_rate_bpm: form.heart_rate_bpm,
        imu_std_g: 0.02,
        gps_speed_kmh: 0.0,
        activity_state: "Resting",
      });
      setCalibrateOut(data);
      setForm((prev) => ({ ...prev, timestamp_sec: prev.timestamp_sec + 10 }));
    } catch (e) {
      setError(e.message);
    }
  }

  async function sendFeedback() {
    setError("");
    try {
      const data = await api.feedback({
        user_id: form.user_id,
        timestamp_sec: form.timestamp_sec,
        body_temp_c: form.body_temp_c,
        ambient_temp_c: form.ambient_temp_c,
        temp_rise_rate_c_per_min: form.temp_rise_rate_c_per_min,
        heart_rate_bpm: form.heart_rate_bpm,
        activity_state: "Resting",
        model_pred_class: predictOut?.elevated_risk ? 2 : 0,
        label_source: "human_verified",
        user_feedback: feedbackLabel,
      });
      setFeedbackOut(data);
    } catch (e) {
      setError(e.message);
    }
  }

  async function decodeSos() {
    setError("");
    try {
      setSosOut(await api.decodeSos(sosHex.trim()));
    } catch (e) {
      setError(e.message);
    }
  }

  return (
    <div className="container">
      <header className="header">
        <div>
          <h1>HeatGuard AI</h1>
          <p className="subtitle">Prototype wearable heat-stroke risk console · API: {api.baseUrl}</p>
        </div>
        <span className="badge">PROVISIONAL · Pending Patent PDF</span>
      </header>

      <div className="banner" role="alert">
        <strong>SYNTHETIC DATASET DISCLAIMER:</strong> Models in this prototype are trained on
        synthetically generated data, not clinically measured human physiology. Scores, alerts,
        and SOS packets verify software behavior only and do <strong>not</strong> reflect clinical
        or real-world accuracy.
      </div>

      {error && <p className="status-err">Error: {error}</p>}

      <div className="grid">
        <section className="card">
          <h2>Backend Health</h2>
          {health ? (
            <>
              <p className="status-ok">Connected ({health.framework})</p>
              <pre>{JSON.stringify(health, null, 2)}</pre>
            </>
          ) : (
            <p className="status-err">{healthErr || "Checking backend..."}</p>
          )}
        </section>

        <section className="card">
          <h2>Telemetry &amp; Risk Prediction</h2>
          <div className="field-grid">
            <label>User / Device ID
              <input value={form.user_id} onChange={(e) => setForm((p) => ({ ...p, user_id: e.target.value }))} />
            </label>
            <label>Timestamp (s)
              <input type="number" value={form.timestamp_sec} onChange={updateNum("timestamp_sec")} />
            </label>
            <label>Body temp (°C)
              <input type="number" step="0.1" value={form.body_temp_c} onChange={updateNum("body_temp_c")} />
            </label>
            <label>Ambient temp (°C)
              <input type="number" step="0.5" value={form.ambient_temp_c} onChange={updateNum("ambient_temp_c")} />
            </label>
            <label>Rise rate (°C/min)
              <input type="number" step="0.01" value={form.temp_rise_rate_c_per_min} onChange={updateNum("temp_rise_rate_c_per_min")} />
            </label>
            <label>Heart rate (bpm)
              <input type="number" step="1" value={form.heart_rate_bpm} onChange={updateNum("heart_rate_bpm")} />
            </label>
            <label>HR delta (bpm)
              <input type="number" step="1" value={form.hr_delta_bpm} onChange={updateNum("hr_delta_bpm")} />
            </label>
            <label>Cloud online
              <select value={String(form.wifi_connected)} onChange={(e) => setForm((p) => ({ ...p, wifi_connected: e.target.value === "true" }))}>
                <option value="true">Online</option>
                <option value="false">Offline (Edge fallback)</option>
              </select>
            </label>
          </div>
          <div className="actions">
            <button onClick={runPredict}>Run /predict</button>
            <button className="secondary" onClick={runCalibrate}>Send /calibrate sample</button>
          </div>
          {predictOut && <pre>{JSON.stringify(predictOut, null, 2)}</pre>}
          {calibrateOut && <pre>{JSON.stringify(calibrateOut, null, 2)}</pre>}
        </section>

        <section className="card">
          <h2>Verified Feedback Log</h2>
          <label>Human-verified label
            <select value={feedbackLabel} onChange={(e) => setFeedbackLabel(e.target.value)}>
              <option value="confirmed_fine">confirmed_fine</option>
              <option value="false_alarm">false_alarm</option>
              <option value="mild_heat_discomfort">mild_heat_discomfort</option>
              <option value="confirmed_heat_exhaustion">confirmed_heat_exhaustion</option>
              <option value="confirmed_heat_stroke">confirmed_heat_stroke</option>
            </select>
          </label>
          <div className="actions">
            <button onClick={sendFeedback}>Log /feedback</button>
          </div>
          {feedbackOut && <pre>{JSON.stringify(feedbackOut, null, 2)}</pre>}
        </section>

        <section className="card">
          <h2>SOS Packet Decoder (26-B CRC-16)</h2>
          <label>Packet hex (52 chars)
            <input value={sosHex} onChange={(e) => setSosHex(e.target.value)} placeholder="a513..." />
          </label>
          <div className="actions">
            <button onClick={decodeSos}>Decode /sos/decode</button>
          </div>
          {sosOut && <pre>{JSON.stringify(sosOut, null, 2)}</pre>}
        </section>
      </div>
    </div>
  );
}
