import { FastForward, Play, RotateCcw, ShieldAlert, SkipForward, WifiOff } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api";
import { StageBanner } from "../components/StageBanner";
import { EmptyState, ErrorState, LoadingState } from "../components/StateViews";
import type { PredictResponse, SimulatorRow } from "../types";

export function SimulatorPage({
  apiKey,
  onPrediction,
  onSelectUser,
}: {
  apiKey?: string;
  onPrediction: (pred: PredictResponse, row: SimulatorRow) => void;
  onSelectUser: (uid: string) => void;
}) {
  const [users, setUsers] = useState<Array<{ user_id: string; row_count: number }>>([]);
  const [selectedUser, setSelectedUser] = useState("");
  const [rows, setRows] = useState<SimulatorRow[]>([]);
  const [idx, setIdx] = useState(0);
  const [simTime, setSimTime] = useState(0);
  const [offline, setOffline] = useState(false);
  const [fallLatched, setFallLatched] = useState(false);
  const [lastPred, setLastPred] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    setLoading(true);
    api
      .simulatorUsers(apiKey)
      .then((res) => {
        if (!active) return;
        setUsers(res.users);
        if (res.users.length > 0) {
          setSelectedUser(res.users[0].user_id);
          onSelectUser(res.users[0].user_id);
        }
      })
      .catch((e) => active && setError(e instanceof Error ? e.message : "Failed to load held-out users"))
      .finally(() => active && setLoading(false));
    return () => {
      active = false;
    };
  }, [apiKey]);

  useEffect(() => {
    if (!selectedUser) return;
    let active = true;
    setError("");
    api
      .simulatorRows(selectedUser, 250, apiKey)
      .then((res) => {
        if (!active) return;
        setRows(res.rows);
        setIdx(0);
        setSimTime(0);
        setLastPred(null);
      })
      .catch((e) => active && setError(e instanceof Error ? e.message : "Failed to load user rows"));
    return () => {
      active = false;
    };
  }, [selectedUser, apiKey]);

  async function sendRow(rowIndex: number, cancelPressed = false) {
    const row = rows[rowIndex % rows.length];
    const resp = await api.predict(
      {
        device_id: selectedUser,
        user_id: selectedUser,
        timestamp_sec: simTime,
        body_temp_c: row.body_temp_c,
        ambient_temp_c: row.ambient_temp_c,
        temp_rise_rate_c_per_min: row.temp_rise_rate_c_per_min,
        heart_rate_bpm: row.heart_rate_bpm,
        hr_delta_bpm: row.hr_delta_bpm,
        wifi_connected: !offline,
        fall_detected: fallLatched,
        cancel_pressed: cancelPressed,
        gps_fix: row.gps_fix,
        latitude: row.latitude,
        longitude: row.longitude,
        satellites: row.satellites,
        battery_pct: row.battery_pct,
      },
      apiKey
    );
    setLastPred(resp);
    onPrediction(resp, row);
    setIdx((rowIndex + 1) % rows.length);
    setSimTime((t) => t + 2);
  }

  async function step(n: number) {
    if (rows.length === 0) return;
    setBusy(true);
    setError("");
    try {
      let curIdx = idx;
      let curTime = simTime;
      for (let i = 0; i < n; i++) {
        const row = rows[curIdx % rows.length];
        const resp = await api.predict(
          {
            device_id: selectedUser,
            user_id: selectedUser,
            timestamp_sec: curTime,
            body_temp_c: row.body_temp_c,
            ambient_temp_c: row.ambient_temp_c,
            temp_rise_rate_c_per_min: row.temp_rise_rate_c_per_min,
            heart_rate_bpm: row.heart_rate_bpm,
            hr_delta_bpm: row.hr_delta_bpm,
            wifi_connected: !offline,
            fall_detected: fallLatched,
            cancel_pressed: false,
            gps_fix: row.gps_fix,
            latitude: row.latitude,
            longitude: row.longitude,
            satellites: row.satellites,
            battery_pct: row.battery_pct,
          },
          apiKey
        );
        setLastPred(resp);
        onPrediction(resp, row);
        curIdx = (curIdx + 1) % rows.length;
        curTime += 2;
      }
      setIdx(curIdx);
      setSimTime(curTime);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Simulation tick failed");
    } finally {
      setBusy(false);
    }
  }

  async function jumpElevated() {
    if (rows.length === 0) return;
    const found = rows.findIndex((r, i) => i >= idx && r.dataset_label_audit_only >= 2);
    const target = found >= 0 ? found : rows.findIndex((r) => r.dataset_label_audit_only >= 2);
    if (target < 0) return;
    setBusy(true);
    setError("");
    try {
      await sendRow(target);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Jump failed");
    } finally {
      setBusy(false);
    }
  }

  async function resetSim() {
    if (!selectedUser) return;
    setBusy(true);
    setError("");
    try {
      await api.resetUser(selectedUser, apiKey);
      setIdx(0);
      setSimTime(0);
      setFallLatched(false);
      setLastPred(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Reset failed");
    } finally {
      setBusy(false);
    }
  }

  if (loading) return <LoadingState text="Loading held-out test users..." />;
  if (error && users.length === 0) return <ErrorState message={error} />;
  if (users.length === 0) return <EmptyState title="No held-out test users found" description="Run python -m ml.train to generate data/processed/splits.json." />;

  return (
    <div className="space-y-4">
      {error && <ErrorState message={error} />}

      <section className="rounded-2xl border border-slate-300 bg-white p-5 shadow-sm dark:border-slate-700 dark:bg-slate-900">
        <h2 className="text-xl font-bold text-slate-900 dark:text-slate-100">Held-Out Test-User Simulator</h2>
        <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
          Replays untouched held-out test users only (synthetic dataset — never training users).
        </p>

        <div className="mt-4 flex flex-wrap items-end gap-3">
          <label className="text-xs font-semibold text-slate-700 dark:text-slate-300">
            Held-out user
            <select
              value={selectedUser}
              onChange={(e) => {
                setSelectedUser(e.target.value);
                onSelectUser(e.target.value);
              }}
              className="mt-1 block min-h-[44px] rounded-lg border border-slate-300 bg-white px-3 text-sm dark:border-slate-700 dark:bg-slate-950"
            >
              {users.map((u) => (
                <option key={u.user_id} value={u.user_id}>
                  {u.user_id} ({u.row_count} rows)
                </option>
              ))}
            </select>
          </label>

          <button
            type="button"
            onClick={() => setOffline((v) => !v)}
            aria-pressed={offline}
            className={`inline-flex min-h-[44px] items-center gap-2 rounded-lg border px-4 text-sm font-semibold ${
              offline
                ? "border-amber-700 bg-amber-200 text-amber-950 dark:border-amber-400 dark:bg-amber-900 dark:text-amber-100"
                : "border-slate-300 bg-white text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
            }`}
          >
            <WifiOff className="h-4 w-4" aria-hidden="true" />
            {offline ? "Cloud Offline (ON)" : "Cloud Online"}
          </button>

          <button
            type="button"
            onClick={() => setFallLatched((v) => !v)}
            aria-pressed={fallLatched}
            className={`inline-flex min-h-[44px] items-center gap-2 rounded-lg border px-4 text-sm font-semibold ${
              fallLatched
                ? "border-red-700 bg-red-600 text-white"
                : "border-slate-300 bg-white text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
            }`}
          >
            <ShieldAlert className="h-4 w-4" aria-hidden="true" />
            {fallLatched ? "Fall Simulated (LATCHED)" : "Simulate Fall"}
          </button>
        </div>

        <div className="mt-4 flex flex-wrap gap-2">
          <button type="button" disabled={busy || rows.length === 0} onClick={() => step(1)} className="inline-flex min-h-[44px] items-center gap-2 rounded-xl bg-blue-700 px-4 text-sm font-semibold text-white hover:bg-blue-800 disabled:opacity-50">
            <SkipForward className="h-4 w-4" aria-hidden="true" />
            Step +1
          </button>
          <button type="button" disabled={busy || rows.length === 0} onClick={() => step(5)} className="inline-flex min-h-[44px] items-center gap-2 rounded-xl bg-slate-800 px-4 text-sm font-semibold text-white hover:bg-slate-700 disabled:opacity-50 dark:bg-slate-200 dark:text-slate-900">
            <FastForward className="h-4 w-4" aria-hidden="true" />
            Step +5
          </button>
          <button type="button" disabled={busy || rows.length === 0} onClick={jumpElevated} className="inline-flex min-h-[44px] items-center gap-2 rounded-xl bg-orange-700 px-4 text-sm font-semibold text-white hover:bg-orange-800 disabled:opacity-50">
            <Play className="h-4 w-4" aria-hidden="true" />
            Jump to Elevated Row
          </button>
          <button type="button" disabled={busy} onClick={resetSim} className="inline-flex min-h-[44px] items-center gap-2 rounded-xl border border-slate-400 bg-white px-4 text-sm font-semibold text-slate-900 hover:bg-slate-100 disabled:opacity-50 dark:border-slate-600 dark:bg-slate-800 dark:text-slate-100">
            <RotateCcw className="h-4 w-4" aria-hidden="true" />
            Reset
          </button>
        </div>

        <div className="mt-3 text-xs text-slate-600 dark:text-slate-400 tabular-nums">
          Row {idx} / {rows.length} · Sim clock: {simTime} s
        </div>
      </section>

      {lastPred ? (
        <div className="space-y-3">
          <StageBanner
            stageName={lastPred.alert.stage_name}
            stale={false}
            disconnected={false}
            cloudOffline={lastPred.cloud_offline}
          />
          <pre className="max-h-72 overflow-auto rounded-2xl bg-slate-950 p-4 text-xs text-slate-100">
            {JSON.stringify(lastPred, null, 2)}
          </pre>
        </div>
      ) : (
        <EmptyState
          title="Simulator ready"
          description="Click Step +1 or Jump to Elevated Row to replay real held-out test data through the backend AlertEngine."
        />
      )}
    </div>
  );
}
