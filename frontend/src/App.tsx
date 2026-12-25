import { Activity, Clock, Cpu, Moon, PlayCircle, SlidersHorizontal, Sun, Wifi, WifiOff } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api, wsUrlForUser } from "./api";
import { CalibrationFeedbackPage } from "./pages/CalibrationFeedbackPage";
import { HistoryPage } from "./pages/HistoryPage";
import { LiveMonitor, type LivePoint } from "./pages/LiveMonitor";
import { ModelInfoPage } from "./pages/ModelInfoPage";
import { SimulatorPage } from "./pages/SimulatorPage";
import type { HealthResponse, HistoryEntry, PageId, PredictResponse, SimulatorRow } from "./types";

const NAV_ITEMS: Array<{ id: PageId; label: string; Icon: typeof Activity }> = [
  { id: "live", label: "Live Monitor", Icon: Activity },
  { id: "history", label: "History", Icon: Clock },
  { id: "calibration", label: "Calibration", Icon: SlidersHorizontal },
  { id: "simulator", label: "Simulator", Icon: PlayCircle },
  { id: "model", label: "Model Info", Icon: Cpu },
];

const STALE_AFTER_SEC = 20;

export default function App() {
  const [page, setPage] = useState<PageId>("live");
  const [dark, setDark] = useState<boolean>(() => {
    try {
      return localStorage.getItem("hg_theme") === "dark";
    } catch {
      return false;
    }
  });
  const [userId, setUserId] = useState("USER_10");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthErr, setHealthErr] = useState("");
  const [wsConnected, setWsConnected] = useState(false);
  const [latestPred, setLatestPred] = useState<PredictResponse | null>(null);
  const [latestHistory, setLatestHistory] = useState<HistoryEntry | null>(null);
  const [lastUpdateMs, setLastUpdateMs] = useState<number | null>(null);
  const [nowMs, setNowMs] = useState<number>(() => Date.now());
  const [series, setSeries] = useState<LivePoint[]>([]);
  const [cancelling, setCancelling] = useState(false);
  const wsRef = useRef<WebSocket | null>(null);
  const wsConnectedRef = useRef(false);

  useEffect(() => {
    const root = document.documentElement;
    if (dark) root.classList.add("dark");
    else root.classList.remove("dark");
    try {
      localStorage.setItem("hg_theme", dark ? "dark" : "light");
    } catch {
      // ignore storage failure
    }
  }, [dark]);

  useEffect(() => {
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    let active = true;
    api
      .health()
      .then((h) => {
        if (!active) return;
        setHealth(h);
        setHealthErr("");
      })
      .catch((e) => {
        if (!active) return;
        setHealth(null);
        setHealthErr(e instanceof Error ? e.message : "Backend unreachable");
      });
    return () => {
      active = false;
    };
  }, []);

  // Load most recent persisted entry when switching users
  useEffect(() => {
    let active = true;
    api
      .getHistory(userId, 30)
      .then((h) => {
        if (!active) return;
        const predEntries = h.history.filter((e) => e.data.inputs && e.data.alert);
        if (predEntries.length > 0) {
          setLatestHistory(predEntries[0]);
          const parsedTs = Date.parse(predEntries[0].recorded_at_utc);
          if (!Number.isNaN(parsedTs)) setLastUpdateMs(parsedTs);
          setSeries(
            [...predEntries].reverse().map((e) => ({
              timeLabel: new Date(e.recorded_at_utc).toLocaleTimeString(),
              sfinal: e.data.alert!.sfinal,
              p_edge: e.data.p_edge ?? e.data.alert!.sfinal,
              p_cloud: e.data.p_cloud ?? null,
              body_temp_c: e.data.inputs!.body_temp_c,
              heart_rate_bpm: e.data.inputs!.heart_rate_bpm,
              ambient_temp_c: e.data.inputs!.ambient_temp_c,
            }))
          );
        } else {
          setLatestHistory(null);
          setSeries([]);
        }
      })
      .catch(() => {
        // handled by health/disconnected banner
      });
    return () => {
      active = false;
    };
  }, [userId]);

  // Live WebSocket stream for selected user
  useEffect(() => {
    let closed = false;
    let ws: WebSocket | null = null;
    try {
      ws = new WebSocket(wsUrlForUser(userId));
      wsRef.current = ws;
      ws.onopen = () => {
        if (!closed) {
          wsConnectedRef.current = true;
          setWsConnected(true);
        }
      };
      ws.onclose = () => {
        if (!closed) {
          wsConnectedRef.current = false;
          setWsConnected(false);
        }
      };
      ws.onerror = () => {
        if (!closed) {
          wsConnectedRef.current = false;
          setWsConnected(false);
        }
      };
      ws.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.event === "predict" && msg.alert) {
            const pred = msg as PredictResponse;
            setLatestPred(pred);
            setLastUpdateMs(Date.now());
            const inp = msg.inputs as { body_temp_c?: number; heart_rate_bpm?: number; ambient_temp_c?: number } | undefined;
            if (inp) {
              setSeries((prev) => [
                ...prev.slice(-59),
                {
                  timeLabel: new Date().toLocaleTimeString(),
                  sfinal: pred.alert.sfinal,
                  p_edge: pred.p_edge,
                  p_cloud: pred.p_cloud,
                  body_temp_c: Number(inp.body_temp_c ?? 0),
                  heart_rate_bpm: Number(inp.heart_rate_bpm ?? 0),
                  ambient_temp_c: Number(inp.ambient_temp_c ?? 0),
                },
              ]);
            }
          }
        } catch {
          // ignore malformed frame
        }
      };
    } catch {
      setWsConnected(false);
    }
    return () => {
      closed = true;
      ws?.close();
    };
  }, [userId]);

  function handleSimPrediction(pred: PredictResponse, row: SimulatorRow) {
    setLatestPred(pred);
    setLastUpdateMs(Date.now());
    setLatestHistory({
      id: Date.now(),
      user_id: pred.user_id,
      recorded_at_utc: new Date().toISOString(),
      source: "simulator",
      data: {
        inputs: {
          body_temp_c: row.body_temp_c,
          ambient_temp_c: row.ambient_temp_c,
          temp_rise_rate_c_per_min: row.temp_rise_rate_c_per_min,
          heart_rate_bpm: row.heart_rate_bpm,
          hr_delta_bpm: row.hr_delta_bpm,
        },
        alert: pred.alert,
        p_edge: pred.p_edge,
        p_cloud: pred.p_cloud,
      },
    });
    if (!wsConnectedRef.current) {
      setSeries((prev) => [
        ...prev.slice(-59),
        {
          timeLabel: new Date().toLocaleTimeString(),
          sfinal: pred.alert.sfinal,
          p_edge: pred.p_edge,
          p_cloud: pred.p_cloud,
          body_temp_c: row.body_temp_c,
          heart_rate_bpm: row.heart_rate_bpm,
          ambient_temp_c: row.ambient_temp_c,
        },
      ]);
    }
  }

  async function handleCancelSos() {
    if (!latestHistory?.data.inputs) return;
    setCancelling(true);
    try {
      const inp = latestHistory.data.inputs;
      const res = await api.predict({
        device_id: userId,
        user_id: userId,
        body_temp_c: inp.body_temp_c,
        ambient_temp_c: inp.ambient_temp_c,
        temp_rise_rate_c_per_min: inp.temp_rise_rate_c_per_min,
        heart_rate_bpm: inp.heart_rate_bpm,
        hr_delta_bpm: inp.hr_delta_bpm,
        cancel_pressed: true,
      });
      setLatestPred(res);
      setLastUpdateMs(Date.now());
    } finally {
      setCancelling(false);
    }
  }

  const ageSec = lastUpdateMs !== null ? Math.max(0, (nowMs - lastUpdateMs) / 1000) : null;
  const stale = ageSec === null || ageSec > STALE_AFTER_SEC;
  const connected = Boolean(health);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100">
      <a href="#main-content" className="sr-only focus:not-sr-only focus:fixed focus:left-2 focus:top-2 focus:z-50 focus:rounded-lg focus:bg-blue-700 focus:px-4 focus:py-2 focus:text-white">
        Skip to main content
      </a>

      {/* Top Header */}
      <header className="sticky top-0 z-30 border-b border-slate-300 bg-white/95 backdrop-blur dark:border-slate-800 dark:bg-slate-950/95">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-3 px-4 py-3">
          <div className="flex min-w-0 items-center gap-3">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-blue-700 font-black text-white">
              HG
            </div>
            <div className="min-w-0">
              <h1 className="truncate text-base font-extrabold tracking-tight sm:text-lg">HeatGuard AI</h1>
              <div className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
                <span className={`inline-flex items-center gap-1 font-semibold ${connected ? "text-emerald-700 dark:text-emerald-400" : "text-red-700 dark:text-red-400"}`}>
                  {connected ? <Wifi className="h-3.5 w-3.5" aria-hidden="true" /> : <WifiOff className="h-3.5 w-3.5" aria-hidden="true" />}
                  {connected ? (wsConnected ? "Live WS" : "API Online") : "Disconnected"}
                </span>
                <span>·</span>
                <span className="truncate font-mono">{userId}</span>
              </div>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span className="hidden rounded-full border border-amber-700 bg-amber-100 px-2.5 py-1 text-[11px] font-bold text-amber-950 sm:inline-block dark:border-amber-500 dark:bg-amber-950 dark:text-amber-100">
              PROVISIONAL · Pending Patent PDF
            </span>
            <button
              type="button"
              onClick={() => setDark((d) => !d)}
              aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
              className="inline-flex h-10 w-10 items-center justify-center rounded-xl border border-slate-300 bg-white text-slate-800 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-100 dark:hover:bg-slate-800"
            >
              {dark ? <Sun className="h-4 w-4" aria-hidden="true" /> : <Moon className="h-4 w-4" aria-hidden="true" />}
            </button>
          </div>
        </div>

        {/* Desktop Nav */}
        <nav aria-label="Primary" className="mx-auto hidden max-w-6xl gap-1 px-4 pb-2 md:flex">
          {NAV_ITEMS.map(({ id, label, Icon }) => {
            const active = page === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setPage(id)}
                aria-current={active ? "page" : undefined}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold transition ${
                  active
                    ? "bg-blue-700 text-white"
                    : "text-slate-700 hover:bg-slate-200 dark:text-slate-300 dark:hover:bg-slate-800"
                }`}
              >
                <Icon className="h-4 w-4" aria-hidden="true" />
                {label}
              </button>
            );
          })}
        </nav>
      </header>

      {/* Mandatory Synthetic Data Disclaimer Banner (Rule 1) */}
      <div className="mx-auto max-w-6xl px-4 pt-3">
        <div
          role="note"
          className="rounded-xl border border-amber-700 bg-amber-50 px-4 py-2 text-xs font-medium text-amber-950 sm:text-sm dark:border-amber-500 dark:bg-amber-950/60 dark:text-amber-100"
        >
          <strong>SYNTHETIC DATASET DISCLAIMER:</strong>{" "}
          {health?.disclaimer ||
            "Trained on synthetically generated data — NOT clinical or real-world performance. Never use for medical decisions."}
        </div>
      </div>

      {/* Main Content */}
      <main id="main-content" className="mx-auto max-w-6xl px-4 pb-24 pt-4 md:pb-8">
        {page === "live" && (
          <LiveMonitor
            userId={userId}
            latest={latestPred}
            latestHistory={latestHistory}
            series={series}
            connected={connected}
            stale={stale}
            ageSec={ageSec}
            error={healthErr}
            onCancelSos={handleCancelSos}
            cancelling={cancelling}
            onGoSimulator={() => setPage("simulator")}
          />
        )}
        {page === "history" && <HistoryPage userId={userId} />}
        {page === "calibration" && <CalibrationFeedbackPage userId={userId} />}
        {page === "simulator" && (
          <SimulatorPage
            onSelectUser={setUserId}
            onPrediction={handleSimPrediction}
          />
        )}
        {page === "model" && <ModelInfoPage />}
      </main>

      {/* Mobile Bottom Nav */}
      <nav
        aria-label="Mobile navigation"
        className="fixed bottom-0 left-0 right-0 z-30 flex border-t border-slate-300 bg-white/95 backdrop-blur md:hidden dark:border-slate-800 dark:bg-slate-950/95"
      >
        {NAV_ITEMS.map(({ id, label, Icon }) => {
          const active = page === id;
          return (
            <button
              key={id}
              type="button"
              onClick={() => setPage(id)}
              aria-current={active ? "page" : undefined}
              className={`flex flex-1 flex-col items-center justify-center gap-0.5 py-2.5 text-[11px] font-semibold ${
                active ? "text-blue-700 dark:text-blue-400" : "text-slate-600 dark:text-slate-400"
              }`}
            >
              <Icon className="h-5 w-5" aria-hidden="true" />
              <span className="truncate">{label.split(" ")[0]}</span>
            </button>
          );
        })}
      </nav>
    </div>
  );
}
