import type {
  CalibrateResponse,
  FeedbackResponse,
  HealthResponse,
  HistoryResponse,
  ModelInfoResponse,
  PredictResponse,
  SimulatorRow,
  SosDecodeResponse,
  UserStateResponse,
} from "./types";

const ENV_BASE = (import.meta.env.VITE_API_URL as string | undefined) || "http://127.0.0.1:8000";
export const API_BASE = ENV_BASE.replace(/\/$/, "");

export function wsUrlForUser(userId: string, apiKey?: string): string {
  const wsProto = API_BASE.startsWith("https://") ? "wss://" : "ws://";
  const host = API_BASE.replace(/^https?:\/\//, "");
  const qs = apiKey ? `?api_key=${encodeURIComponent(apiKey)}` : "";
  return `${wsProto}${host}/ws/live/${encodeURIComponent(userId)}${qs}`;
}

async function req<T>(path: string, options: RequestInit = {}, apiKey?: string): Promise<T> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(options.headers as Record<string, string> | undefined),
  };
  if (apiKey) headers["X-API-Key"] = apiKey;

  const res = await fetch(`${API_BASE}${path}`, { ...options, headers });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || data.detail || `HTTP ${res.status}`);
  }
  return data as T;
}

export const api = {
  health: () => req<HealthResponse>("/health"),
  modelInfo: (apiKey?: string) => req<ModelInfoResponse>("/model/info", {}, apiKey),
  getUser: (userId: string, apiKey?: string) =>
    req<UserStateResponse>(`/users/${encodeURIComponent(userId)}`, {}, apiKey),
  getHistory: (userId: string, limit = 100, apiKey?: string) =>
    req<HistoryResponse>(`/users/${encodeURIComponent(userId)}/history?limit=${limit}`, {}, apiKey),
  resetUser: (userId: string, apiKey?: string) =>
    req<{ user_id: string; reset: boolean; disclaimer: string }>(
      `/users/${encodeURIComponent(userId)}/reset`,
      { method: "POST" },
      apiKey
    ),
  predict: (payload: Record<string, unknown>, apiKey?: string) =>
    req<PredictResponse>("/predict", { method: "POST", body: JSON.stringify(payload) }, apiKey),
  calibrate: (payload: Record<string, unknown>, apiKey?: string) =>
    req<CalibrateResponse>("/calibrate", { method: "POST", body: JSON.stringify(payload) }, apiKey),
  feedback: (payload: Record<string, unknown>, apiKey?: string) =>
    req<FeedbackResponse>("/feedback", { method: "POST", body: JSON.stringify(payload) }, apiKey),
  decodeSos: (packetHex: string, apiKey?: string) =>
    req<SosDecodeResponse>("/sos/decode", { method: "POST", body: JSON.stringify({ packet_hex: packetHex }) }, apiKey),
  simulatorUsers: (apiKey?: string) =>
    req<{ users: Array<{ user_id: string; row_count: number }>; note: string; disclaimer: string }>(
      "/simulator/users",
      {},
      apiKey
    ),
  simulatorRows: (userId: string, limit = 250, apiKey?: string) =>
    req<{ user_id: string; total_rows: number; rows: SimulatorRow[]; disclaimer: string }>(
      `/simulator/users/${encodeURIComponent(userId)}/rows?limit=${limit}`,
      {},
      apiKey
    ),
};
