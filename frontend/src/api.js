const API_BASE = (import.meta.env?.VITE_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.error || data.detail || `HTTP ${res.status}`);
  }
  return data;
}

export const api = {
  baseUrl: API_BASE,
  health: () => request("/health"),
  getUser: (userId) => request(`/users/${encodeURIComponent(userId)}`),
  resetUser: (userId) => request(`/users/${encodeURIComponent(userId)}/reset`, { method: "POST" }),
  predict: (payload) => request("/predict", { method: "POST", body: JSON.stringify(payload) }),
  calibrate: (payload) => request("/calibrate", { method: "POST", body: JSON.stringify(payload) }),
  feedback: (payload) => request("/feedback", { method: "POST", body: JSON.stringify(payload) }),
  decodeSos: (packetHex) => request("/sos/decode", { method: "POST", body: JSON.stringify({ packet_hex: packetHex }) }),
};
