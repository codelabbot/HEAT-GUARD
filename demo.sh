#!/usr/bin/env bash
# HeatGuard AI — One-Command Local Demo (Linux / macOS)
# Reminder: SYNTHETIC dataset only — not clinical or real-world accuracy.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ "${1:-}" != "--skip-tests" ]]; then
  echo "[1/3] Running test suite..."
  python3 -m backend.tests.run_all
fi

if [[ ! -d "$ROOT/frontend/node_modules" ]]; then
  echo "[2/3] Installing frontend dependencies..."
  npm --prefix "$ROOT/frontend" install
fi

echo "[3/3] Starting Backend (http://127.0.0.1:8000) and Frontend (http://127.0.0.1:5173)..."
python3 -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!
trap 'kill "$BACKEND_PID" 2>/dev/null || true' EXIT

npm --prefix "$ROOT/frontend" run dev
