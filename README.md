# HeatGuard AI (Merged Prototype)

> **CRITICAL DISCLAIMER (Rule 1 — SYNTHETIC DATA):** The primary dataset (`data/raw/heat_stroke_band__GOOD_dataset.xlsx`, 5,000 rows, 25 users) is **synthetically generated, not clinically measured**. Every score, calibration result, quantization metric, API response, and UI output in this repository **does not show clinical or real-world accuracy** and must **not** be used for medical or safety-critical decisions.
>
> **Patent Status (Rule 2):** `docs/patent_application.pdf` is **not present** in this repository. All patent-specific constants and packet layouts remain marked **`PROVISIONAL`** in [docs/traceability.md](docs/traceability.md) and [configs/default.yaml](configs/default.yaml).
>
> **Private / Local Only (Rule 5):** Do not push to any public repository. No secrets or real SMS credentials are stored in code.

## System Architecture

```mermaid
flowchart LR
  subgraph Wearable["ESP32-S3 Wearable (firmware/)"]
    S["MAX30205 · SHT31-D · MAX30101 · GSR\n(+ IMU/GPS/LoRa stubs)"]
    DSP["Core 1 DSP\nBandpass · NLMS · Beat Det · Fall Det"]
    EDGE["Core 0 EdgeMLP INT8\n(model_data.h, 568 B)"]
    PWR["PowerManager\n10 Hz / 100 Hz / Deep Sleep"]
    BUF["OfflineRingBuffer\n(128 records, zero heap)"]
    S --> DSP --> EDGE
    DSP --> PWR
  end

  subgraph Alert["Single Alert Engine (ml/alert_engine.py & C++ port)"]
    AE["Adaptive Fusion (alpha, EMA offset)\nCloud-Lost Failover\n6 s Confirm · 12 s Hysteresis\n15 s Dead-Man · 26-B CRC-16 SOS"]
  end

  subgraph Cloud["Cloud Backend (backend/)"]
    API["FastAPI / Starlette API\n+ WS /ws/live/{id}\nAuth · Rate Limit · Logging"]
    MQTT["MQTT Handler\n(heatguard/+/telemetry)"]
    CAL["Calibration & Verified Feedback\n(+ Fixed Safety Floor Guard)"]
    MOD["Canonical Cloud Model\nlogistic_regression.joblib"]
    DB["SQLite Store\n(SQLAlchemy / sqlite3)"]
    SMS["Mock SMS Sink\n(No Credentials)"]
    MQTT --> API
    API --> MOD
    API --> CAL
    API --> DB
    API --> SMS
  end

  subgraph UI["React + TS Web Console (frontend/)"]
    WEB["Live Monitor · History\nCalibration · Simulator · Model Info"]
  end

  EDGE --> AE
  MOD --> AE
  AE -->|"Offline"| BUF
  AE -->|"SOS 26-B"| SMS
  API <-->|"REST + WebSocket"| WEB
```

## Repository Structure
```text
ml/               # data.py, features.py, train.py, optimize.py, evaluation.py, export.py, edge_mlp.py, dsp.py, alert_engine.py, tests/
backend/          # app.py (FastAPI + Starlette), common.py, mqtt_handler.py, sms_mock.py, services/, database/, tests/, Dockerfile
frontend/         # React + TypeScript + Vite + Tailwind + Recharts web app (5 pages, dark/light, live WS), Dockerfile
firmware/         # ESP32-S3 PlatformIO project (model_data.h, power_manager.h, offline_buffer.h, alert parity harness)
data/             # raw/ (synthetic xlsx), external/ (unlabeled X-data1-1km.csv), processed/ (user-disjoint splits.json)
models/           # Active artifacts only: scalers.json, logistic_regression.joblib, edge_mlp.json
configs/          # Single default.yaml config (features, splits, modeling, PROVISIONAL dsp & calibration)
docs/             # MERGE_PLAN.md, traceability.md, validation_plan.md, hardware_bringup.md, VIVA_AND_PATENT_REVIEW.md
reports/          # data_audit.md, model_card.md, edge_export_report.md, optimization_report.md, robustness_and_running_audit.json, figures/
.github/workflows/ci.yml  # Python lint/tests, C++ parity, React build, PlatformIO build
docker-compose.yml        # Backend + Nginx-served Frontend
demo.ps1 / demo.sh        # One-command local demo launchers
```

## Quick Start

### One-Command Local Demo
```powershell
# Windows PowerShell
.\demo.ps1
```
```bash
# Linux / macOS
./demo.sh
```

### Docker Compose
```bash
cp .env.example .env
docker compose up --build
```
*(Frontend on `http://localhost:8080`, backend API on `http://localhost:8000`. Note: Docker is not installed in this sandbox, so `docker compose up` was not run here.)*

### Manual Commands (Target: Python 3.11; verified on Python 3.13.5)
```bash
pip install -r requirements.txt
python -m ml.train                 # Reproducible training, selection, skin-temp audit, INT8 export, model card
python -m backend.tests.run_all    # Full ML + backend + security + parity test suite
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

### API Endpoints (Every HTTP & WS payload includes `disclaimer`)
- `GET /health` — public liveness, active models, `storage_backend`, `auth_enabled`, `safety_floors`, `PROVISIONAL` patent status
- `GET /model/info` — parsed real training/evaluation/INT8/noise/skin-temp reports
- `GET /simulator/users` & `GET /simulator/users/{id}/rows` — **only** the 5 held-out test users
- `GET /users/{id}`, `GET /users/{id}/history`, `POST /users/{id}/reset` — SQLite-persisted profile, history, alert state, feedback counts
- `POST /calibrate` — resting baseline calibration (settle skip, pause-on-move, hard safety override, lock)
- `POST /predict` — single `AlertEngine` fusion, edge fallback on cloud/network failure, train-median imputation for missing non-core sensors (`skin_temp` rejected `422`), mock SMS
- `POST /feedback` — human-verified-only logging (never weakens thresholds below fixed safety floor)
- `POST /sos/decode` — CRC-16 validation & decoding of 26-byte SOS packet hex
- `WS /ws/live/{id}` — live telemetry & alert broadcast (optional `?api_key=` / `X-API-Key` auth)

*(Security: set `HEATGUARD_API_KEYS` or `HEATGUARD_API_KEY` and `HEATGUARD_REQUIRE_AUTH=true` in environment — zero secrets in code. Rate limit configurable via `HEATGUARD_RATE_LIMIT_PER_MIN`, default `120`/min.)*

## Key Documentation
- [docs/MERGE_PLAN.md](docs/MERGE_PLAN.md)
- [docs/traceability.md](docs/traceability.md)
- [docs/validation_plan.md](docs/validation_plan.md)
- [docs/hardware_bringup.md](docs/hardware_bringup.md)
- [docs/VIVA_AND_PATENT_REVIEW.md](docs/VIVA_AND_PATENT_REVIEW.md)
- [reports/data_audit.md](reports/data_audit.md)
- [reports/model_card.md](reports/model_card.md)
- [reports/edge_export_report.md](reports/edge_export_report.md)
- [reports/optimization_report.md](reports/optimization_report.md)
