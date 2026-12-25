# HeatGuard AI (Merged Prototype)

> **CRITICAL DISCLAIMER (Rule 1 — SYNTHETIC DATA):** The primary dataset (`data/raw/heat_stroke_band__GOOD_dataset.xlsx`, 5,000 rows, 25 users) is **synthetically generated, not clinically measured**. Every score, calibration result, quantization metric, API response, and UI output in this repository **does not show clinical or real-world accuracy** and must **not** be used for medical or safety-critical decisions.
>
> **Patent Status (Rule 2):** `docs/patent_application.pdf` is **not present** in this repository. All patent-specific constants and packet layouts remain marked **`PROVISIONAL`** in [docs/traceability.md](docs/traceability.md) and [configs/default.yaml](configs/default.yaml).
>
> **Private / Local Only (Rule 5):** Do not push to any public repository. No secrets or real SMS credentials are stored in code.

Merged HeatGuard AI wearable prototype combining:
- **Repo B base:** leak-free 5-feature binary ML pipeline (`20 dev / 5 held-out test users`, train-only scalers), selected `models/logistic_regression.joblib`, noise-augmented INT8 `EdgeMLP` (`firmware/model_data.h`), DSP & 3-phase IMU fall detector, alert fusion state machine with 26-byte CRC-16 SOS packet, MQTT handler, mock SMS, and ESP32-S3 dual-core PlatformIO firmware.
- **Repo A ported modules:** `PersonalCalibrationEngine` (20-min resting baseline + pause-on-move + hard safety override + thermal-gated daily EMA), verified-only feedback logger, SQLite persistence, `/users/{id}`, `/users/{id}/reset`, `/calibrate`, `/feedback`, `/sos/decode`, 5-level sensor noise stress test, and isolated unlabeled `data/external/X-data1-1km.csv` running-data sanity audit.

## Repository Structure
```text
ml/           # data.py, features.py, train.py, optimize.py, evaluation.py, export.py, edge_mlp.py, dsp.py, alert_engine.py, tests/
backend/      # app.py (FastAPI w/ Starlette fallback), common.py, mqtt_handler.py, sms_mock.py, services/, database/, tests/
frontend/     # React (Vite) web app wired to backend API (synthetic-data banner + PROVISIONAL badge)
firmware/     # ESP32-S3 dual-core PlatformIO project + model_data.h + non-blocking confirmed HW drivers
data/         # raw/ (synthetic xlsx), external/ (unlabeled X-data1-1km.csv), processed/ (user-disjoint splits.json)
models/       # Active artifacts only: scalers.json, logistic_regression.joblib, edge_mlp.json
configs/      # Single default.yaml config (features, splits, modeling, PROVISIONAL dsp & calibration)
docs/         # MERGE_PLAN.md, traceability.md, validation_plan.md, hardware_bringup.md
reports/      # data_audit.md, model_card.md, edge_export_report.md, optimization_report.md, robustness_and_running_audit.json, figures/
```

## Quick Start

### Python Backend & Tests (Target: Python 3.11; verified on Python 3.13.5)
```bash
pip install -r requirements.txt
python -m ml.train
python -m backend.tests.run_all
python -m ml.evaluation
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

### API Endpoints (Every response includes `disclaimer`)
- `GET /health` — runtime, active models (`logistic_regression`, `edge_mlp`), `PROVISIONAL` patent status
- `GET /users/{user_id}` / `POST /users/{user_id}/reset` — SQLite-persisted user profile, alert state, feedback counts
- `POST /calibrate` — resting baseline calibration (settle skip, pause-on-move, safety override, lock)
- `POST /predict` — strict 5-feature cloud + edge scoring, mock SMS, optional AlertEngine fusion & offline failover
- `POST /feedback` — human-verified-only feedback logging (blocks auto-prediction self-poisoning)
- `POST /sos/decode` — CRC-16 validation & decoding of 26-byte SOS packet hex

### React Frontend
```bash
cd frontend
npm install
npm run dev
```
*(Set `VITE_API_URL` if backend runs on a non-default URL; default is `http://127.0.0.1:8000`.)*

### ESP32-S3 Firmware (PlatformIO)
```bash
cd firmware
pio run -e esp32s3_mock
pio run -e esp32s3_hardware
```
*(Not compiled or hardware-tested inside this sandbox.)*

## Key Documentation
- [docs/MERGE_PLAN.md](docs/MERGE_PLAN.md)
- [docs/traceability.md](docs/traceability.md)
- [docs/validation_plan.md](docs/validation_plan.md)
- [docs/hardware_bringup.md](docs/hardware_bringup.md)
- [reports/data_audit.md](reports/data_audit.md)
- [reports/model_card.md](reports/model_card.md)
- [reports/edge_export_report.md](reports/edge_export_report.md)
- [reports/optimization_report.md](reports/optimization_report.md)
