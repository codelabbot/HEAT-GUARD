# Changelog

All notable changes to the **HeatGuard AI** merged prototype.

> **Disclaimer:** Trained and evaluated on a **synthetically generated dataset** (`data/raw/heat_stroke_band__GOOD_dataset.xlsx`). Scores do not indicate clinical or real-world accuracy. `docs/patent_application.pdf` is not present; patent-tied constants remain `PROVISIONAL`.

## [v1.0.0-prototype] — 2026-12-25

### Added
- **Unified architecture:** `ml/`, `backend/`, `frontend/`, `firmware/`, `data/`, `models/`, `configs/`, `docs/`, `reports/` (single copy of each module, single `configs/default.yaml`, single `requirements.txt`).
- **Reproducible ML pipeline (`python -m ml.train`):** leak-free 20 dev / 5 held-out test user split, train-only scalers, `F2 - 0.05 * FPR` + simplicity/Brier/size/speed selection (`logistic_regression` selected), skin-temperature stand-in failure audit, irregular time-gap disclosure, and INT8 export verification (`reports/model_card.md`).
- **Hardware-capable model benchmark (`python -m ml.hardware_benchmark`):** benchmarked 6 tiny ESP32-S3 candidates, promoted noise/bias/dropout-augmented `edge_mlp_24_12_robust_full` (`568 B` INT8, `100.00%` clean Float32/INT8 agreement) across 14 stress scenarios (`reports/hardware_model_report.md`).
- **Backend API & persistence:** FastAPI/Starlette dual app (`GET /health`, `/model/info`, `/simulator/users*`, `/users/{id}*`, `POST /predict`, `/calibrate`, `/feedback`, `/sos/decode`, `WS /ws/live/{id}`), SQLAlchemy/sqlite3 store, single `AlertEngine`, offline/cloud-failure edge fallback, train-median non-core imputation (`skin_temp` rejected `422`), fixed safety floors, env-based API key auth, rate limiting, logging, MQTT handler, and mock SMS.
- **React + TypeScript + Vite + Tailwind + Recharts UI:** 5 mobile-first dark/light accessible pages (Live Monitor with plain-English **Simple Check**, SOS Stage 0–3 presets, Custom SOS Set runner, History, Calibration & Feedback, Simulator, Model Info).
- **ESP32-S3 Firmware:** duty-cycled sensing (`10 Hz / 100 Hz`), safe Stage-0 deep sleep (`power_manager.h`), static `128`-record offline ring buffer (`offline_buffer.h`), C++ vs. Python `AlertEngine` parity harness & 3 parity bug fixes, and labeled battery life estimates.
- **Ops & Docs:** Docker Compose, `.env.example`, `.dockerignore`, `demo.ps1` / `demo.sh`, GitHub Actions CI (`.github/workflows/ci.yml`), architecture diagram in `README.md`, `docs/MERGE_PLAN.md`, `docs/traceability.md`, `docs/validation_plan.md`, `docs/hardware_bringup.md`, and `docs/VIVA_AND_PATENT_REVIEW.md`.
- **Verification:** `50/50` Python tests passed; `tsc --noEmit && vite build` passed; browser QA passed on all 5 pages (`0` console/network errors). *(Not compiled locally: PlatformIO `pio` / host `g++` / Docker.)*
