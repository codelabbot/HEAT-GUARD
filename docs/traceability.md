# HeatGuard AI — Patent-to-Implementation Traceability Matrix

> **CRITICAL DISCLAIMER (Rule 1 — SYNTHETIC DATA):** The dataset (`data/raw/heat_stroke_band__GOOD_dataset.xlsx`) is **synthetically generated, not clinically measured**. All dataset-derived ML scores, calibration demos, and synthetic DSP unit checks **do not show real-world or medical performance**.
>
> **Patent PDF Status (Rule 2 — MISSING):** `docs/patent_application.pdf` is **not present** in this repository (`c:\marge patient project\docs\`). Earlier Repo B docs referenced `docs/patient_application_base_.pdf`, which is also absent. **No patent claim or numerical constant has been invented.** Every row depending on exact patent specifications (§5.3, §5.6–§5.8, §5.13, numbered claims, GPIO pins, and resting baseline duration) is marked **`PROVISIONAL`** until `docs/patent_application.pdf` is uploaded and audited line-by-line.

## Status Legend
- **IMPLEMENTED:** Built and verified against artifacts present in the repository (subject to synthetic-dataset disclaimer).
- **SIMULATED:** Implemented and unit-tested using **SYNTHETIC** signals, mocked services, or local stand-ins because required sensors, brokers, SMS gateways, or hardware are absent. Verifies software behavior — **not** real-world accuracy.
- **NOT TESTABLE:** Cannot be meaningfully verified in the current dataset/environment.

## Traceability Table

| Feature / Patent Area | Status | Code / Artifact | Notes & `PROVISIONAL` Flags |
| --- | --- | --- | --- |
| Dataset schema, range, missing/dup audit & `hr_delta_bpm` identity | `IMPLEMENTED` | `ml/data.py`, `reports/data_audit.md` | 5,000 rows × 22 cols, 25 users, exact `hr_delta_bpm == heart_rate_bpm - hr_baseline_bpm`. |
| External running-data sanity audit (`X-data1-1km.csv`) | `IMPLEMENTED` | `data/external/X-data1-1km.csv`, `ml/evaluation.py`, `ml/tests/test_evaluation.py` | 700 rows, 70 trials, **unlabeled**, `skin_temp` only (never mixed with training or core `body_temp_c`). |
| Core temperature estimation (skin-to-core formula) | `NOT TESTABLE` | `configs/default.yaml` (`apply_skin_to_core_formula: false`), `firmware/include/config.h` (`HG_SKIN_TO_CORE_OFFSET_C = 0.0f`) | `body_temp_c` is already an estimated core temp in synthetic data. **`PROVISIONAL`:** offset awaits reference calibration & patent PDF. |
| 10-minute-ahead prediction & sequence modeling | `NOT TESTABLE` | `reports/data_audit.md`, `reports/model_card.md` | Per-user gaps median `138.0` min (`3.60%` ≤ 10 min). Using same-timestamp `elevated_risk = (label >= 2)` stand-in. |
| **§5.3 PPG band-pass filter** (Butterworth cascaded biquads) | `SIMULATED` | `ml/dsp.py` (`BandpassFilter`), `ml/tests/test_dsp.py` | **No raw PPG in dataset.** Unit-tested on SYNTHETIC signals only. **`PROVISIONAL`:** order/cutoffs (`4`, `0.5–4.0 Hz`) pending patent PDF. |
| **§5.3 NLMS adaptive motion-artifact filter** | `SIMULATED` | `ml/dsp.py` (`NLMSFilter`), `ml/tests/test_dsp.py` | **No raw PPG/accel in dataset.** **`PROVISIONAL`:** taps/step size (`16`, `0.1`) pending patent PDF. |
| **§5.3 60 s on-device resting baseline calibration** | `SIMULATED` | `ml/dsp.py` (`BaselineCalibrator`), `firmware/include/dsp_port.h`, `configs/default.yaml` (`dsp.baseline`) | **`PROVISIONAL`:** `60 s` duration conflicts with Repo A's `20 min + 3 min` cloud calibration; both kept parameterized until patent PDF clarifies. |
| **Personal 20-min resting calibration + hard safety override + thermal-gated EMA** | `SIMULATED` | `backend/services/calibration.py`, `configs/default.yaml` (`calibration`), `backend/tests/test_calibration.py` | Ported from Repo A Phase 5 (decoupled from LightGBM, uses canonical 5-feat model). **`PROVISIONAL`:** `1200 s` rest, `180 s` settle, `α=0.05`, safety override `39.8 °C / 175 bpm`. |
| **§5.7 3-phase IMU fall detector** | `SIMULATED` | `ml/dsp.py` (`FallDetector`), `ml/tests/test_dsp.py` | **No IMU data in dataset.** **`PROVISIONAL`:** free-fall (`0.6 g`), impact (`2.5 g`), immobility (`2.0 s`), tilt (`45°`). |
| GSR & ambient humidity sensing | `NOT TESTABLE` | `firmware/include/hw_drivers.h` (`GsrAdcDriver`, `Sht31Driver`) | Absent from dataset; not ML inputs. **`PROVISIONAL`:** `HG_GSR_US_PER_VOLT`. |
| Exact 5-input ML pipeline, 20/5 user-disjoint split & train-only scalers | `IMPLEMENTED` | `ml/features.py`, `data/processed/splits.json`, `models/scalers.json`, `ml/tests/test_features.py` | Zero user leakage verified by `assert_no_user_leakage()`. Zero actuator/`risk_category` inputs. |
| Canonical cloud model (`logistic_regression.joblib`) & Edge MLP (`5-24-12-1`) | `IMPLEMENTED` | `ml/training.py`, `ml/edge_mlp.py`, `models/logistic_regression.joblib`, `models/edge_mlp.json` | Aligned backend & model selection (`selected_best_model = "logistic_regression"` in `reports/metrics_summary.json`). Unused `random_forest.joblib`, `hist_gradient_boosting.joblib`, `cloud_ensemble.joblib`, and duplicate `edge_mlp_noise_aug.json` removed. |
| 5-level sensor noise stress test (held-out test users) | `IMPLEMENTED` | `ml/evaluation.py`, `reports/robustness_and_running_audit.json`, `ml/tests/test_evaluation.py` | Synthetic noise ladder (Clean → Extreme) on 5 held-out test users only. |
| Verified-only feedback logging (SQLite) | `IMPLEMENTED` | `backend/services/feedback.py`, `backend/database/store.py`, `backend/tests/test_feedback.py` | Marks `eligible_for_retrain = True` only for `human_verified` labels; blocks auto-prediction self-poisoning. |
| Edge INT8 quantization & C header export (`568 B` weights+biases) | `SIMULATED` | `ml/export.py`, `firmware/model_data.h`, `reports/edge_export_report.md`, `ml/tests/test_edge_export.py` | Calibrated on 16 train users only (`0` test users). No TensorFlow in sandbox → `.tflite` flatbuffer **not** emitted. |
| TFLite Micro tensor arena (`< 20 kB` target) | `NOT TESTABLE` | `reports/edge_export_report.md` (`UNVERIFIED`) | Requires TensorFlow conversion & `interpreter->arena_used_bytes()` on physical ESP32-S3. |
| Cloud REST API (`/health`, `/users/*`, `/calibrate`, `/predict`, `/feedback`, `/sos/decode`) | `IMPLEMENTED` | `backend/app.py`, `backend/common.py`, `backend/tests/test_backend.py` | FastAPI when installed; Starlette ASGI fallback active here. Synthetic `disclaimer` attached to **every** response (incl. 422 errors). |
| Cloud MQTT handler & mock SMS | `SIMULATED` | `backend/mqtt_handler.py`, `backend/sms_mock.py` | Decoupled `handle_message()` unit-tested; no live broker, `paho-mqtt`, or real SMS credentials. |
| **§5.6–§5.8 Alert fusion (`alpha`, `SFinal`, EMA offset, 10 s cloud-lost), 6 s/12 s hysteresis, 15 s dead-man & cancel** | `SIMULATED` | `ml/alert_engine.py`, `firmware/include/alert_engine_port.h`, `ml/tests/test_alert_engine.py` | Pure-Python + C++17 port. **`PROVISIONAL`:** exact §5.6–§5.8 constants pending patent PDF. |
| **§5.6–§5.8 26-byte SOS packet with CRC-16** | `SIMULATED` | `ml/alert_engine.py`, `backend/app.py` (`/sos/decode`) | Pack/unpack, no-GPS-fix zeroing & CRC tamper rejection tested. **`PROVISIONAL`:** exact byte layout & CRC-16/CCITT-FALSE variant. |
| React web console (`frontend/`) | `SIMULATED` | `frontend/src/App.jsx`, `frontend/src/api.js` | Scaffolded with synthetic disclaimer banner & `PROVISIONAL` badge; `npm install`/Vite build not run offline in sandbox (`node --check` passed on `api.js`/`vite.config.js`). |
| ESP32-S3 dual-core PlatformIO firmware | `SIMULATED` | `firmware/` | Non-blocking `MAX30205`, `SHT31-D`, `MAX30101`, `GSR` ADC + stubs. Not compiled (`no pio/g++`) and not hardware-tested. **`PROVISIONAL`:** GPIO pins in `firmware/include/config.h`. |
| **§5.13 Real-data validation plan & limitations** | `NOT TESTABLE` | `docs/validation_plan.md` | Provisional engineering + IRB blueprint pending `docs/patent_application.pdf`. |

## Patent Claim Audit Note (Rule 2)
Because `docs/patent_application.pdf` is **not** present in this workspace, numbered patent claims cannot be quoted or verified. Once `docs/patent_application.pdf` is placed in `docs/`, re-audit every `PROVISIONAL` row above line-by-line and update any disagreeing code/config values after user confirmation.
