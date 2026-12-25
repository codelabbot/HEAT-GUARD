# HeatGuard AI — Repository Merge Plan

> **CRITICAL DISCLAIMER (Rule 1 — SYNTHETIC DATA):** The primary dataset (`heat_stroke_band__GOOD_dataset.xlsx`, 5,000 rows, 25 users) is **synthetically generated, not clinically measured**. Every ML, calibration, quantization, API, and dashboard metric cited from either prototype reflects synthetic data separability — **never** clinical or real-world accuracy. This disclaimer will appear in `README.md`, **every** API response, and the UI.
>
> **PATENT SOURCE OF TRUTH (Rule 2 — MISSING PDF):** `docs/patent_application.pdf` is **not present** in either repository. Repo B docs refer to a different filename (`docs/patient_application_base_.pdf`), which is also absent. **No patent value has been invented.** All patent-tied constants (DSP filter order/cutoffs, NLMS taps/step size, resting baseline duration, fall thresholds, `SFinal` alert bands/EMA/hysteresis/dead-man timing, 26-byte SOS packet layout & CRC-16 variant, GPIO pins, and skin-to-core offset) are marked **`PROVISIONAL`** until `docs/patent_application.pdf` is provided and audited line-by-line.
>
> **No Code Written Yet:** This document is the approved-architecture proposal created after read-only inspection of both repositories.

---

## 1. Source Repositories (Read-Only, Gitignored)

Both upstream repositories are cloned read-only into `_sources/`, which is excluded from git via `.gitignore` (verified with `git check-ignore -v _sources/repo_a _sources/repo_b`).

| Label | Local Path | Upstream URL | Commit | Role in Merge |
| --- | --- | --- | --- | --- |
| **Repo A** | `_sources/repo_a/` | `https://github.com/Bidhan012-ops/heatstroke-detecter` | `183f0c20` | Port unique modules: personal calibration, verified feedback log, `/calibrate`, `/feedback`, `/sos/decode`, `/users/{user_id}*`, noise stress test & `X-data1-1km.csv` running-data sanity audit |
| **Repo B** | `_sources/repo_b/` | `https://github.com/codelabbot/patient-project-HeatGuard-AI` | `5a520d5` | **Base architecture**: `src/heatguard/` package, `configs/default.yaml`, leak-free 20/5 user split & train-only scalers, `models/`, `backend/`, `dashboard/`, `firmware/`, `tests/`, `scripts/reproduce.py`, `docs/`, `reports/` |

**Environment Baseline (verified):**
- `Python 3.13.5` (Repo B target noted as `3.11`).
- Installed: `numpy 2.5.4`, `pandas 3.1.1`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `joblib 1.6.0`, `openpyxl 3.1.5`, `PyYAML 6.0.3`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `httpx 0.28.1`, `starlette 1.10.0`, `uvicorn 0.54.0`, `streamlit 1.67.0`, `plotly 7.1.0`, `altair 6.3.0`.
- **Not installed:** `lightgbm`, `fastapi`, `pydantic`, `pytest`, `paho-mqtt`, `shap`, `tensorflow`, PlatformIO (`pio`), C++ compiler (`g++`).
- Repo B's baseline runner executed cleanly: `python _sources/repo_b/scripts/reproduce.py` -> **36/36 passed, 0 failed** (`17/17` required artifacts present).

**Secret Scan (Rule 5):** Regex scan across `.py`, `.yaml`, `.yml`, `.json`, `.h`, `.cpp`, `.md`, `.ini`, `.txt` in both repos returned **0 matches**. No public pushes will be performed.

---

## 2. Duplicate & Diff Audit (`vendor_p2/` and Shared Files)

All 6 files shared between Repo A and Repo B are **byte-for-byte identical** (matching byte size and SHA-256 hash; zero diff):

| Artifact | Repo A Path | Repo B Path | Size (B) | SHA-256 (prefix) | Diff Result | Action |
| --- | --- | --- | ---: | --- | --- | --- |
| `edge_mlp.py` | `phases/phase_06_integrated_pipeline/vendor_p2/edge_mlp.py` | `src/heatguard/edge_mlp.py` | `9,831` | `08A94D0C7B29` | **IDENTICAL** | Keep Repo B copy only; delete vendor duplicate |
| `dsp.py` | `phases/phase_06_integrated_pipeline/vendor_p2/dsp.py` | `src/heatguard/dsp.py` | `25,545` | `1FC36D14EE78` | **IDENTICAL** | Keep Repo B copy only; delete vendor duplicate |
| `alert_engine.py` | `phases/phase_06_integrated_pipeline/vendor_p2/alert_engine.py` | `src/heatguard/alert_engine.py` | `16,780` | `7F1F6FE5284B` | **IDENTICAL** | Keep Repo B copy only; delete vendor duplicate |
| `edge_mlp_noise_aug.json` | `phases/phase_06_integrated_pipeline/vendor_p2/edge_mlp_noise_aug.json` | `models/edge_mlp_noise_aug.json` | `15,838` | `CAAB030A6E2D` | **IDENTICAL** | Keep Repo B copy only; delete vendor duplicate |
| `edge_mlp.json` *(within B)* | *(compared against A's `edge_mlp_noise_aug.json`)* | `models/edge_mlp.json` | `15,838` | `CAAB030A6E2D` | **IDENTICAL** | **Note:** In Repo B, commit `5a520d5` already promoted `edge_mlp_noise_aug.json` into `models/edge_mlp.json` (identical SHA-256 `CAAB030A6E2D5AFC`) |
| `model_data.h` | `phases/phase_06_integrated_pipeline/vendor_p2/model_data.h` | `firmware/model_data.h` | `6,544` | `13C1BB3AAEFF` | **IDENTICAL** | Keep Repo B copy only; delete vendor duplicate |
| `heat_stroke_band__GOOD_dataset.xlsx` | `phases/phase_01_data_prep/raw/heat_stroke_band__GOOD_dataset.xlsx` | `data/raw/heat_stroke_band__GOOD_dataset.xlsx` | `597,248` | `50C93C8633A9` | **IDENTICAL** | Keep Repo B copy only |

**Additional clutter in Repo A to exclude from the merged repo:**
- 6 committed `__pycache__/*.pyc` files (`calibration_engine`, `app`, `test_phase6b_api`, `alert_engine`, `dsp`, `edge_mlp`).
- Editor-specific configs (`.vscode/settings.json`, `pyrightconfig.json` with hardcoded `phases/...` paths).
- Hardcoded `header_path` inside Repo B's `reports/edge_export_summary.json` (`C:\Users\gamin\.gemini\antigravity\scratch\heatguard-ai\firmware\model_data.h`) — should be converted to repo-relative `firmware/model_data.h` during merge cleanup.

---

## 3. Complete Module-by-Module Decision Table

Every module, config, dataset, artifact, firmware file, test, and report across both repos is accounted for below.

### 3.1 Core Library, Data Prep & ML Pipeline

| Domain / Module | Repo A Version | Repo B Version | Keep / Port Decision | Rationale |
| --- | --- | --- | --- | --- |
| Package init | *(none)* | `src/heatguard/__init__.py` | **Keep B** | Standard `src/` package layout |
| Config | Hardcoded constants across `run_phase*.py` | `configs/default.yaml` | **Keep B + extend** | Single YAML source of truth; add `calibration:` and `audit:` sections (`PROVISIONAL`) |
| Raw dataset | `phases/phase_01_data_prep/raw/heat_stroke_band__GOOD_dataset.xlsx` | `data/raw/heat_stroke_band__GOOD_dataset.xlsx` | **Keep B** | Identical SHA-256 (`50C93C8633A9`) |
| External running dataset | `phases/phase_01_data_prep/raw/X-data1-1km.csv` (700×12 unlabeled) | *(none)* | **Port A** → `data/external/X-data1-1km.csv` | Valuable real-world sanity-check data; strictly isolated from training (contains `skin_temp`, never core temp) |
| Data validation & audit | `phases/phase_01_data_prep/run_phase1.py` | `src/heatguard/data.py` | **Keep B** (+ port A's `X-data1-1km.csv` loader) | B checks schema, ranges, `hr_delta` identity, `Class_Summary`, `Data_Dictionary`, time gaps, synthetic i.i.d. signatures, single-feature CV, and plots |
| Features, splits & scalers | `run_phase1.py` (5-fold `StratifiedGroupKFold` over all 25 users; no held-out test set; no saved scaler JSON) | `src/heatguard/features.py` + `data/processed/splits.json` + `models/scalers.json` | **Keep B** | Strict 20 dev / 5 held-out test users, `assert_no_user_leakage()`, train-fold-only `StandardScaler` & medians |
| Baseline / cloud training | `phases/phase_02_baseline_model/run_phase2.py` (11 & 7 feats, 4-class LogReg/RF) + `phases/phase_03_cloud_lgbm/run_phase3.py` (11 & 7 feats, 4-class LightGBM + temp scaling on all 5,000 rows) | `src/heatguard/train.py` (5 feats, binary `elevated_risk >= 2`, dev-only tuning, 5 models + secondary 4-class comparison) + `src/heatguard/optimize.py` | **Keep B** (canonical 5-feat binary pipeline); do **not** merge A's full-dataset-fit `lgbm_cloud_v1` into default path | Avoids 5-feat vs 11-feat split brain, removes full-dataset fit / early-stopping leakage concerns, runs without `lightgbm` |
| Noise & running-data audit | `phases/phase_04_evaluation_audit/run_phase4.py` (5-level Gaussian noise stress test + TreeSHAP + `X-data1-1km.csv` counterfactual probe) | Partial noise/missing ablation in `train.py` & `optimize.py` | **Port A** → `src/heatguard/audit_robustness.py` (adapted to B's canonical 5-feat model + held-out test users; no `lightgbm` dependency) | Adds Clean/Light/Moderate/Heavy/Extreme noise ladder + real running HR/heat monotonicity check without substituting `skin_temp` as core temp |
| Edge MLP | `vendor_p2/edge_mlp.py` + `vendor_p2/edge_mlp_noise_aug.json` | `src/heatguard/edge_mlp.py` + `models/edge_mlp.json` (`== edge_mlp_noise_aug.json`) | **Keep B** | Byte-for-byte identical; single source of truth |
| Edge INT8 export | `vendor_p2/model_data.h` | `src/heatguard/edge_export.py` + `firmware/model_data.h` | **Keep B** | Byte-for-byte identical header; B owns reproducible export & `16 train / 0 test` calibration assertion |
| DSP & IMU fall detector | `vendor_p2/dsp.py` | `src/heatguard/dsp.py` | **Keep B** | Byte-for-byte identical; includes `BandpassFilter`, `NLMSFilter`, `PpgHeartRateEstimator`, `BaselineCalibrator` (60 s), `FallDetector` |
| Alert fusion & 26-B SOS | `vendor_p2/alert_engine.py` | `src/heatguard/alert_engine.py` | **Keep B** | Byte-for-byte identical; pure-Python zero-dep reference matching C++17 port |
| Personal calibration & verified feedback | `phases/phase_05_personal_calibration/calibration_engine.py` (`PersonalCalibrationEngine`, `CalibrationConfig`, `UserProfile`, `HeatGuardScorer`, `log_feedback_event`) + `run_phase5_demo.py` | *(none; only 60 s `BaselineCalibrator` in `dsp.py`)* | **Port A** → `src/heatguard/calibration.py` + `src/heatguard/feedback.py` *(refactored to use B's 5-feat model & `models/scalers.json` instead of `lgbm_cloud_v1.txt`)* | Preserves A's strongest unique feature: settling skip, pause-on-move, outlier rejection, hard safety override during calibration, thermal-gated daily EMA (`α=0.05`), and human-verified-only JSONL feedback logger |
| Integration demo script | `phases/phase_06_integrated_pipeline/run_phase6_integration.py` | `scripts/reproduce.py` | **Keep B** `scripts/reproduce.py` (+ port A's calibration/feedback/SOS end-to-end checks into `tests/`) | Replaces standalone demo script with automated reproducible test checks |
| Quick model tester | `test_model.py` (LightGBM CLI tester) | `tests/` + `scripts/reproduce.py` | **Drop A** (covered by `tests/` & `backend/`; optional CLI helper can be considered later) | Coupled to `lightgbm` & 11-feat `lgbm_cloud_v1.txt` |

### 3.2 Backend API, Messaging & Dashboard

| Domain / Module | Repo A Version | Repo B Version | Keep / Port Decision | Rationale |
| --- | --- | --- | --- | --- |
| Cloud REST API | `phases/phase_06b_backend/app.py` (FastAPI-only; `/health`, `/users/{user_id}`, `/users/{user_id}/reset`, `/calibrate`, `/predict`, `/feedback`, `/sos/decode`; hardcoded Edge scalers; disclaimer only on `/health`) | `backend/app.py` (FastAPI + Starlette ASGI fallback; `/health`, `/predict`; strict 5-feat validation; disclaimer on `/health` & `/predict`) | **Keep B base + port A endpoints** (`/users/{user_id}`, `/users/{user_id}/reset`, `/calibrate`, `/feedback`, `/sos/decode`) | Works in offline/Starlette environments AND with FastAPI when installed; loads scalers from `models/scalers.json`; **adds synthetic disclaimer to every endpoint**; uses B's selected cloud model (see §4 Conflict #2) |
| Shared API validation & scoring | Inline Pydantic models + `HeatGuardScorer` in `phase_06b_backend/app.py` | `backend/common.py` (`PayloadValidationError`, `validate_predict_payload`, `HeatGuardPredictor`, `classify_alert_band`) | **Keep B + extend** | Centralizes strict bounds, extra/leakage-field rejection, and model loading; remove hardcoded `DEFAULT_RF_MODEL_PATH` mismatch |
| MQTT telemetry handler | *(none)* | `backend/mqtt_handler.py` | **Keep B** | Clean decoupled `handle_message()` testable without a broker |
| Mock SMS dispatcher | *(none)* | `backend/sms_mock.py` | **Keep B** | Credential-free mock sink (Rule 5 safe) |
| Interactive UI / Dashboard | *(none)* | `dashboard/app.py` (Streamlit test-set replay on 5 held-out users, online/offline toggle, simulated fall, cancel, 26-B SOS hex) | **Keep B** *(update model label & loader to match selected cloud model; optionally add calibration/feedback panel in a later step)* | Already includes prominent synthetic-data warning and headless `AppTest` |

### 3.3 ESP32-S3 Firmware (Keep B verbatim as base)

| File | Repo A Version | Repo B Version | Decision |
| --- | --- | --- | --- |
| `firmware/platformio.ini` | *(none)* | Dual env (`esp32s3_mock`, `esp32s3_hardware`) | **Keep B** |
| `firmware/README.md` | *(none)* | Honesty disclosure, wiring & build instructions | **Keep B** |
| `firmware/model_data.h` | `vendor_p2/model_data.h` (identical) | `firmware/model_data.h` (568 B INT8 weights+biases) | **Keep B** |
| `firmware/include/config.h` | *(none)* | FreeRTOS schedule, `PROVISIONAL` GPIO/DSP/alert params | **Keep B** *(sync calibration duration comment once Conflict #4 decided)* |
| `firmware/include/sensor_interfaces.h` | *(none)* | Pure virtual interfaces + `SensorSnapshot` | **Keep B** |
| `firmware/include/hw_drivers.h` | *(none)* | Non-blocking `MAX30205`, `SHT31-D`, `MAX30101`, `GSR` ADC + stubs | **Keep B** |
| `firmware/include/mock_sensors.h` | *(none)* | Mock implementations of all 7 interfaces | **Keep B** |
| `firmware/include/mock_dataset.h` | *(none)* | 32 verbatim synthetic dataset rows for replay | **Keep B** |
| `firmware/include/dsp_port.h` | *(none)* | Header-only C++17 DSP + PPG HR estimator (zero heap) | **Keep B** |
| `firmware/include/alert_engine_port.h` | *(none)* | Header-only C++17 `AlertEngine` + 26-B CRC-16 SOS | **Keep B** |
| `firmware/src/main.cpp` | *(none)* | Dual-core FreeRTOS entry point (zero `delay()`) | **Keep B** |

### 3.4 Tests, Scripts, Models, Reports & Docs

| Category | Repo A | Repo B | Decision |
| --- | --- | --- | --- |
| Tests | `phase_06b_backend/test_phase6b_api.py` (8 API tests, FastAPI-only); demo assertions in `run_phase5_demo.py` & `run_phase6_integration.py` | `tests/test_{data,features,edge_export,backend,alert_engine,dsp,dashboard}.py` (36 tests) | **Keep B + add** `tests/test_calibration.py`, `tests/test_feedback.py`, `tests/test_audit_robustness.py`, and expand `tests/test_backend.py` with ported A endpoint tests |
| Reproducibility runner | *(none; manual `python phases/...`)* | `scripts/reproduce.py` | **Keep B + extend** required-artifact list & new test modules |
| Saved model artifacts | `logreg_baseline.joblib`, `rf_baseline.joblib`, `lgbm_cloud_v1.{joblib,txt}`, `lgbm_cloud_v1_core7.joblib`, `lgbm_cloud_v1_calibrator.json` | `logistic_regression.joblib`, `random_forest.joblib`, `hist_gradient_boosting.joblib`, `cloud_ensemble.joblib`, `edge_mlp.json`, `edge_mlp_noise_aug.json`, `scalers.json` | **Keep B** *(do not commit A's 11-feat LightGBM binaries; see Conflict #1/#2)* |
| Docs | `IMPLEMENTATION_PLAN.md` | `README.md`, `docs/{traceability,validation_plan,hardware_bringup}.md` | **Keep B + add** `docs/MERGE_PLAN.md`; normalize patent PDF filename note to `docs/patent_application.pdf` |
| Reports & figures | `phase{1..6}_*.json`, `phase4_model_comparison.csv`, 6 PNGs | `data_audit.md`, `model_card.md`, `edge_export_report.md`, `optimization_report.md`, JSON summaries, 12 PNGs | **Keep B** + add robustness/running-data audit report & figure generated by `audit_robustness.py` *(do not mix A's 25-user CV numbers into B's 20/5 held-out tables)* |
| Dependencies | *(no `requirements.txt`)* | `requirements.txt` | **Keep B + organize** core runnable deps vs optional extras (`lightgbm`, `fastapi`, `pydantic`, `pytest`, `paho-mqtt`, `shap`, `tensorflow`) |
| Generated runtime files | `user_profile_DEMO_01.json`, `feedback_log_DEMO_01.jsonl`, `oof_predictions_phase*.csv`, `train_ready_dataset.csv`, `running_check_dataset.csv`, `*.pyc` | *(none)* | **Drop** (regenerate outputs via scripts; keep `*.jsonl` and `backend/state/` gitignored) |

---

## 4. Conflicts & Resolutions

| # | Conflict Area | Repo A | Repo B | Proposed Resolution / Question for Approval |
| --- | --- | --- | --- | --- |
| **1** | **Feature set & target** | **11 features** (`body_temp_c`, `ambient_temp_c`, `temp_rise_rate_c_per_min`, `heart_rate_bpm`, `hr_baseline_bpm`, `hr_delta_bpm`, `gps_speed_kmh`, + 4 one-hot `activity_state`), **4-class** target (`0..3`) | **5 features** (`body_temp_c`, `ambient_temp_c`, `temp_rise_rate_c_per_min`, `heart_rate_bpm`, `hr_delta_bpm`), **binary** `elevated_risk = (label >= 2)` | **Keep B's 5-feature binary contract** as canonical so cloud, `EdgeMLP`, `firmware/model_data.h`, `models/scalers.json`, `mqtt_handler.py`, and `dashboard/app.py` share one leak-free contract. *(Repo A's `/calibrate` and `/feedback` accept optional `activity_state`/`gps_speed_kmh`/`imu_std_g` for quality gating and audit logs — never fed into the 5-feature ML model.)* |
| **2** | **Cloud model selection (includes internal B contradiction)** | **LightGBM** (`lgbm_cloud_v1.txt`, 4-class, temp-scaled `T=0.999839`; OOF Acc `0.9854`, Macro F1 `0.9829`, Log Loss `0.0450`) | **`model_card.md` & `metrics_summary.json` selected Logistic Regression** (`selected_best_model = "logistic_regression"`, CV criterion `F2 - 0.05 * FPR`), *yet* `backend/common.py`, `backend/app.py`, and `dashboard/app.py` all load **`random_forest.joblib`**! *(Also contains `cloud_ensemble.joblib` from `optimize.py`, unwired.)* | **Switch default cloud model to `models/logistic_regression.joblib`** (matching B's documented CV selection criterion and shipping the built-in train-only `scaler`!), while allowing `model_path` override in `create_app()`/`HeatGuardPredictor` for RF/HistGB/ensemble comparison. Keep LightGBM **not** required (not installed in this environment; note it as optional future plugin if retrained strictly on the 20 dev users). **Please confirm** if you prefer `logistic_regression.joblib` (matches `model_card.md`) vs `random_forest.joblib` (matches current `backend/common.py`). |
| **3** | **Split, leakage & scaler hygiene** | 5-fold `StratifiedGroupKFold` over **all 25 users** (no held-out test set); validation fold passed to LightGBM `early_stopping`; final `lgbm_cloud_v1` & global `T` fit on **all 5,000 rows**; `phase_06b_backend/app.py` **hardcodes** `EDGE_SCALER_MEAN`/`STD`; `phase1_report.json` flags `gps_sos_triggered` `exact_1to1_with_target: false` (because it is `1` only for class 3, still exact target leakage — correctly dropped!) | Strict **20 dev / 5 held-out test users** (`USER_10`, `USER_16`, `USER_17`, `USER_20`, `USER_21`); `StandardScaler` fit on training folds only (`models/scalers.json`); `assert_no_user_leakage()` tested against tampering | **Keep B's split & scaler policy exclusively.** Load EdgeMLP scalers dynamically from `models/scalers.json["edge_mlp_final_train"]` everywhere (zero hardcoded arrays in Python backend). Never mix A's 25-user CV metrics with B's 20/5 metrics. |
| **4** | **Resting baseline calibration duration** | `PersonalCalibrationEngine`: **20 min (`1200 s`) + `3 min` (`180 s`) settling**, pause-on-movement, PPG outlier rejection, hard safety override, thermal-gated daily EMA (`α=0.05`) | `dsp.py` `BaselineCalibrator`, `configs/default.yaml`, & firmware `config.h`: **`60 s`** resting baseline | **Unresolved pending `docs/patent_application.pdf` — mark both `PROVISIONAL`.** In Python backend/calibration engine, keep A's full state machine parameterized via `configs/default.yaml` (`calibration.target_valid_rest_sec: 1200.0`, `settle_sec: 180.0` for cloud personalization), while keeping `dsp.py`/firmware `60 s` on-device boot baseline documented separately as a provisional engineering default. **Please confirm** whether both modes should coexist or share one duration. |
| **5** | **Synthetic-data disclaimer in API** | Only `/health` includes `disclaimer`; **missing** on `/predict`, `/calibrate`, `/feedback`, `/users/{user_id}`, `/sos/decode` | Included on `/health`, `/predict`, MQTT, and `dashboard/app.py` | **Enforce Rule 1 uniformly:** add a shared `SYNTHETIC_DISCLAIMER` constant in `backend/common.py` and attach `"disclaimer"` to **every** HTTP and MQTT JSON response (and error/reset metadata where applicable). |
| **6** | **Missing patent PDF & filename mismatch** | Does not mention patent PDF | References `docs/patient_application_base_.pdf` (absent) | **User Rule 2 specifies `docs/patent_application.pdf`** (also absent). Standardize docs to name `docs/patent_application.pdf`, keep all unverified values marked `PROVISIONAL`, and update `docs/traceability.md` once the PDF is supplied. |
| **7** | **Framework & optional dependencies** | `fastapi` + `pydantic` + `lightgbm` (none installed in this Python 3.13.5 environment) | `starlette` ASGI fallback + `create_fastapi_app()` parity + pure-NumPy `EdgeMLP` + `scripts/reproduce.py` (no `pytest` needed) | **Keep B's dual Starlette/FastAPI pattern and `reproduce.py` runner** so every test executes here with zero new installs, while keeping `fastapi`/`pydantic`/`pytest`/`paho-mqtt`/`lightgbm` cleanly supported when installed. |
| **8** | **Hardcoded path & deprecation warning** | `pyrightconfig.json` & `.vscode/settings.json` | `reports/edge_export_summary.json` stores absolute Windows `header_path`; `starlette.testclient` emits `StarletteDeprecationWarning` for `httpx` | Convert `header_path` to repo-relative path (`firmware/model_data.h`) when updating `edge_export.py`; drop A's IDE files and `.pyc` files. |

---

## 5. Final Merged Folder Structure

```text
HeatGuard-AI/ (c:\marge patient project)
├── .gitignore                        # Ignores _sources/, __pycache__/, backend/state/, *.jsonl, secrets
├── README.md                         # Unified guide + prominent SYNTHETIC DATA disclaimer (Rule 1)
├── requirements.txt                  # Core verified packages + commented optional extras
├── configs/
│   └── default.yaml                  # Single config: features, splits, modeling, PROVISIONAL dsp & calibration
├── data/
│   ├── raw/
│   │   └── heat_stroke_band__GOOD_dataset.xlsx   # Synthetic dataset (5,000 x 22, 25 users)
│   ├── external/
│   │   └── X-data1-1km.csv           # Ported from A: unlabeled real 10 km running data (sanity check ONLY)
│   └── processed/
│       └── splits.json               # B's locked 20 dev / 5 held-out test user-disjoint split
├── docs/
│   ├── MERGE_PLAN.md                 # This document
│   ├── traceability.md               # Updated patent-to-code matrix (PROVISIONAL pending patent_application.pdf)
│   ├── validation_plan.md            # Limitations & real-data IRB validation blueprint
│   └── hardware_bringup.md           # Confirmed hardware wiring & bench guide
├── src/
│   └── heatguard/
│       ├── __init__.py
│       ├── data.py                   # B: workbook audit + loader for external X-data1-1km.csv
│       ├── features.py               # B: exact 5 inputs, disjoint user splits, train-only scalers
│       ├── edge_mlp.py               # B: pure-NumPy 5-24-12-1 EdgeMLP
│       ├── train.py                  # B: dev-only CV/tuning, held-out test eval, model card
│       ├── optimize.py               # B: dev-only noise-robustness optimization
│       ├── edge_export.py            # B: INT8 quantization & C header export (repo-relative paths)
│       ├── dsp.py                    # B: Bandpass, NLMS, PPG HR, 60 s BaselineCalibrator, FallDetector
│       ├── alert_engine.py           # B: fusion, offset EMA, 6s/12s hysteresis, 15s dead-man, 26-B CRC-16 SOS
│       ├── calibration.py            # Ported from A: PersonalCalibrationEngine (settling, pause, safety override, gated EMA)
│       ├── feedback.py               # Ported from A: verified-only JSONL feedback logger (blocks self-poisoning)
│       └── audit_robustness.py       # Ported from A: 5-level Gaussian noise ladder + X-data1-1km.csv counterfactual probe
├── models/
│   ├── scalers.json                  # B: train-fold-only StandardScaler & medians (single source of truth)
│   ├── logistic_regression.joblib    # B: selected canonical cloud model (subject to Conflict #2 sign-off)
│   ├── random_forest.joblib          # B: comparison / optional cloud model
│   ├── hist_gradient_boosting.joblib # B: comparison / optional cloud model
│   ├── cloud_ensemble.joblib         # B: optional soft ensemble candidate
│   ├── edge_mlp.json                 # B: promoted noise-augmented 5-24-12-1 EdgeMLP
│   └── edge_mlp_noise_aug.json       # B: kept for provenance/reference (or documented alias)
├── backend/
│   ├── common.py                     # B + SYNTHETIC_DISCLAIMER + scaler loader + strict payload validators
│   ├── app.py                        # B (Starlette + FastAPI parity) + ported A: /users/{id}, /users/{id}/reset, /calibrate, /feedback, /sos/decode
│   ├── mqtt_handler.py               # B: decoupled local-broker MQTT handler
│   └── sms_mock.py                   # B: credential-free mock SMS sink
├── dashboard/
│   └── app.py                        # B: Streamlit held-out test-user replay (aligned to canonical cloud model)
├── firmware/                         # B verbatim (PlatformIO ESP32-S3 dual-core, mock + confirmed HW drivers)
│   ├── platformio.ini
│   ├── README.md
│   ├── model_data.h
│   ├── include/
│   │   ├── alert_engine_port.h
│   │   ├── config.h
│   │   ├── dsp_port.h
│   │   ├── hw_drivers.h
│   │   ├── mock_dataset.h
│   │   ├── mock_sensors.h
│   │   └── sensor_interfaces.h
│   └── src/
│       └── main.cpp
├── scripts/
│   └── reproduce.py                  # B: artifact checks + full test suite runner
├── reports/
│   ├── data_audit.md                 # B
│   ├── model_card.md                 # B
│   ├── edge_export_report.md         # B
│   ├── edge_export_summary.json      # B (cleaned repo-relative header_path)
│   ├── metrics_summary.json          # B
│   ├── optimization_report.md        # B
│   ├── optimization_summary.json     # B
│   ├── robustness_and_running_audit.json  # New output from ported audit_robustness.py
│   └── figures/                      # B's 12 PNGs + new noise ladder & running sanity check PNGs
├── tests/
│   ├── test_data.py                  # B
│   ├── test_features.py              # B
│   ├── test_edge_export.py           # B
│   ├── test_dsp.py                   # B
│   ├── test_alert_engine.py          # B
│   ├── test_backend.py               # B + ported A tests (/calibrate, /feedback, /sos/decode, /users/*, disclaimers)
│   ├── test_dashboard.py             # B
│   ├── test_calibration.py           # New: ported A Phase 5 self-tests (safety override, pause, spike reject, heat-drift EMA block)
│   ├── test_feedback.py              # New: verified-only feedback gating tests
│   └── test_audit_robustness.py      # New: noise ladder + X-data1-1km.csv isolation & skin_temp caveat tests
└── _sources/                         # Gitignored read-only clones (repo_a, repo_b)
```

---

## 6. Proposed Merge Execution Steps

Each step ends with: **run tests → commit → summary → wait for approval** (Rule 6).

1. **Step 1 — Copy Repo B Base & Clean Metadata:** Copy Repo B (excluding `.git`) into the workspace, add `data/external/X-data1-1km.csv`, normalize `docs/patent_application.pdf` references & `PROVISIONAL` labels, fix relative `header_path` check in `edge_export_summary.json`, verify `python scripts/reproduce.py` passes **36/36**, commit.
2. **Step 2 — Port Personal Calibration & Verified Feedback Log:** Implement `src/heatguard/calibration.py` and `src/heatguard/feedback.py` using B's 5-feature contract and `models/scalers.json` (zero hardcoded scalers), add `calibration:` section to `configs/default.yaml`, add `tests/test_calibration.py` & `tests/test_feedback.py`, run `scripts/reproduce.py`, commit.
3. **Step 3 — Port Noise & Running-Data Audit:** Implement `src/heatguard/audit_robustness.py` (5-level Gaussian noise stress test on held-out test users + `X-data1-1km.csv` counterfactual probe keeping `skin_temp` strictly separate from `body_temp_c`), generate `reports/robustness_and_running_audit.json` & figures, add `tests/test_audit_robustness.py`, run `scripts/reproduce.py`, commit.
4. **Step 4 — Merge Unified Backend Endpoints & Disclaimer Enforcement:** Align `backend/common.py` to the approved canonical cloud model (Conflict #2), add `SYNTHETIC_DISCLAIMER` to **every** API & MQTT response, port `/users/{user_id}`, `/users/{user_id}/reset`, `/calibrate`, `/feedback`, and `/sos/decode` into `backend/app.py` (both Starlette and FastAPI paths), expand `tests/test_backend.py`, run `scripts/reproduce.py`, commit.
5. **Step 5 — Final Alignment (Dashboard, Docs, Full Verification):** Update `dashboard/app.py` model loader/labels to match canonical cloud model, update `README.md` & `docs/traceability.md`, verify `scripts/reproduce.py` + secret scan + zero leakage assertions, commit.
