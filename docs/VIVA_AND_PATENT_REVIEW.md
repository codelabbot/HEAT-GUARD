# HeatGuard AI — Strict Patent Examiner & B.Tech Viva Review

> **Honesty Basis:** Every point below is grounded in files actually inspected and commands actually run in this workspace (`2026-12-25`). No clinical claim, patent claim wording, or hardware test result is fabricated.

---

## Part 1 — Strict Patent Examiner Critique

| # | Patent Examiner Objection | Severity | Status / Fixable Without New Data? |
| --- | --- | --- | --- |
| **P1** | **Missing source specification (`docs/patent_application.pdf` absent).** Cannot verify independent/dependent claim scope, exact mathematical formulas, byte layouts, CRC-16 polynomial, or threshold constants (§5.3, §5.6–§5.8, §5.13). | **CRITICAL** | **Blocked on user PDF.** Fixed all stale `patient_application_base_.pdf` refs across code/headers/docs to `docs/patent_application.pdf` and explicitly marked every unverified constant `PROVISIONAL`. |
| **P2** | **Unproven core-temperature estimation (novelty / enablement gap).** Synthetic data already provides core `body_temp_c`. On `MAX30205` wrist skin contact, no validated skin-to-core transfer function exists (`HG_SKIN_TO_CORE_OFFSET_C = 0.0f`). Passing raw `skin_temp` drops recall to `0.3778` (`-3.0 °C` offset) and flags only `0.1%` of hot 10 km runners (`X-data1-1km.csv`). | **CRITICAL** | **Requires real human core-temp data (IRB study).** Fixed code/API to **explicitly reject** `skin_temp`/`skin_temp_c` stand-in with HTTP `422` and documented failure quantitatively in `reports/model_card.md`. |
| **P3** | **No "10-minutes-ahead" predictive evidence.** Per-user time gaps have median `138.0 min` (`3.60%` ≤ 10 min). Current models classify **same-timestamp** `elevated_risk = (label >= 2)`, not prospective lead time. | **CRITICAL** | **Requires continuous time-series data.** Explicitly disclaimed in `README.md`, `model_card.md`, `ModelInfoPage.tsx`, and `validation_plan.md`; zero fabricated lead-time claims. |
| **P4** | **Internal calibration duration mismatch (`20 min + 3 min` cloud vs. `60 s` firmware).** Could create indefiniteness if a claim specifies one resting baseline window. | **MAJOR** | **Needs patent PDF to pick canonical value.** Both are cleanly parameterized (`configs/default.yaml` `calibration:` vs. `dsp.baseline`) and labeled `PROVISIONAL`. |
| **P5** | **Unverified multi-tier alert thresholds (`0.40 / 0.65 / 0.85`).** On synthetic clusters, `94.0%–99.1%` of `SFinal` outputs lie in `<0.05` or `>0.95`; intermediate warning bands are nearly empty (`0.1%–0.8%`). | **MAJOR** | **Requires real overlapping physiological data.** Quantified openly in `reports/model_card.md` §6 and `reports/figures/sfinal_alert_bands.png`. |
| **P6** | **Uncompiled hardware embodiment & unmeasured TFLM tensor arena.** `pio`/`g++` not installed here; `MPU6050`, `NEO-6M`, `SX1278` are stubs; `.tflite` flatbuffer not emitted; `arena_used_bytes() < 20 kB` is `UNVERIFIED`. | **MAJOR** | **Requires local toolchain + physical board.** CI workflow (`.github/workflows/ci.yml`) and `firmware/README.md` hardware checklist are ready to execute locally. |
| **P7** | **26-byte SOS packet layout & CRC-16/CCITT-FALSE polynomial are provisional.** | **MINOR** | Re-check exact byte order/polynomial once `docs/patent_application.pdf` is uploaded. |

---

## Part 2 — Strict B.Tech Viva Examiner Questions & Weak Points

1. **"Your Logistic Regression gets 99.36% F1 — did you leak data or overfit?"**
   - *Honest answer:* No leakage — verified by `assert_no_user_leakage()`, 20 dev / 5 held-out test users, train-only scalers, and HTTP `422` rejection of `gps_sos_triggered`/`risk_category`/`vibration_motor_mode`/`display_message`. Near-100% accuracy happens **because the synthetic dataset draws tightly separated Gaussian-like clusters** (`elevated_risk=0` body temp p95 `38.22 °C` vs `elevated_risk=1` p05 `38.51 °C`), NOT clinical separability.
2. **"Why did you pick Logistic Regression over Random Forest / Gradient Boosting?"**
   - *Honest answer:* All 4 models scored within 1 fold-to-fold std (`0.0035`) on `F2 - 0.05 * FPR` (`0.9917`–`0.9943`). By our pre-declared simplicity rule, `logistic_regression` won (`1,506 B`, `0.00015 ms/row`, Brier `0.0041`) — easiest to audit, calibrate, and explain via exact Shapley.
3. **"Did you test LightGBM, FastAPI, Pydantic, SQLAlchemy, and Mosquitto?"**
   - *Honest answer:* **No** — those optional packages are absent in this offline environment. We cleanly ran `HistGradientBoostingClassifier`, Starlette ASGI fallback, stdlib `sqlite3` fallback, and decoupled `MQTTHandler.handle_message()`, and documented Docker/CI configs that install the full stack in Python 3.11. Never claim uninstalled tools ran.
4. **"What happens if a user keeps tapping `false_alarm` feedback?"**
   - *Honest answer:* `backend/services/safety.py` enforces **immutable fixed safety floors** (`0.40/0.65/0.85`, `38.5 °C`, `39.8 °C`, `175 bpm`) — feedback only records rows for human-reviewed offline retraining and **cannot** weaken runtime thresholds.
5. **"What happens if Wi-Fi drops during heat stroke?"**
   - *Honest answer:* `EdgePredictor` (`EdgeMLP` `5-24-12-1`) runs **before** cloud inference. Both `wifi_connected=False` and runtime cloud exceptions route through `ml/alert_engine.py` using `p_edge + EMA offset`, keeping SOS escalation alive and buffering records in `OfflineRingBuffer` on ESP32-S3.
6. **"Does your C++ alert engine match Python?"**
   - *Honest answer:* Static parity auditing **caught and fixed 3 real bugs** in `alert_engine_port.h` (step-by-step vs. direct de-escalation, `else` vs. `else if (cand_u < cur_u)`, missing float epsilon tolerance). Parity CSV vectors are generated; host `g++` execution runs automatically in CI (skipped here due to missing `g++`).
7. **"How long does the battery last?"**
   - *Honest answer:* We **do not know yet** — all figures in `firmware/README.md` (`~9.4 h` active, `~24–35 h` mixed, `~210–850 h` sleep on assumed `500 mAh`) are **rough estimates**, not measured values. Real validation requires a PPK2 or bench multimeter.
8. **"What is your #1 next step before calling this a real heat-stroke band?"**
   - *Honest answer:* Obtain `docs/patent_application.pdf`, compile & bench-test confirmed hardware (`MAX30205`, `SHT31-D`, `MAX30101`, `GSR`), then execute the IRB-approved human-subjects study in `docs/validation_plan.md` with reference core temperature + chest ECG + skin-tone fairness stratification.

---

## Part 3 — Fixed During This Review (No New Data Required)

- Fixed all stale `docs/patient_application_base_.pdf` references → `docs/patent_application.pdf` across: `ml/alert_engine.py`, `ml/dsp.py`, `ml/data.py`, `reports/data_audit.md`, `firmware/include/{alert_engine_port,config,dsp_port}.h`, `docs/validation_plan.md`.
- Fixed all stale `src/heatguard/*.py` references → `ml/*.py` in `firmware/include/{alert_engine_port,config,dsp_port}.h`.
- Fixed 3 C++ vs. Python `AlertEngine` parity divergences in `firmware/include/alert_engine_port.h` (previous commit `d5c6d04`).
- Fixed backend/model selection mismatch (`logistic_regression` everywhere instead of `random_forest.joblib`), removed duplicate `vendor_p2/`, removed unused `.joblib` files & `__pycache__`.
- Fixed Calibration card horizontal overflow at 862px & Live Monitor WebSocket duplicate series points (previous commit `842d7e8`).
- Added Docker Compose, `.env.example`, `.dockerignore`, one-command `demo.ps1` / `demo.sh`, GitHub Actions CI (`.github/workflows/ci.yml`), Mermaid architecture diagram in `README.md`, and Phase D ethics/privacy/fairness checklist in `docs/validation_plan.md`.
