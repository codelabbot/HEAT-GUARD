# HeatGuard AI — Limitations & Real-Data Validation Plan (Patent §5.13)

> **CRITICAL DISCLAIMER (Rule 3):** Every ML and quantization score in this repository comes from a **synthetically generated dataset** (`data/raw/heat_stroke_band__GOOD_dataset.xlsx`). **None** of the current results prove clinical safety, diagnostic accuracy, or real-world performance.
>
> **Patent PDF Note (Rule 1 & Rule 2):** `docs/patient_application_base_.pdf` (§5.13) is **not present** in this workspace. The validation protocol below is a concrete engineering and human-subjects validation blueprint aligned to HeatGuard AI's wearable design target; exact §5.13 acceptance criteria must be cross-checked once the patent PDF is supplied.

## 1. Key Limitations of the Current Prototype

| Category | Limitation | Impact |
| --- | --- | --- |
| **Synthetic data** | 5,000 rows appear i.i.d. generated (flat diurnal ambient temp `33.66–35.15 °C`, `139/578` Heat_Stroke overnight, exact `hr_delta_bpm` identity, inconsistent `dT/dt` vs timestamps). | Near-100% CV/test scores measure synthetic separability, **not** physiology. |
| **No temporal sequences** | Median per-user gap `138.0 min` (`3.60%` ≤ 10 min). | True **10-minute-ahead** prediction cannot be trained or evaluated; current target is same-timestamp `elevated_risk = (label >= 2)`. |
| **Alert-band collapse** | `94.0%–99.1%` of `SFinal` outputs lie in `<0.05` or `>0.95`. | Patent tiers `0.40 / 0.65 / 0.85` cannot be meaningfully calibrated or validated on this dataset. |
| **Missing sensor modalities** | No raw PPG, 3-axis accelerometer, GSR, or ambient humidity in the dataset. | Band-pass, NLMS, 60 s baselining, and fall detector are **`SIMULATED`** unit checks on synthetic waves only. |
| **Hardware mismatch & partial kit** | Dataset dictionary names `MLX90614`/`DS18B20`/`DHT22`/`BME280`/`MAX30102`, while confirmed user hardware is `MAX30205`, `SHT31-D`, `MAX30101`, `GSR` ADC (no confirmed `MPU6050`/`NEO-6M`/`SX1278`). | Firmware is uncompiled in sandbox (`no pio/g++`) and **untested on hardware**. |
| **Edge / TFLM unverified** | No TensorFlow / ESP32 in sandbox. | `.tflite` flatbuffer and `interpreter->arena_used_bytes() < 20 kB` remain **`UNVERIFIED`**. |
| **Skin-to-core modeling** | `body_temp_c` is already an estimated core temp. | Skin-to-core transfer equation for `MAX30205` cannot be calibrated from this dataset. |
| **Simulated cloud / SMS** | Local Starlette fallback, decoupled MQTT handler, credential-free SMS mock. | Real TLS auth, cellular/LoRa link loss, and SMS carrier latency are untested. |
| **Missing patent PDF** | `docs/patient_application_base_.pdf` absent. | Exact patent claim list and §5.3 / §5.6–§5.8 / §5.13 specifications are marked `PROVISIONAL`. |

## 2. Real-Data Validation Plan (PROVISIONAL §5.13 Blueprint)

### Phase A — Bench Verification (No Human Subjects)
1. **Firmware build & budget gate:** Compile `pio run -e esp32s3_mock` and `pio run -e esp32s3_hardware`; record exact Flash, RAM, stack high-water marks (`uxTaskGetStackHighWaterMark`), and Core 1 (`100 Hz`) / Core 0 (`2 s`) jitter (`< 1 ms` / `< 50 ms`).
2. **Sensor bench calibration:**
   - `MAX30205` vs. NIST-traceable bath/reference thermometer across `30–42 °C` (target MAE `< ±0.1 °C`).
   - `SHT31-D` vs. calibrated hygrometer/thermometer across `20–50 °C`, `20–90% RH`.
   - `MAX30101` LED drive + photodiode SNR vs. optical simulator; implement & validate beat-to-beat peak detector fed by NLMS-cleaned PPG.
   - `GSR` ADC voltage-to-µS curve against precision decade resistors (`10 kΩ – 10 MΩ`).
   - *(Once attached)* `MPU6050` drop-rig, `NEO-6M` open-sky TTFF, `SX1278` range/PER/CRC-16 link test.
3. **Power & TFLM arena:** Measure active current at `100 Hz` sensing / `2 s` inference / Stage 2 GPS-on / Stage 3 LoRa TX; verify `arena_used_bytes() < 20 kB` if using TFLite Micro.

### Phase B — Ethics / IRB-Approved Controlled Study (Healthy Adults)
- **Governance:** Obtain Institutional Review Board (IRB) approval, informed consent, continuous medical supervision, and hard stop criteria (e.g., core temp ≥ `39.5 °C`, dizziness, ECG arrhythmia, subject request). **Never induce clinical heat stroke** — collect exertional heat-strain trajectories (normal → elevated → exhaustion-onset proxies).
- **Cohort:** Diverse sample (`n ≥ 40–60` initially, stratified by age, sex, BMI, skin tone for PPG/MAX30101 fairness, and fitness level) with **strict subject-level splits** (`GroupKFold` + locked held-out test subjects + temporal split).
- **Reference ground truth (synchronized at ≥ 1 Hz):**
  - Core temperature: ingestible telemetric pill or rectal/esophageal probe (FDA-cleared reference) for calibrating the `MAX30205` skin-to-core estimator.
  - Heart rate: 3-lead chest ECG strap (R-R ground truth) for evaluating NLMS motion-artifact cancellation during rest, walking, running, and outdoor work.
  - Ambient WBGT (wet-bulb globe temperature) station alongside `SHT31-D`.
- **Sampling & labeling:** Store raw continuous `100 Hz` PPG/IMU/GSR and `1 Hz` temps/HR/ECG/core temp. Define **true prospective 10-minute-ahead labels** (`core_temp(t + 10 min) >= threshold` or clinical exertional-strain criteria) plus **baseline drift** over the first `60 s` rest.

### Phase C — Re-Training, Calibration & Shadow Field Trial
1. **Model redevelopment:** Retrain Edge/Cloud models on real subject-grouped splits; add explicit probability calibration (Platt / isotonic) and verify `SFinal` meaningfully populates `[0.40, 0.65)` and `[0.65, 0.85)` bands.
2. **Pre-defined go/no-go metrics (examples — confirm exact §5.13 targets against patent PDF):**
   - Sensitivity (recall) on true elevated-strain events (high priority, minimize FN).
   - False alarms per user-hour (`FPR` / `FA/hr`) during strenuous non-heat-strain exercise and hot-ambient rest.
   - Calibration (`Brier`, `ECE`) and skin-tone / age / sex subgroup parity.
   - End-to-end alert latency (cloud online vs. offline `10 s` fallback), cancel usability, and battery life (`≥ 1 shift`).
3. **Silent shadow pilot:** Deploy on outdoor workers / athletes in **logging-only (non-alerting)** mode to quantify real-world missingness, motion corruption, Wi-Fi/cloud dropouts, GPS TTFF, and false-alarm burden before any live alerting study.
4. **Regulatory path:** Treat HeatGuard AI as wellness/safety monitoring vs. medical device depending on intended claims; consult applicable regulatory guidance (e.g., FDA SaMD / CDS / IEC 60601 / ISO 14971 risk management) before any clinical deployment.
