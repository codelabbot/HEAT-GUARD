# HeatGuard AI — PlatformIO ESP32-S3 Firmware

> **CRITICAL HONESTY DISCLOSURE (Rule 1, Rule 2, Rule 4):**
> - **PlatformIO build status:** **NOT BUILT HERE** — neither `pio`/`platformio` nor any C++ compiler (`g++`/`gcc`/`clang++`/`cl`) is installed on this machine. **No Flash/RAM byte numbers are claimed or invented.** Run `pio run` locally to record exact Flash/RAM usage.
> - **Edge model merged:** [model_data.h](model_data.h) matches the freshly trained `models/edge_mlp.json` from `python -m ml.train` (`568 B` raw INT8 weights+biases, `100.00%` Float32/INT8 agreement on 5 held-out synthetic test users; TFLM tensor arena `< 20 kB` remains `UNVERIFIED`).
> - **Patent status:** `docs/patent_application.pdf` is **not present** — GPIO pins, DSP/fall thresholds, duty-cycle timings, deep-sleep intervals, SOS layout, and CRC-16 variant remain **`PROVISIONAL`**.
> - **Data source:** `MOCK_SENSORS=1` replays 32 verbatim rows from the **SYNTHETIC** dataset (`data/raw/heat_stroke_band__GOOD_dataset.xlsx`).

## Architecture & Power Modules (Zero `delay()`, Zero Heap)
- **Core 1 (`sensingTask`):** reads sensors via pure virtual interfaces, runs `BandpassFilterPort`, `NLMSFilterPort`, `PpgHeartRateEstimatorPort`, `FallDetectorPort`, `BaselineCalibratorPort`, and `TempRateEstimator`. Sensing period dynamically adapts via `PowerManager` (`100 Hz` full active on Stage ≥ 1 / warm ambient / fall / uncalibrated vs. `10 Hz` in Stage 0 cool rest).
- **Core 0 (`inferenceTask`, every `2 s`):** runs `heatguard_edge_predict_int8()` ([model_data.h](model_data.h)), updates `AlertEnginePort` ([alert_engine_port.h](include/alert_engine_port.h) — synced with Python `ml/alert_engine.py`!), pushes offline records into `OfflineRingBuffer` ([offline_buffer.h](include/offline_buffer.h), static `128`-entry ring buffer, overwrite-oldest), and triggers `ILoRaRadio::sendPacket()` on SOS.
- **Deep sleep ([power_manager.h](include/power_manager.h)):** enters `esp_deep_sleep_start()` **only** after sustained Stage 0 cool rest (`HG_DEEP_SLEEP_IDLE_SEC = 300 s`, `PROVISIONAL`), waking on `10 s` timer or active-LOW button. **Never** sleeps during Stage ≥ 1 or fall.

## Battery Life Estimate (`ESTIMATE — NOT MEASURED ON HARDWARE`)
> **Do not treat these figures as measured performance.** Actual battery life must be measured with a Nordic PPK2 or precision bench multimeter across every operating mode.

Formula: `Hours = (C_mAh × 0.85 usable factor) / I_avg_mA` assuming a `500 mAh` LiPo (`HG_BATTERY_CAPACITY_MAH`, `PROVISIONAL`):

| Assumed Mode Mix | Assumed Avg Current (`mA`) | Estimated Runtime (`h`) | Status |
| --- | ---: | ---: | --- |
| Continuous `FULL_ACTIVE` (`100 Hz` + PPG LEDs + active MCU, no Wi-Fi) | `~45 mA` (datasheet rough guess) | `~9.4 h` | **ESTIMATE** |
| Mixed duty-cycled (`10 Hz` rest + `2 s` INT8 infer + periodic sleep) | `~12–18 mA` (rough guess) | `~24–35 h` | **ESTIMATE** |
| Sustained `DEEP_SLEEP` (`10 s` wake duty cycle, Wi-Fi/GPS off) | `~0.5–2 mA` (rough guess) | `~210–850 h` | **ESTIMATE** |

## C++ vs. Python AlertEngine Parity
Static parity check (`ml/tests/test_cpp_alert_parity.py`) verified exact constant equality and fixed 3 real divergences found in `alert_engine_port.h`:
1. Direct de-escalation drop (`current_stage_ = candidate;`) matching Python `ml/alert_engine.py` (previously stepped down 1 stage at a time).
2. `else if (cand_u < cur_u)` exit guard matching Python `elif candidate < current:`.
3. Float epsilon tolerance (`- 1.0e-5f`) on `6 s`, `12 s`, and `15 s` timers.

Run host C++ parity test locally (when `g++` is installed):
```bash
cd firmware/tests
g++ -std=c++17 -Wall -Wextra -I../include test_alert_engine_parity.cpp -o test_alert_engine_parity
./test_alert_engine_parity alert_parity_vectors.csv
```
*(Host C++ compilation/execution was **SKIPPED** here because no C++ compiler is installed.)*

## Local PlatformIO Build (Record Real Flash/RAM Here)
```bash
cd firmware
pio run -e esp32s3_mock
pio run -e esp32s3_hardware
```

## Untested on Hardware Checklist
- [ ] `pio run -e esp32s3_mock` and `pio run -e esp32s3_hardware` compilation & exact Flash/RAM byte counts
- [ ] `MAX30205` I²C `0x48` accuracy & skin-to-core offset calibration (`HG_SKIN_TO_CORE_OFFSET_C` still `0.0f`)
- [ ] `SHT31-D` I²C `0x44` temperature/RH readout & CRC-8 error recovery
- [ ] `MAX30101` I²C `0x57` optical LED drive, wrist contact SNR, and `PpgHeartRateEstimatorPort` vs. chest ECG
- [ ] `GSR` ADC1 `GPIO1` calibration curve (`HG_GSR_US_PER_VOLT`)
- [ ] `MPU6050`, `NEO-6M`, `SX1278` (currently unconfirmed stubs)
- [ ] Real deep-sleep wakeup latency, RTC persistence across sleep cycles, and `PPK2` current draw
- [ ] FreeRTOS task stack high-water marks (`uxTaskGetStackHighWaterMark`) and Core 1 timing jitter
- [ ] Offline ring buffer overflow & reconnection flush against live MQTT/REST broker
- [ ] TFLite Micro `interpreter->arena_used_bytes() < 20 kB` (if migrating from pure-C INT8 runner)
