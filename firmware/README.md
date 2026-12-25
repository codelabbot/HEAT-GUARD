# HeatGuard AI — PlatformIO ESP32-S3 Firmware

> **STATUS & HONESTY DISCLOSURE (Rule 1 & Rule 3):**
> - **Compilation in sandbox:** **NOT COMPILED** — neither PlatformIO (`pio`) nor a C++ compiler (`g++`/`gcc`/`clang++`) is installed in this sandbox. No flash/RAM byte counts are reported or estimated here.
> - **Hardware testing:** **NO hardware testing** has been performed.
> - **Data source:** `MOCK_SENSORS=1` replays 32 real rows verbatim from `data/raw/heat_stroke_band__GOOD_dataset.xlsx`, which is a **synthetically generated** dataset (not clinically measured).

## Dual-Core Non-Blocking Architecture
- **Core 1 (`sensingTask`, 100 Hz / 10 ms period via `vTaskDelayUntil`):** Reads all active sensors behind pure virtual interfaces, runs `BandpassFilterPort`, `NLMSFilterPort`, `FallDetectorPort` (100 Hz), and `BaselineCalibratorPort` + `TempRateEstimator` (1 Hz), then writes a spinlock-guarded `SensorSnapshot` (`portMUX_TYPE`).
- **Core 0 (`inferenceTask`, 0.5 Hz / 2000 ms period via `vTaskDelayUntil`):** Reads `SensorSnapshot`, runs `heatguard_edge_predict_int8()` from [model_data.h](model_data.h) on the exact 5 inputs, updates `AlertEnginePort` (fusion, EMA offset, cloud-lost, 6 s confirmation, 12 s hysteresis, 15 s dead-man, cancel button, 26-byte SOS packet with CRC-16), and invokes `ILoRaRadio::sendPacket()` on SOS.
- **Zero blocking `delay()` calls** anywhere in `include/` or `src/`.

## Hardware Mapping (User-Confirmed vs. Stubbed)
| Interface | User-Confirmed Hardware (`esp32s3_hardware`) | Unconfirmed / Stubbed | `MOCK_SENSORS=1` |
| --- | --- | --- | --- |
| `IBodyTempSensor` | `Max30205Driver` (I²C `0x48`) | — | Replays `body_temp_c` |
| `IAmbientSensor` | `Sht31Driver` (I²C `0x44`, non-blocking `16 ms` state machine + CRC-8) | — | Replays `ambient_temp_c` (`humidity_pct` synthetic `50%`) |
| `IPpgSensor` | `Max30101Driver` (I²C `0x57`, non-blocking FIFO read) | — | Synthetic sine PPG at row's `heart_rate_bpm` |
| `IGsrSensor` | `GsrAdcDriver` (ADC1 `GPIO1`, provisional scaling) | — | Synthetic `2.5 µS` |
| `IImuSensor` | — | `StubImuSensor` (`MPU6050` not confirmed) | Synthetic stationary `1 g` |
| `IGpsModule` | — | `StubGpsModule` (`NEO-6M` not confirmed) | Replays lat/lon/sats (gated off until Stage 2) |
| `ILoRaRadio` | — | `StubLoRaRadio` (`SX1278` not confirmed) | Logs hex 26-byte SOS packet to Serial |

> Note: `MLX90614`, `DS18B20`, `DHT22`, `BME280`, and `MAX30102` (named in the dataset `Data_Dictionary`) were **not** implemented because you confirmed owning `MAX30205`, `SHT31-D`, `MAX30101`, and `GSR`.

## Local Build & Flash/RAM Report
Run on a machine with PlatformIO installed:

```bash
cd firmware
pio run -e esp32s3_mock      # Default: replays dataset rows
pio run -e esp32s3_hardware  # MAX30205 + SHT31-D + MAX30101 + GSR ADC (+ stubs)
```

`pio run` will output the exact ESP32-S3 **Flash** and **RAM** usage. Verify pin assignments in [config.h](include/config.h) (`PIN_I2C_SDA=8`, `PIN_I2C_SCL=9`, `PIN_GSR_ADC=1`, `PIN_CANCEL_BUTTON=0` — **PROVISIONAL**) before powering hardware.

## Caveats Before Hardware Bench Testing
- `Max30101Driver` drains up to 4 FIFO samples per 10 ms Core 1 tick non-blockingly; Core 1 runs `BandpassFilterPort` → `NLMSFilterPort` → `PpgHeartRateEstimatorPort` (`40–200 BPM` adaptive peak detector with `3 s` finger-off timeout) → `BaselineCalibratorPort` (`60 s`) to produce live `heart_rate_bpm` and `hr_delta_bpm`. Optical LED drive and `HG_PPG_MIN_PEAK_AMP` still need bench tuning on your wrist strap.
- `HG_SKIN_TO_CORE_OFFSET_C` defaults to `0.0f` in [config.h](include/config.h) — calibrate against a reference core-temp measurement before interpreting `MAX30205` readings as core temperature.
- `GsrAdcDriver` uses a provisional linear voltage-to-µS scaling (`HG_GSR_US_PER_VOLT`) until calibrated against precision resistors.
- See [docs/hardware_bringup.md](../docs/hardware_bringup.md) for wiring, `ok=[T A P G]` diagnostics, and Serial bench commands (`r`, `c`, `f`).
- `BaselineCalibratorPort` uses a lightweight running mean (zero heap sorting) instead of the 10% trimmed mean used in Python `src/heatguard/dsp.py`.
- `model_data.h` uses the pure ANSI-C INT8 runner (`568 B` raw weights+biases). If you switch to TFLite Micro later, measure `interpreter->arena_used_bytes()` on the ESP32-S3 directly.
