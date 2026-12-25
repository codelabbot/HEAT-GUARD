# HeatGuard AI — Hardware Bring-Up Guide (Your Confirmed Parts)

> **DISCLAIMER (Rule 1 & Rule 3):**
> - The embedded INT8 model (`firmware/model_data.h`) was trained on a **synthetically generated** dataset, **not** clinically measured human physiology. Do **not** use alerts for medical decisions.
> - Pin numbers below are **PROVISIONAL** defaults from [config.h](../firmware/include/config.h) for an **ESP32-S3 DevKitC-1**. Verify against your exact board silkscreen before powering on.
> - Firmware has **not** been compiled or hardware-tested inside this sandbox.

## 1. Confirmed Hardware Wiring (ESP32-S3 DevKitC-1)

| Sensor | Bus / Address | Sensor Pin | ESP32-S3 Pin | Notes |
| --- | --- | --- | --- | --- |
| **MAX30205** (contact body temp) | I²C `0x48` | VIN / GND / SDA / SCL | `3V3` / `GND` / `GPIO8` / `GPIO9` | Use `3.3 V` only; attach `4.7 kΩ` pull-ups if breakout lacks them. |
| **SHT31-D** (ambient temp + RH) | I²C `0x44` | VIN / GND / SDA / SCL | `3V3` / `GND` / `GPIO8` / `GPIO9` | Non-blocking `16 ms` measurement state machine + CRC-8. |
| **MAX30101** (PPG / HR) | I²C `0x57` | VIN / GND / SDA / SCL | `3V3` / `GND` / `GPIO8` / `GPIO9` | Core 1 drains up to 4 FIFO samples/tick → BP → NLMS → `PpgHeartRateEstimatorPort`. |
| **GSR sensor** (electrodermal) | Analog ADC1 | VCC / GND / SIG | `3V3` / `GND` / `GPIO1` (`ADC1_CH0`) | Never feed `> 3.3 V` into ESP32-S3 ADC! |
| **Cancel button** (optional) | Digital | One side / other side | `GPIO0` / `GND` | Active-LOW internal pull-up (`INPUT_PULLUP`). |

*(Unconfirmed parts `MPU6050`, `NEO-6M`, and `SX1278` are wired to safe stub interfaces in `firmware/include/hw_drivers.h`.)*

## 2. Build, Flash & Serial Monitor
Install [PlatformIO](https://platformio.org/), then run:

```bash
cd firmware
# 1) Test dataset-replay mode first (no sensors needed):
pio run -e esp32s3_mock --target upload --target monitor

# 2) Flash your confirmed hardware build (MAX30205 + SHT31-D + MAX30101 + GSR):
pio run -e esp32s3_hardware --target upload --target monitor
```

Expected Serial output (Core 0 every `2 s`, `115200` baud):
```text
[CORE0] t=12.0s mode=HW n=1200 Tb=35.42 Ta=26.15 RH=48.3 GSR=2.14uS dT=0.012 HR=74.2 Base=72.8(rdy=0) dHR=0.0 P_edge=0.0012 SFinal=0.0012 stg=0 dm=0.0s fall=0 ok=[T:1 A:1 P:1 G:1]
```

Check `ok=[T:1 A:1 P:1 G:1]`:
- `T:0` → check `MAX30205` power / `SDA` / `SCL` / address `0x48`
- `A:0` → check `SHT31-D` address `0x44` (`ADDR` pin LOW)
- `P:0` → place finger/wrist firmly on `MAX30101` (`ir > 5000` gate) and check `0x57`
- `G:0` → check `GSR` analog pin `GPIO1`

## 3. Non-Blocking Serial Bench Commands
Type one character in the Serial Monitor (`115200` baud):
- `r` — Reset the `60 s` resting HR baseline, PPG beat detector, and `60 s` temperature rise-rate window.
- `c` — Simulate pressing the SOS cancel button during the `15 s` dead-man countdown.
- `f` — Toggle simulated fall latch on/off (lets you test Stage 3 logic without an `MPU6050`).

## 4. Mandatory Calibration Before Any Real-World Collection
1. **`HG_SKIN_TO_CORE_OFFSET_C` in [config.h](../firmware/include/config.h):** Currently `0.0f`. `MAX30205` reads contact **skin** temperature (~32–36 °C), while `model_data.h` expects estimated **core** temperature (`body_temp_c`). Calibrate against a reference thermometer / IRB core-temp protocol (see [validation_plan.md](validation_plan.md)).
2. **`HG_GSR_US_PER_VOLT` in [config.h](../firmware/include/config.h):** Measure against precision resistors (`10 kΩ–10 MΩ`) across your GSR board's electrodes.
3. **`MAX30101` optical gain & beat detector:** Tune `LED1_PA`/`LED2_PA` and `HG_PPG_MIN_PEAK_AMP` for your wrist strap pressure and skin contact.
