#ifndef HEATGUARD_CONFIG_H
#define HEATGUARD_CONFIG_H

#include <stdint.h>

// ============================================================================
// HeatGuard AI — ESP32-S3 Firmware Configuration
// PROVISIONAL NOTE (Rule 1 & Rule 2):
//   Pin assignments, I2C addresses, DSP parameters, and patent §5.3/§5.6-§5.8
//   constants not yet verified against `docs/patient_application_base_.pdf`
//   must be checked against your exact PCB wiring and the patent PDF.
// ============================================================================

#ifndef MOCK_SENSORS
#define MOCK_SENSORS 1
#endif

// Confirmed user hardware vs. unconfirmed stubs (override via build_flags)
#ifndef HW_ENABLE_MAX30205
#define HW_ENABLE_MAX30205 1
#endif
#ifndef HW_ENABLE_SHT31D
#define HW_ENABLE_SHT31D 1
#endif
#ifndef HW_ENABLE_MAX30101
#define HW_ENABLE_MAX30101 1
#endif
#ifndef HW_ENABLE_GSR_ADC
#define HW_ENABLE_GSR_ADC 1
#endif
#ifndef HW_ENABLE_MPU6050
#define HW_ENABLE_MPU6050 0
#endif
#ifndef HW_ENABLE_NEO6M
#define HW_ENABLE_NEO6M 0
#endif
#ifndef HW_ENABLE_SX1278
#define HW_ENABLE_SX1278 0
#endif

// Dual-core FreeRTOS schedule (strictly non-blocking vTaskDelayUntil)
static constexpr uint32_t HG_CORE_SENSING = 1;
static constexpr uint32_t HG_CORE_INFERENCE = 0;
static constexpr uint32_t HG_SENSING_HZ = 100U;
static constexpr uint32_t HG_SENSING_PERIOD_MS = 1000U / HG_SENSING_HZ;  // 10 ms
static constexpr float HG_SENSING_DT_SEC = 1.0f / static_cast<float>(HG_SENSING_HZ);
static constexpr uint32_t HG_INFERENCE_PERIOD_MS = 2000U;  // every 2 s
static constexpr uint32_t HG_MOCK_REPLAY_HOLD_MS = 2000U;  // advance 1 dataset row every 2 s

// PROVISIONAL ESP32-S3 GPIO map (adjust to match your wiring)
static constexpr int PIN_I2C_SDA = 8;
static constexpr int PIN_I2C_SCL = 9;
static constexpr uint32_t I2C_CLOCK_HZ = 400000U;
static constexpr int PIN_GSR_ADC = 1;         // ADC1_CH0 on ESP32-S3
static constexpr int PIN_CANCEL_BUTTON = 0;   // active-LOW pull-up button

// Standard 7-bit I2C addresses
static constexpr uint8_t I2C_ADDR_MAX30205 = 0x48;
static constexpr uint8_t I2C_ADDR_SHT31D   = 0x44;
static constexpr uint8_t I2C_ADDR_MAX30101 = 0x57;
static constexpr uint8_t I2C_ADDR_MPU6050  = 0x68;  // stubbed unless enabled

// PROVISIONAL ESP32-S3 ADC & GSR scaling
static constexpr float HG_ADC_REF_V = 3.3f;
static constexpr float HG_ADC_MAX = 4095.0f;
// PROVISIONAL GSR calibration factor (uS per volt) — calibrate with known resistors on your board
static constexpr float HG_GSR_US_PER_VOLT = 10.0f / 3.3f;

// PROVISIONAL MAX30205 skin-to-core offset (°C).
// Keep 0.0f until calibrated against a reference core-temp measurement (docs/validation_plan.md).
// DO NOT treat an uncalibrated offset as clinically valid.
static constexpr float HG_SKIN_TO_CORE_OFFSET_C = 0.0f;

// PROVISIONAL PPG adaptive beat-detector parameters (100 Hz MAX30101)
static constexpr float HG_PPG_HR_MIN_BPM = 40.0f;
static constexpr float HG_PPG_HR_MAX_BPM = 200.0f;
static constexpr float HG_PPG_ENV_DECAY = 0.992f;
static constexpr float HG_PPG_THRESH_RATIO = 0.55f;
static constexpr float HG_PPG_MIN_PEAK_AMP = 5.0f;
static constexpr int HG_PPG_RR_WINDOW = 5;
static constexpr float HG_PPG_TIMEOUT_SEC = 3.0f;

// PROVISIONAL sliding-window length for temperature rise rate (°C/min)
// 60 s window sampled at 1 Hz (downsampled from 100 Hz sensing loop)
static constexpr uint32_t HG_TEMP_RATE_WINDOW_SEC = 60U;

// Alert Engine constants (mirrors src/heatguard/alert_engine.py)
static constexpr float HG_ALPHA_BASE = 0.4f;
static constexpr float HG_ALPHA_LATENCY_WEIGHT = 0.6f;
static constexpr float HG_LATENCY_SCALE_SEC = 3.0f;
static constexpr float HG_CLOUD_LOST_TIMEOUT_SEC = 10.0f;
static constexpr float HG_OFFSET_EMA_ALPHA = 0.05f;
static constexpr float HG_OFFSET_LIMIT = 0.15f;

static constexpr float HG_THR_STAGE_1 = 0.40f;
static constexpr float HG_THR_STAGE_2 = 0.65f;
static constexpr float HG_THR_STAGE_3 = 0.85f;
static constexpr float HG_THR_CORE_TEMP_STAGE_2_C = 38.5f;

static constexpr float HG_CONFIRMATION_SEC = 6.0f;
static constexpr float HG_HYSTERESIS_MARGIN = 0.05f;
static constexpr float HG_HYSTERESIS_SEC = 12.0f;
static constexpr float HG_HYSTERESIS_STAGE2_EXIT_TEMP_C = 38.2f;
static constexpr float HG_DEADMAN_COUNTDOWN_SEC = 15.0f;

// PROVISIONAL DSP / Fall thresholds (pending patent §5.3 and §5.7)
static constexpr float HG_NLMS_STEP_SIZE = 0.1f;
static constexpr float HG_NLMS_EPS = 1.0e-6f;
static constexpr float HG_NLMS_WEIGHT_CLIP = 10.0f;
static constexpr int HG_NLMS_TAPS = 16;

static constexpr float HG_FALL_FREE_FALL_G = 0.6f;
static constexpr uint32_t HG_FALL_MIN_FF_SAMPLES = 2U;
static constexpr float HG_FALL_IMPACT_G = 2.5f;
static constexpr float HG_FALL_IMPACT_WINDOW_SEC = 1.0f;
static constexpr float HG_FALL_IMPACT_SETTLE_SEC = 0.5f;
static constexpr float HG_FALL_IMMOBILITY_SEC = 2.0f;
static constexpr float HG_FALL_IMMOBILITY_DEV_G = 0.25f;

static constexpr float HG_BASELINE_DURATION_SEC = 60.0f;
static constexpr uint32_t HG_BASELINE_MIN_SAMPLES = 20U;
static constexpr float HG_BASELINE_MAX_MOTION_G = 0.25f;

// PROVISIONAL power management, duty-cycled sensing, deep sleep & offline buffer
// (All constants pending docs/patent_application.pdf and bench PPK2/multimeter measurement.)
static constexpr uint32_t HG_DUTY_NORMAL_PERIOD_MS = 100U;      // 10 Hz low-power sensing in Stage 0 cool rest
static constexpr uint32_t HG_DUTY_ACTIVE_PERIOD_MS = 10U;       // 100 Hz full sensing on Stage >= 1 / fall / warm ambient
static constexpr float HG_DUTY_WAKE_AMBIENT_C = 32.0f;          // Raise to 100 Hz above 32 C ambient
static constexpr uint32_t HG_DEEP_SLEEP_IDLE_SEC = 300U;        // Enter deep sleep only if sustained cool rest >= 5 min
static constexpr uint32_t HG_DEEP_SLEEP_WAKE_SEC = 10U;         // Timer wakeup interval in deep sleep (10 s)
static constexpr uint32_t HG_OFFLINE_BUFFER_CAPACITY = 128U;    // Fixed static ring buffer (~3.5 kB RAM, zero heap)
static constexpr float HG_BATTERY_CAPACITY_MAH = 500.0f;        // PROVISIONAL assumed LiPo capacity (estimate only!)

#endif  // HEATGUARD_CONFIG_H
