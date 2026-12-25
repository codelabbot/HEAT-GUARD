// ============================================================================
// HeatGuard AI — ESP32-S3 Dual-Core Firmware Entry Point
//
// Core 1: 100 Hz sensing + DSP (band-pass, NLMS, 60 s baseline, fall detector)
// Core 0: Inference every 2 s (INT8 Edge MLP + AlertEngine + 26-byte SOS)
//
// STRICT NON-BLOCKING DESIGN:
//   - Zero delay() calls anywhere.
//   - Periodic execution via FreeRTOS vTaskDelayUntil().
//   - Lock-safe cross-core handoff via portMUX_TYPE spinlock snapshot.
//
// DISCLAIMER (Rule 3):
//   MOCK_SENSORS replays rows verbatim from a synthetically generated dataset.
//   NOT hardware-tested in this environment.
// ============================================================================

#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <stdint.h>

#include "alert_engine_port.h"
#include "config.h"
#include "dsp_port.h"
#include "model_data.h"
#include "offline_buffer.h"
#include "power_manager.h"
#include "sensor_interfaces.h"

#if MOCK_SENSORS
#include "mock_sensors.h"
#else
#include "hw_drivers.h"
#endif

// Shared snapshot protected by FreeRTOS spinlock (O(1) struct copy)
static portMUX_TYPE g_snapshot_mux = portMUX_INITIALIZER_UNLOCKED;
static SensorSnapshot g_shared_snapshot{};

// Sensor pointers behind pure virtual interfaces
static IBodyTempSensor* g_body_temp = nullptr;
static IAmbientSensor* g_ambient = nullptr;
static IPpgSensor* g_ppg = nullptr;
static IGsrSensor* g_gsr = nullptr;
static IImuSensor* g_imu = nullptr;
static IGpsModule* g_gps = nullptr;
static ILoRaRadio* g_lora = nullptr;

#if MOCK_SENSORS
static MockDatasetCursor g_mock_cursor;
static MockBodyTempSensor g_mock_body_temp(g_mock_cursor);
static MockAmbientSensor g_mock_ambient(g_mock_cursor);
static MockPpgSensor g_mock_ppg(g_mock_cursor);
static MockGsrSensor g_mock_gsr;
static MockImuSensor g_mock_imu;
static MockGpsModule g_mock_gps(g_mock_cursor);
static MockLoRaRadio g_mock_lora;
#else
#if HW_ENABLE_MAX30205
static Max30205Driver g_hw_body_temp(Wire, I2C_ADDR_MAX30205);
#endif
#if HW_ENABLE_SHT31D
static Sht31Driver g_hw_ambient(Wire, I2C_ADDR_SHT31D);
#endif
#if HW_ENABLE_MAX30101
static Max30101Driver g_hw_ppg(Wire, I2C_ADDR_MAX30101);
#endif
#if HW_ENABLE_GSR_ADC
static GsrAdcDriver g_hw_gsr(PIN_GSR_ADC);
#endif
static StubImuSensor g_stub_imu;
static StubGpsModule g_stub_gps;
static StubLoRaRadio g_stub_lora;
#endif

// Core 1 DSP state (owned exclusively by Core 1 task)
static BandpassFilterPort g_ppg_bp;
static BandpassFilterPort g_acc_bp;
static NLMSFilterPort g_nlms;
static PpgHeartRateEstimatorPort g_ppg_hr;
static BaselineCalibratorPort g_baseline;
static FallDetectorPort g_fall_detector;
static TempRateEstimator g_temp_rate;

// Core 0 alert, power management & offline buffer state (zero heap allocation)
static AlertEnginePort g_alert_engine;
static PowerManager g_power_mgr;
static OfflineRingBuffer<HG_OFFLINE_BUFFER_CAPACITY> g_offline_buf;
static volatile uint32_t g_sensing_period_ms = HG_DUTY_ACTIVE_PERIOD_MS;
static volatile bool g_gps_requested = false;
static volatile bool g_reset_baseline_req = false;
static volatile bool g_cancel_req = false;
static volatile bool g_sim_fall_bench = false;

static void sensingTask(void* /*pv*/) {
    TickType_t last_wake = xTaskGetTickCount();
    uint32_t tick_counter = 0U;

    SensorSnapshot local{};
    local.mock_mode = (MOCK_SENSORS != 0);

    for (;;) {
        const uint32_t now_ms = millis();
        tick_counter++;

#if MOCK_SENSORS
        g_mock_cursor.advanceIfDue(now_ms);
        const HgMockRow& row = g_mock_cursor.current();
#endif

        float body_t = local.body_temp_c;
        const bool body_ok = (g_body_temp != nullptr) && g_body_temp->readBodyTempC(body_t);

        AmbientReading amb{};
        const bool amb_ok = (g_ambient != nullptr) && g_ambient->poll(amb);

        PpgReading ppg{};
        const bool ppg_ok = (g_ppg != nullptr) && g_ppg->poll(ppg);

        float gsr_us = local.gsr_us;
        const bool gsr_ok = (g_gsr != nullptr) && g_gsr->readMicroSiemens(gsr_us);

        ImuReading imu{};
        const bool imu_ok = (g_imu != nullptr) && g_imu->readAccelG(imu);

        // Patent keeps GPS off until Stage 2
        if (g_gps != nullptr) {
            g_gps->setEnabled(g_gps_requested);
            GpsFix fix{};
            if (g_gps->poll(fix)) {
                local.gps = fix;
            }
        }

        if (g_reset_baseline_req) {
            g_reset_baseline_req = false;
            g_baseline.reset();
            g_ppg_hr.reset();
            g_temp_rate.reset();
        }

        // Core 1 DSP: band-pass + NLMS + live MAX30101 beat detector + fall detector at 100 Hz
        const float acc_mag = imu_ok ? sqrtf(imu.ax_g * imu.ax_g + imu.ay_g * imu.ay_g + imu.az_g * imu.az_g) : 1.0f;
        const float acc_dyn = fabsf(acc_mag - 1.0f);
        const float ppg_bp = g_ppg_bp.step(ppg_ok ? ppg.ir_raw : 0.0f);
        const float ref_bp = g_acc_bp.step(acc_dyn);
        const float ppg_clean = g_nlms.step(ppg_bp, ref_bp);

        float est_hr_bpm = 0.0f;
        const bool est_hr_valid = ppg_ok && g_ppg_hr.step(ppg_clean, HG_SENSING_DT_SEC, est_hr_bpm);
#if !MOCK_SENSORS
        if (est_hr_valid) {
            ppg.heart_rate_bpm = est_hr_bpm;
            ppg.hr_valid = true;
#if HW_ENABLE_MAX30101
            g_hw_ppg.updateExternalHeartRate(est_hr_bpm, true);
#endif
        }
#endif

        const bool fall_now = g_sim_fall_bench ||
                              (imu_ok ? g_fall_detector.update(imu.ax_g, imu.ay_g, imu.az_g, HG_SENSING_DT_SEC) : false);

        // 1 Hz baseline + temperature rise-rate updates (every 100 ticks)
        const float calibrated_body_t = body_t + (local.mock_mode ? 0.0f : HG_SKIN_TO_CORE_OFFSET_C);
        if ((tick_counter % HG_SENSING_HZ) == 0U) {
            if (body_ok) {
                g_temp_rate.pushOneHz(calibrated_body_t);
            }
            if (ppg_ok && ppg.hr_valid) {
                g_baseline.update(ppg.heart_rate_bpm, 1.0f, acc_dyn, true);
            }
        }

        local.sample_count = tick_counter;
        local.timestamp_ms = now_ms;
        local.body_temp_ok = body_ok;
        local.ambient_ok = amb_ok;
        local.ppg_ok = ppg_ok;
        local.gsr_ok = gsr_ok;
        local.imu_ok = imu_ok;
        if (body_ok) local.body_temp_c = calibrated_body_t;
        if (amb_ok) {
            local.ambient_temp_c = amb.temp_c;
            local.humidity_pct = amb.humidity_pct;
        }
        if (ppg_ok && ppg.hr_valid) {
            local.heart_rate_bpm = ppg.heart_rate_bpm;
        }
        if (gsr_ok) local.gsr_us = gsr_us;
        local.ppg_filtered = ppg_clean;
        local.fall_detected = fall_now;
        local.baseline_ready = g_baseline.isReady();
        local.hr_baseline_bpm = g_baseline.baselineHrBpm();

#if MOCK_SENSORS
        local.hr_baseline_bpm = row.hr_baseline_bpm;
        local.hr_delta_bpm = row.hr_delta_bpm;
        local.temp_rise_rate_c_per_min = row.temp_rise_rate_c_per_min;
        local.battery_pct = row.battery_percent;
        local.mock_risk_label = row.risk_label;
#else
        local.hr_delta_bpm = g_baseline.isReady() ? g_baseline.computeHrDelta(local.heart_rate_bpm) : 0.0f;
        local.temp_rise_rate_c_per_min = g_temp_rate.rateCPerMin();
#endif
        local.has_valid_sample = (body_ok && amb_ok && ppg_ok);

        portENTER_CRITICAL(&g_snapshot_mux);
        g_shared_snapshot = local;
        portEXIT_CRITICAL(&g_snapshot_mux);

        const uint32_t cur_period_ms = g_sensing_period_ms;
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(cur_period_ms));
    }
}

static void inferenceTask(void* /*pv*/) {
    TickType_t last_wake = xTaskGetTickCount();
    const TickType_t period_ticks = pdMS_TO_TICKS(HG_INFERENCE_PERIOD_MS);  // 2000 ms

    for (;;) {
        SensorSnapshot snap{};
        portENTER_CRITICAL(&g_snapshot_mux);
        snap = g_shared_snapshot;
        portEXIT_CRITICAL(&g_snapshot_mux);

        // Exact 5 model inputs matching models/scalers.json & firmware/model_data.h:
        // [body_temp_c, ambient_temp_c, temp_rise_rate_c_per_min, heart_rate_bpm, hr_delta_bpm]
        const float features[5] = {
            snap.body_temp_c,
            snap.ambient_temp_c,
            snap.temp_rise_rate_c_per_min,
            snap.heart_rate_bpm,
            snap.hr_delta_bpm,
        };
        const float p_edge = heatguard_edge_predict_int8(features);

        AlertInputPort ain{};
        ain.timestamp_s = static_cast<float>(snap.timestamp_ms) * 0.001f;
        ain.p_edge = p_edge;
        ain.has_cloud = false;        // offline standalone until cloud link is wired
        ain.wifi_connected = false;
        ain.core_temp_c = snap.body_temp_c;
        ain.heart_rate_bpm = snap.heart_rate_bpm;
        ain.early_drift = false;
        ain.fall_detected = snap.fall_detected;
        // Non-blocking Serial bench commands: r=reset 60s baseline, c=cancel SOS, f=toggle bench fall
        while (Serial.available() > 0) {
            const int ch = Serial.read();
            if (ch == 'r' || ch == 'R') {
                g_reset_baseline_req = true;
                Serial.println("[CMD] Baseline reset queued.");
            } else if (ch == 'c' || ch == 'C') {
                g_cancel_req = true;
                Serial.println("[CMD] Cancel queued.");
            } else if (ch == 'f' || ch == 'F') {
                g_sim_fall_bench = !g_sim_fall_bench;
                Serial.printf("[CMD] Bench simulated fall: %s\n", g_sim_fall_bench ? "ON" : "OFF");
            }
        }

        ain.cancel_pressed = (digitalRead(PIN_CANCEL_BUTTON) == LOW) || g_cancel_req;
        g_cancel_req = false;
        ain.gps_fix = snap.gps.valid;
        ain.latitude = snap.gps.latitude;
        ain.longitude = snap.gps.longitude;
        ain.satellites = snap.gps.satellites;
        ain.battery_pct = snap.battery_pct;

        const AlertDecisionPort dec = g_alert_engine.step(ain);
        // Patent keeps GPS off until Stage 2
        g_gps_requested = (static_cast<uint8_t>(dec.stage) >= static_cast<uint8_t>(AlertStagePort::STAGE_2_HIGH));

        // Duty-cycled sensing + offline ring buffer
        g_sensing_period_ms = g_power_mgr.update(
            HG_INFERENCE_PERIOD_MS,
            static_cast<uint8_t>(dec.stage),
            snap.ambient_temp_c,
            dec.sfinal,
            snap.fall_detected,
            snap.baseline_ready);

        if (dec.cloud_offline) {
            OfflineRecord rec{};
            rec.timestamp_ms = snap.timestamp_ms;
            rec.body_temp_c = snap.body_temp_c;
            rec.ambient_temp_c = snap.ambient_temp_c;
            rec.temp_rise_rate_c_per_min = snap.temp_rise_rate_c_per_min;
            rec.heart_rate_bpm = snap.heart_rate_bpm;
            rec.hr_delta_bpm = snap.hr_delta_bpm;
            rec.sfinal = dec.sfinal;
            rec.stage = static_cast<uint8_t>(dec.stage);
            rec.flags = (snap.fall_detected ? 0x01U : 0x00U) | (dec.sos_triggered ? 0x02U : 0x00U) | 0x04U;
            g_offline_buf.push(rec);
        }

        if (dec.sos_triggered && g_lora != nullptr) {
            g_lora->sendPacket(dec.sos_packet, HG_SOS_PACKET_SIZE);
        }

        Serial.printf(
            "[CORE0] t=%.1fs mode=%s pwr=%u buf=%u/%u n=%lu Tb=%.2f Ta=%.2f RH=%.1f GSR=%.2fuS dT=%.3f "
            "HR=%.1f Base=%.1f(rdy=%u) dHR=%.1f P_edge=%.4f SFinal=%.4f stg=%u dm=%.1fs "
            "fall=%u ok=[T:%u A:%u P:%u G:%u]%s\n",
            ain.timestamp_s,
            snap.mock_mode ? "MOCK" : "HW",
            static_cast<unsigned>(g_power_mgr.mode()),
            static_cast<unsigned>(g_offline_buf.size()),
            static_cast<unsigned>(g_offline_buf.capacity()),
            static_cast<unsigned long>(snap.sample_count),
            snap.body_temp_c,
            snap.ambient_temp_c,
            snap.humidity_pct,
            snap.gsr_us,
            snap.temp_rise_rate_c_per_min,
            snap.heart_rate_bpm,
            snap.hr_baseline_bpm,
            snap.baseline_ready ? 1U : 0U,
            snap.hr_delta_bpm,
            p_edge,
            dec.sfinal,
            static_cast<unsigned>(dec.stage),
            dec.deadman_remaining_sec,
            snap.fall_detected ? 1U : 0U,
            snap.body_temp_ok ? 1U : 0U,
            snap.ambient_ok ? 1U : 0U,
            snap.ppg_ok ? 1U : 0U,
            snap.gsr_ok ? 1U : 0U,
            dec.sos_triggered ? " SOS_TX" : "");

        // Only enter deep sleep after sustained cool rest in Stage 0 (never in elevated risk/fall).
        g_power_mgr.enterDeepSleepIfAllowed(static_cast<uint8_t>(dec.stage), snap.fall_detected);

        const uint32_t cur_period_ms = g_sensing_period_ms;
        vTaskDelayUntil(&last_wake, pdMS_TO_TICKS(cur_period_ms));
    }
}

void setup() {
    Serial.begin(115200);
    pinMode(PIN_CANCEL_BUTTON, INPUT_PULLUP);

#if MOCK_SENSORS
    g_body_temp = &g_mock_body_temp;
    g_ambient = &g_mock_ambient;
    g_ppg = &g_mock_ppg;
    g_gsr = &g_mock_gsr;
    g_imu = &g_mock_imu;
    g_gps = &g_mock_gps;
    g_lora = &g_mock_lora;
    Serial.println("[INIT] HeatGuard AI ESP32-S3 starting in MOCK_SENSORS mode (replaying real dataset rows).");
#else
    Wire.begin(PIN_I2C_SDA, PIN_I2C_SCL, I2C_CLOCK_HZ);
#if HW_ENABLE_MAX30205
    g_body_temp = &g_hw_body_temp;
#endif
#if HW_ENABLE_SHT31D
    g_ambient = &g_hw_ambient;
#endif
#if HW_ENABLE_MAX30101
    g_ppg = &g_hw_ppg;
#endif
#if HW_ENABLE_GSR_ADC
    g_gsr = &g_hw_gsr;
#endif
    g_imu = &g_stub_imu;
    g_gps = &g_stub_gps;
    g_lora = &g_stub_lora;
    Serial.println("[INIT] HeatGuard AI ESP32-S3 starting in HARDWARE mode (MAX30205, SHT31-D, MAX30101, GSR).");
#endif

    if (g_body_temp) g_body_temp->begin();
    if (g_ambient) g_ambient->begin();
    if (g_ppg) g_ppg->begin();
    if (g_gsr) g_gsr->begin();
    if (g_imu) g_imu->begin();
    if (g_gps) g_gps->begin();
    if (g_lora) g_lora->begin();

    // Pin sensing to Core 1 (100 Hz) and inference to Core 0 (every 2 s)
    xTaskCreatePinnedToCore(
        sensingTask, "hg_sensing_100hz", 8192, nullptr, 3, nullptr, HG_CORE_SENSING);
    xTaskCreatePinnedToCore(
        inferenceTask, "hg_infer_2s", 8192, nullptr, 2, nullptr, HG_CORE_INFERENCE);
}

void loop() {
    // All real work lives in Core 1 and Core 0 FreeRTOS tasks; sleep cleanly without busy-waiting.
    vTaskDelay(pdMS_TO_TICKS(1000));
}
