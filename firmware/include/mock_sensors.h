#ifndef HEATGUARD_MOCK_SENSORS_H
#define HEATGUARD_MOCK_SENSORS_H

#include <Arduino.h>
#include <math.h>
#include <stdint.h>

#include "config.h"
#include "mock_dataset.h"
#include "sensor_interfaces.h"

// ============================================================================
// MOCK_SENSORS implementations for all 7 hardware interfaces.
// Replays REAL rows from `mock_dataset.h` (verbatim from Sensor_Dataset in
// heat_stroke_band__GOOD_dataset.xlsx). PPG/IMU waveforms are clearly SYNTHETIC
// stand-ins because the dataset contains no raw PPG, accelerometer, GSR, or
// humidity channels. Zero blocking delays.
// ============================================================================

class MockDatasetCursor {
public:
    void advanceIfDue(uint32_t now_ms) {
        if (!started_) {
            started_ = true;
            last_advance_ms_ = now_ms;
            return;
        }
        if ((now_ms - last_advance_ms_) >= HG_MOCK_REPLAY_HOLD_MS) {
            last_advance_ms_ = now_ms;
            idx_ = (idx_ + 1U) % HG_MOCK_DATASET_COUNT;
        }
    }

    const HgMockRow& current() const { return HG_MOCK_DATASET[idx_]; }
    uint32_t index() const { return idx_; }

private:
    bool started_ = false;
    uint32_t last_advance_ms_ = 0U;
    uint32_t idx_ = 0U;
};

class MockBodyTempSensor : public IBodyTempSensor {
public:
    explicit MockBodyTempSensor(const MockDatasetCursor& cursor) : cursor_(cursor) {}
    bool begin() override { return true; }
    bool readBodyTempC(float& out_temp_c) override {
        out_temp_c = cursor_.current().body_temp_c;
        return true;
    }
private:
    const MockDatasetCursor& cursor_;
};

class MockAmbientSensor : public IAmbientSensor {
public:
    explicit MockAmbientSensor(const MockDatasetCursor& cursor) : cursor_(cursor) {}
    bool begin() override { return true; }
    bool poll(AmbientReading& out_reading) override {
        out_reading.temp_c = cursor_.current().ambient_temp_c;
        out_reading.humidity_pct = 50.0f;  // SYNTHETIC placeholder (absent from dataset)
        out_reading.valid = true;
        return true;
    }
private:
    const MockDatasetCursor& cursor_;
};

class MockPpgSensor : public IPpgSensor {
public:
    explicit MockPpgSensor(const MockDatasetCursor& cursor) : cursor_(cursor) {}
    bool begin() override { return true; }
    bool poll(PpgReading& out_reading) override {
        const float hr = cursor_.current().heart_rate_bpm;
        const float t_s = static_cast<float>(millis()) * 0.001f;
        const float freq_hz = hr / 60.0f;
        // SYNTHETIC PPG waveform at dataset row's heart rate
        out_reading.ir_raw = 50000.0f + 1200.0f * sinf(6.2831853f * freq_hz * t_s);
        out_reading.red_raw = 42000.0f + 800.0f * sinf(6.2831853f * freq_hz * t_s);
        out_reading.heart_rate_bpm = hr;
        out_reading.hr_valid = true;
        out_reading.ppg_valid = true;
        return true;
    }
private:
    const MockDatasetCursor& cursor_;
};

class MockGsrSensor : public IGsrSensor {
public:
    bool begin() override { return true; }
    bool readMicroSiemens(float& out_gsr_us) override {
        out_gsr_us = 2.5f;  // SYNTHETIC constant (no GSR in dataset)
        return true;
    }
};

class MockImuSensor : public IImuSensor {
public:
    bool begin() override { return true; }
    bool readAccelG(ImuReading& out_imu) override {
        // SYNTHETIC stationary 1 g vector (no IMU in dataset)
        out_imu.ax_g = 0.0f;
        out_imu.ay_g = 0.0f;
        out_imu.az_g = 1.0f;
        out_imu.valid = true;
        return true;
    }
};

class MockGpsModule : public IGpsModule {
public:
    explicit MockGpsModule(const MockDatasetCursor& cursor) : cursor_(cursor) {}
    bool begin() override { return true; }
    void setEnabled(bool enabled) override { enabled_ = enabled; }
    bool poll(GpsFix& out_fix) override {
        if (!enabled_) {
            out_fix.valid = false;
            out_fix.satellites = 0U;
            return false;
        }
        const HgMockRow& r = cursor_.current();
        out_fix.latitude = r.gps_latitude;
        out_fix.longitude = r.gps_longitude;
        out_fix.satellites = r.gps_satellites;
        out_fix.valid = (r.gps_satellites >= 4U);
        return out_fix.valid;
    }
private:
    const MockDatasetCursor& cursor_;
    bool enabled_ = false;
};

class MockLoRaRadio : public ILoRaRadio {
public:
    bool begin() override { return true; }
    bool sendPacket(const uint8_t* data, size_t len) override {
        if (data == nullptr || len == 0U) return false;
        Serial.printf("[MOCK_LORA] TX %u bytes:", static_cast<unsigned>(len));
        for (size_t i = 0; i < len; ++i) {
            Serial.printf(" %02X", data[i]);
        }
        Serial.println();
        return true;
    }
};

#endif  // HEATGUARD_MOCK_SENSORS_H
