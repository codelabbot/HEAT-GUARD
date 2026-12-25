#ifndef HEATGUARD_SENSOR_INTERFACES_H
#define HEATGUARD_SENSOR_INTERFACES_H

#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Pure virtual hardware interfaces — every driver sits behind an interface so
// real sensors (MAX30205, SHT31-D, MAX30101, GSR, MPU6050, NEO-6M, SX1278),
// stubs, and MOCK_SENSORS dataset replay are interchangeable with zero edits
// to the Core 1 / Core 0 FreeRTOS tasks.
// ============================================================================

struct AmbientReading {
    float temp_c = 0.0f;
    float humidity_pct = 0.0f;
    bool valid = false;
};

struct PpgReading {
    float ir_raw = 0.0f;
    float red_raw = 0.0f;
    float heart_rate_bpm = 0.0f;
    bool hr_valid = false;
    bool ppg_valid = false;
};

struct ImuReading {
    float ax_g = 0.0f;
    float ay_g = 0.0f;
    float az_g = 1.0f;
    bool valid = false;
};

struct GpsFix {
    double latitude = 0.0;
    double longitude = 0.0;
    uint8_t satellites = 0U;
    bool valid = false;
};

class IBodyTempSensor {
public:
    virtual ~IBodyTempSensor() = default;
    virtual bool begin() = 0;
    virtual bool readBodyTempC(float& out_temp_c) = 0;
};

class IAmbientSensor {
public:
    virtual ~IAmbientSensor() = default;
    virtual bool begin() = 0;
    virtual bool poll(AmbientReading& out_reading) = 0;
};

class IPpgSensor {
public:
    virtual ~IPpgSensor() = default;
    virtual bool begin() = 0;
    virtual bool poll(PpgReading& out_reading) = 0;
};

class IGsrSensor {
public:
    virtual ~IGsrSensor() = default;
    virtual bool begin() = 0;
    virtual bool readMicroSiemens(float& out_gsr_us) = 0;
};

class IImuSensor {
public:
    virtual ~IImuSensor() = default;
    virtual bool begin() = 0;
    virtual bool readAccelG(ImuReading& out_imu) = 0;
};

class IGpsModule {
public:
    virtual ~IGpsModule() = default;
    virtual bool begin() = 0;
    virtual void setEnabled(bool enabled) = 0;  // patent keeps GPS off until Stage 2
    virtual bool poll(GpsFix& out_fix) = 0;
};

class ILoRaRadio {
public:
    virtual ~ILoRaRadio() = default;
    virtual bool begin() = 0;
    virtual bool sendPacket(const uint8_t* data, size_t len) = 0;
};

// Shared Core 1 -> Core 0 snapshot guarded by a FreeRTOS spinlock (portMUX_TYPE)
struct SensorSnapshot {
    uint32_t sample_count = 0U;
    uint32_t timestamp_ms = 0U;
    float body_temp_c = 37.0f;
    float ambient_temp_c = 25.0f;
    float humidity_pct = 50.0f;
    float temp_rise_rate_c_per_min = 0.0f;
    float heart_rate_bpm = 70.0f;
    float hr_baseline_bpm = 70.0f;
    float hr_delta_bpm = 0.0f;
    float gsr_us = 0.0f;
    float ppg_filtered = 0.0f;
    bool baseline_ready = false;
    bool fall_detected = false;
    bool has_valid_sample = false;
    bool body_temp_ok = false;
    bool ambient_ok = false;
    bool ppg_ok = false;
    bool gsr_ok = false;
    bool imu_ok = false;
    GpsFix gps{};
    uint8_t battery_pct = 100U;
    // Optional mock-mode reference fields (not used as ML inputs)
    float mock_override_rate_c_per_min = 0.0f;
    float mock_override_hr_delta_bpm = 0.0f;
    uint8_t mock_risk_label = 0U;
    bool mock_mode = false;
};

#endif  // HEATGUARD_SENSOR_INTERFACES_H
