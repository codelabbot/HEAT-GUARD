#ifndef HEATGUARD_HW_DRIVERS_H
#define HEATGUARD_HW_DRIVERS_H

#include <Arduino.h>
#include <Wire.h>
#include <stdint.h>

#include "config.h"
#include "sensor_interfaces.h"

// ============================================================================
// Non-blocking ESP32-S3 hardware drivers for USER-CONFIRMED parts only:
//   - MAX30205 (I2C 0x48, body/skin contact temperature)
//   - SHT31-D  (I2C 0x44, ambient temperature + relative humidity)
//   - MAX30101 (I2C 0x57, optical PPG/heart-rate sensor)
//   - GSR      (ADC1 pin, electrodermal activity)
//
// Unconfirmed parts from patent list (MPU6050, NEO-6M, SX1278) stay behind
// clean interface stubs until you confirm you have them attached.
//
// IMPORTANT: Zero delay() calls anywhere. All multi-step I2C conversions use
// non-blocking millis() state machines. NOT hardware-tested in sandbox.
// ============================================================================

#if HW_ENABLE_MAX30205
class Max30205Driver : public IBodyTempSensor {
public:
    explicit Max30205Driver(TwoWire& wire = Wire, uint8_t addr = I2C_ADDR_MAX30205)
        : wire_(wire), addr_(addr) {}

    bool begin() override {
        wire_.beginTransmission(addr_);
        // Register 0x01 = configuration, 0x00 = continuous normal mode
        wire_.write(0x01);
        wire_.write(0x00);
        return (wire_.endTransmission() == 0);
    }

    bool readBodyTempC(float& out_temp_c) override {
        wire_.beginTransmission(addr_);
        wire_.write(0x00);  // temperature register
        if (wire_.endTransmission(false) != 0) {
            return false;
        }
        if (wire_.requestFrom(addr_, static_cast<uint8_t>(2)) != 2) {
            return false;
        }
        const uint8_t msb = wire_.read();
        const uint8_t lsb = wire_.read();
        const int16_t raw = static_cast<int16_t>((static_cast<uint16_t>(msb) << 8) | lsb);
        // Datasheet LSB = 2^-8 °C = 0.00390625 °C
        out_temp_c = static_cast<float>(raw) * 0.00390625f;
        return true;
    }

private:
    TwoWire& wire_;
    uint8_t addr_;
};
#endif

#if HW_ENABLE_SHT31D
class Sht31Driver : public IAmbientSensor {
public:
    explicit Sht31Driver(TwoWire& wire = Wire, uint8_t addr = I2C_ADDR_SHT31D)
        : wire_(wire), addr_(addr) {}

    bool begin() override {
        waiting_ = false;
        last_valid_ = false;
        return triggerMeasurement();
    }

    bool poll(AmbientReading& out_reading) override {
        const uint32_t now_ms = millis();
        if (!waiting_) {
            triggerMeasurement();
            out_reading = last_reading_;
            return last_valid_;
        }
        // Non-blocking >= 16 ms conversion window (no delay())
        if ((now_ms - cmd_sent_ms_) < 16U) {
            out_reading = last_reading_;
            return last_valid_;
        }
        waiting_ = false;
        if (wire_.requestFrom(addr_, static_cast<uint8_t>(6)) == 6) {
            uint8_t buf[6];
            for (int i = 0; i < 6; ++i) buf[i] = wire_.read();
            if (crc8(buf, 2) == buf[2] && crc8(buf + 3, 2) == buf[5]) {
                const uint16_t t_raw = static_cast<uint16_t>((buf[0] << 8) | buf[1]);
                const uint16_t h_raw = static_cast<uint16_t>((buf[3] << 8) | buf[4]);
                last_reading_.temp_c = -45.0f + 175.0f * (static_cast<float>(t_raw) / 65535.0f);
                last_reading_.humidity_pct = 100.0f * (static_cast<float>(h_raw) / 65535.0f);
                last_reading_.valid = true;
                last_valid_ = true;
            }
        }
        triggerMeasurement();
        out_reading = last_reading_;
        return last_valid_;
    }

private:
    bool triggerMeasurement() {
        wire_.beginTransmission(addr_);
        // Single-shot, high repeatability, clock-stretching disabled (0x2400)
        wire_.write(0x24);
        wire_.write(0x00);
        if (wire_.endTransmission() == 0) {
            cmd_sent_ms_ = millis();
            waiting_ = true;
            return true;
        }
        waiting_ = false;
        return false;
    }

    static uint8_t crc8(const uint8_t* data, size_t len) {
        uint8_t crc = 0xFFU;
        for (size_t i = 0; i < len; ++i) {
            crc ^= data[i];
            for (int b = 0; b < 8; ++b) {
                crc = (crc & 0x80U) ? static_cast<uint8_t>((crc << 1) ^ 0x31U)
                                    : static_cast<uint8_t>(crc << 1);
            }
        }
        return crc;
    }

    TwoWire& wire_;
    uint8_t addr_;
    bool waiting_ = false;
    uint32_t cmd_sent_ms_ = 0U;
    AmbientReading last_reading_{};
    bool last_valid_ = false;
};
#endif

#if HW_ENABLE_MAX30101
class Max30101Driver : public IPpgSensor {
public:
    explicit Max30101Driver(TwoWire& wire = Wire, uint8_t addr = I2C_ADDR_MAX30101)
        : wire_(wire), addr_(addr) {}

    bool begin() override {
        // Basic non-blocking register setup: MODE_CONFIG=0x03 (SpO2/Red+IR), SPO2_CONFIG=0x27 (100 Hz)
        bool ok = true;
        ok = ok && writeReg(0x09, 0x03);  // REG_MODE_CONFIG
        ok = ok && writeReg(0x0A, 0x27);  // REG_SPO2_CONFIG: 4096 nA, 100 sps, 411 us
        ok = ok && writeReg(0x0C, 0x24);  // LED1_PA (Red)
        ok = ok && writeReg(0x0D, 0x24);  // LED2_PA (IR)
        return ok;
    }

    bool poll(PpgReading& out_reading) override {
        uint8_t wr_ptr = 0U, rd_ptr = 0U;
        if (!readReg(0x04, wr_ptr) || !readReg(0x06, rd_ptr)) {
            out_reading.ppg_valid = false;
            return false;
        }
        // Compute available samples (5-bit circular FIFO, 32 deep) and drain up to 4 non-blockingly
        const uint8_t avail = static_cast<uint8_t>((wr_ptr - rd_ptr) & 0x1FU);
        if (avail == 0U) {
            out_reading.ppg_valid = false;
            out_reading.hr_valid = hr_valid_;
            out_reading.heart_rate_bpm = last_hr_bpm_;
            return false;
        }
        const uint8_t to_read = (avail > 4U) ? 4U : avail;
        uint32_t red_last = 0U, ir_last = 0U;
        bool got_any = false;
        for (uint8_t s = 0U; s < to_read; ++s) {
            wire_.beginTransmission(addr_);
            wire_.write(0x07);  // REG_FIFO_DATA
            if (wire_.endTransmission(false) != 0) break;
            if (wire_.requestFrom(addr_, static_cast<uint8_t>(6)) != 6) break;
            uint8_t b[6];
            for (int i = 0; i < 6; ++i) b[i] = wire_.read();
            red_last = ((uint32_t)b[0] << 16 | (uint32_t)b[1] << 8 | b[2]) & 0x3FFFFU;
            ir_last  = ((uint32_t)b[3] << 16 | (uint32_t)b[4] << 8 | b[5]) & 0x3FFFFU;
            got_any = true;
        }
        if (!got_any) {
            out_reading.ppg_valid = false;
            return false;
        }

        out_reading.red_raw = static_cast<float>(red_last);
        out_reading.ir_raw = static_cast<float>(ir_last);
        out_reading.ppg_valid = (ir_last > 5000U);  // simple finger-contact gate
        // Live BPM is computed on Core 1 from band-passed/NLMS-cleaned IR via PpgHeartRateEstimatorPort
        out_reading.heart_rate_bpm = last_hr_bpm_;
        out_reading.hr_valid = hr_valid_;
        return out_reading.ppg_valid;
    }

    // Allows Core 1 DSP pipeline to feed estimated BPM back if computed externally
    void updateExternalHeartRate(float hr_bpm, bool valid) {
        last_hr_bpm_ = hr_bpm;
        hr_valid_ = valid;
    }

private:
    bool writeReg(uint8_t reg, uint8_t val) {
        wire_.beginTransmission(addr_);
        wire_.write(reg);
        wire_.write(val);
        return (wire_.endTransmission() == 0);
    }

    bool readReg(uint8_t reg, uint8_t& val) {
        wire_.beginTransmission(addr_);
        wire_.write(reg);
        if (wire_.endTransmission(false) != 0) return false;
        if (wire_.requestFrom(addr_, static_cast<uint8_t>(1)) != 1) return false;
        val = wire_.read();
        return true;
    }

    TwoWire& wire_;
    uint8_t addr_;
    float last_hr_bpm_ = 0.0f;
    bool hr_valid_ = false;
};
#endif

#if HW_ENABLE_GSR_ADC
class GsrAdcDriver : public IGsrSensor {
public:
    explicit GsrAdcDriver(int pin = PIN_GSR_ADC) : pin_(pin) {}

    bool begin() override {
        pinMode(pin_, INPUT);
        return true;
    }

    bool readMicroSiemens(float& out_gsr_us) override {
        // Non-blocking ADC read; PROVISIONAL linear mapping pending sensor board calibration.
        const uint32_t mv = analogReadMilliVolts(pin_);
        const float v = static_cast<float>(mv) * 0.001f;
        out_gsr_us = v * HG_GSR_US_PER_VOLT;
        return true;
    }

private:
    int pin_;
};
#endif

// ----------------------------------------------------------------------------
// Stubs for unconfirmed peripherals (MPU6050, NEO-6M, SX1278).
// Kept behind interfaces so concrete drivers can drop in without touching main.cpp.
// ----------------------------------------------------------------------------

class StubImuSensor : public IImuSensor {
public:
    bool begin() override { return false; }
    bool readAccelG(ImuReading& out_imu) override {
        out_imu = ImuReading{};
        out_imu.valid = false;
        return false;
    }
};

class StubGpsModule : public IGpsModule {
public:
    bool begin() override { return false; }
    void setEnabled(bool) override {}
    bool poll(GpsFix& out_fix) override {
        out_fix = GpsFix{};
        out_fix.valid = false;
        return false;
    }
};

class StubLoRaRadio : public ILoRaRadio {
public:
    bool begin() override { return false; }
    bool sendPacket(const uint8_t* data, size_t len) override {
        Serial.printf("[STUB_LORA] SX1278 not enabled — dropped %u-byte packet\n",
                      static_cast<unsigned>(len));
        (void)data;
        return false;
    }
};

#endif  // HEATGUARD_HW_DRIVERS_H
