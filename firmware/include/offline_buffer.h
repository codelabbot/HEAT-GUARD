#ifndef HEATGUARD_OFFLINE_BUFFER_H
#define HEATGUARD_OFFLINE_BUFFER_H

#include <stddef.h>
#include <stdint.h>

#include "config.h"

// ============================================================================
// Fixed-capacity static ring buffer for offline telemetry & SOS records.
// Zero heap allocation (safe on ESP32-S3). Overwrites oldest record when full
// so the most recent physiological state is always retained for upload once
// Wi-Fi / BLE / LoRa reconnects.
// ============================================================================

struct OfflineRecord {
    uint32_t timestamp_ms = 0U;
    float body_temp_c = 0.0f;
    float ambient_temp_c = 0.0f;
    float temp_rise_rate_c_per_min = 0.0f;
    float heart_rate_bpm = 0.0f;
    float hr_delta_bpm = 0.0f;
    float sfinal = 0.0f;
    uint8_t stage = 0U;
    uint8_t flags = 0U;  // bit 0: fall, bit 1: sos_triggered, bit 2: cloud_offline
};

template <size_t CAPACITY = HG_OFFLINE_BUFFER_CAPACITY>
class OfflineRingBuffer {
public:
    OfflineRingBuffer() = default;

    void push(const OfflineRecord& rec) {
        buf_[head_] = rec;
        head_ = (head_ + 1U) % CAPACITY;
        if (count_ == CAPACITY) {
            tail_ = (tail_ + 1U) % CAPACITY;
            dropped_++;
        } else {
            count_++;
        }
    }

    bool pop(OfflineRecord& out) {
        if (count_ == 0U) return false;
        out = buf_[tail_];
        tail_ = (tail_ + 1U) % CAPACITY;
        count_--;
        return true;
    }

    void clear() {
        head_ = 0U;
        tail_ = 0U;
        count_ = 0U;
        dropped_ = 0U;
    }

    size_t size() const { return count_; }
    size_t capacity() const { return CAPACITY; }
    bool empty() const { return count_ == 0U; }
    bool full() const { return count_ == CAPACITY; }
    uint32_t dropped() const { return dropped_; }

private:
    OfflineRecord buf_[CAPACITY]{};
    size_t head_ = 0U;
    size_t tail_ = 0U;
    size_t count_ = 0U;
    uint32_t dropped_ = 0U;
};

#endif  // HEATGUARD_OFFLINE_BUFFER_H
