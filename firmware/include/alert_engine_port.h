#ifndef HEATGUARD_ALERT_ENGINE_PORT_H
#define HEATGUARD_ALERT_ENGINE_PORT_H

#include <stdint.h>
#include <string.h>

#include "config.h"

// ============================================================================
// Header-only C++17 port of src/heatguard/alert_engine.py (mirrors logic 1-to-1).
//
// PROVISIONAL NOTE (Rule 1 & Rule 2):
//   `docs/patient_application_base_.pdf` (§5.6–§5.8) is not yet in this repo.
//   The 26-byte SOS packet layout and CRC-16/CCITT-FALSE variant match the
//   Python reference and are marked PROVISIONAL pending review of the PDF.
// ============================================================================

enum class AlertStagePort : uint8_t {
    NORMAL = 0,
    STAGE_1_CAUTION = 1,
    STAGE_2_HIGH = 2,
    STAGE_3_SOS = 3
};

static constexpr uint8_t HG_SOS_MAGIC = 0xA5U;
static constexpr uint8_t HG_SOS_VERSION = 0x1U;
static constexpr uint8_t HG_SOS_FLAG_GPS_VALID = 0x01U;
static constexpr uint8_t HG_SOS_FLAG_FALL = 0x02U;
static constexpr uint8_t HG_SOS_FLAG_CLOUD_OFFLINE = 0x04U;
static constexpr size_t HG_SOS_PACKET_SIZE = 26U;

struct AlertInputPort {
    float timestamp_s = 0.0f;
    float p_edge = 0.0f;
    float p_cloud = 0.0f;
    bool has_cloud = false;
    float cloud_latency_sec = 0.0f;
    bool wifi_connected = false;
    float core_temp_c = 37.0f;
    float heart_rate_bpm = 70.0f;
    bool early_drift = false;
    bool fall_detected = false;
    bool cancel_pressed = false;
    bool gps_fix = false;
    double latitude = 0.0;
    double longitude = 0.0;
    uint8_t satellites = 0U;
    uint8_t battery_pct = 100U;
};

struct AlertDecisionPort {
    float sfinal = 0.0f;
    float alpha = 1.0f;
    bool cloud_offline = true;
    float offset = 0.0f;
    AlertStagePort candidate_stage = AlertStagePort::NORMAL;
    AlertStagePort stage = AlertStagePort::NORMAL;
    bool deadman_active = false;
    float deadman_remaining_sec = 0.0f;
    bool cancelled = false;
    bool sos_triggered = false;
    uint8_t sos_packet[HG_SOS_PACKET_SIZE] = {0};
};

static inline float hg_clipf(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static inline uint16_t hg_crc16_ccitt_false(const uint8_t* data, size_t len) {
    uint16_t crc = 0xFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint16_t>(data[i]) << 8;
        for (int b = 0; b < 8; ++b) {
            if (crc & 0x8000U) {
                crc = static_cast<uint16_t>((crc << 1) ^ 0x1021U);
            } else {
                crc = static_cast<uint16_t>(crc << 1);
            }
        }
    }
    return crc;
}

static inline void hg_write_u16_be(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>((v >> 8) & 0xFFU);
    p[1] = static_cast<uint8_t>(v & 0xFFU);
}

static inline void hg_write_u32_be(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFU);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFU);
    p[3] = static_cast<uint8_t>(v & 0xFFU);
}

static inline void hg_pack_sos_packet(
    uint8_t out_pkt[HG_SOS_PACKET_SIZE],
    uint32_t timestamp_s,
    bool gps_valid,
    double latitude,
    double longitude,
    float core_temp_c,
    float heart_rate_bpm,
    float sfinal,
    AlertStagePort stage,
    uint8_t satellites,
    uint8_t battery_pct,
    uint16_t seq_num,
    bool fall_detected,
    bool cloud_offline) {
    uint8_t flags = 0U;
    if (gps_valid) flags |= HG_SOS_FLAG_GPS_VALID;
    if (fall_detected) flags |= HG_SOS_FLAG_FALL;
    if (cloud_offline) flags |= HG_SOS_FLAG_CLOUD_OFFLINE;

    const int32_t lat_e7 = gps_valid ? static_cast<int32_t>(latitude * 1.0e7) : 0;
    const int32_t lon_e7 = gps_valid ? static_cast<int32_t>(longitude * 1.0e7) : 0;
    const float t_clamped = hg_clipf(core_temp_c, 0.0f, 60.0f);
    const uint16_t temp_x100 = static_cast<uint16_t>(t_clamped * 100.0f + 0.5f);
    const uint8_t hr_u8 = static_cast<uint8_t>(hg_clipf(heart_rate_bpm, 0.0f, 255.0f) + 0.5f);
    const uint8_t sf_u8 = static_cast<uint8_t>(hg_clipf(sfinal, 0.0f, 1.0f) * 255.0f + 0.5f);
    const uint8_t sat_u8 = gps_valid ? static_cast<uint8_t>(satellites > 255U ? 255U : satellites) : 0U;
    const uint8_t bat_u8 = static_cast<uint8_t>(battery_pct > 100U ? 100U : battery_pct);

    out_pkt[0] = HG_SOS_MAGIC;
    out_pkt[1] = static_cast<uint8_t>((HG_SOS_VERSION << 4) | (flags & 0x0FU));
    hg_write_u32_be(&out_pkt[2], timestamp_s);
    hg_write_u32_be(&out_pkt[6], static_cast<uint32_t>(lat_e7));
    hg_write_u32_be(&out_pkt[10], static_cast<uint32_t>(lon_e7));
    hg_write_u16_be(&out_pkt[14], temp_x100);
    out_pkt[16] = hr_u8;
    out_pkt[17] = sf_u8;
    out_pkt[18] = static_cast<uint8_t>(stage);
    out_pkt[19] = sat_u8;
    out_pkt[20] = bat_u8;
    hg_write_u16_be(&out_pkt[21], seq_num);
    out_pkt[23] = 0U;  // reserved byte

    const uint16_t crc = hg_crc16_ccitt_false(out_pkt, 24U);
    hg_write_u16_be(&out_pkt[24], crc);
}

class AlertEnginePort {
public:
    AlertEnginePort() = default;

    static AlertStagePort classifyCandidate(float sfinal, float core_temp_c, bool early_drift, bool fall_detected) {
        if (sfinal >= HG_THR_STAGE_3 || (fall_detected && sfinal >= HG_THR_STAGE_1)) {
            return AlertStagePort::STAGE_3_SOS;
        }
        if (sfinal >= HG_THR_STAGE_2 || core_temp_c >= HG_THR_CORE_TEMP_STAGE_2_C) {
            return AlertStagePort::STAGE_2_HIGH;
        }
        if (sfinal >= HG_THR_STAGE_1 || early_drift) {
            return AlertStagePort::STAGE_1_CAUTION;
        }
        return AlertStagePort::NORMAL;
    }

    AlertDecisionPort step(const AlertInputPort& inp) {
        AlertDecisionPort d{};
        const float p_edge = hg_clipf(inp.p_edge, 0.0f, 1.0f);
        const float dt = has_last_ts_ ? ((inp.timestamp_s > last_ts_) ? (inp.timestamp_s - last_ts_) : 0.0f) : 0.0f;
        last_ts_ = inp.timestamp_s;
        has_last_ts_ = true;

        // 1. Adaptive fusion + cloud-lost EMA fallback
        const bool has_cloud_now = inp.wifi_connected && inp.has_cloud;
        if (has_cloud_now) {
            const float p_cloud = hg_clipf(inp.p_cloud, 0.0f, 1.0f);
            has_last_cloud_ = true;
            last_cloud_ts_ = inp.timestamp_s;
            const float diff = p_cloud - p_edge;
            offset_ = hg_clipf((1.0f - HG_OFFSET_EMA_ALPHA) * offset_ + HG_OFFSET_EMA_ALPHA * diff,
                               -HG_OFFSET_LIMIT, HG_OFFSET_LIMIT);
            const float lat_ratio = hg_clipf(inp.cloud_latency_sec / HG_LATENCY_SCALE_SEC, 0.0f, 1.0f);
            d.alpha = HG_ALPHA_BASE + HG_ALPHA_LATENCY_WEIGHT * lat_ratio;
            d.sfinal = hg_clipf(d.alpha * p_edge + (1.0f - d.alpha) * p_cloud, 0.0f, 1.0f);
            d.cloud_offline = false;
        } else {
            const bool timed_out = (!has_last_cloud_) || ((inp.timestamp_s - last_cloud_ts_) >= HG_CLOUD_LOST_TIMEOUT_SEC);
            if (!inp.wifi_connected || timed_out) {
                d.cloud_offline = true;
                d.alpha = 1.0f;
                d.sfinal = hg_clipf(p_edge + offset_, 0.0f, 1.0f);
            } else {
                d.cloud_offline = false;
                d.alpha = 1.0f;
                d.sfinal = hg_clipf(p_edge + offset_, 0.0f, 1.0f);
            }
        }
        d.offset = offset_;

        // 2. Candidate stage
        const AlertStagePort candidate = classifyCandidate(d.sfinal, inp.core_temp_c, inp.early_drift, inp.fall_detected);
        d.candidate_stage = candidate;

        // 3. 6 s confirmation & 12 s hysteresis (with Stage 2 temp < 38.2 °C)
        bool entered_stage3_this_tick = false;
        const uint8_t cur_u = static_cast<uint8_t>(current_stage_);
        const uint8_t cand_u = static_cast<uint8_t>(candidate);

        if (cand_u > cur_u) {
            deesc_pending_ = false;
            deesc_elapsed_s_ = 0.0f;
            if (!has_pending_esc_ || pending_esc_stage_ != candidate) {
                has_pending_esc_ = true;
                pending_esc_stage_ = candidate;
                esc_elapsed_s_ = 0.0f;
            } else {
                esc_elapsed_s_ += dt;
            }
            if (esc_elapsed_s_ >= (HG_CONFIRMATION_SEC - 1.0e-5f)) {
                current_stage_ = pending_esc_stage_;
                has_pending_esc_ = false;
                esc_elapsed_s_ = 0.0f;
                if (current_stage_ == AlertStagePort::STAGE_3_SOS && !cancelled_for_episode_ && !sos_sent_for_episode_) {
                    entered_stage3_this_tick = true;
                    deadman_active_ = true;
                    deadman_elapsed_s_ = 0.0f;
                }
            }
        } else if (cand_u < cur_u) {
            has_pending_esc_ = false;
            esc_elapsed_s_ = 0.0f;
            if (canExitStage(current_stage_, d.sfinal, inp.core_temp_c, inp.early_drift, inp.fall_detected)) {
                if (!deesc_pending_) {
                    deesc_pending_ = true;
                    deesc_elapsed_s_ = 0.0f;
                } else {
                    deesc_elapsed_s_ += dt;
                }
                if (deesc_elapsed_s_ >= (HG_HYSTERESIS_SEC - 1.0e-5f)) {
                    // Match Python ml/alert_engine.py: drop directly to candidate after 12 s exit hysteresis.
                    current_stage_ = candidate;
                    deesc_pending_ = false;
                    deesc_elapsed_s_ = 0.0f;
                    if (current_stage_ != AlertStagePort::STAGE_3_SOS) {
                        deadman_active_ = false;
                        deadman_elapsed_s_ = 0.0f;
                        sos_sent_for_episode_ = false;
                        cancelled_for_episode_ = false;
                    }
                }
            } else {
                deesc_pending_ = false;
                deesc_elapsed_s_ = 0.0f;
            }
        } else {
            has_pending_esc_ = false;
            esc_elapsed_s_ = 0.0f;
            deesc_pending_ = false;
            deesc_elapsed_s_ = 0.0f;
        }

        // 4. 15 s dead-man countdown, cancel button, and 26-byte SOS packet
        if (current_stage_ == AlertStagePort::STAGE_3_SOS && deadman_active_) {
            if (inp.cancel_pressed) {
                deadman_active_ = false;
                deadman_elapsed_s_ = 0.0f;
                cancelled_for_episode_ = true;
            } else if (!sos_sent_for_episode_ && !cancelled_for_episode_) {
                if (!entered_stage3_this_tick) {
                    deadman_elapsed_s_ += dt;
                }
                if (deadman_elapsed_s_ >= (HG_DEADMAN_COUNTDOWN_SEC - 1.0e-5f)) {
                    sos_sent_for_episode_ = true;
                    deadman_active_ = false;
                    d.sos_triggered = true;
                    sos_seq_num_++;
                    hg_pack_sos_packet(
                        d.sos_packet,
                        static_cast<uint32_t>(inp.timestamp_s > 0.0f ? inp.timestamp_s : 0.0f),
                        inp.gps_fix,
                        inp.latitude,
                        inp.longitude,
                        inp.core_temp_c,
                        inp.heart_rate_bpm,
                        d.sfinal,
                        current_stage_,
                        inp.satellites,
                        inp.battery_pct,
                        sos_seq_num_,
                        inp.fall_detected,
                        d.cloud_offline);
                }
            }
        }

        d.stage = current_stage_;
        d.deadman_active = deadman_active_;
        d.deadman_remaining_sec = deadman_active_
                                      ? ((HG_DEADMAN_COUNTDOWN_SEC - deadman_elapsed_s_ > 0.0f)
                                             ? (HG_DEADMAN_COUNTDOWN_SEC - deadman_elapsed_s_)
                                             : 0.0f)
                                      : 0.0f;
        d.cancelled = cancelled_for_episode_;
        return d;
    }

    float offset() const { return offset_; }
    void setOffset(float off) { offset_ = hg_clipf(off, -HG_OFFSET_LIMIT, HG_OFFSET_LIMIT); }

private:
    static bool canExitStage(AlertStagePort cur, float sfinal, float core_temp_c, bool early_drift, bool fall_detected) {
        if (cur == AlertStagePort::STAGE_3_SOS) {
            const bool sf_ok = sfinal < (HG_THR_STAGE_3 - HG_HYSTERESIS_MARGIN);
            const bool fall_ok = !(fall_detected && sfinal >= HG_THR_STAGE_1);
            return sf_ok && fall_ok;
        }
        if (cur == AlertStagePort::STAGE_2_HIGH) {
            return (sfinal < (HG_THR_STAGE_2 - HG_HYSTERESIS_MARGIN)) &&
                   (core_temp_c < HG_HYSTERESIS_STAGE2_EXIT_TEMP_C);
        }
        if (cur == AlertStagePort::STAGE_1_CAUTION) {
            return (sfinal < (HG_THR_STAGE_1 - HG_HYSTERESIS_MARGIN)) && !early_drift;
        }
        return false;
    }

    float offset_ = 0.0f;
    AlertStagePort current_stage_ = AlertStagePort::NORMAL;
    bool has_last_ts_ = false;
    float last_ts_ = 0.0f;
    bool has_last_cloud_ = false;
    float last_cloud_ts_ = 0.0f;
    bool has_pending_esc_ = false;
    AlertStagePort pending_esc_stage_ = AlertStagePort::NORMAL;
    float esc_elapsed_s_ = 0.0f;
    bool deesc_pending_ = false;
    float deesc_elapsed_s_ = 0.0f;
    bool deadman_active_ = false;
    float deadman_elapsed_s_ = 0.0f;
    bool sos_sent_for_episode_ = false;
    bool cancelled_for_episode_ = false;
    uint16_t sos_seq_num_ = 0U;
};

#endif  // HEATGUARD_ALERT_ENGINE_PORT_H
