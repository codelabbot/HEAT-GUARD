#ifndef HEATGUARD_DSP_PORT_H
#define HEATGUARD_DSP_PORT_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "config.h"

// ============================================================================
// Header-only C++17 port of src/heatguard/dsp.py — zero heap allocation.
// Runs inside ESP32-S3 Core 1 at 100 Hz with no blocking delays.
//
// PROVISIONAL NOTE (Rule 1 & Rule 2):
//   Exact §5.3 & §5.7 parameters are pending `docs/patient_application_base_.pdf`.
//   Butterworth SOS coefficients below were computed via scipy.signal.butter(
//   4, [0.5/50.0, 4.0/50.0], btype="bandpass", output="sos") at fs = 100 Hz.
// ============================================================================

struct BiquadSos {
    float b0, b1, b2, a0, a1, a2;
};

static constexpr int HG_BP_SECTIONS = 4;
static constexpr BiquadSos HG_BP_100HZ_SOS[HG_BP_SECTIONS] = {
    {0.0001113811f, 0.0002227622f, 0.0001113811f, 1.0000000000f, -1.6766954582f, 0.7108019089f},
    {1.0000000000f, 2.0000000000f, 1.0000000000f, 1.0000000000f, -1.8067590609f, 0.8625897096f},
    {1.0000000000f, -2.0000000000f, 1.0000000000f, 1.0000000000f, -1.9333931512f, 0.9349063028f},
    {1.0000000000f, -2.0000000000f, 1.0000000000f, 1.0000000000f, -1.9796314851f, 0.9806565775f},
};

class BandpassFilterPort {
public:
    BandpassFilterPort() { reset(); }

    void reset() {
        for (int i = 0; i < HG_BP_SECTIONS; ++i) {
            z_[i][0] = 0.0f;
            z_[i][1] = 0.0f;
        }
    }

    float step(float sample) {
        if (!isfinite(sample)) {
            return 0.0f;
        }
        float x = sample;
        for (int i = 0; i < HG_BP_SECTIONS; ++i) {
            const BiquadSos& s = HG_BP_100HZ_SOS[i];
            const float y = s.b0 * x + z_[i][0];
            z_[i][0] = s.b1 * x - s.a1 * y + z_[i][1];
            z_[i][1] = s.b2 * x - s.a2 * y;
            x = y;
        }
        return x;
    }

private:
    float z_[HG_BP_SECTIONS][2];
};

class NLMSFilterPort {
public:
    NLMSFilterPort(float mu = HG_NLMS_STEP_SIZE,
                   float eps = HG_NLMS_EPS,
                   float clip = HG_NLMS_WEIGHT_CLIP)
        : mu_(mu), eps_(eps), clip_(clip) {
        reset();
    }

    void reset() {
        memset(weights_, 0, sizeof(weights_));
        memset(buf_, 0, sizeof(buf_));
    }

    float step(float primary, float reference) {
        if (!isfinite(primary) || !isfinite(reference)) {
            return 0.0f;
        }
        for (int i = HG_NLMS_TAPS - 1; i > 0; --i) {
            buf_[i] = buf_[i - 1];
        }
        buf_[0] = reference;

        float y = 0.0f;
        float norm_sq = 0.0f;
        for (int i = 0; i < HG_NLMS_TAPS; ++i) {
            y += weights_[i] * buf_[i];
            norm_sq += buf_[i] * buf_[i];
        }
        const float e = primary - y;
        const float gain = (mu_ * e) / (eps_ + norm_sq);
        for (int i = 0; i < HG_NLMS_TAPS; ++i) {
            float w = weights_[i] + gain * buf_[i];
            if (w > clip_) w = clip_;
            if (w < -clip_) w = -clip_;
            weights_[i] = w;
        }
        return e;
    }

private:
    float mu_;
    float eps_;
    float clip_;
    float weights_[HG_NLMS_TAPS];
    float buf_[HG_NLMS_TAPS];
};

class BaselineCalibratorPort {
public:
    BaselineCalibratorPort() { reset(); }

    void reset() {
        elapsed_sec_ = 0.0f;
        accepted_ = 0U;
        rejected_ = 0U;
        hr_sum_ = 0.0f;
        ready_ = false;
        hr_baseline_ = 70.0f;
    }

    // Lightweight running baseline (avoids heap sorting arrays on MCU;
    // Python BaselineCalibrator uses 10% trimmed mean).
    void update(float hr_bpm, float dt_sec, float accel_dyn_g, bool valid) {
        if (ready_ || dt_sec < 0.0f) {
            return;
        }
        elapsed_sec_ += dt_sec;
        const bool ok = valid && isfinite(hr_bpm) && isfinite(accel_dyn_g) &&
                        hr_bpm >= 35.0f && hr_bpm <= 220.0f &&
                        accel_dyn_g <= HG_BASELINE_MAX_MOTION_G;
        if (ok) {
            accepted_++;
            hr_sum_ += hr_bpm;
        } else {
            rejected_++;
        }
        if (elapsed_sec_ >= HG_BASELINE_DURATION_SEC && accepted_ >= HG_BASELINE_MIN_SAMPLES) {
            hr_baseline_ = hr_sum_ / static_cast<float>(accepted_);
            ready_ = true;
        }
    }

    bool isReady() const { return ready_; }
    float baselineHrBpm() const { return hr_baseline_; }
    float computeHrDelta(float hr_bpm) const { return hr_bpm - hr_baseline_; }

private:
    float elapsed_sec_ = 0.0f;
    uint32_t accepted_ = 0U;
    uint32_t rejected_ = 0U;
    float hr_sum_ = 0.0f;
    bool ready_ = false;
    float hr_baseline_ = 70.0f;
};

enum class FallStatePort : uint8_t {
    IDLE = 0,
    FREE_FALL = 1,
    IMPACT_WAIT_IMMOBILITY = 2,
    FALL_CONFIRMED = 3
};

class FallDetectorPort {
public:
    FallDetectorPort() { reset(); }

    void reset() {
        state_ = FallStatePort::IDLE;
        ff_count_ = 0U;
        wait_timer_s_ = 0.0f;
        post_impact_s_ = 0.0f;
        immob_timer_s_ = 0.0f;
    }

    bool update(float ax_g, float ay_g, float az_g, float dt_sec) {
        if (!isfinite(ax_g) || !isfinite(ay_g) || !isfinite(az_g) || dt_sec < 0.0f) {
            return (state_ == FallStatePort::FALL_CONFIRMED);
        }
        const float mag = sqrtf(ax_g * ax_g + ay_g * ay_g + az_g * az_g);
        const float dyn = fabsf(mag - 1.0f);

        switch (state_) {
            case FallStatePort::FALL_CONFIRMED:
                return true;

            case FallStatePort::IDLE:
                if (mag < HG_FALL_FREE_FALL_G) {
                    ff_count_++;
                    if (ff_count_ >= HG_FALL_MIN_FF_SAMPLES) {
                        state_ = FallStatePort::FREE_FALL;
                        wait_timer_s_ = 0.0f;
                    }
                } else {
                    ff_count_ = 0U;
                }
                break;

            case FallStatePort::FREE_FALL:
                wait_timer_s_ += dt_sec;
                if (mag >= HG_FALL_IMPACT_G) {
                    state_ = FallStatePort::IMPACT_WAIT_IMMOBILITY;
                    post_impact_s_ = 0.0f;
                    immob_timer_s_ = 0.0f;
                } else if (wait_timer_s_ > HG_FALL_IMPACT_WINDOW_SEC) {
                    reset();
                }
                break;

            case FallStatePort::IMPACT_WAIT_IMMOBILITY:
                post_impact_s_ += dt_sec;
                if (dyn <= HG_FALL_IMMOBILITY_DEV_G) {
                    immob_timer_s_ += dt_sec;
                    if (immob_timer_s_ >= HG_FALL_IMMOBILITY_SEC) {
                        state_ = FallStatePort::FALL_CONFIRMED;
                    }
                } else if (post_impact_s_ <= HG_FALL_IMPACT_SETTLE_SEC) {
                    immob_timer_s_ = 0.0f;
                } else {
                    reset();
                }
                break;
        }
        return (state_ == FallStatePort::FALL_CONFIRMED);
    }

    FallStatePort state() const { return state_; }

private:
    FallStatePort state_ = FallStatePort::IDLE;
    uint32_t ff_count_ = 0U;
    float wait_timer_s_ = 0.0f;
    float post_impact_s_ = 0.0f;
    float immob_timer_s_ = 0.0f;
};

// Fixed-size 1 Hz ring buffer computing body_temp rise rate (°C/min) over 60 s
class TempRateEstimator {
public:
    TempRateEstimator() { reset(); }

    void reset() {
        idx_ = 0U;
        count_ = 0U;
        memset(buf_, 0, sizeof(buf_));
    }

    void pushOneHz(float body_temp_c) {
        if (!isfinite(body_temp_c)) return;
        buf_[idx_] = body_temp_c;
        idx_ = (idx_ + 1U) % HG_TEMP_RATE_WINDOW_SEC;
        if (count_ < HG_TEMP_RATE_WINDOW_SEC) {
            count_++;
        }
    }

    float rateCPerMin() const {
        if (count_ < 2U) return 0.0f;
        const uint32_t newest_idx = (idx_ + HG_TEMP_RATE_WINDOW_SEC - 1U) % HG_TEMP_RATE_WINDOW_SEC;
        const uint32_t oldest_idx = (count_ == HG_TEMP_RATE_WINDOW_SEC) ? idx_ : 0U;
        const float dt_min = static_cast<float>(count_ - 1U) / 60.0f;
        return (buf_[newest_idx] - buf_[oldest_idx]) / dt_min;
    }

private:
    float buf_[HG_TEMP_RATE_WINDOW_SEC];
    uint32_t idx_ = 0U;
    uint32_t count_ = 0U;
};

// Zero-heap adaptive-threshold PPG beat detector (mirrors src/heatguard/dsp.py).
// Turns band-passed/NLMS-cleaned MAX30101 IR samples into live heart_rate_bpm on Core 1.
class PpgHeartRateEstimatorPort {
public:
    PpgHeartRateEstimatorPort() { reset(); }

    void reset() {
        env_ = 0.0f;
        was_above_ = false;
        time_s_ = 0.0f;
        has_last_beat_ = false;
        last_beat_s_ = 0.0f;
        rr_count_ = 0U;
        rr_idx_ = 0U;
        hr_bpm_ = 0.0f;
        hr_valid_ = false;
        beat_count_ = 0U;
        memset(rr_buf_, 0, sizeof(rr_buf_));
    }

    bool step(float filtered_ppg, float dt_sec, float& out_hr_bpm) {
        if (!isfinite(filtered_ppg) || dt_sec < 0.0f) {
            out_hr_bpm = hr_bpm_;
            return hr_valid_;
        }
        const float min_rr_s = 60.0f / HG_PPG_HR_MAX_BPM;
        const float max_rr_s = 60.0f / HG_PPG_HR_MIN_BPM;

        time_s_ += dt_sec;
        const float pos = (filtered_ppg > 0.0f) ? filtered_ppg : 0.0f;
        env_ = (pos > env_ * HG_PPG_ENV_DECAY) ? pos : (env_ * HG_PPG_ENV_DECAY);
        const float ratio_thr = HG_PPG_THRESH_RATIO * env_;
        const float thresh = (ratio_thr > HG_PPG_MIN_PEAK_AMP) ? ratio_thr : HG_PPG_MIN_PEAK_AMP;

        const bool above = (filtered_ppg >= thresh);
        if (above && !was_above_) {
            if (!has_last_beat_) {
                has_last_beat_ = true;
                last_beat_s_ = time_s_;
            } else {
                const float rr = time_s_ - last_beat_s_;
                if (rr >= min_rr_s) {
                    last_beat_s_ = time_s_;
                    if (rr <= max_rr_s) {
                        rr_buf_[rr_idx_] = rr;
                        rr_idx_ = (rr_idx_ + 1U) % static_cast<uint32_t>(HG_PPG_RR_WINDOW);
                        if (rr_count_ < static_cast<uint32_t>(HG_PPG_RR_WINDOW)) {
                            rr_count_++;
                        }
                        float sum_rr = 0.0f;
                        for (uint32_t i = 0U; i < rr_count_; ++i) {
                            sum_rr += rr_buf_[i];
                        }
                        const float mean_rr = sum_rr / static_cast<float>(rr_count_);
                        hr_bpm_ = 60.0f / mean_rr;
                        hr_valid_ = (rr_count_ >= 2U);
                        beat_count_++;
                    }
                }
            }
        }

        if (has_last_beat_ && (time_s_ - last_beat_s_) > HG_PPG_TIMEOUT_SEC) {
            hr_valid_ = false;
            hr_bpm_ = 0.0f;
            rr_count_ = 0U;
            rr_idx_ = 0U;
            has_last_beat_ = false;
        }

        was_above_ = above;
        out_hr_bpm = hr_bpm_;
        return hr_valid_;
    }

    float hrBpm() const { return hr_bpm_; }
    bool hrValid() const { return hr_valid_; }
    uint32_t beatCount() const { return beat_count_; }

private:
    float env_ = 0.0f;
    bool was_above_ = false;
    float time_s_ = 0.0f;
    bool has_last_beat_ = false;
    float last_beat_s_ = 0.0f;
    float rr_buf_[HG_PPG_RR_WINDOW];
    uint32_t rr_count_ = 0U;
    uint32_t rr_idx_ = 0U;
    float hr_bpm_ = 0.0f;
    bool hr_valid_ = false;
    uint32_t beat_count_ = 0U;
};

#endif  // HEATGUARD_DSP_PORT_H
