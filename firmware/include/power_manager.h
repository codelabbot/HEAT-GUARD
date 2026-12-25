#ifndef HEATGUARD_POWER_MANAGER_H
#define HEATGUARD_POWER_MANAGER_H

#include <stdint.h>

#include "config.h"

#ifdef ARDUINO
#include <esp_sleep.h>
#include <driver/gpio.h>
#endif

// ============================================================================
// HeatGuard AI — Duty-Cycled Sensing & Deep-Sleep Power Manager (Zero Heap)
//
// PROVISIONAL NOTE (Rule 2):
//   Duty-cycle periods, idle deep-sleep threshold, and battery estimates are
//   PROVISIONAL engineering defaults pending `docs/patent_application.pdf`
//   and real current measurements (e.g., Nordic PPK2 / bench multimeter).
// ============================================================================

enum class PowerMode : uint8_t {
    DUTY_NORMAL = 0,   // Cool rest, Stage 0 -> lower sensing rate (HG_DUTY_NORMAL_PERIOD_MS)
    FULL_ACTIVE = 1,   // Stage >= 1, warm ambient, rising risk, or fall -> 100 Hz
    DEEP_SLEEP  = 2    // Sustained safe cool rest -> timer + button deep sleep
};

class PowerManager {
public:
    PowerManager() = default;

    // Update power mode non-blockingly and return recommended sensing loop period (ms).
    uint32_t update(
        uint32_t dt_ms,
        uint8_t alert_stage,
        float ambient_temp_c,
        float sfinal,
        bool fall_detected,
        bool baseline_ready) {
        const bool need_full = (alert_stage >= 1U) || fall_detected || (sfinal >= 0.25f) ||
                               (ambient_temp_c >= HG_DUTY_WAKE_AMBIENT_C) || !baseline_ready;
        if (need_full) {
            cool_idle_ms_ = 0U;
            mode_ = PowerMode::FULL_ACTIVE;
            return HG_DUTY_ACTIVE_PERIOD_MS;
        }

        cool_idle_ms_ += dt_ms;
        if (cool_idle_ms_ >= (HG_DEEP_SLEEP_IDLE_SEC * 1000U)) {
            mode_ = PowerMode::DEEP_SLEEP;
            return HG_DUTY_NORMAL_PERIOD_MS;
        }

        mode_ = PowerMode::DUTY_NORMAL;
        return HG_DUTY_NORMAL_PERIOD_MS;
    }

    PowerMode mode() const { return mode_; }
    uint32_t coolIdleMs() const { return cool_idle_ms_; }
    void resetIdle() { cool_idle_ms_ = 0U; mode_ = PowerMode::FULL_ACTIVE; }

    // Safe ESP32-S3 deep sleep entry (ONLY invoked in sustained Stage 0 cool rest).
    // Wake sources: periodic timer + active-LOW cancel/wake button.
    // NOT hardware-tested in this workspace.
    bool enterDeepSleepIfAllowed(uint8_t alert_stage, bool fall_detected) {
        if (alert_stage >= 1U || fall_detected || mode_ != PowerMode::DEEP_SLEEP) {
            return false;
        }
#ifdef ARDUINO
        esp_sleep_enable_timer_wakeup(static_cast<uint64_t>(HG_DEEP_SLEEP_WAKE_SEC) * 1000000ULL);
        esp_sleep_enable_ext0_wakeup(static_cast<gpio_num_t>(PIN_CANCEL_BUTTON), 0);
        esp_deep_sleep_start();
#endif
        return true;
    }

private:
    PowerMode mode_ = PowerMode::FULL_ACTIVE;
    uint32_t cool_idle_ms_ = 0U;
};

#endif  // HEATGUARD_POWER_MANAGER_H
