"""Unit tests for PersonalCalibrationEngine (ported from Repo A Phase 5)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.common import HeatGuardPredictor  # noqa: E402
from backend.services.calibration import (  # noqa: E402
    CalibrationConfig,
    PersonalCalibrationEngine,
    SensorSample,
)


def test_hard_safety_override_during_calibration() -> None:
    eng = PersonalCalibrationEngine("CAL_01", CalibrationConfig(sample_interval_sec=10.0))
    res = eng.ingest(SensorSample(100.0, 40.2, 43.0, 0.22, 168.0, 0.02, 0.0, "Resting"))
    assert res["state"] == "CALIBRATING"
    assert res["action"] == "SAFETY_OVERRIDE_SOS"
    assert res["elevated_risk"] == 1
    assert res["alert_band"] == "CRITICAL_SOS"


def test_20min_baseline_lock_pauses_walk_rejects_spikes_and_scores_live() -> None:
    rng = np.random.default_rng(42)
    predictor = HeatGuardPredictor()
    eng = PersonalCalibrationEngine("CAL_02", CalibrationConfig(sample_interval_sec=10.0), predictor=predictor)

    true_rest_hr = 62.0
    lock_event = None
    paused_walk = 0
    paused_spike = 0
    probs: list[float] = []

    for step in range(210):
        t = step * 10.0
        if t < 180:
            s = SensorSample(t, 36.85, 25.5, 0.0, 76.0 + float(rng.normal(0, 1.5)), 0.03, 0.0, "Resting")
        elif 600 <= t < 780:
            s = SensorSample(t, 36.9, 26.0, 0.01, 98.0 + float(rng.normal(0, 2.0)), 0.22, 4.0, "Walking")
        elif 960 <= t < 990:
            s = SensorSample(t, 36.7, 25.5, 0.0, 142.0, 0.03, 0.0, "Resting")
        elif eng.profile.state == "CALIBRATING":
            s = SensorSample(t, 36.7 + float(rng.normal(0, 0.04)), 25.0, 0.0, true_rest_hr + float(rng.normal(0, 1.8)), 0.02, 0.0, "Resting")
        else:
            frac = min(1.0, (step - 160) / 50.0)
            s = SensorSample(t, 36.8 + 4.0 * frac, 28.0 + 16.0 * frac, 0.01 + 0.19 * frac, 75.0 + 92.0 * frac, 0.03, 0.0, "Outdoor_Work")

        res = eng.ingest(s)
        if res["action"] == "PAUSED_BAD_SAMPLE":
            if s.activity_state == "Walking":
                paused_walk += 1
            elif s.heart_rate_bpm >= 130:
                paused_spike += 1
        elif res["action"] == "BASELINE_LOCKED":
            lock_event = res
        elif res["action"] == "PREDICTED":
            probs.append(float(res["probability"]))

    assert lock_event is not None
    assert paused_walk == 18
    assert paused_spike == 3
    assert eng.profile.hr_baseline_bpm is not None
    assert abs(eng.profile.hr_baseline_bpm - true_rest_hr) <= 1.0
    assert min(probs) < 0.1 and max(probs) > 0.9


def test_gated_daily_ema_blocks_heat_and_accepts_cool_rest() -> None:
    rng = np.random.default_rng(7)
    eng = PersonalCalibrationEngine("CAL_03", CalibrationConfig(sample_interval_sec=10.0))
    for i in range(145):
        eng.ingest(SensorSample(i * 10.0, 36.7, 25.0, 0.0, 62.0, 0.02, 0.0, "Resting"))
    assert eng.profile.state == "ACTIVE_MONITORING"
    before = eng.profile.hr_baseline_bpm
    assert before is not None

    hot_window = [
        SensorSample(5000 + i * 10, 38.3, 42.0, 0.02, 108.0 + float(rng.normal(0, 1.0)), 0.03, 0.0, "Resting")
        for i in range(90)
    ]
    res_hot = eng.try_daily_ema_update(hot_window, current_ts_sec=6000.0)
    assert res_hot["updated"] is False
    assert eng.profile.hr_baseline_bpm == before

    cool_window = [
        SensorSample(9000 + i * 10, 36.6, 25.0, 0.0, 58.0 + float(rng.normal(0, 1.0)), 0.02, 0.0, "Resting")
        for i in range(90)
    ]
    res_cool = eng.try_daily_ema_update(cool_window, current_ts_sec=10000.0)
    assert res_cool["updated"] is True
    assert res_cool["new_baseline_bpm"] < before
