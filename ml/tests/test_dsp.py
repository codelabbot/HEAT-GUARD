"""Unit tests for HeatGuard AI DSP, 60 s baselining, and fall detector.

IMPORTANT (Rule 1, Rule 2, Rule 3):
Every signal in this file is **SYNTHETIC** — the real dataset contains NO PPG,
accelerometer, GSR, or humidity data. These tests verify **code behavior**
(filter attenuation, adaptive cancellation math, timer/rejection logic, and
state-machine transitions). They are **NOT** accuracy or clinical performance
results. All covered features are marked `SIMULATED` in `docs/traceability.md`.
"""

from __future__ import annotations

import math

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.alert_engine import AlertEngine, AlertInput, AlertStage
from ml.dsp import (
    BandpassConfig,
    BandpassFilter,
    BaselineCalibrator,
    BaselineConfig,
    FallDetector,
    FallDetectorConfig,
    FallState,
    NLMSConfig,
    NLMSFilter,
    PpgHeartRateEstimator,
    PpgHrConfig,
    accel_dynamic_g,
    accel_magnitude_g,
    filter_ppg_with_accel,
)


def _tone_rms(signal: np.ndarray, fs: float, target_hz: float) -> float:
    """Measure RMS amplitude near `target_hz` via single-bin DFT projection."""
    n = signal.shape[0]
    t = np.arange(n, dtype=np.float64) / fs
    proj = np.sum(signal * np.exp(-2j * np.pi * target_hz * t)) * (2.0 / n)
    return float(abs(proj) / math.sqrt(2.0))


def test_synthetic_bandpass_rejects_dc_wander_and_hf_noise() -> None:
    """SYNTHETIC signal test: preserve 1.5 Hz PPG, attenuate DC, 0.1 Hz, 12 Hz."""
    fs = 50.0
    duration_s = 20.0
    t = np.arange(int(fs * duration_s), dtype=np.float64) / fs

    # SYNTHETIC PPG + DC offset + slow baseline drift + high-frequency noise
    dc = 100.0
    wander = 5.0 * np.sin(2.0 * np.pi * 0.1 * t)
    pulse = 1.0 * np.sin(2.0 * np.pi * 1.5 * t)  # 90 BPM
    hf = 2.0 * np.sin(2.0 * np.pi * 12.0 * t)
    raw = dc + wander + pulse + hf

    cfg = BandpassConfig(sample_rate_hz=fs, low_cut_hz=0.5, high_cut_hz=4.0, order=4)
    bp = BandpassFilter(cfg)
    out = bp.process(raw)

    # Discard initial settling transient (first 5 s)
    steady = out[int(5 * fs) :]
    assert np.all(np.isfinite(out))
    assert abs(float(np.mean(steady))) < 0.05  # DC removed
    assert _tone_rms(steady, fs, 0.1) < 0.05  # low-freq drift attenuated
    assert _tone_rms(steady, fs, 12.0) < 0.02  # high-freq noise attenuated
    inband_rms = _tone_rms(steady, fs, 1.5)
    assert 0.65 < inband_rms < 0.76  # ~1/sqrt(2) = 0.707 preserved

    # Verify streaming step-by-step matches batch process() identically
    bp_stream = BandpassFilter(cfg)
    streamed = np.array([bp_stream.step(float(v)) for v in raw[:200]])
    np.testing.assert_allclose(streamed, out[:200], atol=1e-12)


def test_synthetic_bandpass_validation() -> None:
    """Reject invalid cutoff/order/sample-rate settings and non-finite inputs."""
    for bad_cfg in (
        BandpassConfig(sample_rate_hz=0.0, low_cut_hz=0.5, high_cut_hz=4.0),
        BandpassConfig(sample_rate_hz=50.0, low_cut_hz=4.0, high_cut_hz=0.5),
        BandpassConfig(sample_rate_hz=50.0, low_cut_hz=0.5, high_cut_hz=25.0),
        BandpassConfig(sample_rate_hz=50.0, low_cut_hz=0.5, high_cut_hz=4.0, order=0),
    ):
        try:
            BandpassFilter(bad_cfg)
            raise AssertionError(f"Expected ValueError for {bad_cfg}")
        except ValueError:
            pass

    bp = BandpassFilter()
    try:
        bp.step(float("nan"))
        raise AssertionError("Expected ValueError on NaN sample")
    except ValueError:
        pass


def test_synthetic_nlms_cancels_correlated_motion_artifact() -> None:
    """SYNTHETIC signal test: NLMS suppresses 2.8 Hz motion while keeping 1.3 Hz pulse."""
    rng = np.random.default_rng(42)
    fs = 50.0
    n = int(fs * 25.0)
    t = np.arange(n, dtype=np.float64) / fs

    # SYNTHETIC clean pulse (78 BPM = 1.3 Hz)
    clean_pulse = 0.8 * np.sin(2.0 * np.pi * 1.3 * t)
    # SYNTHETIC accelerometer motion reference (2.8 Hz + slight jitter)
    motion_ref = 1.0 * np.sin(2.0 * np.pi * 2.8 * t) + 0.1 * rng.normal(size=n)
    # Correlated motion artifact mixed into PPG via a 3-sample delayed FIR path
    artifact = (
        1.8 * motion_ref
        + 0.9 * np.roll(motion_ref, 2)
        - 0.5 * np.roll(motion_ref, 4)
    )
    artifact[:4] = 0.0
    primary = clean_pulse + artifact

    nlms = NLMSFilter(NLMSConfig(num_taps=16, step_size=0.25, eps=1e-6))
    cleaned, est = nlms.process(primary, motion_ref)

    # Evaluate after convergence (last 10 s)
    sl = slice(int(15 * fs), n)
    raw_artifact_rms = _tone_rms(primary[sl], fs, 2.8)
    cleaned_artifact_rms = _tone_rms(cleaned[sl], fs, 2.8)
    cleaned_pulse_rms = _tone_rms(cleaned[sl], fs, 1.3)
    raw_pulse_rms = _tone_rms(primary[sl], fs, 1.3)

    assert np.all(np.isfinite(cleaned))
    assert np.all(np.isfinite(est))
    # Strong artifact suppression (> 15 dB / < 18% remaining)
    assert cleaned_artifact_rms < 0.15 * raw_artifact_rms
    # Underlying pulse component preserved
    assert cleaned_pulse_rms > 0.75 * raw_pulse_rms


def test_synthetic_nlms_chain_and_zero_ref_stability() -> None:
    """SYNTHETIC end-to-end chain (3-axis accel) and zero-reference safety."""
    fs = 50.0
    t = np.arange(int(fs * 20.0), dtype=np.float64) / fs
    motion = 0.6 * np.sin(2.0 * np.pi * 2.6 * t)
    ppg_raw = 50.0 + 0.7 * np.sin(2.0 * np.pi * 1.2 * t) + 2.2 * motion
    accel_xyz = np.column_stack([np.zeros_like(t), np.zeros_like(t), 1.0 + motion])

    ppg_bp, ppg_clean, _ = filter_ppg_with_accel(
        ppg_raw,
        accel_xyz,
        bp_config=BandpassConfig(sample_rate_hz=fs, low_cut_hz=0.5, high_cut_hz=4.0, order=4),
        nlms_config=NLMSConfig(num_taps=16, step_size=0.2),
    )
    sl = slice(int(12 * fs), None)
    assert _tone_rms(ppg_clean[sl], fs, 2.6) < 0.25 * _tone_rms(ppg_bp[sl], fs, 2.6)
    assert _tone_rms(ppg_clean[sl], fs, 1.2) > 0.35

    # Zero-reference input must not divide by zero or explode
    nlms_zero = NLMSFilter(NLMSConfig(num_taps=8, step_size=0.5, eps=1e-6))
    for _ in range(50):
        res = nlms_zero.step(1.23, 0.0)
        assert math.isfinite(res.cleaned) and res.norm_sq == 0.0
    nlms_zero.reset()
    assert float(np.sum(np.abs(nlms_zero.weights))) == 0.0


def test_synthetic_60s_baselining_rejects_motion_and_glitches() -> None:
    """SYNTHETIC 60 s HR stream: ready only at 60 s; rejects motion/invalid spikes."""
    rng = np.random.default_rng(7)
    cal = BaselineCalibrator(
        BaselineConfig(
            duration_sec=60.0,
            min_valid_samples=20,
            max_motion_g=0.25,
            hr_valid_min_bpm=35.0,
            hr_valid_max_bpm=220.0,
            trim_fraction=0.10,
        )
    )

    # First 59 s at 1 Hz: resting HR ~70 bpm, with injected motion spikes and dropouts
    for sec in range(59):
        if sec in (10, 20, 30):
            # High-motion spike must be rejected
            stats = cal.update(155.0, dt_sec=1.0, accel_dyn_g=0.8, skin_temp_c=33.0)
        elif sec == 40:
            # Sensor dropout / invalid flag
            stats = cal.update(float("nan"), dt_sec=1.0, valid=False)
        elif sec == 50:
            # Out-of-range reading
            stats = cal.update(260.0, dt_sec=1.0, accel_dyn_g=0.05)
        else:
            hr = 70.0 + float(rng.normal(0.0, 0.8))
            stats = cal.update(
                hr,
                dt_sec=1.0,
                accel_dyn_g=0.05,
                skin_temp_c=33.2,
                gsr_us=2.5,
                humidity_pct=55.0,
            )
        assert not stats.is_ready
        assert stats.hr_baseline_bpm is None

    try:
        cal.compute_hr_delta(90.0)
        raise AssertionError("Expected RuntimeError before 60 s calibration completes")
    except RuntimeError:
        pass

    # 60th second finishes calibration
    done = cal.update(70.0, dt_sec=1.0, accel_dyn_g=0.05, skin_temp_c=33.2, gsr_us=2.5, humidity_pct=55.0)
    assert done.is_ready
    assert done.accepted_samples == 55
    assert done.rejected_samples == 5
    assert done.hr_baseline_bpm is not None and 69.0 <= done.hr_baseline_bpm <= 71.0
    assert done.skin_temp_baseline_c is not None and abs(done.skin_temp_baseline_c - 33.2) < 0.05
    assert done.gsr_baseline_us is not None and abs(done.gsr_baseline_us - 2.5) < 1e-6
    assert done.humidity_baseline_pct is not None and abs(done.humidity_baseline_pct - 55.0) < 1e-6

    delta = cal.compute_hr_delta(100.0)
    assert abs(delta - (100.0 - done.hr_baseline_bpm)) < 1e-9

    # Baseline freezes after completion until reset()
    frozen = cal.update(180.0, dt_sec=10.0, accel_dyn_g=0.0)
    assert frozen.hr_baseline_bpm == done.hr_baseline_bpm

    cal.reset()
    assert not cal.snapshot().is_ready
    assert cal.snapshot().accepted_samples == 0


def test_synthetic_fall_detector_positive_and_negative_controls() -> None:
    """SYNTHETIC 3-axis accelerometer sequences for §5.7-style 3-phase fall detector."""
    dt = 0.02  # 50 Hz
    cfg = FallDetectorConfig(
        free_fall_g=0.6,
        free_fall_min_samples=2,
        impact_g=2.5,
        impact_window_sec=1.0,
        immobility_sec=2.0,
        immobility_dev_g=0.25,
    )

    # 1) Positive synthetic fall: upright rest -> free-fall -> impact -> lying still (tilted 90°)
    fall_seq = (
        [(0.0, 0.0, 1.0)] * 25  # 0.5 s rest
        + [(0.1, 0.1, 0.1)] * 10  # 0.2 s free-fall (~0.17 g)
        + [(0.0, 2.8, 2.2)] * 3  # impact (~3.56 g)
        + [(1.0, 0.0, 0.0)] * 105  # 2.1 s immobile, tilted 90 deg
    )
    det = FallDetector(cfg)
    results = det.process_sequence(fall_seq, dt)
    states_seen = {r.state for r in results}
    assert FallState.FREE_FALL in states_seen
    assert FallState.IMPACT_WAIT_IMMOBILITY in states_seen
    assert results[-1].state == FallState.FALL_CONFIRMED
    assert results[-1].fall_detected is True
    assert results[-1].tilt_change_deg is not None and results[-1].tilt_change_deg > 80.0

    # Integration smoke check: latched fall + SFinal >= 0.40 escalates AlertEngine candidate
    engine = AlertEngine()
    out = engine.step(
        AlertInput(
            timestamp_s=1.0,
            p_edge=0.50,
            p_cloud=0.50,
            cloud_latency_sec=0.0,
            core_temp_c=37.4,
            heart_rate_bpm=95.0,
            fall_detected=results[-1].fall_detected,
        )
    )
    assert out.candidate_stage == AlertStage.STAGE_3_SOS

    # Verify reset() clears latch
    det.reset()
    assert det.state == FallState.IDLE
    assert not det.update(0.0, 0.0, 1.0, dt).fall_detected

    # 2) Negative control: brisk walking/running oscillation (no free-fall)
    det_walk = FallDetector(cfg)
    walk_seq = [(0.0, 0.2, 1.0 + 0.8 * math.sin(2 * math.pi * 2.5 * i * dt)) for i in range(250)]
    assert not any(r.fall_detected for r in det_walk.process_sequence(walk_seq, dt))

    # 3) Negative control: free-fall without impact (times out after 1.0 s)
    det_nofall = FallDetector(cfg)
    nofall_seq = [(0.0, 0.0, 1.0)] * 10 + [(0.1, 0.0, 0.1)] * 5 + [(0.0, 0.0, 1.0)] * 80
    assert not any(r.fall_detected for r in det_nofall.process_sequence(nofall_seq, dt))

    # 4) Negative control: impact bump without preceding free-fall
    det_bump = FallDetector(cfg)
    bump_seq = [(0.0, 0.0, 1.0)] * 10 + [(0.0, 0.0, 3.5)] * 3 + [(0.0, 0.0, 1.0)] * 120
    assert not any(r.fall_detected for r in det_bump.process_sequence(bump_seq, dt))

    # 5) Negative control: free-fall + impact followed by immediate recovery movement
    det_recover = FallDetector(cfg)
    recover_seq = (
        [(0.0, 0.0, 1.0)] * 10
        + [(0.1, 0.0, 0.1)] * 8
        + [(0.0, 3.0, 1.0)] * 3
        + [(0.0, 0.0, 1.0)] * 20  # brief stillness (< 2 s)
        + [(0.0, 0.6, 1.4)] * 15  # gets back up and moves (> 0.25 g dynamic)
        + [(0.0, 0.0, 1.0)] * 120
    )
    assert not any(r.fall_detected for r in det_recover.process_sequence(recover_seq, dt))


def test_synthetic_fall_detector_tilt_requirement_and_helpers() -> None:
    """When `require_tilt_change=True`, upright stillness after impact must not trigger."""
    dt = 0.02
    assert abs(accel_magnitude_g(0.0, 3.0, 4.0) - 5.0) < 1e-12
    assert abs(accel_dynamic_g(0.0, 0.0, 1.2) - 0.2) < 1e-12

    det = FallDetector(FallDetectorConfig(require_tilt_change=True, min_tilt_change_deg=45.0))
    # Same vertical orientation before and after -> tilt ~0 deg -> rejected
    upright_seq = (
        [(0.0, 0.0, 1.0)] * 15
        + [(0.0, 0.0, 0.2)] * 8
        + [(0.0, 0.0, 3.2)] * 3
        + [(0.0, 0.0, 1.0)] * 120
    )
    assert not any(r.fall_detected for r in det.process_sequence(upright_seq, dt))


def test_synthetic_ppg_hr_estimator_rates_and_timeout() -> None:
    """SYNTHETIC PPG test: adaptive peak detector recovers 60/90/140 BPM and clears on timeout."""
    fs = 100.0
    dt = 1.0 / fs
    for target_bpm in (60.0, 90.0, 140.0):
        est = PpgHeartRateEstimator(PpgHrConfig(sample_rate_hz=fs, min_peak_amp=5.0))
        freq_hz = target_bpm / 60.0
        n = int(fs * 12.0)
        hr_out = 0.0
        valid_out = False
        for i in range(n):
            # SYNTHETIC filtered PPG wave
            sample = 100.0 * math.sin(2.0 * math.pi * freq_hz * i * dt)
            hr_out, valid_out = est.step(sample, dt)
        assert valid_out is True, f"HR did not lock for {target_bpm} BPM"
        assert abs(hr_out - target_bpm) <= 3.0, f"Expected ~{target_bpm}, got {hr_out:.2f}"

    # Verify finger-off timeout (> 3.0 s flat signal) clears valid flag
    est_off = PpgHeartRateEstimator(PpgHrConfig(sample_rate_hz=fs, min_peak_amp=5.0, timeout_sec=3.0))
    for i in range(int(fs * 8.0)):
        est_off.step(100.0 * math.sin(2.0 * math.pi * 1.5 * i * dt), dt)
    assert est_off.hr_valid is True
    for _ in range(int(fs * 4.0)):
        hr_after, valid_after = est_off.step(0.0, dt)
    assert valid_after is False and hr_after == 0.0

