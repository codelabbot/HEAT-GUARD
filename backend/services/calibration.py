"""Personal 20-minute resting calibration & thermal-gated daily EMA updater.

Ported from Repo A's `phases/phase_05_personal_calibration/calibration_engine.py`,
decoupled from LightGBM and wired to the canonical 5-feature cloud predictor.

PROVISIONAL NOTE (Rule 2):
`docs/patent_application.pdf` is not present in this workspace. All resting
calibration windows, quality gates, safety override thresholds, and EMA
constants are PROVISIONAL engineering defaults loaded from `configs/default.yaml`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from backend.common import HeatGuardPredictor, classify_alert_band

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


@dataclass
class SensorSample:
    timestamp_sec: float
    body_temp_c: float
    ambient_temp_c: float
    temp_rise_rate_c_per_min: float
    heart_rate_bpm: float
    imu_std_g: float = 0.02
    gps_speed_kmh: float = 0.0
    activity_state: str = "Resting"


@dataclass
class CalibrationConfig:
    """PROVISIONAL personal calibration parameters (default: 3 min settle + 20 min valid rest)."""

    settle_sec: float = 180.0
    target_valid_rest_sec: float = 1200.0
    sample_interval_sec: float = 10.0
    max_imu_std_g: float = 0.08
    max_ambient_temp_c: float = 30.0
    max_temp_rise_rate: float = 0.01
    min_hr_bpm: float = 40.0
    max_hr_bpm: float = 110.0
    min_body_temp_c: float = 35.5
    max_body_temp_c: float = 37.9
    fallback_sos_body_temp_c: float = 39.8
    fallback_sos_hr_resting_bpm: float = 175.0
    ema_alpha: float = 0.05
    ema_max_body_temp_c: float = 37.5
    ema_min_cool_rest_samples: int = 60
    ema_alert_cooldown_sec: float = 1800.0

    @classmethod
    def from_yaml(cls, config_path: Path = DEFAULT_CONFIG_PATH) -> "CalibrationConfig":
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        section = raw.get("calibration", {})
        return cls(**{k: v for k, v in section.items() if k in cls.__dataclass_fields__})


@dataclass
class UserProfile:
    user_id: str
    state: str = "CALIBRATING"  # CALIBRATING | ACTIVE_MONITORING
    hr_baseline_bpm: float | None = None
    body_temp_baseline_c: float | None = None
    hr_rest_std: float | None = None
    body_temp_rest_std: float | None = None
    valid_rest_sec_collected: float = 0.0
    calibrated_at_utc: str | None = None
    ema_updates: list[dict[str, Any]] = field(default_factory=list)
    last_alert_ts_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UserProfile":
        return cls(**data)


class PersonalCalibrationEngine:
    """State machine managing initial baseline lock, safety fallback, live scoring & gated EMA."""

    def __init__(
        self,
        user_id: str,
        config: CalibrationConfig | None = None,
        predictor: HeatGuardPredictor | None = None,
        profile: UserProfile | None = None,
    ) -> None:
        self.cfg = config or CalibrationConfig.from_yaml()
        self.profile = profile if profile is not None else UserProfile(user_id=user_id)
        self.predictor = predictor
        self._first_ts_sec: float | None = None
        self._hr_buffer: list[float] = []
        self._bt_buffer: list[float] = []
        self._last_sample_ts_sec: float | None = None

    def _quality_gate(self, s: SensorSample, max_body_temp: float) -> tuple[bool, str]:
        if s.activity_state != "Resting":
            return False, f"activity={s.activity_state}"
        if s.imu_std_g >= self.cfg.max_imu_std_g:
            return False, f"movement_imu={s.imu_std_g:.3f}g"
        if s.ambient_temp_c >= self.cfg.max_ambient_temp_c:
            return False, f"hot_ambient={s.ambient_temp_c:.1f}C"
        if s.temp_rise_rate_c_per_min > self.cfg.max_temp_rise_rate:
            return False, f"rising_temp={s.temp_rise_rate_c_per_min:.3f}C/min"
        if not (self.cfg.min_hr_bpm <= s.heart_rate_bpm <= self.cfg.max_hr_bpm):
            return False, f"hr_outlier={s.heart_rate_bpm:.1f}bpm"
        if not (self.cfg.min_body_temp_c <= s.body_temp_c <= max_body_temp):
            return False, f"body_temp_out_of_rest_range={s.body_temp_c:.2f}C"
        return True, "ok"

    def _hard_safety_override(self, s: SensorSample) -> bool:
        if s.body_temp_c >= self.cfg.fallback_sos_body_temp_c:
            return True
        if (
            s.activity_state == "Resting"
            and s.imu_std_g < self.cfg.max_imu_std_g
            and s.heart_rate_bpm >= self.cfg.fallback_sos_hr_resting_bpm
        ):
            return True
        return False

    def ingest(self, s: SensorSample) -> dict[str, Any]:
        if self._first_ts_sec is None:
            self._first_ts_sec = s.timestamp_sec
        dt = (
            self.cfg.sample_interval_sec
            if self._last_sample_ts_sec is None
            else max(0.0, s.timestamp_sec - self._last_sample_ts_sec)
        )
        if dt <= 0.0:
            dt = self.cfg.sample_interval_sec
        self._last_sample_ts_sec = s.timestamp_sec

        # 1) Hard safety override ALWAYS active (even during initial calibration).
        if self._hard_safety_override(s):
            self.profile.last_alert_ts_sec = s.timestamp_sec
            return {
                "state": self.profile.state,
                "action": "SAFETY_OVERRIDE_SOS",
                "elevated_risk": 1,
                "probability": 1.0,
                "alert_band": "CRITICAL_SOS",
                "reason": f"hard_threshold_exceeded (body_temp={s.body_temp_c:.2f}C, hr={s.heart_rate_bpm:.1f})",
            }

        # 2) Initial resting calibration phase.
        if self.profile.state == "CALIBRATING":
            elapsed = s.timestamp_sec - self._first_ts_sec
            if elapsed < self.cfg.settle_sec:
                return {
                    "state": "CALIBRATING",
                    "action": "SETTLING_SKIP",
                    "progress_pct": 0.0,
                    "reason": f"settling_period ({elapsed:.0f}/{self.cfg.settle_sec:.0f}s)",
                }

            ok, reason = self._quality_gate(s, max_body_temp=self.cfg.max_body_temp_c)
            if not ok:
                return {
                    "state": "CALIBRATING",
                    "action": "PAUSED_BAD_SAMPLE",
                    "progress_pct": round(100.0 * self.profile.valid_rest_sec_collected / self.cfg.target_valid_rest_sec, 1),
                    "reason": reason,
                }

            self._hr_buffer.append(s.heart_rate_bpm)
            self._bt_buffer.append(s.body_temp_c)
            self.profile.valid_rest_sec_collected += dt

            if self.profile.valid_rest_sec_collected >= self.cfg.target_valid_rest_sec:
                self.profile.hr_baseline_bpm = round(float(np.median(self._hr_buffer)), 2)
                self.profile.body_temp_baseline_c = round(float(np.median(self._bt_buffer)), 3)
                self.profile.hr_rest_std = round(float(np.std(self._hr_buffer)), 2)
                self.profile.body_temp_rest_std = round(float(np.std(self._bt_buffer)), 3)
                self.profile.state = "ACTIVE_MONITORING"
                self.profile.calibrated_at_utc = datetime.now(timezone.utc).isoformat()
                return {
                    "state": "ACTIVE_MONITORING",
                    "action": "BASELINE_LOCKED",
                    "progress_pct": 100.0,
                    "hr_baseline_bpm": self.profile.hr_baseline_bpm,
                    "body_temp_baseline_c": self.profile.body_temp_baseline_c,
                    "n_clean_samples": len(self._hr_buffer),
                }

            return {
                "state": "CALIBRATING",
                "action": "COLLECTING_REST",
                "progress_pct": round(100.0 * self.profile.valid_rest_sec_collected / self.cfg.target_valid_rest_sec, 1),
                "reason": "ok",
            }

        # 3) Active monitoring phase (canonical 5-feature cloud model).
        assert self.profile.hr_baseline_bpm is not None
        out: dict[str, Any] = {
            "state": "ACTIVE_MONITORING",
            "action": "PREDICTED",
            "hr_baseline_bpm": self.profile.hr_baseline_bpm,
        }
        if self.predictor is not None:
            hr_delta = s.heart_rate_bpm - self.profile.hr_baseline_bpm
            x_row = np.array(
                [[s.body_temp_c, s.ambient_temp_c, s.temp_rise_rate_c_per_min, s.heart_rate_bpm, hr_delta]],
                dtype=np.float64,
            )
            pred = self.predictor.predict(x_row)
            out.update(pred)
            out["hr_delta_bpm"] = round(float(hr_delta), 2)
            if pred["probability"] >= 0.40:
                self.profile.last_alert_ts_sec = s.timestamp_sec
            out["alert_band"] = classify_alert_band(pred["probability"])
        return out

    def try_daily_ema_update(self, rest_window: list[SensorSample], current_ts_sec: float) -> dict[str, Any]:
        """Strictly gated daily baseline EMA — blocks hot/alert/noisy windows."""
        if self.profile.state != "ACTIVE_MONITORING" or self.profile.hr_baseline_bpm is None:
            return {"updated": False, "reason": "not_calibrated"}

        if self.profile.last_alert_ts_sec is not None:
            since_alert = current_ts_sec - self.profile.last_alert_ts_sec
            if since_alert < self.cfg.ema_alert_cooldown_sec:
                return {"updated": False, "reason": f"alert_cooldown ({since_alert:.0f}s < {self.cfg.ema_alert_cooldown_sec:.0f}s)"}

        clean_hr: list[float] = []
        reject_reasons: dict[str, int] = {}
        for s in rest_window:
            ok, reason = self._quality_gate(s, max_body_temp=self.cfg.ema_max_body_temp_c)
            if ok:
                clean_hr.append(s.heart_rate_bpm)
            else:
                key = reason.split("=")[0]
                reject_reasons[key] = reject_reasons.get(key, 0) + 1

        if len(clean_hr) < self.cfg.ema_min_cool_rest_samples:
            return {
                "updated": False,
                "reason": f"insufficient_clean_cool_rest ({len(clean_hr)}/{self.cfg.ema_min_cool_rest_samples})",
                "reject_reasons": reject_reasons,
            }

        old_base = self.profile.hr_baseline_bpm
        session_median = float(np.median(clean_hr))
        new_base = (1.0 - self.cfg.ema_alpha) * old_base + self.cfg.ema_alpha * session_median
        self.profile.hr_baseline_bpm = round(new_base, 3)
        event = {
            "ts_sec": current_ts_sec,
            "old_baseline_bpm": round(old_base, 3),
            "clean_session_median_bpm": round(session_median, 3),
            "new_baseline_bpm": round(new_base, 3),
            "alpha": self.cfg.ema_alpha,
            "n_clean_samples": len(clean_hr),
        }
        self.profile.ema_updates.append(event)
        return {"updated": True, **event}
