"""Shared validation, disclaimer, model & scaler loaders for HeatGuard AI backend."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml.edge_mlp import EdgeMLP

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CLOUD_MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression.joblib"
DEFAULT_EDGE_MODEL_PATH = PROJECT_ROOT / "models" / "edge_mlp.json"
DEFAULT_SCALERS_PATH = PROJECT_ROOT / "models" / "scalers.json"

SYNTHETIC_DISCLAIMER = (
    "SYNTHETIC DATASET ONLY — NOT clinical or real-world performance. "
    "Do not use for medical or safety-critical decisions."
)

PROVISIONAL_PATENT_NOTE = (
    "PROVISIONAL: docs/patent_application.pdf is not present in this workspace; "
    "alert thresholds, calibration windows, and SOS packet layout remain provisional."
)

REQUIRED_FEATURES: tuple[str, ...] = (
    "body_temp_c",
    "ambient_temp_c",
    "temp_rise_rate_c_per_min",
    "heart_rate_bpm",
    "hr_delta_bpm",
)

FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "body_temp_c": (35.0, 43.0),
    "ambient_temp_c": (15.0, 55.0),
    "temp_rise_rate_c_per_min": (-0.2, 0.5),
    "heart_rate_bpm": (40.0, 220.0),
    "hr_delta_bpm": (-30.0, 160.0),
}

ALERT_BANDS: tuple[tuple[float, str], ...] = (
    (0.85, "CRITICAL_SOS"),
    (0.65, "HIGH_HEAT_EXHAUSTION"),
    (0.40, "CAUTION"),
    (0.00, "NORMAL"),
)

USER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ALLOWED_ACTIVITIES: frozenset[str] = frozenset({"Resting", "Walking", "Outdoor_Work", "Running"})


class PayloadValidationError(ValueError):
    """Raised when telemetry JSON fails schema, type, finite, or range checks."""


def validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not USER_ID_RE.match(user_id):
        raise PayloadValidationError("user_id must match [A-Za-z0-9_-]{1,64}")
    return user_id


def classify_alert_band(probability: float) -> str:
    for threshold, name in ALERT_BANDS:
        if probability >= threshold:
            return name
    return "NORMAL"


def _parse_float(payload: dict[str, Any], key: str, lo: float, hi: float, default: float | None = None) -> float:
    if key not in payload or payload[key] is None:
        if default is not None:
            return default
        raise PayloadValidationError(f"Missing required field '{key}'.")
    raw = payload[key]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise PayloadValidationError(f"Field '{key}' must be numeric (got {type(raw).__name__}).")
    val = float(raw)
    if not math.isfinite(val):
        raise PayloadValidationError(f"Field '{key}' must be finite (got {raw}).")
    if val < lo or val > hi:
        raise PayloadValidationError(f"Field '{key}'={val} outside valid bounds [{lo}, {hi}].")
    return val


def load_train_medians(scalers_path: Path = DEFAULT_SCALERS_PATH) -> dict[str, float]:
    """Load train-only medians (`dev_full`) from models/scalers.json for missing-sensor imputation."""
    raw = json.loads(Path(scalers_path).read_text(encoding="utf-8"))
    medians = raw["dev_full"]["train_median"]
    return {name: float(val) for name, val in zip(raw["feature_names"], medians)}


def validate_predict_payload(
    payload: Any,
    train_medians: dict[str, float] | None = None,
    allow_missing_non_core: bool = True,
) -> tuple[str, np.ndarray, dict[str, float], list[str]]:
    """Validate 5-feature telemetry; reject leakage/extra/skin_temp; optionally impute non-core missing sensors."""
    if not isinstance(payload, dict):
        raise PayloadValidationError("Request body must be a JSON object.")

    if "skin_temp" in payload or "skin_temp_c" in payload:
        raise PayloadValidationError(
            "Peripheral skin_temp cannot be substituted for core body_temp_c without a validated skin-to-core estimator."
        )

    allowed_keys = set(REQUIRED_FEATURES) | {"device_id"}
    extra_keys = sorted(set(payload.keys()) - allowed_keys)
    if extra_keys:
        raise PayloadValidationError(f"Unexpected/disallowed fields rejected: {extra_keys}")

    device_id = str(payload.get("device_id", "UNKNOWN_DEVICE")).strip()
    if not device_id or len(device_id) > 64:
        raise PayloadValidationError("device_id must be a non-empty string up to 64 chars.")

    parsed: dict[str, float] = {}
    vals: list[float] = []
    imputed: list[str] = []
    for key in REQUIRED_FEATURES:
        lo, hi = FEATURE_BOUNDS[key]
        is_absent = (key not in payload) or (payload[key] is None)
        if is_absent:
            if key != "body_temp_c" and allow_missing_non_core and train_medians and key in train_medians:
                fval = float(train_medians[key])
                imputed.append(key)
            else:
                raise PayloadValidationError(f"Missing required feature: '{key}'.")
        else:
            fval = _parse_float(payload, key, lo, hi)
        parsed[key] = fval
        vals.append(fval)

    return device_id, np.asarray([vals], dtype=np.float64), parsed, imputed


def validate_calibrate_payload(payload: Any) -> dict[str, Any]:
    """Validate incoming /calibrate sample payload."""
    if not isinstance(payload, dict):
        raise PayloadValidationError("Request body must be a JSON object.")
    allowed = {
        "user_id",
        "timestamp_sec",
        "body_temp_c",
        "ambient_temp_c",
        "temp_rise_rate_c_per_min",
        "heart_rate_bpm",
        "imu_std_g",
        "gps_speed_kmh",
        "activity_state",
    }
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise PayloadValidationError(f"Unexpected/disallowed fields rejected: {extra}")

    user_id = validate_user_id(payload.get("user_id", ""))
    activity = str(payload.get("activity_state", "Resting"))
    if activity not in ALLOWED_ACTIVITIES:
        raise PayloadValidationError(f"activity_state must be one of {sorted(ALLOWED_ACTIVITIES)}.")

    return {
        "user_id": user_id,
        "timestamp_sec": _parse_float(payload, "timestamp_sec", 0.0, 1e12),
        "body_temp_c": _parse_float(payload, "body_temp_c", *FEATURE_BOUNDS["body_temp_c"]),
        "ambient_temp_c": _parse_float(payload, "ambient_temp_c", *FEATURE_BOUNDS["ambient_temp_c"]),
        "temp_rise_rate_c_per_min": _parse_float(payload, "temp_rise_rate_c_per_min", *FEATURE_BOUNDS["temp_rise_rate_c_per_min"], default=0.0),
        "heart_rate_bpm": _parse_float(payload, "heart_rate_bpm", *FEATURE_BOUNDS["heart_rate_bpm"]),
        "imu_std_g": _parse_float(payload, "imu_std_g", 0.0, 20.0, default=0.02),
        "gps_speed_kmh": _parse_float(payload, "gps_speed_kmh", 0.0, 30.0, default=0.0),
        "activity_state": activity,
    }


def validate_feedback_payload(payload: Any) -> dict[str, Any]:
    """Validate incoming /feedback event payload."""
    if not isinstance(payload, dict):
        raise PayloadValidationError("Request body must be a JSON object.")
    allowed = {
        "user_id",
        "timestamp_sec",
        "body_temp_c",
        "ambient_temp_c",
        "temp_rise_rate_c_per_min",
        "heart_rate_bpm",
        "hr_baseline_bpm",
        "imu_std_g",
        "gps_speed_kmh",
        "activity_state",
        "model_pred_class",
        "label_source",
        "user_feedback",
    }
    extra = sorted(set(payload.keys()) - allowed)
    if extra:
        raise PayloadValidationError(f"Unexpected/disallowed fields rejected: {extra}")

    user_id = validate_user_id(payload.get("user_id", ""))
    activity = str(payload.get("activity_state", "Resting"))
    if activity not in ALLOWED_ACTIVITIES:
        raise PayloadValidationError(f"activity_state must be one of {sorted(ALLOWED_ACTIVITIES)}.")

    label_source = payload.get("label_source")
    if label_source not in {"human_verified", "auto_model_prediction"}:
        raise PayloadValidationError("label_source must be 'human_verified' or 'auto_model_prediction'.")

    pred_cls = payload.get("model_pred_class")
    if isinstance(pred_cls, bool) or not isinstance(pred_cls, int) or not (0 <= pred_cls <= 3):
        raise PayloadValidationError("model_pred_class must be an integer in [0, 3].")

    user_fb = payload.get("user_feedback")
    if user_fb is not None and not isinstance(user_fb, str):
        raise PayloadValidationError("user_feedback must be a string or null.")

    hr_base = payload.get("hr_baseline_bpm")
    parsed_hr_base = None
    if hr_base is not None:
        parsed_hr_base = _parse_float(payload, "hr_baseline_bpm", 40.0, 120.0)

    return {
        "user_id": user_id,
        "timestamp_sec": _parse_float(payload, "timestamp_sec", 0.0, 1e12),
        "body_temp_c": _parse_float(payload, "body_temp_c", *FEATURE_BOUNDS["body_temp_c"]),
        "ambient_temp_c": _parse_float(payload, "ambient_temp_c", *FEATURE_BOUNDS["ambient_temp_c"]),
        "temp_rise_rate_c_per_min": _parse_float(payload, "temp_rise_rate_c_per_min", *FEATURE_BOUNDS["temp_rise_rate_c_per_min"]),
        "heart_rate_bpm": _parse_float(payload, "heart_rate_bpm", *FEATURE_BOUNDS["heart_rate_bpm"]),
        "hr_baseline_bpm": parsed_hr_base,
        "imu_std_g": _parse_float(payload, "imu_std_g", 0.0, 20.0, default=0.05),
        "gps_speed_kmh": _parse_float(payload, "gps_speed_kmh", 0.0, 30.0, default=0.0),
        "activity_state": activity,
        "model_pred_class": pred_cls,
        "label_source": label_source,
        "user_feedback": user_fb,
    }


def validate_sos_decode_payload(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise PayloadValidationError("Request body must be a JSON object.")
    extra = sorted(set(payload.keys()) - {"packet_hex"})
    if extra:
        raise PayloadValidationError(f"Unexpected/disallowed fields rejected: {extra}")
    packet_hex = payload.get("packet_hex")
    if not isinstance(packet_hex, str) or len(packet_hex.strip()) != 52:
        raise PayloadValidationError("packet_hex must be a 52-character hex string (26 bytes).")
    return packet_hex.strip()


class HeatGuardPredictor:
    """Canonical 5-feature cloud binary classifier (defaults to selected Logistic Regression)."""

    def __init__(self, model_path: Path = DEFAULT_CLOUD_MODEL_PATH) -> None:
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.scaler = bundle.get("scaler")
        self.features = tuple(bundle["features"])
        if self.features != REQUIRED_FEATURES:
            raise ValueError(f"Model feature mismatch: expected {REQUIRED_FEATURES}, got {self.features}")
        self.model_path = Path(model_path)
        self.model_name = self.model_path.stem

    def predict(self, x_row: np.ndarray) -> dict[str, Any]:
        x_in = self.scaler.transform(x_row) if self.scaler is not None else x_row
        prob = float(self.model.predict_proba(x_in)[0, 1])
        pred_cls = int(prob >= 0.50)
        band = classify_alert_band(prob)
        return {
            "elevated_risk": pred_cls,
            "probability": prob,
            "alert_band": band,
            "sms_should_trigger": band == "CRITICAL_SOS",
        }


class EdgePredictor:
    """EdgeMLP inference wrapper loading scalers dynamically from models/scalers.json."""

    def __init__(
        self,
        model_path: Path = DEFAULT_EDGE_MODEL_PATH,
        scalers_path: Path = DEFAULT_SCALERS_PATH,
    ) -> None:
        self.model = EdgeMLP.from_json(model_path)
        raw = json.loads(Path(scalers_path).read_text(encoding="utf-8"))
        feat_names = tuple(raw["feature_names"])
        if feat_names != REQUIRED_FEATURES:
            raise ValueError(f"Scaler feature mismatch: expected {REQUIRED_FEATURES}, got {feat_names}")
        s_edge = raw["edge_mlp_final_train"]
        self.mean = np.asarray(s_edge["mean"], dtype=np.float64)
        self.std = np.asarray(s_edge["std"], dtype=np.float64)
        self.model_name = Path(model_path).stem

    def predict_proba(self, x_row: np.ndarray) -> float:
        x_std = (np.asarray(x_row, dtype=np.float64) - self.mean) / self.std
        return float(self.model.predict_positive_proba(x_std)[0])
