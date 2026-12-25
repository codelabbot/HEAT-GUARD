"""Verified-only feedback logger service (blocks model self-poisoning).

Ported from Repo A's `log_feedback_event` in `calibration_engine.py`.
Writes to SQLite (`StateStore`) and optionally appends to a JSONL file.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.database.store import StateStore
from backend.services.calibration import SensorSample

VERIFIED_FEEDBACK_LABELS: dict[str, int] = {
    "confirmed_fine": 0,
    "false_alarm": 0,
    "mild_heat_discomfort": 1,
    "confirmed_heat_exhaustion": 2,
    "confirmed_heat_stroke": 3,
}


def record_feedback_event(
    user_id: str,
    sample: SensorSample,
    hr_baseline_bpm: float,
    model_pred_class: int,
    label_source: str,
    user_feedback: str | None = None,
    store: StateStore | None = None,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Build and persist feedback event. Only human-verified labels are eligible for retrain."""
    is_verified = (label_source == "human_verified") and (user_feedback in VERIFIED_FEEDBACK_LABELS)
    record: dict[str, Any] = {
        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        "user_id": user_id,
        "features": {
            "body_temp_c": sample.body_temp_c,
            "ambient_temp_c": sample.ambient_temp_c,
            "temp_rise_rate_c_per_min": sample.temp_rise_rate_c_per_min,
            "heart_rate_bpm": sample.heart_rate_bpm,
            "hr_baseline_bpm": hr_baseline_bpm,
            "hr_delta_bpm": round(sample.heart_rate_bpm - hr_baseline_bpm, 2),
            "gps_speed_kmh": sample.gps_speed_kmh,
            "activity_state": sample.activity_state,
        },
        "model_pred_class": int(model_pred_class),
        "label_source": label_source,
        "user_feedback": user_feedback,
        "verified_target_label": VERIFIED_FEEDBACK_LABELS[user_feedback] if is_verified else None,
        "eligible_for_retrain": bool(is_verified),
    }
    if store is not None:
        record["id"] = store.insert_feedback(record)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    return record
