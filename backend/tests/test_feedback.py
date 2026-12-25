"""Unit tests for SQLite StateStore and verified-only feedback logger."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.database.store import StateStore  # noqa: E402
from backend.services.calibration import SensorSample  # noqa: E402
from backend.services.feedback import record_feedback_event  # noqa: E402


def test_verified_only_feedback_sqlite_and_jsonl() -> None:
    store = StateStore(":memory:")
    with tempfile.TemporaryDirectory() as td:
        jsonl_path = Path(td) / "fb.jsonl"
        r1 = record_feedback_event(
            "U1",
            SensorSample(100, 36.8, 26.0, 0.0, 66.0),
            62.0,
            model_pred_class=0,
            label_source="human_verified",
            user_feedback="confirmed_fine",
            store=store,
            log_path=jsonl_path,
        )
        r2 = record_feedback_event(
            "U1",
            SensorSample(200, 39.2, 41.0, 0.11, 138.0),
            62.0,
            model_pred_class=2,
            label_source="human_verified",
            user_feedback="confirmed_heat_exhaustion",
            store=store,
            log_path=jsonl_path,
        )
        r3 = record_feedback_event(
            "U1",
            SensorSample(300, 38.4, 37.0, 0.06, 122.0),
            62.0,
            model_pred_class=1,
            label_source="auto_model_prediction",
            user_feedback=None,
            store=store,
            log_path=jsonl_path,
        )
        assert r1["eligible_for_retrain"] is True
        assert r2["eligible_for_retrain"] is True
        assert r3["eligible_for_retrain"] is False
        assert len(store.list_feedback("U1")) == 3
        assert len(store.list_feedback("U1", eligible_only=True)) == 2
        lines = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 3
    store.close()
