"""Tests for API key auth, rate limiting, WebSocket auth, and safety floor enforcement."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from starlette.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from backend.app import create_app  # noqa: E402
from backend.services.safety import (  # noqa: E402
    FLOOR_BODY_TEMP_SOS_C,
    FLOOR_CORE_TEMP_STAGE_2_C,
    FLOOR_HR_RESTING_SOS_BPM,
    FLOOR_STAGE_1_PROB,
    FLOOR_STAGE_2_PROB,
    FLOOR_STAGE_3_PROB,
    SafetyThresholds,
    apply_feedback_threshold_guard,
    enforce_safety_floor,
)

SAMPLE = {
    "device_id": "SEC_01",
    "body_temp_c": 36.8,
    "ambient_temp_c": 29.0,
    "temp_rise_rate_c_per_min": 0.01,
    "heart_rate_bpm": 78.0,
    "hr_delta_bpm": 10.0,
}


def test_safety_floor_blocks_weakening_and_feedback_never_lowers_it() -> None:
    attempted_weak = SafetyThresholds(
        stage_1_prob=0.80,
        stage_2_prob=0.90,
        stage_3_prob=0.99,
        core_temp_stage_2_c=41.0,
        body_temp_sos_c=42.5,
        hr_resting_sos_bpm=210.0,
    )
    clamped = enforce_safety_floor(attempted_weak)
    assert clamped.stage_1_prob == FLOOR_STAGE_1_PROB
    assert clamped.stage_2_prob == FLOOR_STAGE_2_PROB
    assert clamped.stage_3_prob == FLOOR_STAGE_3_PROB
    assert clamped.core_temp_stage_2_c == FLOOR_CORE_TEMP_STAGE_2_C
    assert clamped.body_temp_sos_c == FLOOR_BODY_TEMP_SOS_C
    assert clamped.hr_resting_sos_bpm == FLOOR_HR_RESTING_SOS_BPM

    client = TestClient(create_app(db_path=":memory:"))
    fb = client.post(
        "/feedback",
        json={
            "user_id": "SAFE_USER",
            "timestamp_sec": 100.0,
            "body_temp_c": 39.2,
            "ambient_temp_c": 41.0,
            "temp_rise_rate_c_per_min": 0.11,
            "heart_rate_bpm": 138.0,
            "model_pred_class": 2,
            "label_source": "human_verified",
            "user_feedback": "false_alarm",
        },
    )
    assert fb.status_code == 200
    assert fb.json()["safety_floors_enforced"] is True
    assert fb.json()["safety_floors"]["stage_3_prob"] == FLOOR_STAGE_3_PROB
    assert apply_feedback_threshold_guard(SafetyThresholds(), "false_alarm") == SafetyThresholds()


def test_api_key_auth_and_websocket_auth() -> None:
    test_key = "test-runtime-key-not-a-secret"
    client = TestClient(create_app(db_path=":memory:", api_keys={test_key}, require_auth=True))

    # /health stays public
    assert client.get("/health").status_code == 200

    # Missing & wrong key rejected 401
    r_no = client.post("/predict", json=SAMPLE)
    assert r_no.status_code == 401
    assert "SYNTHETIC" in r_no.json()["disclaimer"].upper()
    assert client.post("/predict", json=SAMPLE, headers={"X-API-Key": "wrong"}).status_code == 401

    # Valid key succeeds
    assert client.post("/predict", json=SAMPLE, headers={"X-API-Key": test_key}).status_code == 200

    # WebSocket rejects missing/bad key
    rejected = False
    try:
        with client.websocket_connect("/ws/live/SEC_01?api_key=bad"):
            pass
    except WebSocketDisconnect as exc:
        assert exc.code == 1008
        rejected = True
    assert rejected

    # WebSocket accepts valid key
    with client.websocket_connect(f"/ws/live/SEC_01?api_key={test_key}") as ws:
        hello = ws.receive_json()
        assert hello["event"] == "connected"


def test_rate_limiting_returns_429_with_retry_after() -> None:
    client = TestClient(create_app(db_path=":memory:", rate_limit_per_min=3))
    assert client.post("/predict", json=SAMPLE).status_code == 200
    assert client.post("/predict", json=SAMPLE).status_code == 200
    assert client.post("/predict", json=SAMPLE).status_code == 200
    r4 = client.post("/predict", json=SAMPLE)
    assert r4.status_code == 429
    assert "Retry-After" in r4.headers
    assert "SYNTHETIC" in r4.json()["disclaimer"].upper()
