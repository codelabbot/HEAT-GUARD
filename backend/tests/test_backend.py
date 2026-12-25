"""Unified API, MQTT, disclaimer, calibration, feedback & SOS tests for backend."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from starlette.testclient import TestClient  # noqa: E402

from backend.app import create_app  # noqa: E402
from backend.mqtt_handler import MQTTHandler  # noqa: E402
from backend.sms_mock import MockSMSClient  # noqa: E402

NORMAL_SAMPLE = {
    "device_id": "BAND_01",
    "body_temp_c": 36.8,
    "ambient_temp_c": 29.0,
    "temp_rise_rate_c_per_min": 0.01,
    "heart_rate_bpm": 78.0,
    "hr_delta_bpm": 10.0,
}

CRITICAL_SAMPLE = {
    "device_id": "BAND_02",
    "body_temp_c": 40.9,
    "ambient_temp_c": 45.0,
    "temp_rise_rate_c_per_min": 0.22,
    "heart_rate_bpm": 168.0,
    "hr_delta_bpm": 102.0,
}


def _make_client(sms: MockSMSClient | None = None) -> TestClient:
    return TestClient(create_app(db_path=":memory:", sms_client=sms))


def test_health_endpoint_uses_selected_logreg_and_disclaimer() -> None:
    client = _make_client()
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["cloud_model"] == "logistic_regression"
    assert body["edge_model"] == "edge_mlp"
    assert body["storage"] == "sqlite"
    assert body["sms_mode"] == "mock_no_credentials"
    assert body["patent_status"] == "PROVISIONAL"
    assert len(body["features"]) == 5
    assert "SYNTHETIC" in body["disclaimer"].upper()


def test_predict_normal_critical_mock_sms_and_disclaimer() -> None:
    sms = MockSMSClient()
    client = _make_client(sms=sms)

    rn = client.post("/predict", json=NORMAL_SAMPLE)
    assert rn.status_code == 200
    bn = rn.json()
    assert bn["elevated_risk"] == 0
    assert bn["alert_band"] == "NORMAL"
    assert bn["sms"] is None
    assert "SYNTHETIC" in bn["disclaimer"].upper()
    assert len(sms.sent_messages) == 0

    rc = client.post("/predict", json=CRITICAL_SAMPLE)
    assert rc.status_code == 200
    bc = rc.json()
    assert bc["elevated_risk"] == 1
    assert bc["alert_band"] == "CRITICAL_SOS"
    assert bc["sms"]["status"] == "MOCK_SENT"
    assert bc["sms"]["credentials_used"] is False
    assert "SYNTHETIC" in bc["disclaimer"].upper()
    assert len(sms.sent_messages) == 1


def test_predict_rejects_invalid_and_leakage_payloads() -> None:
    client = _make_client()

    bad_missing = {k: v for k, v in NORMAL_SAMPLE.items() if k != "ambient_temp_c"}
    r_miss = client.post("/predict", json=bad_missing)
    assert r_miss.status_code == 422
    assert "SYNTHETIC" in r_miss.json()["disclaimer"].upper()

    for leak_key, leak_val in [
        ("gps_sos_triggered", 1),
        ("risk_category", "Heat_Stroke"),
        ("vibration_motor_mode", "CONTINUOUS_SOS"),
        ("display_message", "SOS_HEAT_STROKE"),
    ]:
        rl = client.post("/predict", json={**NORMAL_SAMPLE, leak_key: leak_val})
        assert rl.status_code == 422, f"Leakage key {leak_key} was not rejected"

    assert client.post("/predict", json={**NORMAL_SAMPLE, "body_temp_c": 52.0}).status_code == 422
    assert client.post("/predict", json={**NORMAL_SAMPLE, "heart_rate_bpm": "fast"}).status_code == 422
    assert client.post("/predict", json={**NORMAL_SAMPLE, "hr_delta_bpm": True}).status_code == 422
    assert (
        client.post("/predict", content=b"{not-json", headers={"content-type": "application/json"}).status_code
        == 422
    )


def test_calibrate_user_persistence_and_reset() -> None:
    client = _make_client()
    locked = False
    for i in range(145):
        resp = client.post(
            "/calibrate",
            json={
                "user_id": "API_USER_01",
                "timestamp_sec": float(i * 10),
                "body_temp_c": 36.7,
                "ambient_temp_c": 25.0,
                "temp_rise_rate_c_per_min": 0.0,
                "heart_rate_bpm": 62.0,
                "imu_std_g": 0.02,
                "gps_speed_kmh": 0.0,
                "activity_state": "Resting",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert "SYNTHETIC" in body["disclaimer"].upper()
        if body["action"] == "BASELINE_LOCKED":
            locked = True
            break
    assert locked

    u = client.get("/users/API_USER_01")
    assert u.status_code == 200
    assert u.json()["profile"]["state"] == "ACTIVE_MONITORING"
    assert u.json()["profile"]["hr_baseline_bpm"] == 62.0
    assert "SYNTHETIC" in u.json()["disclaimer"].upper()

    rst = client.post("/users/API_USER_01/reset")
    assert rst.status_code == 200
    assert rst.json()["reset"] is True
    assert "SYNTHETIC" in rst.json()["disclaimer"].upper()
    assert client.get("/users/API_USER_01").json()["profile"]["state"] == "CALIBRATING"


def test_predict_offline_failover_and_sos_decode_with_crc_check() -> None:
    client = _make_client()

    # Offline high-risk failover
    r_off = client.post(
        "/predict",
        json={
            "device_id": "SOS_USER",
            "user_id": "SOS_USER",
            "timestamp_sec": 0.0,
            "body_temp_c": 39.4,
            "ambient_temp_c": 41.0,
            "temp_rise_rate_c_per_min": 0.12,
            "heart_rate_bpm": 142.0,
            "hr_delta_bpm": 75.0,
            "wifi_connected": False,
        },
    )
    assert r_off.status_code == 200
    d_off = r_off.json()
    assert d_off["cloud_offline"] is True
    assert d_off["alert"]["cloud_offline"] is True
    assert d_off["alert"]["sfinal"] > 0.85

    # Stage 3 escalation -> 15 s dead-man -> 26-byte CRC-16 SOS packet
    sos_hex = None
    for sec in range(1, 45):
        r_sos = client.post(
            "/predict",
            json={
                "device_id": "SOS_USER",
                "user_id": "SOS_USER",
                "timestamp_sec": float(sec),
                "body_temp_c": 40.7,
                "ambient_temp_c": 44.0,
                "temp_rise_rate_c_per_min": 0.20,
                "heart_rate_bpm": 165.0,
                "hr_delta_bpm": 98.0,
                "fall_detected": True,
                "gps_fix": True,
                "latitude": 22.5726,
                "longitude": 88.3639,
                "satellites": 8,
                "battery_pct": 81,
            },
        )
        assert r_sos.status_code == 200
        al = r_sos.json()["alert"]
        if al["sos_triggered"]:
            sos_hex = al["sos_packet_hex"]
            assert al["sos_packet_bytes"] == 26
            break
    assert sos_hex is not None

    dec = client.post("/sos/decode", json={"packet_hex": sos_hex})
    assert dec.status_code == 200
    dec_body = dec.json()
    assert dec_body["crc_valid"] is True
    assert dec_body["stage"] == 3
    assert dec_body["patent_status"] == "PROVISIONAL"
    assert "SYNTHETIC" in dec_body["disclaimer"].upper()

    # Corrupted CRC rejected (422)
    bad_hex = sos_hex[:-2] + ("00" if sos_hex[-2:] != "00" else "ff")
    r_bad = client.post("/sos/decode", json={"packet_hex": bad_hex})
    assert r_bad.status_code == 422
    assert "SYNTHETIC" in r_bad.json()["disclaimer"].upper()


def test_feedback_endpoint_verified_only_gating() -> None:
    client = _make_client()
    fb_ok = client.post(
        "/feedback",
        json={
            "user_id": "FB_USER",
            "timestamp_sec": 2100.0,
            "body_temp_c": 39.2,
            "ambient_temp_c": 41.0,
            "temp_rise_rate_c_per_min": 0.11,
            "heart_rate_bpm": 138.0,
            "model_pred_class": 2,
            "label_source": "human_verified",
            "user_feedback": "confirmed_heat_exhaustion",
        },
    )
    fb_auto = client.post(
        "/feedback",
        json={
            "user_id": "FB_USER",
            "timestamp_sec": 2110.0,
            "body_temp_c": 38.4,
            "ambient_temp_c": 37.0,
            "temp_rise_rate_c_per_min": 0.06,
            "heart_rate_bpm": 122.0,
            "model_pred_class": 1,
            "label_source": "auto_model_prediction",
            "user_feedback": None,
        },
    )
    assert fb_ok.status_code == 200 and fb_ok.json()["eligible_for_retrain"] is True
    assert "SYNTHETIC" in fb_ok.json()["disclaimer"].upper()
    assert fb_auto.status_code == 200 and fb_auto.json()["eligible_for_retrain"] is False
    assert "SYNTHETIC" in fb_auto.json()["disclaimer"].upper()

    user_info = client.get("/users/FB_USER").json()
    assert user_info["feedback_count"] == 2
    assert user_info["eligible_feedback_count"] == 1


def test_mqtt_handler_normal_critical_and_errors() -> None:
    published: list[tuple[str, str]] = []
    sms = MockSMSClient()
    handler = MQTTHandler(sms_client=sms, publish_fn=lambda t, m: published.append((t, m)))

    payload_no_id = {k: v for k, v in CRITICAL_SAMPLE.items() if k != "device_id"}
    out = handler.handle_message("heatguard/BAND_99/telemetry", json.dumps(payload_no_id).encode("utf-8"))
    assert out["ok"] is True
    assert out["device_id"] == "BAND_99"
    assert out["cloud_model"] == "logistic_regression"
    assert out["alert_topic"] == "heatguard/BAND_99/alert"
    assert out["elevated_risk"] == 1
    assert out["alert_band"] == "CRITICAL_SOS"
    assert out["sms"]["status"] == "MOCK_SENT"
    assert "SYNTHETIC" in out["disclaimer"].upper()
    assert len(published) == 1
    assert len(sms.sent_messages) == 1

    bad_json = handler.handle_message("heatguard/BAND_99/telemetry", b"corrupt")
    assert bad_json["ok"] is False
    assert "SYNTHETIC" in bad_json["disclaimer"].upper()
    assert handler.error_count == 1

    bad_range = handler.handle_message(
        "heatguard/BAND_99/telemetry",
        json.dumps({**NORMAL_SAMPLE, "body_temp_c": 10.0}).encode("utf-8"),
    )
    assert bad_range["ok"] is False
    assert handler.error_count == 2
