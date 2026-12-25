"""Comprehensive API, WebSocket, MQTT, missing-sensor, offline & alert-stage tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from starlette.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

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


def _make_client(**kwargs) -> TestClient:
    return TestClient(create_app(db_path=":memory:", **kwargs))


def test_health_endpoint_reports_backend_and_disclaimer() -> None:
    client = _make_client()
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["cloud_model"] == "logistic_regression"
    assert body["edge_model"] == "edge_mlp"
    assert body["storage_backend"] in {"sqlalchemy_sqlite", "sqlite3_fallback"}
    assert body["sms_mode"] == "mock_no_credentials"
    assert body["patent_status"] == "PROVISIONAL"
    assert "stage_3_prob" in body["safety_floors"]
    assert "SYNTHETIC" in body["disclaimer"].upper()


def test_predict_bad_inputs_and_leakage_rejected() -> None:
    client = _make_client()
    for leak_key, leak_val in [
        ("gps_sos_triggered", 1),
        ("risk_category", "Heat_Stroke"),
        ("vibration_motor_mode", "CONTINUOUS_SOS"),
        ("display_message", "SOS_HEAT_STROKE"),
    ]:
        rl = client.post("/predict", json={**NORMAL_SAMPLE, leak_key: leak_val})
        assert rl.status_code == 422
        assert "SYNTHETIC" in rl.json()["disclaimer"].upper()

    assert client.post("/predict", json={**NORMAL_SAMPLE, "body_temp_c": 52.0}).status_code == 422
    assert client.post("/predict", json={**NORMAL_SAMPLE, "heart_rate_bpm": "fast"}).status_code == 422
    assert client.post("/predict", json={**NORMAL_SAMPLE, "hr_delta_bpm": True}).status_code == 422
    assert client.post("/predict", content=b"{not-json", headers={"content-type": "application/json"}).status_code == 422


def test_predict_missing_sensors_and_skin_temp_rejected() -> None:
    client = _make_client()

    # Non-core missing sensor imputed from train-only median and flagged
    missing_amb = {k: v for k, v in NORMAL_SAMPLE.items() if k != "ambient_temp_c"}
    r_imp = client.post("/predict", json=missing_amb)
    assert r_imp.status_code == 200
    d_imp = r_imp.json()
    assert d_imp["missing_sensor_warning"] is True
    assert "ambient_temp_c" in d_imp["imputed_features"]
    assert "SYNTHETIC" in d_imp["disclaimer"].upper()

    # Critical sensor body_temp_c missing -> rejected 422
    missing_core = {k: v for k, v in NORMAL_SAMPLE.items() if k != "body_temp_c"}
    assert client.post("/predict", json=missing_core).status_code == 422

    # Peripheral skin_temp stand-in rejected 422
    skin_sub = {k: v for k, v in NORMAL_SAMPLE.items() if k != "body_temp_c"}
    skin_sub["skin_temp_c"] = 34.5
    r_skin = client.post("/predict", json=skin_sub)
    assert r_skin.status_code == 422
    assert "skin_temp" in r_skin.json()["error"]


def test_offline_mode_and_cloud_failure_still_alert_via_edge() -> None:
    sms = MockSMSClient()
    # Explicit wifi_connected=False
    client_off = _make_client(sms_client=sms)
    r_off = client_off.post(
        "/predict",
        json={**CRITICAL_SAMPLE, "user_id": "OFF_1", "timestamp_sec": 0.0, "wifi_connected": False},
    )
    assert r_off.status_code == 200
    d_off = r_off.json()
    assert d_off["cloud_offline"] is True
    assert d_off["p_cloud"] is None
    assert d_off["alert"]["sfinal"] > 0.85
    assert d_off["sms"]["status"] == "MOCK_SENT"

    # Cloud exception during online request still falls back to edge
    client_err = _make_client(simulate_cloud_failure=True)
    r_err = client_err.post(
        "/predict",
        json={**CRITICAL_SAMPLE, "user_id": "ERR_1", "timestamp_sec": 0.0, "wifi_connected": True},
    )
    assert r_err.status_code == 200
    d_err = r_err.json()
    assert d_err["cloud_offline"] is True
    assert d_err["cloud_error"] is not None
    assert d_err["alert"]["sfinal"] > 0.85


def test_every_alert_stage_and_sos_decode_via_api() -> None:
    client = _make_client()

    # Stage 0: NORMAL
    r0 = client.post("/predict", json={**NORMAL_SAMPLE, "user_id": "STG_U", "timestamp_sec": 0.0})
    assert r0.status_code == 200 and r0.json()["alert"]["stage_name"] == "NORMAL"

    # Stage 1: CAUTION (candidate 1 sustained >= 6 s)
    caution_sample = {
        "device_id": "STG_U",
        "user_id": "STG_U",
        "body_temp_c": 38.45,
        "ambient_temp_c": 37.0,
        "temp_rise_rate_c_per_min": 0.05,
        "heart_rate_bpm": 122.0,
        "hr_delta_bpm": 55.0,
    }
    stage1_seen = False
    for ts in [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]:
        r1 = client.post("/predict", json={**caution_sample, "timestamp_sec": ts})
        assert r1.status_code == 200
        if r1.json()["alert"]["stage_name"] == "STAGE_1_CAUTION" or r1.json()["alert"]["candidate_stage"] >= 1:
            stage1_seen = True
    assert stage1_seen

    # Stage 2: HIGH (high temp + high risk sustained)
    high_sample = {
        "device_id": "STG_U",
        "user_id": "STG_U",
        "body_temp_c": 38.6,
        "ambient_temp_c": 39.0,
        "temp_rise_rate_c_per_min": 0.07,
        "heart_rate_bpm": 128.0,
        "hr_delta_bpm": 60.0,
    }
    r2 = None
    for ts in [20.0, 23.0, 26.0, 29.0, 32.0]:
        r2 = client.post("/predict", json={**high_sample, "timestamp_sec": ts})
    assert r2 is not None and r2.json()["alert"]["candidate_stage"] >= 2

    # Stage 3: SOS + 15 s dead-man -> 26-byte CRC-16 packet -> /sos/decode
    sos_hex = None
    for ts in range(40, 80):
        r3 = client.post(
            "/predict",
            json={
                **CRITICAL_SAMPLE,
                "device_id": "STG_U",
                "user_id": "STG_U",
                "timestamp_sec": float(ts),
                "fall_detected": True,
                "gps_fix": True,
                "latitude": 22.5726,
                "longitude": 88.3639,
                "satellites": 8,
                "battery_pct": 81,
            },
        )
        assert r3.status_code == 200
        al = r3.json()["alert"]
        if al["sos_triggered"]:
            sos_hex = al["sos_packet_hex"]
            assert al["stage_name"] == "STAGE_3_SOS"
            assert al["sos_packet_bytes"] == 26
            break
    assert sos_hex is not None

    dec = client.post("/sos/decode", json={"packet_hex": sos_hex})
    assert dec.status_code == 200 and dec.json()["crc_valid"] is True and dec.json()["stage"] == 3
    bad_hex = sos_hex[:-2] + ("00" if sos_hex[-2:] != "00" else "ff")
    assert client.post("/sos/decode", json={"packet_hex": bad_hex}).status_code == 422


def test_calibrate_history_feedback_and_websocket_live() -> None:
    client = _make_client(rate_limit_per_min=300)

    # Calibrate lock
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
        if resp.json()["action"] == "BASELINE_LOCKED":
            locked = True
            break
    assert locked

    # History populated
    hist = client.get("/users/API_USER_01/history?limit=10")
    assert hist.status_code == 200
    assert hist.json()["count"] == 10
    assert "SYNTHETIC" in hist.json()["disclaimer"].upper()

    # WebSocket live connect + send telemetry + receive fused prediction
    with client.websocket_connect("/ws/live/API_USER_01") as ws:
        hello = ws.receive_json()
        assert hello["event"] == "connected"
        assert "SYNTHETIC" in hello["disclaimer"].upper()
        ws.send_json({**NORMAL_SAMPLE, "device_id": "API_USER_01", "timestamp_sec": 2000.0})
        live = ws.receive_json()
        assert live["event"] == "predict"
        assert live["user_id"] == "API_USER_01"
        assert "alert" in live
        assert "SYNTHETIC" in live["disclaimer"].upper()


def test_mqtt_handler_normal_critical_offline_and_errors() -> None:
    published: list[tuple[str, str]] = []
    sms = MockSMSClient()
    handler = MQTTHandler(sms_client=sms, publish_fn=lambda t, m: published.append((t, m)))

    payload_no_id = {k: v for k, v in CRITICAL_SAMPLE.items() if k != "device_id"}
    out = handler.handle_message("heatguard/BAND_99/telemetry", json.dumps(payload_no_id).encode("utf-8"))
    assert out["ok"] is True
    assert out["device_id"] == "BAND_99"
    assert out["alert_topic"] == "heatguard/BAND_99/alert"
    assert out["alert_band"] == "CRITICAL_SOS"
    assert out["sms"]["status"] == "MOCK_SENT"
    assert "SYNTHETIC" in out["disclaimer"].upper()
    assert len(published) == 1

    # Offline MQTT still alerts via edge
    off = handler.handle_message(
        "heatguard/BAND_99/telemetry",
        json.dumps({**payload_no_id, "wifi_connected": False}).encode("utf-8"),
    )
    assert off["ok"] is True and off["cloud_offline"] is True and off["alert"]["sfinal"] > 0.85

    bad_json = handler.handle_message("heatguard/BAND_99/telemetry", b"corrupt")
    assert bad_json["ok"] is False and handler.error_count == 1
    bad_range = handler.handle_message(
        "heatguard/BAND_99/telemetry",
        json.dumps({**NORMAL_SAMPLE, "body_temp_c": 10.0}).encode("utf-8"),
    )
    assert bad_range["ok"] is False and handler.error_count == 2


def test_model_info_and_simulator_heldout_only() -> None:
    client = _make_client()
    mi = client.get("/model/info")
    assert mi.status_code == 200
    body = mi.json()
    assert body["selected_best_model"] == "logistic_regression"
    assert len(body["test_users"]) == 5
    assert body["edge_export"]["prediction_agreement_pct"] >= 99.0
    assert "SYNTHETIC" in body["disclaimer"].upper()

    su = client.get("/simulator/users")
    assert su.status_code == 200
    users = [u["user_id"] for u in su.json()["users"]]
    assert len(users) == 5
    assert "USER_01" not in users  # dev user must NOT be exposed for simulator replay

    rows = client.get(f"/simulator/users/{users[0]}/rows?limit=5")
    assert rows.status_code == 200
    assert len(rows.json()["rows"]) == 5
    assert "SYNTHETIC" in rows.json()["disclaimer"].upper()

    # Dev user rejected
    assert client.get("/simulator/users/USER_01/rows").status_code == 422
