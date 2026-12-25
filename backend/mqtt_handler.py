"""Local-broker MQTT telemetry handler for HeatGuard AI.

Subscribes to `heatguard/+/telemetry`, validates the exact 5-feature payload,
runs the canonical cloud model (`models/logistic_regression.joblib`), publishes
JSON alerts to `heatguard/{device_id}/alert`, and triggers the credential-free
MockSMSClient on `CRITICAL_SOS` (>= 0.85).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from backend.common import (
    DEFAULT_CLOUD_MODEL_PATH,
    SYNTHETIC_DISCLAIMER,
    HeatGuardPredictor,
    PayloadValidationError,
    validate_predict_payload,
)
from backend.sms_mock import MockSMSClient

PublishFn = Callable[[str, str], Any]


class MQTTHandler:
    """Stateful MQTT telemetry processor with local validation, scoring, and mock SMS."""

    def __init__(
        self,
        model_path: Path = DEFAULT_CLOUD_MODEL_PATH,
        sms_client: MockSMSClient | None = None,
        publish_fn: PublishFn | None = None,
    ) -> None:
        self.predictor = HeatGuardPredictor(model_path)
        self.sms = sms_client if sms_client is not None else MockSMSClient()
        self.publish_fn = publish_fn
        self.processed_count = 0
        self.error_count = 0
        self.published_events: list[tuple[str, dict[str, Any]]] = []

    def handle_message(self, topic: str, payload_bytes: bytes | str) -> dict[str, Any]:
        """Validate one MQTT telemetry message, score it, emit alert, and trigger mock SMS."""
        try:
            text = payload_bytes.decode("utf-8") if isinstance(payload_bytes, (bytes, bytearray)) else str(payload_bytes)
            body = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            self.error_count += 1
            return {"ok": False, "topic": topic, "error": f"Invalid JSON payload: {exc}", "disclaimer": SYNTHETIC_DISCLAIMER}

        parts = topic.split("/")
        if isinstance(body, dict) and "device_id" not in body and len(parts) == 3 and parts[0] == "heatguard":
            body = {**body, "device_id": parts[1]}

        try:
            device_id, x_row, _ = validate_predict_payload(body)
        except PayloadValidationError as exc:
            self.error_count += 1
            return {"ok": False, "topic": topic, "error": str(exc), "disclaimer": SYNTHETIC_DISCLAIMER}

        pred = self.predictor.predict(x_row)
        sms_receipt = None
        if pred["sms_should_trigger"]:
            sms_receipt = self.sms.send_alert(device_id, pred["alert_band"], pred["probability"])

        alert_topic = f"heatguard/{device_id}/alert"
        out_msg: dict[str, Any] = {
            "ok": True,
            "device_id": device_id,
            "source_topic": topic,
            "alert_topic": alert_topic,
            "cloud_model": self.predictor.model_name,
            **pred,
            "sms": sms_receipt,
            "disclaimer": SYNTHETIC_DISCLAIMER,
        }
        self.processed_count += 1
        self.published_events.append((alert_topic, out_msg))
        if self.publish_fn is not None:
            self.publish_fn(alert_topic, json.dumps(out_msg))
        return out_msg


def run_local_broker_client(
    broker_host: str = "127.0.0.1",
    broker_port: int = 1883,
    topic: str = "heatguard/+/telemetry",
    model_path: Path = DEFAULT_CLOUD_MODEL_PATH,
) -> None:
    """Connect to a LOCAL MQTT broker (requires `paho-mqtt` and local broker)."""
    import paho.mqtt.client as mqtt  # type: ignore

    client = mqtt.Client()
    handler = MQTTHandler(model_path=model_path, publish_fn=lambda t, m: client.publish(t, m))

    def on_connect(c: Any, _userdata: Any, _flags: Any, rc: int) -> None:
        if rc == 0:
            c.subscribe(topic)
        else:
            raise RuntimeError(f"MQTT connect failed with code {rc}")

    def on_message(_c: Any, _userdata: Any, msg: Any) -> None:
        handler.handle_message(msg.topic, msg.payload)

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(broker_host, broker_port, keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    run_local_broker_client()
