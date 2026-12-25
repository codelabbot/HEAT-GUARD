"""Mock SMS alert dispatcher for HeatGuard AI (ZERO real credentials, local-only)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

logger = logging.getLogger("heatguard.sms_mock")


@dataclass(frozen=True)
class MockSMSRecord:
    """In-memory record of a simulated SMS alert."""

    timestamp_utc: str
    recipient_label: str
    device_id: str
    alert_band: str
    probability: float
    message: str


@dataclass
class MockSMSClient:
    """Credential-free mock SMS sender that logs and records messages locally."""

    sent_messages: list[MockSMSRecord] = field(default_factory=list)

    def send_alert(
        self,
        device_id: str,
        alert_band: str,
        probability: float,
        recipient_label: str = "MOCK_EMERGENCY_CONTACT",
    ) -> dict[str, Any]:
        ts = datetime.now(timezone.utc).isoformat()
        msg = (
            f"[MOCK SMS — NO REAL MESSAGE SENT] HeatGuard AI alert for {device_id}: "
            f"band={alert_band}, elevated_risk_prob={probability:.3f}. "
            f"Synthetic demo only."
        )
        rec = MockSMSRecord(
            timestamp_utc=ts,
            recipient_label=recipient_label,
            device_id=device_id,
            alert_band=alert_band,
            probability=float(probability),
            message=msg,
        )
        self.sent_messages.append(rec)
        logger.info("%s", msg)
        return {
            "status": "MOCK_SENT",
            "credentials_used": False,
            "recipient_label": recipient_label,
            "device_id": device_id,
            "alert_band": alert_band,
            "timestamp_utc": ts,
            "message": msg,
        }
