"""Unified Cloud API for HeatGuard AI.

Merges Repo B's strict 5-feature validation, Starlette/FastAPI dual runtime,
EdgeMLP (scalers loaded from `models/scalers.json`), and mock SMS with Repo A's
personal calibration, verified-only feedback logging, per-user state inspection/reset,
and 26-byte CRC-16 SOS packet decoding — persisted in SQLite (`backend/database/store.py`).

Uses FastAPI when installed (`fastapi` + `pydantic`), otherwise cleanly falls back
to Starlette ASGI with identical routes, validation, and disclaimer contract.

Run locally:
    uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any, Literal

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from backend.common import (
    DEFAULT_CLOUD_MODEL_PATH,
    DEFAULT_EDGE_MODEL_PATH,
    DEFAULT_SCALERS_PATH,
    FEATURE_BOUNDS,
    PROVISIONAL_PATENT_NOTE,
    REQUIRED_FEATURES,
    SYNTHETIC_DISCLAIMER,
    EdgePredictor,
    HeatGuardPredictor,
    PayloadValidationError,
    validate_calibrate_payload,
    validate_feedback_payload,
    validate_predict_payload,
    validate_sos_decode_payload,
    validate_user_id,
)
from backend.database.store import DEFAULT_DB_PATH, StateStore
from backend.services.calibration import (
    CalibrationConfig,
    PersonalCalibrationEngine,
    SensorSample,
    UserProfile,
)
from backend.services.feedback import record_feedback_event
from backend.sms_mock import MockSMSClient
from ml.alert_engine import AlertEngine, AlertEngineState, AlertInput, unpack_sos_packet

OPTIONAL_MONITOR_FIELDS: frozenset[str] = frozenset(
    {
        "user_id",
        "timestamp_sec",
        "cloud_latency_sec",
        "wifi_connected",
        "early_drift",
        "fall_detected",
        "cancel_pressed",
        "gps_fix",
        "latitude",
        "longitude",
        "satellites",
        "battery_pct",
    }
)


def _cors_origins() -> list[str]:
    raw = os.environ.get("HEATGUARD_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return [o.strip() for o in raw.split(",") if o.strip()]


class HeatGuardRuntime:
    """Shared stateful runtime used by both Starlette and FastAPI app builders."""

    def __init__(
        self,
        cloud_model_path: Path = DEFAULT_CLOUD_MODEL_PATH,
        edge_model_path: Path = DEFAULT_EDGE_MODEL_PATH,
        scalers_path: Path = DEFAULT_SCALERS_PATH,
        db_path: Path | str = DEFAULT_DB_PATH,
        sms_client: MockSMSClient | None = None,
    ) -> None:
        self.cloud_predictor = HeatGuardPredictor(cloud_model_path)
        self.edge_predictor = EdgePredictor(edge_model_path, scalers_path)
        self.store = StateStore(db_path)
        self.sms = sms_client if sms_client is not None else MockSMSClient()
        self.cal_cfg = CalibrationConfig.from_yaml()
        self._cal_engines: dict[str, PersonalCalibrationEngine] = {}
        self._alert_engines: dict[str, AlertEngine] = {}

    def get_cal_engine(self, user_id: str) -> PersonalCalibrationEngine:
        if user_id not in self._cal_engines:
            raw = self.store.load_profile(user_id)
            prof = UserProfile.from_dict(raw) if raw is not None else UserProfile(user_id=user_id)
            self._cal_engines[user_id] = PersonalCalibrationEngine(
                user_id=user_id,
                config=self.cal_cfg,
                predictor=self.cloud_predictor,
                profile=prof,
            )
        return self._cal_engines[user_id]

    def get_alert_engine(self, user_id: str) -> AlertEngine:
        if user_id not in self._alert_engines:
            raw = self.store.load_alert_state(user_id)
            state = AlertEngineState(**raw) if raw is not None else AlertEngineState()
            self._alert_engines[user_id] = AlertEngine(state=state)
        return self._alert_engines[user_id]

    def health_payload(self, framework: str) -> dict[str, Any]:
        return {
            "status": "ok",
            "framework": framework,
            "cloud_model": self.cloud_predictor.model_name,
            "edge_model": self.edge_predictor.model_name,
            "features": list(self.cloud_predictor.features),
            "sms_mode": "mock_no_credentials",
            "storage": "sqlite",
            "patent_status": "PROVISIONAL",
            "patent_note": PROVISIONAL_PATENT_NOTE,
            "disclaimer": SYNTHETIC_DISCLAIMER,
        }

    def get_user_payload(self, user_id: str) -> dict[str, Any]:
        uid = validate_user_id(user_id)
        cal = self.get_cal_engine(uid)
        ale = self.get_alert_engine(uid)
        fb = self.store.list_feedback(user_id=uid)
        return {
            "user_id": uid,
            "profile": {
                "state": cal.profile.state,
                "hr_baseline_bpm": cal.profile.hr_baseline_bpm,
                "body_temp_baseline_c": cal.profile.body_temp_baseline_c,
                "valid_rest_sec_collected": cal.profile.valid_rest_sec_collected,
                "calibrated_at_utc": cal.profile.calibrated_at_utc,
            },
            "alert_state": {
                "current_stage": int(ale.state.current_stage),
                "offset": round(float(ale.state.offset), 5),
                "deadman_active": bool(ale.state.deadman_active),
                "sos_sent_for_episode": bool(ale.state.sos_sent_for_episode),
                "sos_seq_num": int(ale.state.sos_seq_num),
            },
            "feedback_count": len(fb),
            "eligible_feedback_count": sum(1 for r in fb if r["eligible_for_retrain"]),
            "disclaimer": SYNTHETIC_DISCLAIMER,
        }

    def reset_user_payload(self, user_id: str) -> dict[str, Any]:
        uid = validate_user_id(user_id)
        self._cal_engines.pop(uid, None)
        self._alert_engines.pop(uid, None)
        self.store.reset_user(uid)
        return {"user_id": uid, "reset": True, "disclaimer": SYNTHETIC_DISCLAIMER}

    def calibrate_payload(self, body: Any) -> dict[str, Any]:
        parsed = validate_calibrate_payload(body)
        uid = parsed["user_id"]
        cal = self.get_cal_engine(uid)
        sample = SensorSample(
            timestamp_sec=parsed["timestamp_sec"],
            body_temp_c=parsed["body_temp_c"],
            ambient_temp_c=parsed["ambient_temp_c"],
            temp_rise_rate_c_per_min=parsed["temp_rise_rate_c_per_min"],
            heart_rate_bpm=parsed["heart_rate_bpm"],
            imu_std_g=parsed["imu_std_g"],
            gps_speed_kmh=parsed["gps_speed_kmh"],
            activity_state=parsed["activity_state"],
        )
        result = cal.ingest(sample)
        self.store.save_profile(uid, cal.profile.to_dict())
        return {"user_id": uid, **result, "patent_status": "PROVISIONAL", "disclaimer": SYNTHETIC_DISCLAIMER}

    def predict_payload(self, body: Any) -> dict[str, Any]:
        if not isinstance(body, dict):
            raise PayloadValidationError("Request body must be a JSON object.")

        # Split core 5-feature telemetry from optional alert/fusion fields; reject everything else (incl. leakage!).
        core_body = {k: v for k, v in body.items() if k not in OPTIONAL_MONITOR_FIELDS}
        device_id, x_row, parsed = validate_predict_payload(core_body)

        monitor_opts = {k: v for k, v in body.items() if k in OPTIONAL_MONITOR_FIELDS}
        wifi_connected = bool(monitor_opts.get("wifi_connected", True))
        if not isinstance(monitor_opts.get("wifi_connected", True), bool):
            raise PayloadValidationError("wifi_connected must be boolean.")

        p_edge = self.edge_predictor.predict_proba(x_row)
        cloud_res = self.cloud_predictor.predict(x_row) if wifi_connected else None

        sms_receipt = None
        if cloud_res is not None and cloud_res["sms_should_trigger"]:
            sms_receipt = self.sms.send_alert(device_id, cloud_res["alert_band"], cloud_res["probability"])

        alert_summary: dict[str, Any] | None = None
        if "timestamp_sec" in monitor_opts or "user_id" in monitor_opts:
            uid = validate_user_id(str(monitor_opts.get("user_id", device_id)))
            ts = float(monitor_opts.get("timestamp_sec", 0.0))
            lat = monitor_opts.get("latitude")
            lon = monitor_opts.get("longitude")
            ale = self.get_alert_engine(uid)
            dec = ale.step(
                AlertInput(
                    timestamp_s=ts,
                    p_edge=p_edge,
                    p_cloud=cloud_res["probability"] if cloud_res is not None else None,
                    core_temp_c=parsed["body_temp_c"],
                    heart_rate_bpm=parsed["heart_rate_bpm"],
                    cloud_latency_sec=float(monitor_opts.get("cloud_latency_sec", 0.4)),
                    wifi_connected=wifi_connected,
                    early_drift=bool(monitor_opts.get("early_drift", False)),
                    fall_detected=bool(monitor_opts.get("fall_detected", False)),
                    cancel_pressed=bool(monitor_opts.get("cancel_pressed", False)),
                    gps_fix=bool(monitor_opts.get("gps_fix", False)),
                    latitude=float(lat) if lat is not None else None,
                    longitude=float(lon) if lon is not None else None,
                    satellites=int(monitor_opts.get("satellites", 0)),
                    battery_pct=int(monitor_opts.get("battery_pct", 100)),
                )
            )
            self.store.save_alert_state(uid, dataclasses.asdict(ale.state))
            alert_summary = {
                "sfinal": round(float(dec.sfinal), 5),
                "alpha": round(float(dec.alpha), 4) if dec.alpha is not None else None,
                "cloud_offline": bool(dec.cloud_offline),
                "offset": round(float(dec.offset), 5),
                "candidate_stage": int(dec.candidate_stage),
                "stage": int(dec.stage),
                "stage_name": dec.stage.name,
                "deadman_active": bool(dec.deadman_active),
                "deadman_remaining_sec": round(float(dec.deadman_remaining_sec), 2),
                "cancelled": bool(dec.cancelled),
                "sos_triggered": bool(dec.sos_triggered),
                "sos_packet_hex": dec.sos_packet.hex() if dec.sos_packet is not None else None,
                "sos_packet_bytes": len(dec.sos_packet) if dec.sos_packet is not None else 0,
            }

        resp: dict[str, Any] = {
            "device_id": device_id,
            "cloud_model": self.cloud_predictor.model_name,
            "p_edge": round(p_edge, 6),
            "elevated_risk": cloud_res["elevated_risk"] if cloud_res is not None else int(p_edge >= 0.50),
            "probability": cloud_res["probability"] if cloud_res is not None else p_edge,
            "alert_band": cloud_res["alert_band"] if cloud_res is not None else ("CRITICAL_SOS" if p_edge >= 0.85 else "HIGH_HEAT_EXHAUSTION" if p_edge >= 0.65 else "CAUTION" if p_edge >= 0.40 else "NORMAL"),
            "sms_should_trigger": cloud_res["sms_should_trigger"] if cloud_res is not None else (p_edge >= 0.85),
            "cloud_offline": not wifi_connected,
            "sms": sms_receipt,
            "alert": alert_summary,
            "disclaimer": SYNTHETIC_DISCLAIMER,
        }
        return resp

    def feedback_payload(self, body: Any) -> dict[str, Any]:
        parsed = validate_feedback_payload(body)
        uid = parsed["user_id"]
        cal = self.get_cal_engine(uid)
        hr_base = float(
            parsed["hr_baseline_bpm"]
            if parsed["hr_baseline_bpm"] is not None
            else (cal.profile.hr_baseline_bpm if cal.profile.hr_baseline_bpm is not None else 67.0)
        )
        sample = SensorSample(
            timestamp_sec=parsed["timestamp_sec"],
            body_temp_c=parsed["body_temp_c"],
            ambient_temp_c=parsed["ambient_temp_c"],
            temp_rise_rate_c_per_min=parsed["temp_rise_rate_c_per_min"],
            heart_rate_bpm=parsed["heart_rate_bpm"],
            imu_std_g=parsed["imu_std_g"],
            gps_speed_kmh=parsed["gps_speed_kmh"],
            activity_state=parsed["activity_state"],
        )
        rec = record_feedback_event(
            user_id=uid,
            sample=sample,
            hr_baseline_bpm=hr_base,
            model_pred_class=parsed["model_pred_class"],
            label_source=parsed["label_source"],
            user_feedback=parsed["user_feedback"],
            store=self.store,
        )
        return {**rec, "disclaimer": SYNTHETIC_DISCLAIMER}

    def decode_sos_payload(self, body: Any) -> dict[str, Any]:
        packet_hex = validate_sos_decode_payload(body)
        try:
            raw = bytes.fromhex(packet_hex)
            decoded = unpack_sos_packet(raw)
        except ValueError as exc:
            raise PayloadValidationError(str(exc)) from exc
        decoded["stage"] = int(decoded["stage"])
        decoded["patent_status"] = "PROVISIONAL"
        decoded["disclaimer"] = SYNTHETIC_DISCLAIMER
        return decoded


def create_starlette_app(
    cloud_model_path: Path = DEFAULT_CLOUD_MODEL_PATH,
    edge_model_path: Path = DEFAULT_EDGE_MODEL_PATH,
    scalers_path: Path = DEFAULT_SCALERS_PATH,
    db_path: Path | str = DEFAULT_DB_PATH,
    sms_client: MockSMSClient | None = None,
) -> Starlette:
    runtime = HeatGuardRuntime(cloud_model_path, edge_model_path, scalers_path, db_path, sms_client)

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(runtime.health_payload("starlette_fallback"))

    async def get_user(request: Request) -> JSONResponse:
        try:
            return JSONResponse(runtime.get_user_payload(request.path_params["user_id"]))
        except PayloadValidationError as exc:
            return JSONResponse({"error": str(exc), "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=422)

    async def reset_user(request: Request) -> JSONResponse:
        try:
            return JSONResponse(runtime.reset_user_payload(request.path_params["user_id"]))
        except PayloadValidationError as exc:
            return JSONResponse({"error": str(exc), "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=422)

    async def _json_endpoint(request: Request, handler) -> JSONResponse:
        try:
            body = await request.json()
        except (json.JSONDecodeError, ValueError):
            return JSONResponse({"error": "Invalid JSON body.", "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=422)
        try:
            return JSONResponse(handler(body))
        except PayloadValidationError as exc:
            return JSONResponse({"error": str(exc), "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=422)

    async def calibrate(request: Request) -> JSONResponse:
        return await _json_endpoint(request, runtime.calibrate_payload)

    async def predict(request: Request) -> JSONResponse:
        return await _json_endpoint(request, runtime.predict_payload)

    async def feedback(request: Request) -> JSONResponse:
        return await _json_endpoint(request, runtime.feedback_payload)

    async def decode_sos(request: Request) -> JSONResponse:
        return await _json_endpoint(request, runtime.decode_sos_payload)

    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=_cors_origins(),
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )
    ]
    app = Starlette(
        middleware=middleware,
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/users/{user_id}", get_user, methods=["GET"]),
            Route("/users/{user_id}/reset", reset_user, methods=["POST"]),
            Route("/calibrate", calibrate, methods=["POST"]),
            Route("/predict", predict, methods=["POST"]),
            Route("/feedback", feedback, methods=["POST"]),
            Route("/sos/decode", decode_sos, methods=["POST"]),
        ],
    )
    app.state.runtime = runtime
    return app


def create_fastapi_app(
    cloud_model_path: Path = DEFAULT_CLOUD_MODEL_PATH,
    edge_model_path: Path = DEFAULT_EDGE_MODEL_PATH,
    scalers_path: Path = DEFAULT_SCALERS_PATH,
    db_path: Path | str = DEFAULT_DB_PATH,
    sms_client: MockSMSClient | None = None,
) -> Any:
    """Create FastAPI app with Pydantic schemas (used when `fastapi` + `pydantic` are installed)."""
    from fastapi import FastAPI, HTTPException  # type: ignore
    from fastapi.middleware.cors import CORSMiddleware as FastAPICORS  # type: ignore
    from pydantic import BaseModel, ConfigDict, Field  # type: ignore

    runtime = HeatGuardRuntime(cloud_model_path, edge_model_path, scalers_path, db_path, sms_client)
    ActivityType = Literal["Resting", "Walking", "Outdoor_Work", "Running"]

    class CalibrateRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        user_id: str = Field(..., min_length=1, max_length=64)
        timestamp_sec: float = Field(..., ge=0.0)
        body_temp_c: float = Field(..., ge=FEATURE_BOUNDS["body_temp_c"][0], le=FEATURE_BOUNDS["body_temp_c"][1])
        ambient_temp_c: float = Field(..., ge=FEATURE_BOUNDS["ambient_temp_c"][0], le=FEATURE_BOUNDS["ambient_temp_c"][1])
        temp_rise_rate_c_per_min: float = Field(default=0.0, ge=FEATURE_BOUNDS["temp_rise_rate_c_per_min"][0], le=FEATURE_BOUNDS["temp_rise_rate_c_per_min"][1])
        heart_rate_bpm: float = Field(..., ge=FEATURE_BOUNDS["heart_rate_bpm"][0], le=FEATURE_BOUNDS["heart_rate_bpm"][1])
        imu_std_g: float = Field(default=0.02, ge=0.0, le=20.0)
        gps_speed_kmh: float = Field(default=0.0, ge=0.0, le=30.0)
        activity_state: ActivityType = "Resting"

    class PredictRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        device_id: str = Field(default="UNKNOWN_DEVICE", min_length=1, max_length=64)
        body_temp_c: float = Field(..., ge=FEATURE_BOUNDS["body_temp_c"][0], le=FEATURE_BOUNDS["body_temp_c"][1])
        ambient_temp_c: float = Field(..., ge=FEATURE_BOUNDS["ambient_temp_c"][0], le=FEATURE_BOUNDS["ambient_temp_c"][1])
        temp_rise_rate_c_per_min: float = Field(..., ge=FEATURE_BOUNDS["temp_rise_rate_c_per_min"][0], le=FEATURE_BOUNDS["temp_rise_rate_c_per_min"][1])
        heart_rate_bpm: float = Field(..., ge=FEATURE_BOUNDS["heart_rate_bpm"][0], le=FEATURE_BOUNDS["heart_rate_bpm"][1])
        hr_delta_bpm: float = Field(..., ge=FEATURE_BOUNDS["hr_delta_bpm"][0], le=FEATURE_BOUNDS["hr_delta_bpm"][1])
        user_id: str | None = Field(default=None, min_length=1, max_length=64)
        timestamp_sec: float | None = Field(default=None, ge=0.0)
        cloud_latency_sec: float = Field(default=0.4, ge=0.0, le=30.0)
        wifi_connected: bool = True
        early_drift: bool = False
        fall_detected: bool = False
        cancel_pressed: bool = False
        gps_fix: bool = False
        latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
        longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
        satellites: int = Field(default=0, ge=0, le=64)
        battery_pct: int = Field(default=100, ge=0, le=100)

    class FeedbackRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        user_id: str = Field(..., min_length=1, max_length=64)
        timestamp_sec: float = Field(..., ge=0.0)
        body_temp_c: float = Field(..., ge=FEATURE_BOUNDS["body_temp_c"][0], le=FEATURE_BOUNDS["body_temp_c"][1])
        ambient_temp_c: float = Field(..., ge=FEATURE_BOUNDS["ambient_temp_c"][0], le=FEATURE_BOUNDS["ambient_temp_c"][1])
        temp_rise_rate_c_per_min: float = Field(..., ge=FEATURE_BOUNDS["temp_rise_rate_c_per_min"][0], le=FEATURE_BOUNDS["temp_rise_rate_c_per_min"][1])
        heart_rate_bpm: float = Field(..., ge=FEATURE_BOUNDS["heart_rate_bpm"][0], le=FEATURE_BOUNDS["heart_rate_bpm"][1])
        hr_baseline_bpm: float | None = Field(default=None, ge=40.0, le=120.0)
        imu_std_g: float = Field(default=0.05, ge=0.0, le=20.0)
        gps_speed_kmh: float = Field(default=0.0, ge=0.0, le=30.0)
        activity_state: ActivityType = "Resting"
        model_pred_class: int = Field(..., ge=0, le=3)
        label_source: Literal["human_verified", "auto_model_prediction"]
        user_feedback: str | None = None

    class DecodeSOSRequest(BaseModel):
        model_config = ConfigDict(extra="forbid")
        packet_hex: str = Field(..., min_length=52, max_length=52)

    app = FastAPI(title="HeatGuard AI Cloud API", version="1.0.0")
    app.add_middleware(FastAPICORS, allow_origins=_cors_origins(), allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["*"])

    @app.get("/health")
    def health() -> dict[str, Any]:
        return runtime.health_payload("fastapi")

    @app.get("/users/{user_id}")
    def get_user(user_id: str) -> dict[str, Any]:
        try:
            return runtime.get_user_payload(user_id)
        except PayloadValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/users/{user_id}/reset")
    def reset_user(user_id: str) -> dict[str, Any]:
        try:
            return runtime.reset_user_payload(user_id)
        except PayloadValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/calibrate")
    def calibrate(req: CalibrateRequest) -> dict[str, Any]:
        try:
            return runtime.calibrate_payload(req.model_dump())
        except PayloadValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        try:
            return runtime.predict_payload(req.model_dump(exclude_none=True))
        except PayloadValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/feedback")
    def feedback(req: FeedbackRequest) -> dict[str, Any]:
        try:
            return runtime.feedback_payload(req.model_dump())
        except PayloadValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/sos/decode")
    def decode_sos(req: DecodeSOSRequest) -> dict[str, Any]:
        try:
            return runtime.decode_sos_payload(req.model_dump())
        except PayloadValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    app.state.runtime = runtime
    return app


def create_app(
    cloud_model_path: Path = DEFAULT_CLOUD_MODEL_PATH,
    edge_model_path: Path = DEFAULT_EDGE_MODEL_PATH,
    scalers_path: Path = DEFAULT_SCALERS_PATH,
    db_path: Path | str = DEFAULT_DB_PATH,
    sms_client: MockSMSClient | None = None,
) -> Any:
    """Prefer FastAPI when installed; fall back cleanly to Starlette ASGI."""
    try:
        import fastapi  # type: ignore  # noqa: F401
        import pydantic  # type: ignore  # noqa: F401

        return create_fastapi_app(cloud_model_path, edge_model_path, scalers_path, db_path, sms_client)
    except ImportError:
        return create_starlette_app(cloud_model_path, edge_model_path, scalers_path, db_path, sms_client)


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
