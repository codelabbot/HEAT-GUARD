"""Unified Cloud API for HeatGuard AI.

Features:
- Uses FastAPI + Pydantic when installed; Starlette ASGI fallback active in offline sandbox.
- SQLite persistence via SQLAlchemy 2.0 when installed, stdlib sqlite3 fallback otherwise.
- ONE AlertEngine (`ml.alert_engine.AlertEngine`) for all edge/cloud fusion and alert stages.
- Cloud/network failure fallback: EdgeMLP + AlertEngine still alert when cloud is down or throws.
- Missing non-core sensors imputed from train-only medians (flagged); missing body_temp_c or
  skin_temp stand-in rejected with HTTP 422.
- Safety floor guard: user feedback NEVER lowers/weakens thresholds below the fixed floor.
- Security: env-based API key auth (zero hardcoded secrets), sliding-window rate limiting,
  structured request logging, CORS, and mock SMS (no real credentials).
- Endpoints: /health, /predict, /calibrate, /feedback, /users/{id}, /users/{id}/history,
  /users/{id}/reset, /sos/decode, and WebSocket /ws/live/{id}.
- Rule 1: synthetic dataset disclaimer included on EVERY HTTP and WebSocket payload.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from backend.common import (
    DEFAULT_CLOUD_MODEL_PATH,
    DEFAULT_EDGE_MODEL_PATH,
    DEFAULT_SCALERS_PATH,
    FEATURE_BOUNDS,
    PROVISIONAL_PATENT_NOTE,
    SYNTHETIC_DISCLAIMER,
    EdgePredictor,
    HeatGuardPredictor,
    PayloadValidationError,
    classify_alert_band,
    load_train_medians,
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
from backend.services.safety import SafetyThresholds, apply_feedback_threshold_guard
from backend.services.security import (
    SlidingWindowRateLimiter,
    load_api_keys_from_env,
    log_request,
    verify_api_key,
)
from backend.sms_mock import MockSMSClient
from ml.alert_engine import AlertEngine, AlertEngineState, AlertInput, AlertStage, unpack_sos_packet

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


class LiveConnectionManager:
    """In-memory per-user WebSocket broadcaster for `/ws/live/{user_id}`."""

    def __init__(self) -> None:
        self._subs: dict[str, list[WebSocket]] = {}

    async def connect(self, user_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self._subs.setdefault(user_id, []).append(ws)

    def disconnect(self, user_id: str, ws: WebSocket) -> None:
        conns = self._subs.get(user_id, [])
        if ws in conns:
            conns.remove(ws)
        if not conns and user_id in self._subs:
            del self._subs[user_id]

    async def broadcast(self, user_id: str, message: dict[str, Any]) -> None:
        conns = list(self._subs.get(user_id, []))
        for ws in conns:
            try:
                await ws.send_json(message)
            except Exception:
                self.disconnect(user_id, ws)


class HeatGuardRuntime:
    """Shared stateful runtime used by Starlette, FastAPI, WebSocket, and MQTT."""

    def __init__(
        self,
        cloud_model_path: Path = DEFAULT_CLOUD_MODEL_PATH,
        edge_model_path: Path = DEFAULT_EDGE_MODEL_PATH,
        scalers_path: Path = DEFAULT_SCALERS_PATH,
        db_path: Path | str = DEFAULT_DB_PATH,
        sms_client: MockSMSClient | None = None,
        api_keys: frozenset[str] | set[str] | None = None,
        require_auth: bool | None = None,
        rate_limit_per_min: int | None = None,
        simulate_cloud_failure: bool = False,
    ) -> None:
        self.cloud_predictor = HeatGuardPredictor(cloud_model_path)
        self.edge_predictor = EdgePredictor(edge_model_path, scalers_path)
        self.train_medians = load_train_medians(scalers_path)
        self.store = StateStore(db_path)
        self.sms = sms_client if sms_client is not None else MockSMSClient()
        self.cal_cfg = CalibrationConfig.from_yaml()
        self.safety_thresholds = SafetyThresholds()
        self.simulate_cloud_failure = simulate_cloud_failure
        self.ws_manager = LiveConnectionManager()

        env_keys = load_api_keys_from_env()
        self.api_keys = frozenset(api_keys) if api_keys is not None else env_keys
        if require_auth is None:
            self.require_auth = os.environ.get("HEATGUARD_REQUIRE_AUTH", "").lower() in {"1", "true", "yes"} or bool(self.api_keys)
        else:
            self.require_auth = bool(require_auth)

        rpm = rate_limit_per_min if rate_limit_per_min is not None else int(os.environ.get("HEATGUARD_RATE_LIMIT_PER_MIN", "120"))
        self.rate_limiter = SlidingWindowRateLimiter(max_requests=rpm, window_sec=60.0)

        self._cal_engines: dict[str, PersonalCalibrationEngine] = {}
        self._alert_engines: dict[str, AlertEngine] = {}
        self._sim_cache: tuple[list[str], dict[str, list[dict[str, Any]]]] | None = None

    def _load_simulator_data(self) -> tuple[list[str], dict[str, list[dict[str, Any]]]]:
        if self._sim_cache is not None:
            return self._sim_cache
        import pandas as pd  # local import keeps startup lean

        root = Path(__file__).resolve().parents[1]
        splits = json.loads((root / "data" / "processed" / "splits.json").read_text(encoding="utf-8"))
        test_users: list[str] = list(splits["test_users"])
        df = pd.read_excel(root / "data" / "raw" / "heat_stroke_band__GOOD_dataset.xlsx", sheet_name="Sensor_Dataset")
        df_test = df[df["user_id"].isin(test_users)].sort_values(["user_id", "timestamp", "record_id"])
        by_user: dict[str, list[dict[str, Any]]] = {}
        for uid in test_users:
            sub = df_test[df_test["user_id"] == uid]
            rows: list[dict[str, Any]] = []
            for _, r in sub.iterrows():
                rows.append(
                    {
                        "record_id": int(r["record_id"]),
                        "timestamp": str(r["timestamp"]),
                        "body_temp_c": float(r["body_temp_c"]),
                        "ambient_temp_c": float(r["ambient_temp_c"]),
                        "temp_rise_rate_c_per_min": float(r["temp_rise_rate_c_per_min"]),
                        "heart_rate_bpm": float(r["heart_rate_bpm"]),
                        "hr_delta_bpm": float(r["hr_delta_bpm"]),
                        "activity_state": str(r["activity_state"]),
                        "gps_fix": int(r["gps_satellites"]) >= 4,
                        "latitude": float(r["gps_latitude"]),
                        "longitude": float(r["gps_longitude"]),
                        "satellites": int(r["gps_satellites"]),
                        "battery_pct": int(r["battery_percent"]),
                        "dataset_label_audit_only": int(r["heat_stroke_risk_label"]),
                    }
                )
            by_user[uid] = rows
        self._sim_cache = (test_users, by_user)
        return self._sim_cache

    def model_info_payload(self) -> dict[str, Any]:
        root = Path(__file__).resolve().parents[1]
        metrics = json.loads((root / "reports" / "metrics_summary.json").read_text(encoding="utf-8"))
        edge = json.loads((root / "reports" / "edge_export_summary.json").read_text(encoding="utf-8"))
        rob_path = root / "reports" / "robustness_and_running_audit.json"
        robustness = json.loads(rob_path.read_text(encoding="utf-8")) if rob_path.exists() else None
        return {
            "selected_best_model": metrics["selected_best_model"],
            "selection_details": metrics.get("selection_details"),
            "feature_names": metrics["feature_names"],
            "excluded_columns": metrics["excluded_columns"],
            "dev_users": metrics["dev_users"],
            "test_users": metrics["test_users"],
            "dev_rows": metrics["dev_rows"],
            "test_rows": metrics["test_rows"],
            "lgbm_available": metrics.get("lgbm_available", False),
            "time_gap_summary": metrics.get("time_gap_summary"),
            "cv_results": {k: v["agg"] for k, v in metrics["cv_results"].items()},
            "test_results": metrics["test_results"],
            "test_per_user": metrics["test_per_user"],
            "calibration": metrics["calibration"],
            "alert_bands": metrics["alert_bands"],
            "exact_shapley": metrics["exact_shapley"],
            "skin_temp_failure": metrics.get("skin_temp_failure"),
            "secondary_multiclass": metrics["secondary_multiclass"],
            "leakage_investigation": metrics["leakage_investigation"],
            "edge_export": edge,
            "noise_stress_test": robustness.get("noise_stress_test") if robustness else None,
            "patent_status": "PROVISIONAL",
            "patent_note": PROVISIONAL_PATENT_NOTE,
            "disclaimer": SYNTHETIC_DISCLAIMER,
        }

    def simulator_users_payload(self) -> dict[str, Any]:
        users, by_user = self._load_simulator_data()
        return {
            "users": [{"user_id": u, "row_count": len(by_user[u])} for u in users],
            "note": "Held-out test users ONLY (never used during training, tuning, or scaler fitting).",
            "disclaimer": SYNTHETIC_DISCLAIMER,
        }

    def simulator_rows_payload(self, user_id: str, limit: int = 250) -> dict[str, Any]:
        uid = validate_user_id(user_id)
        users, by_user = self._load_simulator_data()
        if uid not in users:
            raise PayloadValidationError(f"User '{uid}' is not a held-out test user. Allowed: {users}")
        rows = by_user[uid][: max(1, min(int(limit), 500))]
        return {
            "user_id": uid,
            "total_rows": len(by_user[uid]),
            "rows": rows,
            "disclaimer": SYNTHETIC_DISCLAIMER,
        }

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
            "storage_backend": self.store.backend_engine,
            "auth_enabled": self.require_auth,
            "sms_mode": "mock_no_credentials",
            "safety_floors": dataclasses.asdict(self.safety_thresholds),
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
                "current_stage_name": AlertStage(int(ale.state.current_stage)).name,
                "offset": round(float(ale.state.offset), 5),
                "deadman_active": bool(ale.state.deadman_active),
                "sos_sent_for_episode": bool(ale.state.sos_sent_for_episode),
                "sos_seq_num": int(ale.state.sos_seq_num),
            },
            "safety_floors": dataclasses.asdict(self.safety_thresholds),
            "feedback_count": len(fb),
            "eligible_feedback_count": sum(1 for r in fb if r["eligible_for_retrain"]),
            "disclaimer": SYNTHETIC_DISCLAIMER,
        }

    def get_user_history_payload(self, user_id: str, limit: int = 100) -> dict[str, Any]:
        uid = validate_user_id(user_id)
        events = self.store.get_history(uid, limit=limit)
        return {
            "user_id": uid,
            "count": len(events),
            "history": events,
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
        self.store.append_history(uid, "calibrate", result)
        return {"user_id": uid, **result, "patent_status": "PROVISIONAL", "disclaimer": SYNTHETIC_DISCLAIMER}

    def predict_payload(self, body: Any, source: str = "http") -> dict[str, Any]:
        if not isinstance(body, dict):
            raise PayloadValidationError("Request body must be a JSON object.")

        core_body = {k: v for k, v in body.items() if k not in OPTIONAL_MONITOR_FIELDS}
        device_id, x_row, parsed, imputed = validate_predict_payload(
            core_body, train_medians=self.train_medians, allow_missing_non_core=True
        )

        monitor_opts = {k: v for k, v in body.items() if k in OPTIONAL_MONITOR_FIELDS}
        wifi_val = monitor_opts.get("wifi_connected", True)
        if not isinstance(wifi_val, bool):
            raise PayloadValidationError("wifi_connected must be boolean.")
        wifi_connected = wifi_val

        # Edge inference ALWAYS runs first so edge alerts survive cloud/network outages.
        p_edge = self.edge_predictor.predict_proba(x_row)

        p_cloud: float | None = None
        cloud_error: str | None = None
        if wifi_connected:
            try:
                if self.simulate_cloud_failure:
                    raise RuntimeError("Simulated cloud inference failure")
                cloud_res = self.cloud_predictor.predict(x_row)
                p_cloud = float(cloud_res["probability"])
            except Exception as exc:
                cloud_error = str(exc)
                wifi_connected = False

        uid = validate_user_id(str(monitor_opts.get("user_id", device_id)))
        ale = self.get_alert_engine(uid)
        ts = float(monitor_opts.get("timestamp_sec", (ale.state.last_timestamp_s + 2.0) if ale.state.last_timestamp_s is not None else 0.0))
        lat = monitor_opts.get("latitude")
        lon = monitor_opts.get("longitude")

        # ONE single AlertEngine handles fusion (alpha, SFinal, offset EMA, cloud-lost) & stages.
        dec = ale.step(
            AlertInput(
                timestamp_s=ts,
                p_edge=p_edge,
                p_cloud=p_cloud,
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

        effective_prob = float(dec.sfinal)
        alert_band = classify_alert_band(effective_prob)
        sms_receipt = None
        if alert_band == "CRITICAL_SOS" or dec.sos_triggered:
            sms_receipt = self.sms.send_alert(device_id, alert_band, effective_prob)

        alert_summary: dict[str, Any] = {
            "sfinal": round(effective_prob, 5),
            "alpha": round(float(dec.alpha), 4) if dec.alpha is not None else None,
            "cloud_offline": bool(dec.cloud_offline),
            "offset": round(float(dec.offset), 5),
            "candidate_stage": int(dec.candidate_stage),
            "candidate_stage_name": dec.candidate_stage.name,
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
            "user_id": uid,
            "inputs": parsed,
            "cloud_model": self.cloud_predictor.model_name,
            "p_edge": round(p_edge, 6),
            "p_cloud": round(p_cloud, 6) if p_cloud is not None else None,
            "cloud_offline": bool(dec.cloud_offline),
            "cloud_error": cloud_error,
            "elevated_risk": int(effective_prob >= 0.50),
            "probability": effective_prob,
            "alert_band": alert_band,
            "sms_should_trigger": alert_band == "CRITICAL_SOS" or bool(dec.sos_triggered),
            "sms": sms_receipt,
            "imputed_features": imputed,
            "missing_sensor_warning": bool(imputed),
            "alert": alert_summary,
            "patent_status": "PROVISIONAL",
            "disclaimer": SYNTHETIC_DISCLAIMER,
        }
        self.store.append_history(uid, source, {"inputs": parsed, "imputed": imputed, "alert": alert_summary, "p_edge": resp["p_edge"], "p_cloud": resp["p_cloud"]})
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
        # Safety invariant: user feedback NEVER lowers/weakens alert thresholds below fixed floor.
        self.safety_thresholds = apply_feedback_threshold_guard(self.safety_thresholds, parsed["user_feedback"])
        self.store.append_history(uid, "feedback", {"eligible_for_retrain": rec["eligible_for_retrain"], "user_feedback": rec["user_feedback"]})
        return {
            **rec,
            "safety_floors_enforced": True,
            "safety_floors": dataclasses.asdict(self.safety_thresholds),
            "disclaimer": SYNTHETIC_DISCLAIMER,
        }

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


def _client_id(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _security_check(runtime: HeatGuardRuntime, request: Request) -> JSONResponse | None:
    if request.url.path == "/health" or request.method == "OPTIONS":
        return None
    if not verify_api_key(request.headers.get("X-API-Key"), runtime.api_keys, runtime.require_auth):
        return JSONResponse({"error": "Invalid or missing API key.", "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=401)
    rl = runtime.rate_limiter.check(_client_id(request))
    if not rl.allowed:
        return JSONResponse(
            {"error": "Rate limit exceeded.", "retry_after_sec": rl.retry_after_sec, "disclaimer": SYNTHETIC_DISCLAIMER},
            status_code=429,
            headers={"Retry-After": str(rl.retry_after_sec)},
        )
    return None


def create_starlette_app(
    cloud_model_path: Path = DEFAULT_CLOUD_MODEL_PATH,
    edge_model_path: Path = DEFAULT_EDGE_MODEL_PATH,
    scalers_path: Path = DEFAULT_SCALERS_PATH,
    db_path: Path | str = DEFAULT_DB_PATH,
    sms_client: MockSMSClient | None = None,
    api_keys: frozenset[str] | set[str] | None = None,
    require_auth: bool | None = None,
    rate_limit_per_min: int | None = None,
    simulate_cloud_failure: bool = False,
) -> Starlette:
    runtime = HeatGuardRuntime(
        cloud_model_path,
        edge_model_path,
        scalers_path,
        db_path,
        sms_client,
        api_keys=api_keys,
        require_auth=require_auth,
        rate_limit_per_min=rate_limit_per_min,
        simulate_cloud_failure=simulate_cloud_failure,
    )

    async def _wrap(request: Request, fn) -> JSONResponse:
        t0 = time.perf_counter()
        sec_err = _security_check(runtime, request)
        if sec_err is not None:
            log_request(request.method, request.url.path, sec_err.status_code, (time.perf_counter() - t0) * 1000.0, _client_id(request))
            return sec_err
        resp = await fn(request)
        log_request(request.method, request.url.path, resp.status_code, (time.perf_counter() - t0) * 1000.0, _client_id(request))
        return resp

    async def health(request: Request) -> JSONResponse:
        return await _wrap(request, lambda _r: _async_json(runtime.health_payload("starlette_fallback")))

    async def _async_json(data: dict[str, Any], status_code: int = 200) -> JSONResponse:
        return JSONResponse(data, status_code=status_code)

    async def get_user(request: Request) -> JSONResponse:
        async def _go(r: Request) -> JSONResponse:
            try:
                return JSONResponse(runtime.get_user_payload(r.path_params["user_id"]))
            except PayloadValidationError as exc:
                return JSONResponse({"error": str(exc), "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=422)

        return await _wrap(request, _go)

    async def get_history(request: Request) -> JSONResponse:
        async def _go(r: Request) -> JSONResponse:
            try:
                lim_raw = r.query_params.get("limit", "100")
                lim = int(lim_raw)
                return JSONResponse(runtime.get_user_history_payload(r.path_params["user_id"], limit=lim))
            except (ValueError, PayloadValidationError) as exc:
                return JSONResponse({"error": str(exc), "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=422)

        return await _wrap(request, _go)

    async def reset_user(request: Request) -> JSONResponse:
        async def _go(r: Request) -> JSONResponse:
            try:
                return JSONResponse(runtime.reset_user_payload(r.path_params["user_id"]))
            except PayloadValidationError as exc:
                return JSONResponse({"error": str(exc), "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=422)

        return await _wrap(request, _go)

    async def _json_endpoint(request: Request, handler, broadcast_event: str | None = None) -> JSONResponse:
        async def _go(r: Request) -> JSONResponse:
            try:
                body = await r.json()
            except (json.JSONDecodeError, ValueError):
                return JSONResponse({"error": "Invalid JSON body.", "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=422)
            try:
                out = handler(body)
            except PayloadValidationError as exc:
                return JSONResponse({"error": str(exc), "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=422)
            if broadcast_event and "user_id" in out:
                await runtime.ws_manager.broadcast(out["user_id"], {"event": broadcast_event, **out})
            return JSONResponse(out)

        return await _wrap(request, _go)

    async def calibrate(request: Request) -> JSONResponse:
        return await _json_endpoint(request, runtime.calibrate_payload, broadcast_event="calibrate")

    async def predict(request: Request) -> JSONResponse:
        return await _json_endpoint(request, runtime.predict_payload, broadcast_event="predict")

    async def feedback(request: Request) -> JSONResponse:
        return await _json_endpoint(request, runtime.feedback_payload, broadcast_event="feedback")

    async def decode_sos(request: Request) -> JSONResponse:
        return await _json_endpoint(request, runtime.decode_sos_payload)

    async def ws_live(websocket: WebSocket) -> None:
        raw_uid = websocket.path_params["user_id"]
        provided_key = websocket.query_params.get("api_key") or websocket.headers.get("X-API-Key")
        if not verify_api_key(provided_key, runtime.api_keys, runtime.require_auth):
            await websocket.close(code=1008)
            return
        try:
            uid = validate_user_id(raw_uid)
        except PayloadValidationError:
            await websocket.close(code=1008)
            return
        await runtime.ws_manager.connect(uid, websocket)
        try:
            await websocket.send_json({"event": "connected", **runtime.get_user_payload(uid)})
            while True:
                msg = await websocket.receive_json()
                try:
                    out = runtime.predict_payload({**msg, "user_id": uid}, source="ws")
                    await runtime.ws_manager.broadcast(uid, {"event": "predict", **out})
                except PayloadValidationError as exc:
                    await websocket.send_json({"event": "error", "error": str(exc), "disclaimer": SYNTHETIC_DISCLAIMER})
        except WebSocketDisconnect:
            pass
        finally:
            runtime.ws_manager.disconnect(uid, websocket)

    async def model_info(request: Request) -> JSONResponse:
        return await _wrap(request, lambda _r: _async_json(runtime.model_info_payload()))

    async def simulator_users(request: Request) -> JSONResponse:
        return await _wrap(request, lambda _r: _async_json(runtime.simulator_users_payload()))

    async def simulator_rows(request: Request) -> JSONResponse:
        async def _go(r: Request) -> JSONResponse:
            try:
                lim = int(r.query_params.get("limit", "250"))
                return JSONResponse(runtime.simulator_rows_payload(r.path_params["user_id"], limit=lim))
            except (ValueError, PayloadValidationError) as exc:
                return JSONResponse({"error": str(exc), "disclaimer": SYNTHETIC_DISCLAIMER}, status_code=422)

        return await _wrap(request, _go)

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
            Route("/model/info", model_info, methods=["GET"]),
            Route("/simulator/users", simulator_users, methods=["GET"]),
            Route("/simulator/users/{user_id}/rows", simulator_rows, methods=["GET"]),
            Route("/users/{user_id}", get_user, methods=["GET"]),
            Route("/users/{user_id}/history", get_history, methods=["GET"]),
            Route("/users/{user_id}/reset", reset_user, methods=["POST"]),
            Route("/calibrate", calibrate, methods=["POST"]),
            Route("/predict", predict, methods=["POST"]),
            Route("/feedback", feedback, methods=["POST"]),
            Route("/sos/decode", decode_sos, methods=["POST"]),
            WebSocketRoute("/ws/live/{user_id}", ws_live),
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
    api_keys: frozenset[str] | set[str] | None = None,
    require_auth: bool | None = None,
    rate_limit_per_min: int | None = None,
    simulate_cloud_failure: bool = False,
) -> Any:
    """Create FastAPI + Pydantic app (used automatically when `fastapi` + `pydantic` are installed)."""
    from fastapi import Depends, FastAPI, HTTPException, Request as FRequest, WebSocket as FWebSocket  # type: ignore
    from fastapi.middleware.cors import CORSMiddleware as FastAPICORS  # type: ignore
    from pydantic import BaseModel, ConfigDict, Field  # type: ignore

    runtime = HeatGuardRuntime(
        cloud_model_path,
        edge_model_path,
        scalers_path,
        db_path,
        sms_client,
        api_keys=api_keys,
        require_auth=require_auth,
        rate_limit_per_min=rate_limit_per_min,
        simulate_cloud_failure=simulate_cloud_failure,
    )
    ActivityType = Literal["Resting", "Walking", "Outdoor_Work", "Running"]

    def _guard(request: FRequest) -> None:
        if not verify_api_key(request.headers.get("X-API-Key"), runtime.api_keys, runtime.require_auth):
            raise HTTPException(status_code=401, detail="Invalid or missing API key.")
        client_host = request.client.host if request.client else "unknown"
        rl = runtime.rate_limiter.check(client_host)
        if not rl.allowed:
            raise HTTPException(status_code=429, detail=f"Rate limit exceeded. Retry in {rl.retry_after_sec}s.")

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
        ambient_temp_c: float | None = Field(default=None, ge=FEATURE_BOUNDS["ambient_temp_c"][0], le=FEATURE_BOUNDS["ambient_temp_c"][1])
        temp_rise_rate_c_per_min: float | None = Field(default=None, ge=FEATURE_BOUNDS["temp_rise_rate_c_per_min"][0], le=FEATURE_BOUNDS["temp_rise_rate_c_per_min"][1])
        heart_rate_bpm: float | None = Field(default=None, ge=FEATURE_BOUNDS["heart_rate_bpm"][0], le=FEATURE_BOUNDS["heart_rate_bpm"][1])
        hr_delta_bpm: float | None = Field(default=None, ge=FEATURE_BOUNDS["hr_delta_bpm"][0], le=FEATURE_BOUNDS["hr_delta_bpm"][1])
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

    @app.get("/model/info", dependencies=[Depends(_guard)])
    def model_info() -> dict[str, Any]:
        return runtime.model_info_payload()

    @app.get("/simulator/users", dependencies=[Depends(_guard)])
    def simulator_users() -> dict[str, Any]:
        return runtime.simulator_users_payload()

    @app.get("/simulator/users/{user_id}/rows", dependencies=[Depends(_guard)])
    def simulator_rows(user_id: str, limit: int = 250) -> dict[str, Any]:
        return runtime.simulator_rows_payload(user_id, limit=limit)

    @app.get("/users/{user_id}", dependencies=[Depends(_guard)])
    def get_user(user_id: str) -> dict[str, Any]:
        return runtime.get_user_payload(user_id)

    @app.get("/users/{user_id}/history", dependencies=[Depends(_guard)])
    def get_history(user_id: str, limit: int = 100) -> dict[str, Any]:
        return runtime.get_user_history_payload(user_id, limit=limit)

    @app.post("/users/{user_id}/reset", dependencies=[Depends(_guard)])
    def reset_user(user_id: str) -> dict[str, Any]:
        return runtime.reset_user_payload(user_id)

    @app.post("/calibrate", dependencies=[Depends(_guard)])
    async def calibrate(req: CalibrateRequest) -> dict[str, Any]:
        out = runtime.calibrate_payload(req.model_dump())
        await runtime.ws_manager.broadcast(out["user_id"], {"event": "calibrate", **out})
        return out

    @app.post("/predict", dependencies=[Depends(_guard)])
    async def predict(req: PredictRequest) -> dict[str, Any]:
        out = runtime.predict_payload(req.model_dump(exclude_none=True))
        await runtime.ws_manager.broadcast(out["user_id"], {"event": "predict", **out})
        return out

    @app.post("/feedback", dependencies=[Depends(_guard)])
    async def feedback(req: FeedbackRequest) -> dict[str, Any]:
        out = runtime.feedback_payload(req.model_dump())
        await runtime.ws_manager.broadcast(out["user_id"], {"event": "feedback", **out})
        return out

    @app.post("/sos/decode", dependencies=[Depends(_guard)])
    def decode_sos(req: DecodeSOSRequest) -> dict[str, Any]:
        return runtime.decode_sos_payload(req.model_dump())

    @app.websocket("/ws/live/{user_id}")
    async def ws_live(websocket: FWebSocket, user_id: str) -> None:
        key = websocket.query_params.get("api_key") or websocket.headers.get("X-API-Key")
        if not verify_api_key(key, runtime.api_keys, runtime.require_auth):
            await websocket.close(code=1008)
            return
        await runtime.ws_manager.connect(user_id, websocket)
        try:
            await websocket.send_json({"event": "connected", **runtime.get_user_payload(user_id)})
            while True:
                msg = await websocket.receive_json()
                out = runtime.predict_payload({**msg, "user_id": user_id}, source="ws")
                await runtime.ws_manager.broadcast(user_id, {"event": "predict", **out})
        except Exception:
            pass
        finally:
            runtime.ws_manager.disconnect(user_id, websocket)

    app.state.runtime = runtime
    return app


def create_app(**kwargs: Any) -> Any:
    """Prefer FastAPI when installed; fall back cleanly to Starlette ASGI."""
    try:
        import fastapi  # type: ignore  # noqa: F401
        import pydantic  # type: ignore  # noqa: F401

        return create_fastapi_app(**kwargs)
    except ImportError:
        return create_starlette_app(**kwargs)


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
