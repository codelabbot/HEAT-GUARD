"""Lightweight stdlib SQLite persistence store for HeatGuard AI backend."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "backend" / "state" / "heatguard.db"


class StateStore:
    """Stores per-user calibration profiles, alert engine state, and feedback events in SQLite."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.is_memory = str(db_path) == ":memory:"
        self.db_path = ":memory:" if self.is_memory else str(Path(db_path))
        if not self.is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS alert_states (
                    user_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS feedback_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    logged_at_utc TEXT NOT NULL,
                    model_pred_class INTEGER NOT NULL,
                    label_source TEXT NOT NULL,
                    user_feedback TEXT,
                    verified_target_label INTEGER,
                    eligible_for_retrain INTEGER NOT NULL,
                    features_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_user ON feedback_events(user_id);
                """
            )

    def load_profile(self, user_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT payload_json FROM user_profiles WHERE user_id = ?", (user_id,)
        ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def save_profile(self, user_id: str, payload: dict[str, Any]) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO user_profiles (user_id, payload_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (user_id, json.dumps(payload)),
            )

    def load_alert_state(self, user_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT payload_json FROM alert_states WHERE user_id = ?", (user_id,)
        ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def save_alert_state(self, user_id: str, payload: dict[str, Any]) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO alert_states (user_id, payload_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (user_id, json.dumps(payload)),
            )

    def reset_user(self, user_id: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM user_profiles WHERE user_id = ?", (user_id,))
            self._conn.execute("DELETE FROM alert_states WHERE user_id = ?", (user_id,))

    def insert_feedback(self, record: dict[str, Any]) -> int:
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO feedback_events (
                    user_id, logged_at_utc, model_pred_class, label_source,
                    user_feedback, verified_target_label, eligible_for_retrain, features_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["user_id"],
                    record["logged_at_utc"],
                    int(record["model_pred_class"]),
                    record["label_source"],
                    record["user_feedback"],
                    record["verified_target_label"],
                    1 if record["eligible_for_retrain"] else 0,
                    json.dumps(record["features"]),
                ),
            )
            return int(cur.lastrowid)

    def list_feedback(self, user_id: str | None = None, eligible_only: bool = False) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if eligible_only:
            clauses.append("eligible_for_retrain = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM feedback_events {where} ORDER BY id ASC", tuple(params)
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "id": int(r["id"]),
                    "user_id": r["user_id"],
                    "logged_at_utc": r["logged_at_utc"],
                    "model_pred_class": int(r["model_pred_class"]),
                    "label_source": r["label_source"],
                    "user_feedback": r["user_feedback"],
                    "verified_target_label": r["verified_target_label"],
                    "eligible_for_retrain": bool(r["eligible_for_retrain"]),
                    "features": json.loads(r["features_json"]),
                }
            )
        return out

    def close(self) -> None:
        self._conn.close()
