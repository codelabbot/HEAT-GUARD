"""SQLite persistence layer for HeatGuard AI backend (SQLAlchemy 2.0 with stdlib fallback).

Uses SQLAlchemy ORM when `sqlalchemy` is installed (`backend_engine = "sqlalchemy_sqlite"`),
otherwise falls back transparently to Python stdlib `sqlite3` (`backend_engine = "sqlite3_fallback"`)
with the exact same schema and method contract.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "backend" / "state" / "heatguard.db"

try:
    from sqlalchemy import DateTime, Integer, String, Text, create_engine, select  # type: ignore
    from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column  # type: ignore

    HAS_SQLALCHEMY = True
except ImportError:
    HAS_SQLALCHEMY = False


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


if HAS_SQLALCHEMY:
    class _Base(DeclarativeBase):
        pass

    class UserProfileRow(_Base):
        __tablename__ = "user_profiles"
        user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
        payload_json: Mapped[str] = mapped_column(Text, nullable=False)
        updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    class AlertStateRow(_Base):
        __tablename__ = "alert_states"
        user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
        payload_json: Mapped[str] = mapped_column(Text, nullable=False)
        updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    class TelemetryHistoryRow(_Base):
        __tablename__ = "telemetry_history"
        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        user_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
        recorded_at_utc: Mapped[str] = mapped_column(String(64), nullable=False)
        source: Mapped[str] = mapped_column(String(32), nullable=False)
        payload_json: Mapped[str] = mapped_column(Text, nullable=False)

    class FeedbackEventRow(_Base):
        __tablename__ = "feedback_events"
        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        user_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
        logged_at_utc: Mapped[str] = mapped_column(String(64), nullable=False)
        model_pred_class: Mapped[int] = mapped_column(Integer, nullable=False)
        label_source: Mapped[str] = mapped_column(String(32), nullable=False)
        user_feedback: Mapped[str | None] = mapped_column(String(64), nullable=True)
        verified_target_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
        eligible_for_retrain: Mapped[int] = mapped_column(Integer, nullable=False)
        features_json: Mapped[str] = mapped_column(Text, nullable=False)


class StateStore:
    """Unified SQLite persistence for profiles, alert states, history, and verified feedback."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.is_memory = str(db_path) == ":memory:"
        self.db_path = ":memory:" if self.is_memory else str(Path(db_path))
        if not self.is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        if HAS_SQLALCHEMY:
            self.backend_engine = "sqlalchemy_sqlite"
            url = "sqlite:///:memory:" if self.is_memory else f"sqlite:///{Path(self.db_path).as_posix()}"
            self._engine = create_engine(url, connect_args={"check_same_thread": False})
            _Base.metadata.create_all(self._engine)
            self._conn = None
        else:
            self.backend_engine = "sqlite3_fallback"
            self._engine = None
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._init_sqlite3_schema()

    def _init_sqlite3_schema(self) -> None:
        assert self._conn is not None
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
                CREATE TABLE IF NOT EXISTS telemetry_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    recorded_at_utc TEXT NOT NULL,
                    source TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_history_user ON telemetry_history(user_id);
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
        if HAS_SQLALCHEMY:
            with Session(self._engine) as s:
                row = s.get(UserProfileRow, user_id)
                return json.loads(row.payload_json) if row else None
        assert self._conn is not None
        row = self._conn.execute("SELECT payload_json FROM user_profiles WHERE user_id = ?", (user_id,)).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def save_profile(self, user_id: str, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload)
        if HAS_SQLALCHEMY:
            with Session(self._engine) as s:
                row = s.get(UserProfileRow, user_id)
                if row is None:
                    s.add(UserProfileRow(user_id=user_id, payload_json=encoded))
                else:
                    row.payload_json = encoded
                    row.updated_at = datetime.now(timezone.utc)
                s.commit()
            return
        assert self._conn is not None
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO user_profiles (user_id, payload_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (user_id, encoded),
            )

    def load_alert_state(self, user_id: str) -> dict[str, Any] | None:
        if HAS_SQLALCHEMY:
            with Session(self._engine) as s:
                row = s.get(AlertStateRow, user_id)
                return json.loads(row.payload_json) if row else None
        assert self._conn is not None
        row = self._conn.execute("SELECT payload_json FROM alert_states WHERE user_id = ?", (user_id,)).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def save_alert_state(self, user_id: str, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload)
        if HAS_SQLALCHEMY:
            with Session(self._engine) as s:
                row = s.get(AlertStateRow, user_id)
                if row is None:
                    s.add(AlertStateRow(user_id=user_id, payload_json=encoded))
                else:
                    row.payload_json = encoded
                    row.updated_at = datetime.now(timezone.utc)
                s.commit()
            return
        assert self._conn is not None
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO alert_states (user_id, payload_json, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(user_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (user_id, encoded),
            )

    def append_history(self, user_id: str, source: str, payload: dict[str, Any]) -> int:
        ts = _utc_now_iso()
        encoded = json.dumps(payload)
        if HAS_SQLALCHEMY:
            with Session(self._engine) as s:
                row = TelemetryHistoryRow(user_id=user_id, recorded_at_utc=ts, source=source, payload_json=encoded)
                s.add(row)
                s.commit()
                return int(row.id)
        assert self._conn is not None
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO telemetry_history (user_id, recorded_at_utc, source, payload_json) VALUES (?, ?, ?, ?)",
                (user_id, ts, source, encoded),
            )
            return int(cur.lastrowid)

    def get_history(self, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        lim = max(1, min(int(limit), 1000))
        if HAS_SQLALCHEMY:
            with Session(self._engine) as s:
                rows = s.execute(
                    select(TelemetryHistoryRow)
                    .where(TelemetryHistoryRow.user_id == user_id)
                    .order_by(TelemetryHistoryRow.id.desc())
                    .limit(lim)
                ).scalars().all()
                return [
                    {
                        "id": int(r.id),
                        "user_id": r.user_id,
                        "recorded_at_utc": r.recorded_at_utc,
                        "source": r.source,
                        "data": json.loads(r.payload_json),
                    }
                    for r in rows
                ]
        assert self._conn is not None
        rows = self._conn.execute(
            "SELECT * FROM telemetry_history WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (user_id, lim),
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "user_id": r["user_id"],
                "recorded_at_utc": r["recorded_at_utc"],
                "source": r["source"],
                "data": json.loads(r["payload_json"]),
            }
            for r in rows
        ]

    def reset_user(self, user_id: str) -> None:
        if HAS_SQLALCHEMY:
            with Session(self._engine) as s:
                for model in (UserProfileRow, AlertStateRow):
                    row = s.get(model, user_id)
                    if row is not None:
                        s.delete(row)
                s.commit()
            return
        assert self._conn is not None
        with self._conn:
            self._conn.execute("DELETE FROM user_profiles WHERE user_id = ?", (user_id,))
            self._conn.execute("DELETE FROM alert_states WHERE user_id = ?", (user_id,))

    def insert_feedback(self, record: dict[str, Any]) -> int:
        if HAS_SQLALCHEMY:
            with Session(self._engine) as s:
                row = FeedbackEventRow(
                    user_id=record["user_id"],
                    logged_at_utc=record["logged_at_utc"],
                    model_pred_class=int(record["model_pred_class"]),
                    label_source=record["label_source"],
                    user_feedback=record["user_feedback"],
                    verified_target_label=record["verified_target_label"],
                    eligible_for_retrain=1 if record["eligible_for_retrain"] else 0,
                    features_json=json.dumps(record["features"]),
                )
                s.add(row)
                s.commit()
                return int(row.id)
        assert self._conn is not None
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
        if HAS_SQLALCHEMY:
            with Session(self._engine) as s:
                stmt = select(FeedbackEventRow)
                if user_id is not None:
                    stmt = stmt.where(FeedbackEventRow.user_id == user_id)
                if eligible_only:
                    stmt = stmt.where(FeedbackEventRow.eligible_for_retrain == 1)
                stmt = stmt.order_by(FeedbackEventRow.id.asc())
                rows = s.execute(stmt).scalars().all()
                return [
                    {
                        "id": int(r.id),
                        "user_id": r.user_id,
                        "logged_at_utc": r.logged_at_utc,
                        "model_pred_class": int(r.model_pred_class),
                        "label_source": r.label_source,
                        "user_feedback": r.user_feedback,
                        "verified_target_label": r.verified_target_label,
                        "eligible_for_retrain": bool(r.eligible_for_retrain),
                        "features": json.loads(r.features_json),
                    }
                    for r in rows
                ]
        assert self._conn is not None
        clauses: list[str] = []
        params: list[Any] = []
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if eligible_only:
            clauses.append("eligible_for_retrain = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(f"SELECT * FROM feedback_events {where} ORDER BY id ASC", tuple(params)).fetchall()
        return [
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
            for r in rows
        ]

    def close(self) -> None:
        if self._engine is not None:
            self._engine.dispose()
        if self._conn is not None:
            self._conn.close()
