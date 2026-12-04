"""SQLite telemetry storage for NeuroRoute API requests."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


_DB_PATH = Path(__file__).resolve().parent / "neuroroute.db"


def _connect() -> sqlite3.Connection:
    """Open the telemetry database and enable row dictionaries."""
    connection = sqlite3.connect(_DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def _create_table(connection: sqlite3.Connection) -> None:
    """Create the request log table if it is not already present."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS request_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            query TEXT,
            plan_nodes TEXT,
            reason TEXT,
            escalated INTEGER,
            confidence REAL,
            stop_reason TEXT,
            answer_text TEXT,
            total_latency_s REAL,
            total_cost_usd REAL,
            steps_json TEXT
        )
        """
    )
    connection.commit()


with _connect() as _connection:
    _create_table(_connection)


def log_request(result: dict) -> int:
    """Insert one NeuroRoute result and return its new database id."""
    created_at = datetime.now(timezone.utc).isoformat()
    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO request_logs (
                created_at, query, plan_nodes, reason, escalated, confidence,
                stop_reason, answer_text, total_latency_s, total_cost_usd,
                steps_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                result.get("query", ""),
                json.dumps(result.get("plan_nodes", [])),
                result.get("reason"),
                int(bool(result.get("escalated", False))),
                float(result.get("confidence", 0.0)),
                result.get("stop_reason"),
                result.get("answer_text", ""),
                float(result.get("total_latency_s", 0.0)),
                float(result.get("total_cost_usd", 0.0)),
                json.dumps(result.get("steps", [])),
            ),
        )
        connection.commit()
        return int(cursor.lastrowid)


def get_recent_logs(limit: int = 20) -> list[dict]:
    """Return recent request logs with JSON columns decoded."""
    safe_limit = max(0, int(limit))
    with _connect() as connection:
        rows = connection.execute(
            "SELECT * FROM request_logs ORDER BY id DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()

    logs = []
    for row in rows:
        log = dict(row)
        log["plan_nodes"] = json.loads(log["plan_nodes"] or "[]")
        log["steps_json"] = json.loads(log["steps_json"] or "[]")
        logs.append(log)
    return logs
