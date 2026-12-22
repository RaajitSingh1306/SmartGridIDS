"""Async SQLite alert log via aiosqlite."""

import aiosqlite
from pathlib import Path
from datetime import datetime, timezone
from backend.config import settings


DB_PATH = settings.db_path

CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,
    severity        TEXT    NOT NULL,
    ensemble_score  REAL    NOT NULL,
    top_feature     TEXT    NOT NULL,
    top_shap_value  REAL    NOT NULL,
    packet_rate     REAL    NOT NULL,
    data_volume     REAL    NOT NULL,
    requests_sm     REAL    NOT NULL,
    latency_ms      REAL    NOT NULL
)
"""


async def init_db() -> None:
    """Create the alerts SQLite database and table if they do not exist."""
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(CREATE_TABLE)
        await db.commit()


async def insert_alert(result: dict, record: dict) -> int:
    """Insert a single anomaly alert record and return its row ID."""
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            """INSERT INTO alerts
               (timestamp, severity, ensemble_score, top_feature, top_shap_value,
                packet_rate, data_volume, requests_sm, latency_ms)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                datetime.now(timezone.utc).isoformat(),
                result["severity"],
                result["ensemble_score"],
                result["top_feature"],
                result["top_shap_value"],
                record["Packet_Transmission_Rate_pps"],
                record["Data_Volume_KBps"],
                record["Requests_per_SM"],
                record["Network_Latency_ms"],
            ),
        )
        await db.commit()
        return cursor.lastrowid


async def insert_alerts_batch(items: list[tuple[dict, dict]]) -> int:
    """Insert multiple anomaly alerts in a single transaction and return the count."""
    if not items:
        return 0
    now_iso = datetime.now(timezone.utc).isoformat()
    params = [
        (
            now_iso,
            result["severity"],
            result["ensemble_score"],
            result["top_feature"],
            result["top_shap_value"],
            record["Packet_Transmission_Rate_pps"],
            record["Data_Volume_KBps"],
            record["Requests_per_SM"],
            record["Network_Latency_ms"],
        )
        for result, record in items
    ]
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executemany(
            """INSERT INTO alerts
               (timestamp, severity, ensemble_score, top_feature, top_shap_value,
                packet_rate, data_volume, requests_sm, latency_ms)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            params,
        )
        await db.commit()
    return len(params)


async def get_alerts(limit: int = 50, severity: str | None = None) -> list[dict]:
    """Fetch recent alerts, optionally filtered by severity level."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        if severity:
            cursor = await db.execute(
                "SELECT * FROM alerts WHERE severity=? ORDER BY id DESC LIMIT ?",
                (severity.upper(), limit),
            )
        else:
            cursor = await db.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
            )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]


async def count_alerts() -> int:
    """Return total number of stored alerts."""
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute("SELECT COUNT(*) FROM alerts")
        row = await cursor.fetchone()
        return row[0] if row else 0


async def clear_alerts() -> int:
    """Delete all stored alerts and return the number of removed rows."""
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute("DELETE FROM alerts")
        await db.commit()
        return cursor.rowcount
