"""
database/database.py
SQLite storage for detection history and the statistics shown on the dashboard.

Timestamps are stored in UTC (ISO 8601) and converted to local time only for display/grouping.
"""

from __future__ import annotations

import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from config import settings

logger = logging.getLogger("face_anti_spoofing.database")

VALID_LABELS = tuple(settings.CLASS_NAMES.values())  # ("SPOOF", "REAL")
BUCKET_FORMATS = {"minute": "%Y-%m-%d %H:%M", "hour": "%Y-%m-%d %H:00", "day": "%Y-%m-%d"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS detections (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp  TEXT    NOT NULL,
    label      TEXT    NOT NULL CHECK (label IN ('REAL', 'SPOOF')),
    p_real     REAL    NOT NULL CHECK (p_real BETWEEN 0 AND 1),
    confidence REAL    NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    source     TEXT    NOT NULL,
    session_id TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_detections_timestamp ON detections (timestamp);
CREATE INDEX IF NOT EXISTS idx_detections_session   ON detections (session_id);
"""


class DatabaseError(RuntimeError):
    """Raised when a database operation fails."""


class DetectionDatabase:
    """Small wrapper around one SQLite file. Each call opens and closes its own connection,
    which keeps it safe with Streamlit's re-running scripts and threads."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path or settings.DATABASE_PATH)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise DatabaseError(f"Cannot create database folder {self.path.parent}: {error}") from error
        with self._connection() as connection:
            connection.executescript(SCHEMA)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection: Optional[sqlite3.Connection] = None
        try:
            connection = sqlite3.connect(self.path, timeout=10)
            connection.row_factory = sqlite3.Row
            yield connection
            connection.commit()
        except sqlite3.Error as error:
            if connection is not None:
                connection.rollback()
            raise DatabaseError(f"Database error ({self.path}): {error}") from error
        finally:
            if connection is not None:
                connection.close()

    # ------------------------------------------------------------------ writing
    def add_detection(
        self,
        label: str,
        p_real: float,
        confidence: float,
        source: str = "webcam",
        session_id: str = "default",
        timestamp: Optional[str] = None,
    ) -> int:
        """Store one detection and return its row id."""
        if label not in VALID_LABELS:
            raise ValueError(f"label must be one of {VALID_LABELS}, got {label!r}.")
        if not (0.0 <= p_real <= 1.0 and 0.0 <= confidence <= 1.0):
            raise ValueError("p_real and confidence must be between 0 and 1.")

        stamp = timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO detections (timestamp, label, p_real, confidence, source, session_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (stamp, label, float(p_real), float(confidence), source, session_id),
            )
            return int(cursor.lastrowid)

    def clear_history(self) -> int:
        """Delete every stored detection. Returns the number of rows removed."""
        with self._connection() as connection:
            return connection.execute("DELETE FROM detections").rowcount

    # ------------------------------------------------------------------ reading
    def get_recent(self, limit: int = settings.HISTORY_DISPLAY_LIMIT, label: Optional[str] = None) -> List[Dict]:
        """Most recent detections first, optionally filtered by label."""
        if label is not None and label not in VALID_LABELS:
            raise ValueError(f"label must be one of {VALID_LABELS} or None.")
        query = "SELECT id, timestamp, label, p_real, confidence, source, session_id FROM detections"
        parameters: list = []
        if label is not None:
            query += " WHERE label = ?"
            parameters.append(label)
        query += " ORDER BY id DESC LIMIT ?"
        parameters.append(int(limit))
        with self._connection() as connection:
            return [dict(row) for row in connection.execute(query, parameters).fetchall()]

    def get_counts(self, session_id: Optional[str] = None) -> Dict[str, int]:
        """Totals per label (optionally for one session): {'REAL': n, 'SPOOF': m, 'TOTAL': n + m}."""
        query = "SELECT label, COUNT(*) AS total FROM detections"
        parameters: list = []
        if session_id is not None:
            query += " WHERE session_id = ?"
            parameters.append(session_id)
        query += " GROUP BY label"
        counts = {label: 0 for label in VALID_LABELS}
        with self._connection() as connection:
            for row in connection.execute(query, parameters).fetchall():
                counts[row["label"]] = int(row["total"])
        counts["TOTAL"] = sum(counts[label] for label in VALID_LABELS)
        return counts

    def get_activity(self, bucket: str = "hour", max_buckets: int = 24) -> List[Dict]:
        """Detections per time bucket (local time) and label, oldest first.
        Each item: {'bucket': '2026-12-07 14:00', 'label': 'REAL', 'count': 5}."""
        if bucket not in BUCKET_FORMATS:
            raise ValueError(f"bucket must be one of {sorted(BUCKET_FORMATS)}.")
        query = (
            "SELECT bucket, label, COUNT(*) AS count FROM ("
            "  SELECT strftime(?, timestamp, 'localtime') AS bucket, label FROM detections"
            ") GROUP BY bucket, label ORDER BY bucket DESC LIMIT ?"
        )
        with self._connection() as connection:
            rows = connection.execute(query, (BUCKET_FORMATS[bucket], int(max_buckets) * len(VALID_LABELS))).fetchall()
        return [dict(row) for row in reversed(rows)]

    def get_confidence_stats(self) -> Dict[str, Dict[str, float]]:
        """Average and minimum confidence per label (only labels that have data)."""
        query = ("SELECT label, COUNT(*) AS total, AVG(confidence) AS average, MIN(confidence) AS minimum "
                 "FROM detections GROUP BY label")
        with self._connection() as connection:
            return {
                row["label"]: {"count": int(row["total"]), "average": float(row["average"]),
                               "minimum": float(row["minimum"])}
                for row in connection.execute(query).fetchall()
            }
