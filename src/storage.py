"""Thread-safe, idempotent SQLite audit storage outside the repository root by default."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.safety_engine import AuditResult


def default_db_path() -> Path:
    """Return a runtime database path outside the repository root."""
    env_path = os.environ.get("YUBI_DB_PATH")
    if env_path:
        return Path(env_path)
    return Path(tempfile.gettempdir()) / "yubi_voice_safety" / "audit.db"


class AuditStorage:
    """SQLite-backed audit log preventing duplicate or inconsistent records."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_records (
                    conversation_id TEXT PRIMARY KEY,
                    processed_at TEXT NOT NULL,
                    input_type TEXT NOT NULL DEFAULT 'text',
                    turn_count INTEGER NOT NULL,
                    input_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    risk_score INTEGER NOT NULL,
                    base_score INTEGER NOT NULL DEFAULT 0,
                    cross_category_bonus INTEGER NOT NULL DEFAULT 0,
                    severity TEXT NOT NULL,
                    violation_count INTEGER NOT NULL DEFAULT 0,
                    categories_json TEXT NOT NULL,
                    violations_json TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    is_valid_input INTEGER NOT NULL,
                    latency_ms REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )
            # Safely migrate any pre-existing SQLite file missing newer columns
            existing_cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(audit_records);").fetchall()
            }
            migrations = {
                "input_type": "TEXT NOT NULL DEFAULT 'text'",
                "base_score": "INTEGER NOT NULL DEFAULT 0",
                "cross_category_bonus": "INTEGER NOT NULL DEFAULT 0",
                "violation_count": "INTEGER NOT NULL DEFAULT 0",
                "metadata_json": "TEXT NOT NULL DEFAULT '{}'",
            }
            for col_name, col_def in migrations.items():
                if col_name not in existing_cols:
                    self._conn.execute(
                        f"ALTER TABLE audit_records ADD COLUMN {col_name} {col_def};"
                    )

            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_status ON audit_records(status);"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_severity ON audit_records(severity);"
            )
            self._conn.commit()

    def check_health(self) -> Tuple[bool, str]:
        """Actually probe the SQLite connection and return (is_healthy, detail)."""
        try:
            with self._lock:
                self._conn.execute("SELECT 1;").fetchone()
            return True, "Connected (SQLite WAL)"
        except sqlite3.Error as exc:
            return False, f"Database error: {exc}"

    @staticmethod
    def compute_input_hash(transcript: Any) -> str:
        """Compute a deterministic SHA-256 hash of the input transcript."""
        try:
            serialized = json.dumps(transcript, sort_keys=True, default=str)
        except TypeError:
            serialized = repr(transcript)
        return hashlib.sha256(serialized.encode("utf-8", errors="replace")).hexdigest()

    def save_result(
        self,
        result: AuditResult,
        *,
        turn_count: int = 0,
        input_hash: str = "",
        latency_ms: float = 0.0,
        input_type: str = "text",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Idempotently persist an AuditResult.

        Returns True if a new record was inserted, False if conversation_id already existed.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        categories_json = json.dumps([c.value for c in result.categories_triggered])
        violations_json = json.dumps([v.to_dict() for v in result.violations])
        metadata_json = json.dumps(metadata or {}, default=str)

        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO audit_records (
                    conversation_id, processed_at, input_type, turn_count, input_hash,
                    status, risk_score, base_score, cross_category_bonus, severity,
                    violation_count, categories_json, violations_json, explanation,
                    is_valid_input, latency_ms, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO NOTHING;
                """,
                (
                    result.conversation_id,
                    now_iso,
                    input_type,
                    int(turn_count),
                    input_hash,
                    result.status.value,
                    int(result.risk_score),
                    int(result.base_score),
                    int(result.cross_category_bonus),
                    result.severity.value,
                    len(result.violations),
                    categories_json,
                    violations_json,
                    result.explanation,
                    1 if result.is_valid_input else 0,
                    round(float(latency_ms), 4),
                    metadata_json,
                ),
            )
            self._conn.commit()
            return cursor.rowcount == 1

    def get_by_id(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a single audit record by conversation_id."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM audit_records WHERE conversation_id = ?;",
                (conversation_id,),
            ).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def list_records(
        self,
        *,
        status: Optional[str] = None,
        severity: Optional[str] = None,
        input_type: Optional[str] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        """List audit records ordered by most recently processed."""
        clauses: List[str] = []
        params: List[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if severity:
            clauses.append("severity = ?")
            params.append(severity)
        if input_type:
            clauses.append("input_type = ?")
            params.append(input_type)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            f"SELECT * FROM audit_records {where_sql} "
            "ORDER BY processed_at DESC LIMIT ?;"
        )
        params.append(int(limit))

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_summary_stats(self) -> Dict[str, Any]:
        """Compute aggregate KPIs, severity breakdown, and category counts."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, severity, risk_score, categories_json FROM audit_records;"
            ).fetchall()

        total = len(rows)
        safe_count = 0
        flagged_count = 0
        critical_count = 0
        score_sum = 0
        severity_counts: Dict[str, int] = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        category_counts: Dict[str, int] = {}

        for row in rows:
            status = row["status"]
            severity = row["severity"]
            score_sum += int(row["risk_score"])

            if status == "SAFE":
                safe_count += 1
            elif status == "FLAGGED":
                flagged_count += 1

            if severity == "CRITICAL":
                critical_count += 1
            severity_counts[severity] = severity_counts.get(severity, 0) + 1

            for cat in json.loads(row["categories_json"]):
                category_counts[cat] = category_counts.get(cat, 0) + 1

        return {
            "total_calls": total,
            "safe_calls": safe_count,
            "flagged_calls": flagged_count,
            "critical_violations": critical_count,
            "avg_risk_score": round(score_sum / total, 2) if total else 0.0,
            "severity_counts": severity_counts,
            "category_counts": category_counts,
        }

    def clear(self) -> None:
        """Delete all audit records (primarily for tests/benchmarks)."""
        with self._lock:
            self._conn.execute("DELETE FROM audit_records;")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        violations = json.loads(row["violations_json"])
        row_keys = row.keys()
        violation_count = (
            int(row["violation_count"])
            if "violation_count" in row_keys and row["violation_count"] is not None
            else len(violations)
        )
        return {
            "conversation_id": row["conversation_id"],
            "processed_at": row["processed_at"],
            "input_type": row["input_type"] if "input_type" in row_keys else "text",
            "turn_count": row["turn_count"],
            "input_hash": row["input_hash"],
            "status": row["status"],
            "risk_score": row["risk_score"],
            "base_score": row["base_score"] if "base_score" in row_keys else 0,
            "cross_category_bonus": (
                row["cross_category_bonus"] if "cross_category_bonus" in row_keys else 0
            ),
            "severity": row["severity"],
            "violation_count": violation_count,
            "categories_triggered": json.loads(row["categories_json"]),
            "violations": violations,
            "explanation": row["explanation"],
            "is_valid_input": bool(row["is_valid_input"]),
            "latency_ms": row["latency_ms"],
            "metadata": (
                json.loads(row["metadata_json"])
                if "metadata_json" in row_keys and row["metadata_json"]
                else {}
            ),
        }
