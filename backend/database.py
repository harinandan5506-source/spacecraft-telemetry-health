"""
database.py — SQLite persistence for passes, assessments, metrics and the
immutable Operator Audit Log. Uses only the standard-library sqlite3 module.

Tables
  passes          one row per pass: context, telemetry, note, ground truth
  assessments     latest 4-layer engine output per pass (full JSON + key columns)
  audit_log       APPEND-ONLY operator decisions. UPDATE and DELETE are blocked
                  by SQLite triggers, so the history cannot be rewritten.
  system_metrics  key/value JSON store (offline evaluation results, model info)

Confirmation status of a pass is never stored separately; it is derived from
the most recent audit_log entry for that pass (no entry -> PENDING). That keeps
one source of truth and makes the audit log the record of every decision.

Usage:
    python database.py            # create tables, seed passes if empty
    python database.py --reset    # drop everything and re-seed from the generator
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from schema import (
    DATASET_SPLITS,
    OPERATOR_ACTIONS,
    ORBIT_PHASES,
    SEVERITY_LEVELS,
    TELEMETRY_FIELDS,
)

BACKEND_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("SPACECRAFT_DB_PATH", BACKEND_DIR / "data" / "mission.db"))

MIN_OVERRIDE_REASON_CHARS = 10
DEFAULT_OPERATOR_ID = "console-operator"

PASS_COLUMNS: tuple[str, ...] = (
    "pass_id",
    "timestamp",
    "orbit_phase",
    "elevation_deg",
    "pass_duration_sec",
    *TELEMETRY_FIELDS,
    "operator_note",
    "is_showcase",
    "showcase_order",
    "showcase_title",
    "showcase_description",
    "expected_behavior",
    "scenario",
    "fault_mode",
    "ground_truth_severity",
    "note_intent",
    "split",
)


def _sql_in(values: tuple[str, ...]) -> str:
    return "(" + ", ".join(f"'{v}'" for v in values) + ")"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
_TELEMETRY_COLUMNS_SQL = ",\n    ".join(f"{f} REAL" for f in TELEMETRY_FIELDS)

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS passes (
    pass_id               TEXT PRIMARY KEY,
    timestamp             TEXT NOT NULL,
    orbit_phase           TEXT NOT NULL CHECK (orbit_phase IN {_sql_in(ORBIT_PHASES)}),
    elevation_deg         REAL,
    pass_duration_sec     REAL,
    {_TELEMETRY_COLUMNS_SQL},
    operator_note         TEXT NOT NULL DEFAULT '',
    is_showcase           INTEGER NOT NULL DEFAULT 0 CHECK (is_showcase IN (0, 1)),
    showcase_order        INTEGER,
    showcase_title        TEXT,
    showcase_description  TEXT,
    expected_behavior     TEXT,
    scenario              TEXT,
    fault_mode            TEXT,
    ground_truth_severity TEXT CHECK (ground_truth_severity IS NULL
                                      OR ground_truth_severity IN {_sql_in(SEVERITY_LEVELS)}),
    note_intent           TEXT,
    split                 TEXT CHECK (split IS NULL OR split IN {_sql_in(DATASET_SPLITS)})
);

CREATE INDEX IF NOT EXISTS idx_passes_split ON passes(split);
CREATE INDEX IF NOT EXISTS idx_passes_timestamp ON passes(timestamp);

CREATE TABLE IF NOT EXISTS assessments (
    pass_id              TEXT PRIMARY KEY REFERENCES passes(pass_id) ON DELETE CASCADE,
    severity             TEXT NOT NULL CHECK (severity IN {_sql_in(SEVERITY_LEVELS)}),
    confidence           REAL NOT NULL CHECK (confidence BETWEEN 0 AND 100),
    uncertainty_flag     INTEGER NOT NULL DEFAULT 0 CHECK (uncertainty_flag IN (0, 1)),
    hard_limit_override  INTEGER NOT NULL DEFAULT 0 CHECK (hard_limit_override IN (0, 1)),
    telemetry_risk_score REAL,
    note_risk_score      REAL,
    engine_version       TEXT,
    assessed_at          TEXT NOT NULL,
    assessment_json      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    pass_id         TEXT NOT NULL REFERENCES passes(pass_id),
    ai_severity     TEXT NOT NULL CHECK (ai_severity IN {_sql_in(SEVERITY_LEVELS)}),
    ai_confidence   REAL,
    operator_action TEXT NOT NULL CHECK (operator_action IN {_sql_in(OPERATOR_ACTIONS)}),
    final_severity  TEXT NOT NULL CHECK (final_severity IN {_sql_in(SEVERITY_LEVELS)}),
    operator_reason TEXT,
    operator_id     TEXT NOT NULL DEFAULT '{DEFAULT_OPERATOR_ID}',
    timestamp       TEXT NOT NULL,
    -- Business rules enforced by the database itself, not just the API:
    --   CONFIRMED  -> final severity equals the AI severity
    --   OVERRIDDEN -> final severity differs AND a justification is given
    CHECK (
        (operator_action = 'CONFIRMED' AND final_severity = ai_severity)
        OR
        (operator_action = 'OVERRIDDEN' AND final_severity <> ai_severity
         AND length(trim(coalesce(operator_reason, ''))) >= {MIN_OVERRIDE_REASON_CHARS})
    )
);

CREATE INDEX IF NOT EXISTS idx_audit_pass ON audit_log(pass_id, id);

-- Immutability: the audit log is append-only.
CREATE TRIGGER IF NOT EXISTS audit_log_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is not permitted');
END;

CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is not permitted');
END;

CREATE TABLE IF NOT EXISTS system_metrics (
    key        TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

DROP_SQL = """
DROP TABLE IF EXISTS audit_log;
DROP TABLE IF EXISTS assessments;
DROP TABLE IF EXISTS system_metrics;
DROP TABLE IF EXISTS passes;
"""


# ---------------------------------------------------------------------------
# Connection handling
# ---------------------------------------------------------------------------
@contextmanager
def get_connection(db_path: Optional[Path] = None) -> Iterator[sqlite3.Connection]:
    """
    Open a short-lived connection (one per request/operation).
    Commits on success, rolls back on any exception, always closes.
    """
    path = Path(db_path) if db_path is not None else DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(reset: bool = False, db_path: Optional[Path] = None) -> None:
    """Create all tables (idempotent). reset=True drops everything first."""
    with get_connection(db_path) as conn:
        conn.execute("PRAGMA journal_mode = WAL")  # readers don't block the writer
        if reset:
            conn.executescript(DROP_SQL)
        conn.executescript(SCHEMA_SQL)


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------
def _clean_value(value: Any) -> Any:
    """Convert numpy scalars / NaN into plain Python values SQLite understands."""
    if value is None:
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()  # numpy scalar -> Python scalar
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, bool):
        return int(value)
    return value


def _json_default(obj: Any) -> Any:
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def _dumps(obj: Any) -> str:
    return json.dumps(obj, default=_json_default, allow_nan=False)


def _pass_row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    if "is_showcase" in d:
        d["is_showcase"] = bool(d["is_showcase"])
    return d


# ---------------------------------------------------------------------------
# Passes
# ---------------------------------------------------------------------------
def seed_passes(passes: list[dict], db_path: Optional[Path] = None) -> int:
    """
    Insert or update passes. Uses an UPSERT (not INSERT OR REPLACE) so that
    re-seeding never deletes a row that the audit log references.
    """
    cols = ", ".join(PASS_COLUMNS)
    placeholders = ", ".join(f":{c}" for c in PASS_COLUMNS)
    updates = ", ".join(f"{c} = excluded.{c}" for c in PASS_COLUMNS if c != "pass_id")
    sql = (
        f"INSERT INTO passes ({cols}) VALUES ({placeholders}) "
        f"ON CONFLICT(pass_id) DO UPDATE SET {updates}"
    )
    rows = [{c: _clean_value(p.get(c)) for c in PASS_COLUMNS} for p in passes]
    with get_connection(db_path) as conn:
        conn.executemany(sql, rows)
    return len(rows)


def count_passes(db_path: Optional[Path] = None) -> int:
    with get_connection(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM passes").fetchone()[0])


def get_pass(pass_id: str, db_path: Optional[Path] = None) -> Optional[dict]:
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM passes WHERE pass_id = ?", (pass_id,)).fetchone()
    return _pass_row_to_dict(row) if row else None


def list_passes(split: Optional[str] = None, db_path: Optional[Path] = None) -> list[dict]:
    """All passes (optionally one split), showcase first, then newest first."""
    sql = "SELECT * FROM passes"
    params: tuple = ()
    if split is not None:
        if split not in DATASET_SPLITS:
            raise ValueError(f"split must be one of {DATASET_SPLITS}")
        sql += " WHERE split = ?"
        params = (split,)
    sql += " ORDER BY is_showcase DESC, showcase_order ASC, timestamp DESC"
    with get_connection(db_path) as conn:
        return [_pass_row_to_dict(r) for r in conn.execute(sql, params).fetchall()]


_LATEST_DECISION_SQL = """
SELECT a.*
FROM audit_log a
JOIN (SELECT pass_id, MAX(id) AS max_id FROM audit_log GROUP BY pass_id) latest
  ON a.id = latest.max_id
"""


def list_pass_summaries(db_path: Optional[Path] = None) -> list[dict]:
    """
    Lightweight rows for the Pass Queue sidebar: pass context, AI severity and
    confidence, and the confirmation status derived from the audit log.
    """
    sql = f"""
    SELECT p.pass_id, p.timestamp, p.orbit_phase, p.elevation_deg,
           p.is_showcase, p.showcase_order, p.showcase_title, p.split,
           s.severity            AS ai_severity,
           s.confidence          AS confidence,
           s.uncertainty_flag    AS uncertainty_flag,
           s.hard_limit_override AS hard_limit_override,
           d.operator_action     AS operator_action,
           d.final_severity      AS final_severity,
           d.timestamp           AS decided_at
    FROM passes p
    LEFT JOIN assessments s ON s.pass_id = p.pass_id
    LEFT JOIN ({_LATEST_DECISION_SQL}) d ON d.pass_id = p.pass_id
    ORDER BY p.is_showcase DESC, p.showcase_order ASC, p.timestamp DESC
    """
    out = []
    with get_connection(db_path) as conn:
        for row in conn.execute(sql).fetchall():
            d = dict(row)
            d["is_showcase"] = bool(d["is_showcase"])
            d["uncertainty_flag"] = bool(d["uncertainty_flag"]) if d["uncertainty_flag"] is not None else None
            d["hard_limit_override"] = (
                bool(d["hard_limit_override"]) if d["hard_limit_override"] is not None else None
            )
            d["confirmation_status"] = d.pop("operator_action") or "PENDING"
            # Severity that operations currently acts on: operator's if decided, else AI's.
            d["effective_severity"] = d["final_severity"] or d["ai_severity"]
            out.append(d)
    return out


# ---------------------------------------------------------------------------
# Assessments
# ---------------------------------------------------------------------------
def save_assessment(
    pass_id: str, assessment: dict, engine_version: str, db_path: Optional[Path] = None
) -> None:
    """Store (or replace) the engine output for a pass."""
    severity = assessment["severity"]
    if severity not in SEVERITY_LEVELS:
        raise ValueError(f"invalid severity {severity!r}")
    confidence = float(assessment["confidence"])
    row = {
        "pass_id": pass_id,
        "severity": severity,
        "confidence": confidence,
        "uncertainty_flag": int(bool(assessment.get("uncertainty_flag", False))),
        "hard_limit_override": int(bool(assessment.get("hard_limit_override", False))),
        "telemetry_risk_score": _clean_value(assessment.get("telemetry_risk_score")),
        "note_risk_score": _clean_value(assessment.get("note_risk_score")),
        "engine_version": engine_version,
        "assessed_at": _utc_now(),
        "assessment_json": _dumps(assessment),
    }
    sql = """
    INSERT INTO assessments (pass_id, severity, confidence, uncertainty_flag,
        hard_limit_override, telemetry_risk_score, note_risk_score,
        engine_version, assessed_at, assessment_json)
    VALUES (:pass_id, :severity, :confidence, :uncertainty_flag,
        :hard_limit_override, :telemetry_risk_score, :note_risk_score,
        :engine_version, :assessed_at, :assessment_json)
    ON CONFLICT(pass_id) DO UPDATE SET
        severity = excluded.severity,
        confidence = excluded.confidence,
        uncertainty_flag = excluded.uncertainty_flag,
        hard_limit_override = excluded.hard_limit_override,
        telemetry_risk_score = excluded.telemetry_risk_score,
        note_risk_score = excluded.note_risk_score,
        engine_version = excluded.engine_version,
        assessed_at = excluded.assessed_at,
        assessment_json = excluded.assessment_json
    """
    with get_connection(db_path) as conn:
        conn.execute(sql, row)


def assessment_versions(db_path: Optional[Path] = None) -> dict[str, int]:
    """How many stored assessments exist per engine version."""
    with get_connection(db_path) as conn:
        return {r[0]: int(r[1]) for r in conn.execute(
            "SELECT engine_version, COUNT(*) FROM assessments GROUP BY engine_version")}


def get_assessment(pass_id: str, db_path: Optional[Path] = None) -> Optional[dict]:
    """Full stored assessment dict (parsed JSON) plus storage metadata."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT assessment_json, engine_version, assessed_at FROM assessments WHERE pass_id = ?",
            (pass_id,),
        ).fetchone()
    if row is None:
        return None
    assessment = json.loads(row["assessment_json"])
    assessment["engine_version"] = row["engine_version"]
    assessment["assessed_at"] = row["assessed_at"]
    return assessment


def count_assessments(db_path: Optional[Path] = None) -> int:
    with get_connection(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM assessments").fetchone()[0])


# ---------------------------------------------------------------------------
# Operator audit log (append-only)
# ---------------------------------------------------------------------------
def record_decision(
    pass_id: str,
    operator_action: str,
    final_severity: Optional[str] = None,
    operator_reason: Optional[str] = None,
    operator_id: str = DEFAULT_OPERATOR_ID,
    db_path: Optional[Path] = None,
) -> dict:
    """
    Append an operator decision for a pass.

    The AI severity is read from the stored assessment on the server, never
    taken from the client, so the log always records what the system really said.

    Rules (also enforced by the table's CHECK constraint):
      CONFIRMED  : final_severity defaults to the AI severity; if given it must match.
      OVERRIDDEN : final_severity is required, must differ from the AI severity,
                   and operator_reason must be at least 10 characters.

    Raises LookupError if the pass or its assessment does not exist,
    ValueError if the decision breaks a rule.
    """
    operator_action = (operator_action or "").strip().upper()
    if operator_action not in OPERATOR_ACTIONS:
        raise ValueError(f"operator_action must be one of {OPERATOR_ACTIONS}")
    reason = (operator_reason or "").strip() or None
    operator_id = (operator_id or "").strip() or DEFAULT_OPERATOR_ID

    with get_connection(db_path) as conn:
        if conn.execute("SELECT 1 FROM passes WHERE pass_id = ?", (pass_id,)).fetchone() is None:
            raise LookupError(f"pass {pass_id!r} not found")
        assessment = conn.execute(
            "SELECT severity, confidence FROM assessments WHERE pass_id = ?", (pass_id,)
        ).fetchone()
        if assessment is None:
            raise LookupError(f"pass {pass_id!r} has no assessment to confirm or override")
        ai_severity = assessment["severity"]

        if operator_action == "CONFIRMED":
            if final_severity is not None and final_severity != ai_severity:
                raise ValueError(
                    "CONFIRMED decisions keep the AI severity; use OVERRIDDEN to change it"
                )
            final_severity = ai_severity
        else:
            if final_severity not in SEVERITY_LEVELS:
                raise ValueError(f"final_severity must be one of {SEVERITY_LEVELS}")
            if final_severity == ai_severity:
                raise ValueError("an override must change the severity; use CONFIRMED instead")
            if reason is None or len(reason) < MIN_OVERRIDE_REASON_CHARS:
                raise ValueError(
                    f"an override requires a justification of at least "
                    f"{MIN_OVERRIDE_REASON_CHARS} characters"
                )

        entry = {
            "pass_id": pass_id,
            "ai_severity": ai_severity,
            "ai_confidence": float(assessment["confidence"]),
            "operator_action": operator_action,
            "final_severity": final_severity,
            "operator_reason": reason,
            "operator_id": operator_id,
            "timestamp": _utc_now(),
        }
        cur = conn.execute(
            """
            INSERT INTO audit_log (pass_id, ai_severity, ai_confidence, operator_action,
                                   final_severity, operator_reason, operator_id, timestamp)
            VALUES (:pass_id, :ai_severity, :ai_confidence, :operator_action,
                    :final_severity, :operator_reason, :operator_id, :timestamp)
            """,
            entry,
        )
        entry["id"] = int(cur.lastrowid)
    return entry


def get_latest_decision(pass_id: str, db_path: Optional[Path] = None) -> Optional[dict]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM audit_log WHERE pass_id = ? ORDER BY id DESC LIMIT 1", (pass_id,)
        ).fetchone()
    return dict(row) if row else None


def get_confirmation_status(pass_id: str, db_path: Optional[Path] = None) -> str:
    latest = get_latest_decision(pass_id, db_path)
    return latest["operator_action"] if latest else "PENDING"


def get_audit_log(
    pass_id: Optional[str] = None, limit: int = 500, db_path: Optional[Path] = None
) -> list[dict]:
    """Operator decision history, newest first."""
    limit = max(1, min(int(limit), 5000))
    sql = "SELECT * FROM audit_log"
    params: list = []
    if pass_id is not None:
        sql += " WHERE pass_id = ?"
        params.append(pass_id)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    with get_connection(db_path) as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


# ---------------------------------------------------------------------------
# System metrics (key/value JSON)
# ---------------------------------------------------------------------------
def save_metrics(key: str, value: Any, db_path: Optional[Path] = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO system_metrics (key, value_json, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json,
                                           updated_at = excluded.updated_at
            """,
            (key, _dumps(value), _utc_now()),
        )


def get_metrics(key: str, db_path: Optional[Path] = None) -> Optional[dict]:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT value_json, updated_at FROM system_metrics WHERE key = ?", (key,)
        ).fetchone()
    if row is None:
        return None
    return {"value": json.loads(row["value_json"]), "updated_at": row["updated_at"]}


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
def bootstrap(reset: bool = False, db_path: Optional[Path] = None) -> dict:
    """
    Create the schema and seed the deterministic dataset if the passes table
    is empty (or always, after a reset). Safe to call on every API start-up.
    """
    from data_generator import generate_dataset  # local import: avoids a cycle at import time

    init_db(reset=reset, db_path=db_path)
    seeded = 0
    if count_passes(db_path) == 0:
        seeded = seed_passes(generate_dataset(), db_path)
    return {
        "db_path": str(Path(db_path) if db_path is not None else DB_PATH),
        "seeded": seeded,
        "passes": count_passes(db_path),
        "assessments": count_assessments(db_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialise the mission SQLite database.")
    parser.add_argument("--reset", action="store_true", help="drop all tables (including the audit log) and re-seed")
    args = parser.parse_args()

    info = bootstrap(reset=args.reset)
    print(f"Database: {info['db_path']}")
    print(f"Seeded this run: {info['seeded']}  |  passes: {info['passes']}  |  assessments: {info['assessments']}")
    with get_connection() as conn:
        for split, n in conn.execute("SELECT split, COUNT(*) FROM passes GROUP BY split ORDER BY split"):
            print(f"  split={split:<9} {n}")
        n_audit = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
    print(f"Audit log entries: {n_audit}")


if __name__ == "__main__":
    main()
