"""
main.py — FastAPI backend for the Spacecraft Telemetry Health Assessment system.

On start-up:
  1. Create/seed the SQLite database (deterministic dataset, seed=42).
  2. Fit the 4-layer engine on the TRAIN split only.
  3. Assess every pass and store the result.
  4. Run the offline evaluation on the TEST split and store the metrics.

Run (from backend/):
    uvicorn main:app --reload --port 8000

Endpoints
  GET  /api/health                   liveness + counts
  GET  /api/config                   parameter limits, severity scheme, engine description
  GET  /api/passes                   pass queue summaries (showcase first)
  GET  /api/passes/{pass_id}         full pass telemetry, note, 4-layer assessment, decisions
  POST /api/assess                   live evaluation of custom telemetry + note (not stored)
  POST /api/passes/{pass_id}/decision  operator CONFIRMED / OVERRIDDEN (append-only log)
  GET  /api/audit-log                operator decision history
  GET  /api/metrics                  offline evaluation metrics (test split)
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import database as db
from engine import ENGINE_VERSION, LOW_CONFIDENCE_THRESHOLD, HealthEngine, build_engine
from evaluate import compute_metrics
from schema import (
    CONFIRMATION_STATUSES,
    SEVERITY_LEVELS,
    TELEMETRY_FIELDS,
    spec_for_api,
)

log = logging.getLogger("uvicorn.error")

# Fields that are the evaluation "answer key" — never shown on the operator console.
HIDDEN_FIELDS = ("ground_truth_severity", "scenario", "fault_mode", "note_intent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    info = db.bootstrap()
    passes = db.list_passes()
    engine: HealthEngine = build_engine(passes)   # deterministic: same model every start

    # Re-assess only if the stored results are missing or from another engine version.
    if db.assessment_versions().get(ENGINE_VERSION, 0) != len(passes):
        log.info("Assessing %d passes with engine v%s ...", len(passes), ENGINE_VERSION)
        for p in passes:
            db.save_assessment(p["pass_id"], engine.assess(p), ENGINE_VERSION)
    stored = db.get_metrics("evaluation")
    if stored is None or stored["value"].get("engine_version") != ENGINE_VERSION:
        log.info("Running offline evaluation on the test split ...")
        metrics = compute_metrics(engine, passes)
        metrics["engine_version"] = ENGINE_VERSION
        db.save_metrics("evaluation", metrics)
    else:
        metrics = stored["value"]
    app.state.engine = engine
    log.info(
        "Health engine v%s ready: %d passes, test accuracy %.1f%%, "
        "hard-limit compliance %.1f%% (startup %.1fs)",
        ENGINE_VERSION, len(passes), 100 * (metrics["accuracy"] or 0),
        metrics["hard_limit_compliance"]["compliance_pct"], time.perf_counter() - t0,
    )
    log.info("Database: %s", info["db_path"])
    yield


app = FastAPI(
    title="Spacecraft Telemetry Health Assessment API",
    version=ENGINE_VERSION,
    description="Decision support only: every assessment requires operator confirmation.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------
class AssessRequest(BaseModel):
    pass_id: Optional[str] = Field(default="LIVE-SIM", max_length=40)
    orbit_phase: Literal["SUNLIGHT", "ECLIPSE"]
    elevation_deg: Optional[float] = Field(default=45.0, ge=0, le=90)
    pass_duration_sec: Optional[float] = Field(default=480.0, ge=0, le=3600)
    battery_voltage_v: Optional[float] = None
    bus_current_a: Optional[float] = None
    solar_array_power_w: Optional[float] = None
    battery_temp_c: Optional[float] = None
    transceiver_temp_c: Optional[float] = None
    downlink_snr_db: Optional[float] = None
    packet_loss_pct: Optional[float] = None
    pointing_error_deg: Optional[float] = None
    reaction_wheel_rpm: Optional[float] = None
    operator_note: str = Field(default="", max_length=2000)


class DecisionRequest(BaseModel):
    operator_action: Literal["CONFIRMED", "OVERRIDDEN"]
    final_severity: Optional[Literal["NOMINAL", "WATCH", "ACTION_REQUIRED", "CRITICAL"]] = None
    operator_reason: Optional[str] = Field(default=None, max_length=1000)
    operator_id: Optional[str] = Field(default=None, max_length=60)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _engine(request: Request) -> HealthEngine:
    return request.app.state.engine


def _public_pass(p: dict) -> dict:
    return {k: v for k, v in p.items() if k not in HIDDEN_FIELDS}


def _pass_detail(pass_id: str) -> dict:
    p = db.get_pass(pass_id)
    if p is None:
        raise HTTPException(status_code=404, detail=f"pass {pass_id!r} not found")
    assessment = db.get_assessment(pass_id)
    decisions = db.get_audit_log(pass_id=pass_id, limit=50)
    latest = decisions[0] if decisions else None
    status = latest["operator_action"] if latest else "PENDING"
    if assessment is not None:
        assessment["human_confirmation_status"] = status
    return {
        "pass": _public_pass(p),
        "assessment": assessment,
        "confirmation": {
            "status": status,
            "final_severity": latest["final_severity"] if latest else None,
            "latest": latest,
            "history": decisions,
        },
    }


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "engine_version": ENGINE_VERSION,
        "passes": db.count_passes(),
        "assessments": db.count_assessments(),
    }


@app.get("/api/config")
def config(request: Request) -> dict:
    return {
        "parameters": spec_for_api(),
        "telemetry_fields": list(TELEMETRY_FIELDS),
        "severity_levels": list(SEVERITY_LEVELS),
        "confirmation_statuses": list(CONFIRMATION_STATUSES),
        "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "min_override_reason_chars": db.MIN_OVERRIDE_REASON_CHARS,
        "engine": _engine(request).describe(),
    }


@app.get("/api/passes")
def list_passes(
    severity: Optional[str] = Query(default=None, description="filter by AI severity"),
    status: Optional[str] = Query(default=None, description="PENDING | CONFIRMED | OVERRIDDEN"),
    phase: Optional[str] = Query(default=None, description="SUNLIGHT | ECLIPSE"),
    q: Optional[str] = Query(default=None, description="pass id substring"),
) -> dict:
    rows = db.list_pass_summaries()
    if severity:
        rows = [r for r in rows if r["ai_severity"] == severity.upper()]
    if status:
        rows = [r for r in rows if r["confirmation_status"] == status.upper()]
    if phase:
        rows = [r for r in rows if r["orbit_phase"] == phase.upper()]
    if q:
        rows = [r for r in rows if q.lower() in r["pass_id"].lower()]
    return {"count": len(rows), "passes": rows}


@app.get("/api/passes/{pass_id}")
def get_pass(pass_id: str) -> dict:
    return _pass_detail(pass_id)


@app.post("/api/assess")
def assess(body: AssessRequest, request: Request) -> dict:
    try:
        result = _engine(request).assess(body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result["human_confirmation_status"] = "NOT_APPLICABLE (live simulation, not stored)"
    return result


@app.post("/api/passes/{pass_id}/decision")
def record_decision(pass_id: str, body: DecisionRequest) -> dict:
    try:
        entry = db.record_decision(
            pass_id=pass_id,
            operator_action=body.operator_action,
            final_severity=body.final_severity,
            operator_reason=body.operator_reason,
            operator_id=body.operator_id or db.DEFAULT_OPERATOR_ID,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"entry": entry, **_pass_detail(pass_id)}


@app.get("/api/audit-log")
def audit_log(
    pass_id: Optional[str] = Query(default=None),
    limit: int = Query(default=500, ge=1, le=5000),
) -> dict:
    rows = db.get_audit_log(pass_id=pass_id, limit=limit)
    return {"count": len(rows), "entries": rows}


@app.get("/api/metrics")
def metrics() -> dict:
    stored = db.get_metrics("evaluation")
    if stored is None:
        raise HTTPException(status_code=503, detail="metrics not computed yet")
    return {"updated_at": stored["updated_at"], **stored["value"]}
