"""
api_server.py — FastAPI REST API Server
Stage 3: Command Center & Orchestration

Exposes the orchestration actions as RESTful endpoints so that:
    - The Streamlit dashboard can call them via HTTP from action buttons
    - External CMMS / ERP systems can trigger actions programmatically
    - The Stage 2 engine can directly request actions via API

Endpoints:
    POST /api/v1/actions/vm-migration          Initiate live VM migration
    POST /api/v1/actions/work-order            Create CMMS work order
    POST /api/v1/jobs/{job_id}/resolve         Resolve a maintenance job
    GET  /api/v1/jobs                          List active jobs
    GET  /api/v1/jobs/{job_id}                 Get job details
    GET  /api/v1/fleet/summary                 Fleet health KPIs
    GET  /api/v1/fleet/alerts                  Active CRITICAL/WARNING assets
    GET  /api/v1/health                        API health check

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

try:
    from fastapi import FastAPI, HTTPException, BackgroundTasks
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    FastAPI = None   # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

_STAGE3 = str(Path(__file__).resolve().parents[1])
if _STAGE3 not in sys.path:
    sys.path.insert(0, _STAGE3)

from shared.database import get_database
from orchestration.orchestrator import Orchestrator

API_HOST = os.environ.get("API_HOST", "0.0.0.0")
API_PORT = int(os.environ.get("API_PORT", "8001"))


# =============================================================================
# REQUEST / RESPONSE MODELS
# =============================================================================

if FASTAPI_AVAILABLE:

    class VMMigrationRequest(BaseModel):
        device_id:      str
        component_type: str
        rul_hours:      float
        risk_level:     str
        rationale:      Optional[str] = ""
        triggered_by:   Optional[str] = "api"

    class WorkOrderRequest(BaseModel):
        device_id:      str
        component_type: str
        rul_hours:      float
        risk_level:     str
        description:    Optional[str] = ""
        triggered_by:   Optional[str] = "api"
        assignee:       Optional[str] = "UNASSIGNED"

    class ResolveJobRequest(BaseModel):
        notes: Optional[str] = "Resolved via API"


# =============================================================================
# APP FACTORY
# =============================================================================

def create_app() -> "FastAPI":
    """
    Build and return the FastAPI application with all routes registered.
    Called once on startup.
    """
    if not FASTAPI_AVAILABLE:
        raise RuntimeError(
            "fastapi not installed. Run: pip install fastapi uvicorn"
        )

    db   = get_database()
    db.init_schema()
    orch = Orchestrator(db)

    app = FastAPI(
        title       = "Predictive Maintenance Orchestration API",
        description = "RESTful API for the AI Hardware Maintenance Command Center",
        version     = "1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins  = ["*"],   # tighten in production
        allow_methods  = ["*"],
        allow_headers  = ["*"],
    )

    # ── Health check ─────────────────────────────────────────────────────────
    @app.get("/api/v1/health")
    def health_check():
        return {"status": "ok", "version": "1.0.0"}

    # ── Fleet endpoints ───────────────────────────────────────────────────────
    @app.get("/api/v1/fleet/summary")
    def fleet_summary():
        """Fleet-wide health KPIs — consumed by Streamlit header metrics."""
        return db.get_fleet_summary()

    @app.get("/api/v1/fleet/alerts")
    def fleet_alerts(limit: int = 50):
        """All CRITICAL and WARNING assets, ordered by urgency."""
        return db.get_active_alerts(limit=limit)

    @app.get("/api/v1/fleet/inferences")
    def fleet_inferences(limit: int = 200):
        """Latest inference per device — used by Streamlit heatmap."""
        return db.get_latest_inferences(limit=limit)

    @app.get("/api/v1/devices/{device_id}/history")
    def device_history(device_id: str, hours: int = 24):
        """Time-series of inferences for one device."""
        return db.get_device_history(device_id=device_id, hours=hours)

    @app.get("/api/v1/devices/{device_id}/jobs")
    def device_jobs(device_id: str):
        """All maintenance jobs for a specific device."""
        return db.get_job_history(device_id=device_id)

    # ── Action endpoints ──────────────────────────────────────────────────────
    @app.post("/api/v1/actions/vm-migration")
    def trigger_vm_migration(req: VMMigrationRequest, background: BackgroundTasks):
        """
        Initiate a live VM migration for an endangered host.
        Called by Streamlit 'Migrate Now' button and auto-orchestration bridge.
        """
        result = orch.initiate_vm_migration(
            device_id      = req.device_id,
            component_type = req.component_type,
            rul_hours      = req.rul_hours,
            risk_level     = req.risk_level,
            rationale      = req.rationale or "",
            triggered_by   = req.triggered_by or "api",
        )
        if not result.success:
            raise HTTPException(status_code=500, detail=result.message)
        return result.to_dict()

    @app.post("/api/v1/actions/work-order")
    def create_work_order(req: WorkOrderRequest, background: BackgroundTasks):
        """
        Generate a CMMS maintenance work order.
        Called by Streamlit 'Create Work Order' button.
        """
        result = orch.create_work_order(
            device_id      = req.device_id,
            component_type = req.component_type,
            rul_hours      = req.rul_hours,
            risk_level     = req.risk_level,
            description    = req.description or "",
            triggered_by   = req.triggered_by or "api",
            assignee       = req.assignee or "UNASSIGNED",
        )
        if not result.success:
            raise HTTPException(status_code=500, detail=result.message)
        return result.to_dict()

    # ── Jobs endpoints ────────────────────────────────────────────────────────
    @app.get("/api/v1/jobs")
    def list_jobs(limit: int = 100):
        """All non-resolved maintenance jobs."""
        return db.get_active_jobs(limit=limit)

    @app.post("/api/v1/jobs/{job_id}/resolve")
    def resolve_job(job_id: str, req: ResolveJobRequest):
        """Mark a maintenance job as resolved after physical maintenance."""
        result = orch.resolve_job(job_id=job_id, notes=req.notes or "Resolved via API")
        if not result.success:
            raise HTTPException(status_code=404, detail=result.message)
        return result.to_dict()

    return app


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    app = create_app()
    uvicorn.run(app, host=API_HOST, port=API_PORT, log_level="info")
