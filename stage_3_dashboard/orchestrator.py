"""
orchestrator.py — Integration & Orchestration Module
Stage 3: Command Center & Orchestration

Translates AI predictions into real-world automated actions:

    Action 1: Live VM Migration
        When a CRITICAL prediction is received with trigger_vm_migration=True,
        this module calls the hypervisor/cloud API to migrate all VMs from
        the endangered host to healthy infrastructure — before hardware fails.

    Action 2: CMMS Work Order
        When a WARNING or CRITICAL prediction has trigger_work_order=True,
        this module creates a formatted maintenance ticket in the CMMS system
        (or ERP), pre-populated with the device ID, failure rationale, and
        recommended parts.

    Action 3: Alert Notification
        Sends structured alerts to configured notification channels
        (email/Slack/PagerDuty webhook).

All actions are:
    - Logged to the PostgreSQL `maintenance_jobs` table
    - Exposed as RESTful API endpoints via FastAPI (api_server.py)
    - Callable directly from the Streamlit dashboard action buttons

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Optional

import requests

logger = logging.getLogger(__name__)

# ── External system endpoints (override via .env) ────────────────────────────
CMMS_API_URL         = os.environ.get("CMMS_API_URL",    "http://localhost:9100/api/cmms")
HYPERVISOR_API_URL   = os.environ.get("HYPERVISOR_URL",  "http://localhost:9200/api/hypervisor")
ALERT_WEBHOOK_URL    = os.environ.get("ALERT_WEBHOOK",   "")
CMMS_API_KEY         = os.environ.get("CMMS_API_KEY",    "")
MOCK_EXTERNAL_CALLS  = os.environ.get("MOCK_EXTERNAL",   "true").lower() == "true"
CMMS_RETRY_LIMIT     = int(os.environ.get("CMMS_API_RETRY_LIMIT", "3"))


# =============================================================================
# ACTION RESULT
# =============================================================================

class ActionResult:
    """Result object returned from every orchestration action."""

    def __init__(
        self,
        success:     bool,
        job_id:      str  = "",
        action_type: str  = "",
        message:     str  = "",
        external_id: str  = "",
    ) -> None:
        self.success     = success
        self.job_id      = job_id
        self.action_type = action_type
        self.message     = message
        self.external_id = external_id
        self.timestamp   = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict:
        return {
            "success":     self.success,
            "job_id":      self.job_id,
            "action_type": self.action_type,
            "message":     self.message,
            "external_id": self.external_id,
            "timestamp":   self.timestamp,
        }


# =============================================================================
# ORCHESTRATOR
# =============================================================================

class Orchestrator:
    """
    Central orchestration hub.

    Provides three action methods called by:
        1. KafkaToPostgres bridge (automatic, on every prediction)
        2. FastAPI REST endpoints   (programmatic, from external systems)
        3. Streamlit dashboard      (manual, from operator action buttons)

    All actions write to the maintenance_jobs PostgreSQL table and
    optionally call external CMMS / hypervisor APIs.
    """

    def __init__(self, db) -> None:
        self.db = db
        logger.info(
            "Orchestrator initialised | mock_external=%s", MOCK_EXTERNAL_CALLS
        )

    # =========================================================================
    # ACTION 1: LIVE VM MIGRATION
    # =========================================================================

    def initiate_vm_migration(
        self,
        device_id:      str,
        component_type: str,
        rul_hours:      float,
        risk_level:     str,
        rationale:      str  = "",
        triggered_by:   str  = "manual",
    ) -> ActionResult:
        """
        Trigger a live VM migration for an endangered host.

        Flow:
            1. Create a maintenance_job record (type=VM_MIGRATION, status=IN_PROGRESS)
            2. Call the hypervisor API to initiate the migration
            3. Update job status based on API response
            4. Send alert notification

        Args:
            device_id      : Failing hardware asset identifier
            component_type : HDD | SSD | CPU | GPU | RAM
            rul_hours      : Remaining Useful Life in hours
            risk_level     : CRITICAL | WARNING
            rationale      : Human-readable failure reason from Stage 2
            triggered_by   : "auto" (bridge) | "manual" (dashboard button)

        Returns:
            ActionResult: Success/failure with job_id and external migration ID
        """
        logger.info(
            "VM MIGRATION | device=%s rul=%.1fh triggered_by=%s",
            device_id, rul_hours, triggered_by
        )

        description = (
            f"Live VM migration triggered by AI engine. "
            f"Device: {device_id} ({component_type}). "
            f"RUL: {rul_hours:.1f}h. "
            f"Reason: {rationale or 'AI predicted imminent failure'}"
        )

        # 1. Create job record
        job_id = self.db.create_maintenance_job(
            device_id      = device_id,
            component_type = component_type,
            job_type       = "VM_MIGRATION",
            rul_hours      = rul_hours,
            risk_level     = risk_level,
            description    = description,
            priority       = "CRITICAL",
            metadata       = {
                "triggered_by": triggered_by,
                "rationale":    rationale,
            },
        )

        if not job_id:
            return ActionResult(False, message="Failed to create job record in database")

        # 2. Call hypervisor API
        migration_id = self._call_hypervisor_api(device_id, job_id)

        # 3. Update job status
        status = "IN_PROGRESS" if migration_id else "PENDING"
        self.db.update_job_status(
            job_id  = job_id,
            status  = status,
            notes   = f"Migration ID: {migration_id}" if migration_id else "Awaiting hypervisor",
            cmms_id = migration_id or "",
        )

        # 4. Alert
        self._send_alert(
            title   = f"🔄 VM MIGRATION INITIATED — {device_id}",
            message = description,
            level   = "critical",
        )

        return ActionResult(
            success     = True,
            job_id      = job_id,
            action_type = "VM_MIGRATION",
            message     = f"VM migration initiated for {device_id}",
            external_id = migration_id or "",
        )

    # =========================================================================
    # ACTION 2: CMMS WORK ORDER
    # =========================================================================

    def create_work_order(
        self,
        device_id:      str,
        component_type: str,
        rul_hours:      float,
        risk_level:     str,
        description:    str  = "",
        triggered_by:   str  = "manual",
        assignee:       str  = "UNASSIGNED",
    ) -> ActionResult:
        """
        Generate a CMMS maintenance work order for a degrading component.

        Flow:
            1. Create a maintenance_job record (type=WORK_ORDER)
            2. POST to CMMS API with device details and AI rationale
            3. Update job with CMMS ticket ID
            4. Send alert notification

        Args:
            device_id      : Failing hardware asset identifier
            component_type : Component type (HDD, CPU, etc.)
            rul_hours      : Remaining Useful Life in hours
            risk_level     : CRITICAL | WARNING
            description    : AI-generated failure description
            triggered_by   : "auto" | "manual"
            assignee       : Maintenance team member to assign

        Returns:
            ActionResult: Success/failure with job_id and CMMS ticket ID
        """
        logger.info(
            "WORK ORDER | device=%s rul=%.1fh risk=%s triggered_by=%s",
            device_id, rul_hours, risk_level, triggered_by
        )

        # Auto-determine priority from risk level
        priority = "CRITICAL" if risk_level == "CRITICAL" else "HIGH"

        full_description = (
            f"[AI-GENERATED WORK ORDER]\n"
            f"Device: {device_id}\n"
            f"Component: {component_type}\n"
            f"Predicted RUL: {rul_hours:.1f} hours\n"
            f"Risk Level: {risk_level}\n"
            f"Failure Reason: {description}\n"
            f"Triggered by: {triggered_by}\n"
            f"Created: {datetime.now(timezone.utc).isoformat()}"
        )

        # 1. Create job record
        job_id = self.db.create_maintenance_job(
            device_id      = device_id,
            component_type = component_type,
            job_type       = "WORK_ORDER",
            rul_hours      = rul_hours,
            risk_level     = risk_level,
            description    = full_description,
            priority       = priority,
            metadata       = {
                "triggered_by": triggered_by,
                "assignee":     assignee,
            },
        )

        if not job_id:
            return ActionResult(False, message="Failed to create job record")

        # 2. Submit to CMMS
        cmms_ticket_id = self._call_cmms_api(
            device_id, component_type, rul_hours, risk_level, description, job_id
        )

        # 3. Update job
        self.db.update_job_status(
            job_id  = job_id,
            status  = "PENDING",
            notes   = f"CMMS ticket: {cmms_ticket_id}" if cmms_ticket_id else "",
            cmms_id = cmms_ticket_id or "",
        )

        # 4. Alert
        self._send_alert(
            title   = f"🔧 WORK ORDER CREATED — {device_id}",
            message = f"CMMS ticket {cmms_ticket_id or 'pending'} | {description}",
            level   = "warning" if risk_level == "WARNING" else "critical",
        )

        return ActionResult(
            success     = True,
            job_id      = job_id,
            action_type = "WORK_ORDER",
            message     = f"Work order created for {device_id}. CMMS: {cmms_ticket_id or 'pending'}",
            external_id = cmms_ticket_id or "",
        )

    # =========================================================================
    # ACTION 3: RESOLVE JOB
    # =========================================================================

    def resolve_job(
        self,
        job_id:     str,
        notes:      str = "Resolved by operator",
    ) -> ActionResult:
        """Mark a maintenance job as resolved after physical work is complete."""
        success = self.db.update_job_status(
            job_id = job_id,
            status = "RESOLVED",
            notes  = notes,
        )
        msg = "Job resolved successfully" if success else "Failed to update job status"
        logger.info("JOB RESOLVED | job_id=%s | %s", job_id, msg)
        return ActionResult(success=success, job_id=job_id,
                            action_type="RESOLVE", message=msg)

    # =========================================================================
    # EXTERNAL API HELPERS
    # =========================================================================

    def _call_hypervisor_api(self, device_id: str, job_id: str) -> Optional[str]:
        """
        Call the hypervisor / cloud orchestration API to initiate VM migration.
        Returns an external migration ID, or None on failure.

        In MOCK mode (MOCK_EXTERNAL=true), returns a synthetic migration ID.
        In production, this calls the real hypervisor endpoint
        (VMware vCenter, OpenStack Nova, AWS EC2 migrate-instance, etc.)
        """
        if MOCK_EXTERNAL_CALLS:
            mock_id = f"VM-MIGR-{uuid.uuid4().hex[:8].upper()}"
            logger.info("MOCK hypervisor API | migration_id=%s device=%s", mock_id, device_id)
            return mock_id

        try:
            resp = requests.post(
                f"{HYPERVISOR_API_URL}/migrate",
                json={
                    "source_host": device_id,
                    "job_id":      job_id,
                    "priority":    "CRITICAL",
                },
                headers={"Authorization": f"Bearer {CMMS_API_KEY}"},
                timeout=10,
            )
            if resp.status_code in (200, 201, 202):
                return resp.json().get("migration_id", "")
            logger.error("Hypervisor API returned %d: %s", resp.status_code, resp.text)
        except requests.RequestException as exc:
            logger.error("Hypervisor API call failed: %s", exc)
        return None

    def _call_cmms_api(
        self,
        device_id:      str,
        component_type: str,
        rul_hours:      float,
        risk_level:     str,
        description:    str,
        job_id:         str,
    ) -> Optional[str]:
        """
        POST a new work order to the CMMS / ERP system.
        Returns the CMMS ticket ID string, or None on failure.

        In MOCK mode, returns a synthetic ticket ID like "WO-4821".
        In production, this calls the real CMMS endpoint
        (IBM Maximo, SAP PM, ServiceNow, Fiix, etc.)
        """
        if MOCK_EXTERNAL_CALLS:
            import random
            ticket_id = f"WO-{random.randint(1000, 9999)}"
            logger.info("MOCK CMMS API | ticket=%s device=%s", ticket_id, device_id)
            return ticket_id

        payload = {
            "title":            f"[AI] {component_type} failure predicted — {device_id}",
            "device_id":        device_id,
            "component_type":   component_type,
            "rul_hours":        rul_hours,
            "priority":         risk_level,
            "description":      description,
            "source_job_id":    job_id,
            "created_at":       datetime.now(timezone.utc).isoformat(),
        }

        for attempt in range(1, CMMS_RETRY_LIMIT + 1):
            try:
                resp = requests.post(
                    f"{CMMS_API_URL}/work-orders",
                    json=payload,
                    headers={
                        "Authorization": f"Bearer {CMMS_API_KEY}",
                        "Content-Type":  "application/json",
                    },
                    timeout=15,
                )
                if resp.status_code in (200, 201):
                    return resp.json().get("ticket_id", "")
                logger.warning("CMMS attempt %d returned %d", attempt, resp.status_code)
            except requests.RequestException as exc:
                logger.warning("CMMS attempt %d failed: %s", attempt, exc)

        logger.error("CMMS API failed after %d attempts for %s", CMMS_RETRY_LIMIT, device_id)
        return None

    def _send_alert(self, title: str, message: str, level: str = "info") -> None:
        """Send alert to configured webhook (Slack, PagerDuty, Teams, etc.)."""
        if not ALERT_WEBHOOK_URL:
            logger.info("ALERT [%s] %s — %s", level.upper(), title, message[:80])
            return

        try:
            requests.post(
                ALERT_WEBHOOK_URL,
                json={"text": f"*{title}*\n{message}", "level": level},
                timeout=5,
            )
        except Exception as exc:   # noqa: BLE001
            logger.warning("Alert webhook failed: %s", exc)
