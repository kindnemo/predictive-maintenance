"""
database.py — PostgreSQL Database Layer
Stage 3: Command Center & Orchestration

Manages the two primary tables consumed by the Streamlit dashboard:
    1. health_inferences  — AI prediction outputs from Stage 2
    2. maintenance_jobs   — CMMS work orders and orchestration actions

Stage 2 integration:
    Stage 2 analytical_engine.py publishes PredictionPayload objects to the
    `hardware-predictions` Kafka topic. The Kafka-to-Postgres writer
    (kafka_to_postgres.py) in this stage consumes those messages and
    persists them into the `health_inferences` table here.

    PredictionPayload field → health_inferences column mapping:
        device_id           → device_id (primary key component)
        timestamp           → inference_timestamp (primary key component)
        component_type      → component_type
        rul_hours           → rul_hours
        health_score_pct    → health_score_pct
        risk_level          → risk_level
        anomaly_score       → anomaly_score
        is_zero_day_fault   → is_zero_day
        anomaly_category    → anomaly_category
        trigger_vm_migration → trigger_vm_migration
        trigger_work_order  → trigger_work_order
        prediction_rationale → rationale
        confidence.*        → confidence_pct
        raw_outputs.*       → stored as JSONB

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Generator, Optional

try:
    import psycopg2
    import psycopg2.extras
    from psycopg2.extras import RealDictCursor
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False
    psycopg2 = None         # type: ignore[assignment]
    RealDictCursor = dict   # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

# ─── Connection config from environment ──────────────────────────────────────
DB_CONFIG = {
    "host":     os.environ.get("POSTGRES_HOST",     "localhost"),
    "port":     int(os.environ.get("POSTGRES_PORT", "5432")),
    "database": os.environ.get("POSTGRES_DB",       "predictive_maintenance"),
    "user":     os.environ.get("POSTGRES_USER",     "pmuser"),
    "password": os.environ.get("POSTGRES_PASSWORD", "pmpassword"),
}

# ─── Risk level colours for the dashboard ────────────────────────────────────
RISK_COLOUR = {
    "CRITICAL": "#FF4B4B",   # Red
    "WARNING":  "#FFA500",   # Amber
    "HEALTHY":  "#00C853",   # Green
    "UNKNOWN":  "#9E9E9E",   # Grey
}

RISK_EMOJI = {
    "CRITICAL": "🔴",
    "WARNING":  "🟡",
    "HEALTHY":  "🟢",
    "UNKNOWN":  "⚪",
}


# =============================================================================
# CONNECTION POOL
# =============================================================================

class Database:
    """
    Thin PostgreSQL wrapper used by all Stage 3 components.

    Provides:
        - Context-managed connections (auto-commit / rollback)
        - Schema initialisation (idempotent CREATE TABLE IF NOT EXISTS)
        - CRUD helpers for health_inferences and maintenance_jobs
        - Query helpers consumed directly by the Streamlit dashboard

    Usage:
        db = Database()
        db.init_schema()
        rows = db.get_latest_inferences()
    """

    def __init__(self) -> None:
        self._config = DB_CONFIG
        self._test_connection()

    def _test_connection(self) -> None:
        """Verify the database is reachable on startup."""
        if not PSYCOPG2_AVAILABLE:
            raise RuntimeError("psycopg2 not installed")
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
            logger.info("PostgreSQL connected | host=%s db=%s",
                        self._config["host"], self._config["database"])
        except Exception as exc:   # noqa: BLE001
            logger.warning("PostgreSQL not reachable: %s — dashboard will use mock data", exc)
            raise

    @contextmanager
    def _connect(self) -> Generator:
        """Yield an auto-commit connection; roll back on error."""
        conn = psycopg2.connect(**self._config)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # =========================================================================
    # SCHEMA INITIALISATION
    # =========================================================================

    def init_schema(self) -> None:
        """
        Create all required tables if they do not exist.
        Idempotent — safe to call on every startup.
        """
        ddl = """
        -- ── health_inferences ───────────────────────────────────────────────
        -- Written by kafka_to_postgres.py (Stage 2 → Stage 3 bridge).
        -- Read by the Streamlit dashboard for all visualisations.
        CREATE TABLE IF NOT EXISTS health_inferences (
            id                  SERIAL          PRIMARY KEY,
            device_id           TEXT            NOT NULL,
            inference_timestamp TIMESTAMPTZ     NOT NULL,
            component_type      TEXT            NOT NULL,
            rul_hours           FLOAT           NOT NULL DEFAULT -1,
            health_score_pct    FLOAT           NOT NULL DEFAULT 100,
            risk_level          TEXT            NOT NULL DEFAULT 'UNKNOWN',
            anomaly_score       FLOAT           NOT NULL DEFAULT 0,
            is_zero_day         BOOLEAN         NOT NULL DEFAULT FALSE,
            anomaly_category    TEXT            NOT NULL DEFAULT 'NONE',
            trigger_vm_migration BOOLEAN        NOT NULL DEFAULT FALSE,
            trigger_work_order  BOOLEAN         NOT NULL DEFAULT FALSE,
            rationale           TEXT            NOT NULL DEFAULT '',
            top_feature         TEXT            NOT NULL DEFAULT '',
            confidence_pct      FLOAT           NOT NULL DEFAULT 0,
            raw_outputs         JSONB           NOT NULL DEFAULT '{}',
            schema_version      TEXT            NOT NULL DEFAULT '1.0.0',
            processing_latency_ms FLOAT         NOT NULL DEFAULT 0,
            created_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW()
        );

        CREATE INDEX IF NOT EXISTS idx_hi_device_ts
            ON health_inferences (device_id, inference_timestamp DESC);

        CREATE INDEX IF NOT EXISTS idx_hi_risk
            ON health_inferences (risk_level, inference_timestamp DESC);

        CREATE INDEX IF NOT EXISTS idx_hi_rul
            ON health_inferences (rul_hours, inference_timestamp DESC);

        -- ── maintenance_jobs ─────────────────────────────────────────────────
        -- Created by the orchestration module when work orders / VM migrations
        -- are triggered. Read by the dashboard for the Active Actions panel.
        CREATE TABLE IF NOT EXISTS maintenance_jobs (
            job_id              UUID            PRIMARY KEY DEFAULT gen_random_uuid(),
            device_id           TEXT            NOT NULL,
            component_type      TEXT            NOT NULL,
            job_type            TEXT            NOT NULL,   -- 'VM_MIGRATION' | 'WORK_ORDER' | 'ALERT'
            status              TEXT            NOT NULL DEFAULT 'PENDING',
            priority            TEXT            NOT NULL DEFAULT 'NORMAL',
            rul_hours_at_creation FLOAT         NOT NULL DEFAULT -1,
            risk_level          TEXT            NOT NULL DEFAULT 'UNKNOWN',
            description         TEXT            NOT NULL DEFAULT '',
            cmms_ticket_id      TEXT            NOT NULL DEFAULT '',
            assigned_to         TEXT            NOT NULL DEFAULT 'UNASSIGNED',
            created_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
            updated_at          TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
            resolved_at         TIMESTAMPTZ,
            notes               TEXT            NOT NULL DEFAULT '',
            metadata            JSONB           NOT NULL DEFAULT '{}'
        );

        CREATE INDEX IF NOT EXISTS idx_mj_device
            ON maintenance_jobs (device_id, created_at DESC);

        CREATE INDEX IF NOT EXISTS idx_mj_status
            ON maintenance_jobs (status, created_at DESC);
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(ddl)
            logger.info("Database schema initialised")
        except Exception as exc:   # noqa: BLE001
            logger.error("Schema init failed: %s", exc)

    # =========================================================================
    # health_inferences READS (consumed by Streamlit dashboard)
    # =========================================================================

    def get_latest_inferences(self, limit: int = 200) -> list[dict]:
        """
        Return the most recent inference per device — one row per asset.
        Used to populate the Global Infrastructure Overview heatmap.

        Returns rows ordered by risk severity then RUL ascending (most urgent first).
        """
        sql = """
            SELECT DISTINCT ON (device_id)
                device_id, component_type, rul_hours, health_score_pct,
                risk_level, anomaly_score, is_zero_day, anomaly_category,
                trigger_vm_migration, trigger_work_order, rationale,
                top_feature, confidence_pct, raw_outputs,
                inference_timestamp, processing_latency_ms
            FROM health_inferences
            ORDER BY device_id, inference_timestamp DESC
            LIMIT %s
        """
        return self._fetch(sql, (limit,))

    def get_device_history(
        self,
        device_id: str,
        hours:     int = 24,
    ) -> list[dict]:
        """
        Return the time-series of inferences for one device over the last N hours.
        Used to render the RUL trend chart in the Device Deep-Dive panel.
        """
        sql = """
            SELECT device_id, component_type, rul_hours, health_score_pct,
                   risk_level, anomaly_score, inference_timestamp,
                   rationale, top_feature, confidence_pct
            FROM health_inferences
            WHERE device_id = %s
              AND inference_timestamp >= NOW() - INTERVAL '%s hours'
            ORDER BY inference_timestamp ASC
        """
        return self._fetch(sql, (device_id, hours))

    def get_fleet_summary(self) -> dict:
        """
        Return aggregate fleet statistics for the dashboard header KPIs.
        Result shape:
            {total, critical, warning, healthy, unknown,
             avg_health_pct, avg_rul_hours, zero_day_count}
        """
        sql = """
            SELECT
                COUNT(*)                                    AS total,
                SUM(CASE WHEN risk_level='CRITICAL' THEN 1 ELSE 0 END) AS critical,
                SUM(CASE WHEN risk_level='WARNING'  THEN 1 ELSE 0 END) AS warning,
                SUM(CASE WHEN risk_level='HEALTHY'  THEN 1 ELSE 0 END) AS healthy,
                SUM(CASE WHEN risk_level='UNKNOWN'  THEN 1 ELSE 0 END) AS unknown,
                AVG(health_score_pct)                       AS avg_health_pct,
                AVG(CASE WHEN rul_hours >= 0 THEN rul_hours END) AS avg_rul_hours,
                SUM(CASE WHEN is_zero_day   THEN 1 ELSE 0 END) AS zero_day_count
            FROM (
                SELECT DISTINCT ON (device_id)
                    device_id, risk_level, health_score_pct,
                    rul_hours, is_zero_day
                FROM health_inferences
                ORDER BY device_id, inference_timestamp DESC
            ) latest
        """
        rows = self._fetch(sql, ())
        if rows:
            row = rows[0]
            return {
                "total":         int(row["total"]         or 0),
                "critical":      int(row["critical"]      or 0),
                "warning":       int(row["warning"]       or 0),
                "healthy":       int(row["healthy"]       or 0),
                "unknown":       int(row["unknown"]       or 0),
                "avg_health_pct":float(row["avg_health_pct"] or 100.0),
                "avg_rul_hours": float(row["avg_rul_hours"]  or -1.0),
                "zero_day_count":int(row["zero_day_count"] or 0),
            }
        return {"total":0,"critical":0,"warning":0,"healthy":0,"unknown":0,
                "avg_health_pct":100.0,"avg_rul_hours":-1.0,"zero_day_count":0}

    def get_active_alerts(self, limit: int = 50) -> list[dict]:
        """
        Return assets currently in CRITICAL or WARNING state, ordered by urgency.
        Used to populate the Active Alerts panel with action buttons.
        """
        sql = """
            SELECT DISTINCT ON (device_id)
                device_id, component_type, rul_hours, health_score_pct,
                risk_level, anomaly_score, is_zero_day, anomaly_category,
                trigger_vm_migration, trigger_work_order, rationale,
                top_feature, confidence_pct, inference_timestamp
            FROM health_inferences
            WHERE risk_level IN ('CRITICAL', 'WARNING')
            ORDER BY device_id, inference_timestamp DESC
            LIMIT %s
        """
        rows = self._fetch(sql, (limit,))
        # Sort: CRITICAL first, then by RUL ascending (most urgent first)
        rows.sort(key=lambda r: (
            0 if r["risk_level"] == "CRITICAL" else 1,
            r["rul_hours"] if r["rul_hours"] >= 0 else 9999
        ))
        return rows

    def get_throughput_history(self, hours: int = 24) -> list[dict]:
        """
        Return per-hour inference counts for the event throughput chart.
        """
        sql = """
            SELECT
                date_trunc('hour', inference_timestamp) AS hour,
                COUNT(*)                                AS event_count,
                SUM(CASE WHEN risk_level='CRITICAL' THEN 1 ELSE 0 END) AS critical_count,
                SUM(CASE WHEN anomaly_score > 0.7   THEN 1 ELSE 0 END) AS anomaly_count
            FROM health_inferences
            WHERE inference_timestamp >= NOW() - INTERVAL '%s hours'
            GROUP BY 1
            ORDER BY 1 ASC
        """
        return self._fetch(sql, (hours,))

    # =========================================================================
    # health_inferences WRITES (called by kafka_to_postgres.py)
    # =========================================================================

    def upsert_inference(self, payload: dict) -> bool:
        """
        Insert a new inference record from a Stage 2 PredictionPayload dict.
        Called by kafka_to_postgres.py on every Kafka message from
        the `hardware-predictions` topic.
        """
        sql = """
            INSERT INTO health_inferences (
                device_id, inference_timestamp, component_type,
                rul_hours, health_score_pct, risk_level,
                anomaly_score, is_zero_day, anomaly_category,
                trigger_vm_migration, trigger_work_order,
                rationale, top_feature, confidence_pct,
                raw_outputs, schema_version, processing_latency_ms
            ) VALUES (
                %(device_id)s, %(inference_timestamp)s, %(component_type)s,
                %(rul_hours)s, %(health_score_pct)s, %(risk_level)s,
                %(anomaly_score)s, %(is_zero_day)s, %(anomaly_category)s,
                %(trigger_vm_migration)s, %(trigger_work_order)s,
                %(rationale)s, %(top_feature)s, %(confidence_pct)s,
                %(raw_outputs)s, %(schema_version)s, %(processing_latency_ms)s
            )
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, {
                        "device_id":            payload.get("device_id", "unknown"),
                        "inference_timestamp":  payload.get("timestamp",
                                                datetime.now(timezone.utc).isoformat()),
                        "component_type":       payload.get("component_type", "UNKNOWN"),
                        "rul_hours":            payload.get("rul_hours", -1.0),
                        "health_score_pct":     payload.get("health_score_pct", 100.0),
                        "risk_level":           payload.get("risk_level", "UNKNOWN"),
                        "anomaly_score":        payload.get("anomaly_score", 0.0),
                        "is_zero_day":          payload.get("is_zero_day_fault", False),
                        "anomaly_category":     payload.get("anomaly_category", "NONE"),
                        "trigger_vm_migration": payload.get("trigger_vm_migration", False),
                        "trigger_work_order":   payload.get("trigger_work_order", False),
                        "rationale":            payload.get("prediction_rationale", ""),
                        "top_feature":          payload.get("top_contributing_feature", ""),
                        "confidence_pct":       payload.get("confidence", {}).get(
                                                    "ensemble_confidence_pct", 0.0),
                        "raw_outputs":          json.dumps(payload.get("raw_outputs", {})),
                        "schema_version":       payload.get("schema_version", "1.0.0"),
                        "processing_latency_ms":payload.get("processing_latency_ms", 0.0),
                    })
            return True
        except Exception as exc:   # noqa: BLE001
            logger.error("upsert_inference failed: %s", exc)
            return False

    # =========================================================================
    # maintenance_jobs CRUD
    # =========================================================================

    def create_maintenance_job(
        self,
        device_id:      str,
        component_type: str,
        job_type:       str,
        rul_hours:      float,
        risk_level:     str,
        description:    str,
        priority:       str  = "HIGH",
        metadata:       dict = None,
    ) -> Optional[str]:
        """
        Create a new maintenance job record. Returns the new job_id UUID string.
        Called by the orchestration module and the Streamlit action buttons.
        """
        sql = """
            INSERT INTO maintenance_jobs (
                device_id, component_type, job_type, status, priority,
                rul_hours_at_creation, risk_level, description, metadata
            ) VALUES (
                %s, %s, %s, 'PENDING', %s, %s, %s, %s, %s
            ) RETURNING job_id::text
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, (
                        device_id, component_type, job_type, priority,
                        rul_hours, risk_level, description,
                        json.dumps(metadata or {})
                    ))
                    row = cur.fetchone()
                    return row[0] if row else None
        except Exception as exc:   # noqa: BLE001
            logger.error("create_maintenance_job failed: %s", exc)
            return None

    def update_job_status(
        self,
        job_id:   str,
        status:   str,
        notes:    str  = "",
        cmms_id:  str  = "",
    ) -> bool:
        """Update the status of an existing maintenance job."""
        sql = """
            UPDATE maintenance_jobs
            SET status      = %s,
                notes       = CASE WHEN %s != '' THEN %s ELSE notes END,
                cmms_ticket_id = CASE WHEN %s != '' THEN %s ELSE cmms_ticket_id END,
                updated_at  = NOW(),
                resolved_at = CASE WHEN %s IN ('RESOLVED','CANCELLED')
                              THEN NOW() ELSE resolved_at END
            WHERE job_id = %s::uuid
        """
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, (
                        status, notes, notes, cmms_id, cmms_id, status,
                        job_id
                    ))
            return True
        except Exception as exc:   # noqa: BLE001
            logger.error("update_job_status failed: %s", exc)
            return False

    def get_active_jobs(self, limit: int = 100) -> list[dict]:
        """Return all non-resolved maintenance jobs for the dashboard jobs table."""
        sql = """
            SELECT job_id::text, device_id, component_type, job_type,
                   status, priority, rul_hours_at_creation, risk_level,
                   description, cmms_ticket_id, assigned_to,
                   created_at, updated_at, notes
            FROM maintenance_jobs
            WHERE status NOT IN ('RESOLVED', 'CANCELLED')
            ORDER BY
                CASE priority WHEN 'CRITICAL' THEN 0 WHEN 'HIGH' THEN 1
                              WHEN 'NORMAL'   THEN 2 ELSE 3 END,
                created_at DESC
            LIMIT %s
        """
        return self._fetch(sql, (limit,))

    def get_job_history(self, device_id: str) -> list[dict]:
        """Return all jobs ever created for a specific device."""
        sql = """
            SELECT job_id::text, job_type, status, priority,
                   description, cmms_ticket_id, created_at, resolved_at, notes
            FROM maintenance_jobs
            WHERE device_id = %s
            ORDER BY created_at DESC
            LIMIT 50
        """
        return self._fetch(sql, (device_id,))

    # =========================================================================
    # INTERNAL HELPERS
    # =========================================================================

    def _fetch(self, sql: str, params: tuple) -> list[dict]:
        """Execute a SELECT and return results as a list of dicts."""
        try:
            with self._connect() as conn:
                with conn.cursor(cursor_factory=RealDictCursor) as cur:
                    cur.execute(sql, params)
                    return [dict(r) for r in cur.fetchall()]
        except Exception as exc:   # noqa: BLE001
            logger.error("Query failed: %s", exc)
            return []


# =============================================================================
# MOCK DATABASE (for development without PostgreSQL)
# =============================================================================

class MockDatabase:
    """
    Returns realistic synthetic data when PostgreSQL is unavailable.
    Allows the Streamlit dashboard to run and be demonstrated on any
    machine — including WSL2 dev environments — without a live database.

    Automatically selected by the dashboard when the real DB is unreachable.
    """

    import random as _random
    from datetime import datetime as _dt, timezone as _tz, timedelta as _td

    _DEVICES = [
        ("srv-lko-rack7-hdd-00", "HDD"),  ("srv-lko-rack7-ssd-01", "SSD"),
        ("srv-lko-rack7-cpu-00", "CPU"),  ("gpu-node-03-gpu-00",    "GPU"),
        ("srv-lko-rack4-ram-00", "RAM"),  ("srv-lko-rack4-hdd-01", "HDD"),
        ("edge-node-11-cpu-00",  "CPU"),  ("srv-lko-rack4-ssd-02", "SSD"),
    ]

    @classmethod
    def _now(cls):
        from datetime import datetime, timezone
        return datetime.now(timezone.utc)

    def get_fleet_summary(self) -> dict:
        return {"total":8,"critical":2,"warning":3,"healthy":3,"unknown":0,
                "avg_health_pct":67.4,"avg_rul_hours":84.2,"zero_day_count":1}

    def get_latest_inferences(self, limit: int = 200) -> list[dict]:
        import random
        from datetime import timedelta
        rows = []
        risk_pool = ["CRITICAL","CRITICAL","WARNING","WARNING","WARNING","HEALTHY","HEALTHY","HEALTHY"]
        for i,(dev,comp) in enumerate(self._DEVICES):
            risk = risk_pool[i % len(risk_pool)]
            rul  = (random.uniform(10,44) if risk=="CRITICAL"
                    else random.uniform(48,160) if risk=="WARNING"
                    else random.uniform(168,8760))
            rows.append({
                "device_id":          dev,
                "component_type":     comp,
                "rul_hours":          round(rul, 1),
                "health_score_pct":   round(min(100, rul/87.6*100), 1),
                "risk_level":         risk,
                "anomaly_score":      round(random.uniform(0.6,0.95) if risk=="CRITICAL" else
                                            random.uniform(0.2,0.6)  if risk=="WARNING"  else
                                            random.uniform(0.0,0.15), 3),
                "is_zero_day":        (i == 3),
                "anomaly_category":   "THERMAL_SPIKE" if comp in ("CPU","GPU") else "SMART_DEGRADATION",
                "trigger_vm_migration": risk=="CRITICAL",
                "trigger_work_order": risk in ("CRITICAL","WARNING"),
                "rationale":          ("Reallocated sector growth 3× baseline" if comp=="HDD"
                                       else "CPU temp 2.4σ above 24h baseline" if comp=="CPU"
                                       else "SSD wear at 78%" if comp=="SSD"
                                       else "Normal operation"),
                "top_feature":        ("reallocated_sectors_rate" if comp=="HDD"
                                       else "cpu_temp_zscore"),
                "confidence_pct":     round(random.uniform(75,95), 1),
                "inference_timestamp": self._now() - timedelta(seconds=random.randint(0,60)),
                "processing_latency_ms": round(random.uniform(100,200), 1),
                "raw_outputs": {},
            })
        return rows

    def get_device_history(self, device_id: str, hours: int = 24) -> list[dict]:
        import random
        from datetime import timedelta
        rows = []
        base_rul = random.uniform(20, 500)
        for i in range(min(hours*6, 144)):   # one point per 10 min
            ts   = self._now() - timedelta(minutes=(hours*60 - i*10))
            rul  = max(0, base_rul + random.gauss(0, 5) - i * 0.1)
            risk = "CRITICAL" if rul < 48 else "WARNING" if rul < 168 else "HEALTHY"
            rows.append({"device_id":device_id,"rul_hours":round(rul,1),
                         "health_score_pct":round(min(100,rul/87.6*100),1),
                         "risk_level":risk,"anomaly_score":round(random.uniform(0,0.3),3),
                         "inference_timestamp":ts,"confidence_pct":85.0,
                         "component_type":"HDD","rationale":"","top_feature":""})
        return rows

    def get_active_alerts(self, limit: int = 50) -> list[dict]:
        all_rows = self.get_latest_inferences()
        alerts   = [r for r in all_rows if r["risk_level"] in ("CRITICAL","WARNING")]
        alerts.sort(key=lambda r:(0 if r["risk_level"]=="CRITICAL" else 1, r["rul_hours"]))
        return alerts[:limit]

    def get_throughput_history(self, hours: int = 24) -> list[dict]:
        import random
        from datetime import timedelta
        rows = []
        for h in range(hours):
            ts = self._now() - timedelta(hours=hours-h)
            rows.append({"hour":ts,"event_count":random.randint(80,120),
                         "critical_count":random.randint(0,5),
                         "anomaly_count":random.randint(2,12)})
        return rows

    def get_fleet_summary(self) -> dict:
        return {"total":8,"critical":2,"warning":3,"healthy":3,"unknown":0,
                "avg_health_pct":67.4,"avg_rul_hours":84.2,"zero_day_count":1}

    def create_maintenance_job(self,device_id,component_type,job_type,rul_hours,
                               risk_level,description,priority="HIGH",metadata=None):
        import uuid
        job_id = str(uuid.uuid4())
        logger.info("MOCK JOB CREATED | id=%s dev=%s type=%s", job_id, device_id, job_type)
        return job_id

    def update_job_status(self,job_id,status,notes="",cmms_id=""):
        logger.info("MOCK JOB UPDATED | id=%s status=%s", job_id, status)
        return True

    def get_active_jobs(self, limit: int = 100) -> list[dict]:
        import random, uuid
        from datetime import timedelta
        return [
            {"job_id":str(uuid.uuid4()),"device_id":"srv-lko-rack7-hdd-00",
             "component_type":"HDD","job_type":"WORK_ORDER","status":"PENDING",
             "priority":"CRITICAL","rul_hours_at_creation":22.3,"risk_level":"CRITICAL",
             "description":"S.M.A.R.T reallocated sectors growing — replace drive",
             "cmms_ticket_id":"WO-4821","assigned_to":"UNASSIGNED",
             "created_at":self._now()-timedelta(minutes=12),"updated_at":self._now(),
             "notes":""},
            {"job_id":str(uuid.uuid4()),"device_id":"gpu-node-03-gpu-00",
             "component_type":"GPU","job_type":"VM_MIGRATION","status":"IN_PROGRESS",
             "priority":"HIGH","rul_hours_at_creation":38.5,"risk_level":"CRITICAL",
             "description":"Live VM migration triggered — GPU thermal runaway risk",
             "cmms_ticket_id":"VM-0042","assigned_to":"auto-orchestrator",
             "created_at":self._now()-timedelta(minutes=5),"updated_at":self._now(),
             "notes":"Migration 60% complete"},
        ]

    def get_job_history(self, device_id: str) -> list[dict]:
        return []

    def upsert_inference(self, payload: dict) -> bool:
        """Accept a Stage 2 PredictionPayload dict — mock always succeeds."""
        logger.debug("MOCK upsert_inference | device=%s risk=%s",
                     payload.get("device_id"), payload.get("risk_level"))
        return True

    def init_schema(self) -> None:
        logger.info("MockDatabase: init_schema() no-op")


def get_database() -> Database | MockDatabase:
    """
    Return a real Database instance, or MockDatabase if PostgreSQL is unreachable.
    Called once at Streamlit app startup and cached in st.session_state.
    """
    try:
        db = Database()
        # Quick smoke test
        db._fetch("SELECT 1", ())
        return db
    except Exception:   # noqa: BLE001
        logger.warning("Using MockDatabase — PostgreSQL unavailable")
        return MockDatabase()
