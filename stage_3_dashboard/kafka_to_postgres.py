"""
kafka_to_postgres.py — Stage 2 → Stage 3 Bridge
Stage 3: Command Center & Orchestration

Consumes PredictionPayload messages from the `hardware-predictions` Kafka
topic (produced by Stage 2 analytical_engine.py) and persists them into
the PostgreSQL `health_inferences` table consumed by the Streamlit dashboard.

Also triggers automatic orchestration actions:
    - trigger_vm_migration=True  → calls OrchestratorClient.initiate_vm_migration()
    - trigger_work_order=True    → calls OrchestratorClient.create_work_order()

This process runs as a standalone service alongside the Streamlit dashboard.

Stage integration:
    Stage 2 → `hardware-predictions` Kafka topic → THIS BRIDGE → PostgreSQL
    Streamlit dashboard reads from PostgreSQL every 30 seconds via st.rerun()

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

# ── Stage 2 contract import ───────────────────────────────────────────────────
_STAGE2 = os.environ.get(
    "STAGE2_PATH",
    str(Path(__file__).resolve().parents[2] / "stage_2_ai_engine")
)
if _STAGE2 not in sys.path:
    sys.path.insert(0, _STAGE2)

try:
    from shared.contracts import PredictionPayload   # type: ignore[import]
    STAGE2_CONTRACT_AVAILABLE = True
except ImportError:
    STAGE2_CONTRACT_AVAILABLE = False
    PredictionPayload = None   # type: ignore[assignment,misc]

try:
    from confluent_kafka import Consumer, KafkaError   # type: ignore[import]
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False

logger = logging.getLogger(__name__)

KAFKA_BROKER        = "{}:{}".format(
    os.environ.get("KAFKA_BROKER_HOST", "localhost"),
    os.environ.get("KAFKA_BROKER_PORT", "9092"),
)
PREDICTIONS_TOPIC   = os.environ.get("PREDICTIONS_TOPIC", "hardware-predictions")
AUTO_ORCHESTRATE    = os.environ.get("AUTO_ORCHESTRATE", "true").lower() == "true"


class KafkaToPostgres:
    """
    Bridge that moves Stage 2 predictions from Kafka into PostgreSQL
    and fires automatic orchestration actions.
    """

    def __init__(self, db, orchestrator=None) -> None:
        self.db           = db
        self.orchestrator = orchestrator
        self._running     = threading.Event()
        self._running.set()
        self._consumed    = 0
        self._errors      = 0

        signal.signal(signal.SIGTERM, self._shutdown)
        signal.signal(signal.SIGINT,  self._shutdown)

    def _shutdown(self, *_) -> None:
        logger.info("Bridge shutdown signal received")
        self._running.clear()

    def run(self) -> None:
        """Start the Kafka consumer loop. Blocks until shutdown."""
        if not KAFKA_AVAILABLE:
            logger.warning("confluent_kafka not installed — bridge in mock mode")
            self._mock_loop()
            return

        consumer = Consumer({
            "bootstrap.servers":  KAFKA_BROKER,
            "group.id":           "stage3-postgres-bridge",
            "auto.offset.reset":  "latest",
            "enable.auto.commit": False,
        })
        consumer.subscribe([PREDICTIONS_TOPIC])
        logger.info("Bridge consuming %s → PostgreSQL", PREDICTIONS_TOPIC)

        while self._running.is_set():
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    logger.error("Kafka error: %s", msg.error())
                continue

            try:
                payload_dict = json.loads(msg.value().decode("utf-8"))
                self._process(payload_dict)
                consumer.commit(message=msg, asynchronous=True)
                self._consumed += 1
            except Exception as exc:   # noqa: BLE001
                self._errors += 1
                logger.error("Bridge processing error: %s", exc)

        consumer.close()
        logger.info("Bridge stopped | consumed=%d errors=%d",
                    self._consumed, self._errors)

    def _process(self, payload_dict: dict) -> None:
        """Persist to PostgreSQL and trigger orchestration if needed."""
        # 1. Write to health_inferences table
        self.db.upsert_inference(payload_dict)

        # 2. Auto-orchestrate if enabled
        if AUTO_ORCHESTRATE and self.orchestrator:
            device_id      = payload_dict.get("device_id", "")
            component_type = payload_dict.get("component_type", "UNKNOWN")
            rul_hours      = payload_dict.get("rul_hours", -1.0)
            risk_level     = payload_dict.get("risk_level", "UNKNOWN")
            rationale      = payload_dict.get("prediction_rationale", "")

            if payload_dict.get("trigger_vm_migration"):
                self.orchestrator.initiate_vm_migration(
                    device_id=device_id,
                    component_type=component_type,
                    rul_hours=rul_hours,
                    risk_level=risk_level,
                    rationale=rationale,
                    triggered_by="auto",
                )

            elif payload_dict.get("trigger_work_order"):
                self.orchestrator.create_work_order(
                    device_id=device_id,
                    component_type=component_type,
                    rul_hours=rul_hours,
                    risk_level=risk_level,
                    description=rationale or f"{component_type} degradation detected",
                    triggered_by="auto",
                )

    def _mock_loop(self) -> None:
        """Simulate bridge operation when Kafka is unavailable."""
        logger.info("Mock bridge running — no real Kafka messages will be processed")
        while self._running.is_set():
            time.sleep(5)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s")
    _stage3 = str(Path(__file__).resolve().parent.parent)
    if _stage3 not in sys.path:
        sys.path.insert(0, _stage3)

    from shared.database import get_database
    from orchestration.orchestrator import Orchestrator

    db   = get_database()
    db.init_schema()
    orch = Orchestrator(db)
    bridge = KafkaToPostgres(db=db, orchestrator=orch)
    bridge.run()
