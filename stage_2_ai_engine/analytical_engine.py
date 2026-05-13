"""
analytical_engine.py — Stage 2 Main Orchestrator
AI Analytical Engine

This is the primary entry point for Stage 2. It:
    1. Consumes HardwareTelemetryPayload messages from `hardware-telemetry`
       (produced by Stage 1 ingestion_worker.py)
    2. Passes each payload through the three-module pipeline:
         Module A → FeatureEngineer.compute()
         Module B → RULEngine.predict()
         Module C → TSADDetector.detect()
    3. Merges all outputs into a single PredictionPayload
    4. Publishes to the `hardware-predictions` Kafka topic
       (consumed by Stage 3 Command Center)

Thread model:
    - One AnalyticalEngine instance per process
    - ThreadPoolExecutor: one worker per active device_id for parallel inference
    - Kafka consumer runs on the main thread; inference runs on worker threads
    - All shared state (FeatureStore, model weights) is read-only after init

Stage integration:
    ← Stage 1 : consumes `hardware-telemetry`   (HardwareTelemetryPayload)
    → Stage 3 : publishes `hardware-predictions` (PredictionPayload)

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# Path resolution: allow running from project root or from stage_2 directory
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# Stage 1 schema path (sibling directory)
_STAGE1_INGESTION = os.environ.get(
    "STAGE1_PATH",
    str(_ROOT.parent / "stage_1_ingestion" / "ingestion")
)
if _STAGE1_INGESTION not in sys.path:
    sys.path.insert(0, _STAGE1_INGESTION)

try:
    from confluent_kafka import Producer, KafkaException  # type: ignore
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False
    Producer = None  # type: ignore[assignment,misc]

from module_a_preprocessing.feature_store import FeatureStore, RawReading
from module_a_preprocessing.feature_engineer import FeatureEngineer
from module_a_preprocessing.kafka_consumer import TelemetryConsumer
from module_b_rul_engine.rul_engine import RULEngine
from module_c_anomaly.tsad_model import TSADDetector
from shared.contracts import AnomalyCategory, PredictionPayload

logger = logging.getLogger(__name__)

# Configuration
KAFKA_BROKER      = "{}:{}".format(
    os.environ.get("KAFKA_BROKER_HOST", "localhost"),
    os.environ.get("KAFKA_BROKER_PORT", "9092"),
)
PREDICTIONS_TOPIC = os.environ.get("PREDICTIONS_TOPIC", "hardware-predictions")
MAX_WORKERS       = int(os.environ.get("ENGINE_WORKERS", "8"))
LOG_LEVEL         = os.environ.get("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)


# =============================================================================
# PREDICTION PRODUCER (Stage 2 → Stage 3)
# =============================================================================

class PredictionProducer:
    """
    Publishes PredictionPayload objects to the `hardware-predictions` Kafka topic.
    Mirrors the TelemetryProducer design from Stage 1 for consistency.
    """

    def __init__(self) -> None:
        self._producer = None
        self._sent = 0
        self._failed = 0

        if KAFKA_AVAILABLE:
            try:
                self._producer = Producer({
                    "bootstrap.servers": KAFKA_BROKER,
                    "acks":              "all",
                    "retries":           5,
                    "compression.type":  "lz4",
                    "linger.ms":         10,
                    "enable.idempotence": True,
                    "client.id":         f"stage2-engine-{socket.gethostname()}",
                })
                logger.info("Prediction producer connected → %s | topic=%s",
                            KAFKA_BROKER, PREDICTIONS_TOPIC)
            except Exception as exc:  # noqa: BLE001
                logger.error("Producer init failed: %s — mock mode", exc)
        else:
            logger.warning("confluent_kafka unavailable — mock publish mode")

    def publish(self, payload: PredictionPayload) -> bool:
        """Serialize and publish a PredictionPayload to Kafka."""
        msg_json = payload.to_json()
        msg_key  = payload.device_id.encode("utf-8")

        if self._producer is None:
            logger.info("MOCK PUBLISH | device=%s | rul=%.1fh | risk=%s",
                        payload.device_id, payload.rul_hours, payload.risk_level)
            return True

        try:
            self._producer.produce(
                topic    = PREDICTIONS_TOPIC,
                key      = msg_key,
                value    = msg_json.encode("utf-8"),
                callback = self._delivery_callback,
            )
            self._producer.poll(0)
            return True
        except Exception as exc:  # noqa: BLE001
            self._failed += 1
            logger.error("Kafka produce failed for %s: %s", payload.device_id, exc)
            return False

    def _delivery_callback(self, err, msg) -> None:
        if err:
            self._failed += 1
            logger.error("Delivery failed | topic=%s | %s", msg.topic(), err)
        else:
            self._sent += 1

    def flush(self, timeout: float = 10.0) -> None:
        if self._producer:
            self._producer.flush(timeout=timeout)

    def stats(self) -> dict:
        return {"sent": self._sent, "failed": self._failed}


# =============================================================================
# ANALYTICAL ENGINE — main orchestrator
# =============================================================================

class AnalyticalEngine:
    """
    Stage 2 main orchestrator.

    Pipeline per message:
        Stage1Payload → RawReading → FeatureStore.append()
                     → FeatureEngineer.compute()  → FeatureVector
                     → RULEngine.predict()         → PredictionPayload (RUL)
                     → TSADDetector.detect()        → AnomalyResult
                     → merge()                     → PredictionPayload (final)
                     → PredictionProducer.publish() → Kafka hardware-predictions

    Usage:
        engine = AnalyticalEngine()
        engine.start()   # blocks until SIGTERM
    """

    def __init__(self) -> None:
        logger.info("Initialising Stage 2 Analytical Engine...")

        # --- Module A: Feature Engineering ---
        self.feature_store   = FeatureStore()
        self.feature_engineer = FeatureEngineer(self.feature_store)

        # --- Module B: RUL Engine ---
        self.rul_engine = RULEngine()
        self.rul_engine.load_models()

        # --- Module C: TSAD Anomaly Detection ---
        self.tsad_detector = TSADDetector(device="cpu")
        self.tsad_detector.load_model()

        # --- Kafka I/O ---
        self.consumer = TelemetryConsumer(group_id="stage2-analytical-engine")
        self.producer = PredictionProducer()

        # --- Thread pool for parallel per-device inference ---
        self.executor = ThreadPoolExecutor(
            max_workers=MAX_WORKERS,
            thread_name_prefix="inference"
        )

        # --- Shutdown flag ---
        self._running = threading.Event()
        self._running.set()

        # --- Metrics ---
        self._processed   = 0
        self._errors      = 0
        self._start_time  = time.monotonic()

        signal.signal(signal.SIGTERM, self._handle_shutdown)
        signal.signal(signal.SIGINT,  self._handle_shutdown)

        logger.info("Analytical Engine ready | workers=%d", MAX_WORKERS)

    def _handle_shutdown(self, signum, frame) -> None:
        logger.info("Shutdown signal %d received — draining...", signum)
        self._running.clear()

    # =========================================================================
    # MAIN PROCESSING PIPELINE
    # =========================================================================

    def _process_payload(self, raw_payload) -> None:
        """
        Full three-module pipeline for a single Stage 1 payload.
        Runs inside a ThreadPoolExecutor worker thread.
        """
        try:
            t_start = time.monotonic()

            # --- Module A: ingest into feature store and compute features ---
            reading = RawReading(raw_payload)
            self.feature_store.append(reading)
            fv = self.feature_engineer.compute(raw_payload.device_id)

            # --- Module B: RUL prediction ---
            prediction = self.rul_engine.predict(fv)

            # --- Module C: anomaly detection ---
            anomaly = self.tsad_detector.detect(fv)

            # --- Merge anomaly results into prediction payload ---
            prediction.anomaly_score      = anomaly.anomaly_score
            prediction.is_zero_day_fault  = anomaly.is_zero_day
            prediction.anomaly_category   = anomaly.anomaly_category

            prediction.raw_outputs.tsad_reconstruction_error = anomaly.reconstruction_error
            prediction.raw_outputs.tsad_z_score              = anomaly.z_score
            prediction.raw_outputs.top_anomaly_feature       = anomaly.top_feature
            prediction.confidence.tsad_confidence_pct        = anomaly.confidence_pct

            # --- Elevate risk if TSAD flags an anomaly ---
            if anomaly.is_anomaly and not anomaly.is_zero_day:
                # TSAD corroborates — tighten the RUL estimate
                if prediction.rul_hours > 72.0:
                    prediction.rul_hours = min(prediction.rul_hours, 72.0)
                    prediction.derive_operational_flags()

            if anomaly.is_zero_day:
                # Novel fault — override to CRITICAL regardless of RUL model
                from shared.contracts import RiskLevel
                prediction.risk_level           = RiskLevel.CRITICAL.value
                prediction.trigger_work_order   = True
                prediction.prediction_rationale += "; ZERO-DAY fault pattern detected"

            # Stamp final processing latency
            prediction.processing_latency_ms = round(
                (time.monotonic() - t_start) * 1000.0, 2
            )

            # --- Publish to Stage 3 ---
            self.producer.publish(prediction)
            self._processed += 1

            logger.debug(
                "Pipeline complete | device=%s | rul=%.1fh | risk=%s | "
                "anomaly=%.3f | latency=%.1fms",
                raw_payload.device_id,
                prediction.rul_hours,
                prediction.risk_level,
                prediction.anomaly_score,
                prediction.processing_latency_ms,
            )

        except Exception as exc:  # noqa: BLE001
            self._errors += 1
            logger.error(
                "Pipeline error for device=%s: %s",
                getattr(raw_payload, "device_id", "unknown"),
                exc, exc_info=True
            )

    # =========================================================================
    # ENGINE LIFECYCLE
    # =========================================================================

    def start(self) -> None:
        """
        Start the analytical engine. Blocks until SIGTERM/SIGINT.

        The consumer streams Stage 1 payloads; each payload is submitted
        to the thread pool for non-blocking parallel inference.
        """
        logger.info("=" * 60)
        logger.info(" Stage 2 — AI Analytical Engine")
        logger.info(" Host: %s | PID: %d | Started: %s",
                    socket.gethostname(), os.getpid(),
                    datetime.now(timezone.utc).isoformat())
        logger.info(" Consuming: %s → Publishing: %s",
                    "hardware-telemetry", PREDICTIONS_TOPIC)
        logger.info("=" * 60)

        try:
            for raw_payload in self.consumer.stream():
                if not self._running.is_set():
                    break
                # Submit to thread pool — never blocks the consumer loop
                self.executor.submit(self._process_payload, raw_payload)

        except Exception as exc:  # noqa: BLE001
            logger.critical("Consumer loop crashed: %s", exc, exc_info=True)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        """Graceful shutdown — wait for in-flight inference, flush Kafka."""
        logger.info("Shutting down executor (waiting for in-flight tasks)...")
        self.executor.shutdown(wait=True, cancel_futures=False)

        logger.info("Flushing prediction producer...")
        self.producer.flush(timeout=15.0)

        self.consumer.stop()

        uptime = round((time.monotonic() - self._start_time) / 60.0, 1)
        logger.info(
            "Engine stopped | processed=%d errors=%d uptime=%.1f min | "
            "kafka=%s",
            self._processed, self._errors, uptime,
            self.producer.stats()
        )


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    try:
        engine = AnalyticalEngine()
        engine.start()
        sys.exit(0)
    except Exception as exc:  # noqa: BLE001
        logger.critical("Fatal startup error: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
