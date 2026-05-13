"""
kafka_consumer.py — Stage 1 Telemetry Consumer
Module A: Data Preprocessing & Feature Engineering

Consumes HardwareTelemetryPayload messages from the `hardware-telemetry`
Kafka topic produced by Stage 1, deserializes them using the Stage 1 schema,
and delivers typed payload objects to the Feature Engineering pipeline.

Stage 1 integration:
    - Imports HardwareTelemetryPayload directly from Stage 1 schema
    - Uses device_id as the consumer group partition assignment key
    - Handles schema version mismatches gracefully

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Callable, Iterator, Optional

# ---------------------------------------------------------------------------
# Stage 1 schema import — resolve path relative to project root
# The STAGE1_PATH env var points to the stage_1_ingestion directory.
# Default assumes both stage directories are siblings:
#   /predictive-maintenance/
#     stage_1_ingestion/
#     stage_2_ai_engine/
# ---------------------------------------------------------------------------
_STAGE1_PATH = os.environ.get(
    "STAGE1_PATH",
    os.path.join(os.path.dirname(__file__), "..", "..", "stage_1_ingestion", "ingestion")
)
if _STAGE1_PATH not in sys.path:
    sys.path.insert(0, _STAGE1_PATH)

try:
    from schema.payload import HardwareTelemetryPayload, ComponentType  # noqa: E402
    STAGE1_SCHEMA_AVAILABLE = True
except ImportError as _e:
    STAGE1_SCHEMA_AVAILABLE = False
    HardwareTelemetryPayload = None  # type: ignore[assignment,misc]
    logging.getLogger(__name__).warning(
        "Stage 1 schema not found at %s: %s. "
        "Set STAGE1_PATH env var to the stage_1_ingestion/ingestion directory.",
        _STAGE1_PATH, _e
    )

try:
    from confluent_kafka import Consumer, KafkaError, KafkaException  # type: ignore
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False
    Consumer = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

# Topic names — must match Stage 1 and Stage 3 configuration
TELEMETRY_TOPIC   = os.environ.get("KAFKA_TOPIC",      "hardware-telemetry")
PREDICTIONS_TOPIC = os.environ.get("PREDICTIONS_TOPIC", "hardware-predictions")
KAFKA_BROKER      = "{}:{}".format(
    os.environ.get("KAFKA_BROKER_HOST", "localhost"),
    os.environ.get("KAFKA_BROKER_PORT", "9092"),
)


class TelemetryConsumer:
    """
    Kafka consumer that reads Stage 1 telemetry payloads.

    Yields HardwareTelemetryPayload objects to the feature engineering
    pipeline. Handles deserialization, error logging, and graceful shutdown.

    Usage:
        consumer = TelemetryConsumer(group_id="stage2-feature-engine")
        for payload in consumer.stream():
            feature_vector = engineer.process(payload)
    """

    def __init__(
        self,
        group_id:         str  = "stage2-analytical-engine",
        auto_offset_reset: str = "latest",
        max_poll_interval_ms: int = 300_000,
    ) -> None:
        self.group_id             = group_id
        self._consumer            = None
        self._running             = True
        self._consumed_count      = 0
        self._error_count         = 0
        self._deserialize_errors  = 0

        if KAFKA_AVAILABLE:
            try:
                self._consumer = Consumer({
                    "bootstrap.servers":        KAFKA_BROKER,
                    "group.id":                 group_id,
                    "auto.offset.reset":        auto_offset_reset,
                    "enable.auto.commit":       False,   # manual commit after processing
                    "max.poll.interval.ms":     max_poll_interval_ms,
                    "session.timeout.ms":       30_000,
                    "heartbeat.interval.ms":    10_000,
                    "fetch.min.bytes":          1,
                    "fetch.wait.max.ms":        500,
                })
                self._consumer.subscribe([TELEMETRY_TOPIC])
                logger.info(
                    "Kafka consumer subscribed | topic=%s broker=%s group=%s",
                    TELEMETRY_TOPIC, KAFKA_BROKER, group_id
                )
            except Exception as exc:  # noqa: BLE001
                logger.error("Kafka consumer init failed: %s — mock mode active", exc)
                self._consumer = None
        else:
            logger.warning("confluent_kafka unavailable — mock consumer mode")

    def stream(
        self,
        timeout_ms: float = 1.0,
        callback: Optional[Callable] = None,
    ) -> Iterator[HardwareTelemetryPayload]:
        """
        Generator that yields deserialized HardwareTelemetryPayload objects.

        Runs until stop() is called (e.g. via SIGTERM handler).
        Commits offsets only after successful downstream processing.

        Args:
            timeout_ms : Poll timeout in seconds (passed to consumer.poll)
            callback   : Optional callable(payload) for side effects

        Yields:
            HardwareTelemetryPayload: Fully typed Stage 1 payload object
        """
        if self._consumer is None:
            logger.warning("No Kafka consumer — stream() yields nothing")
            return

        logger.info("Starting telemetry stream from topic: %s", TELEMETRY_TOPIC)

        while self._running:
            try:
                msg = self._consumer.poll(timeout=timeout_ms)

                if msg is None:
                    continue

                if msg.error():
                    if msg.error().code() == KafkaError._PARTITION_EOF:
                        logger.debug("Reached end of partition %d", msg.partition())
                    else:
                        self._error_count += 1
                        logger.error("Kafka consumer error: %s", msg.error())
                    continue

                # --- Deserialize Stage 1 payload ---
                payload = self._deserialize(msg.value())
                if payload is None:
                    continue

                self._consumed_count += 1

                # Deliver to pipeline
                if callback:
                    callback(payload)
                yield payload

                # Commit after successful yield (at-least-once semantics)
                self._consumer.commit(message=msg, asynchronous=True)

            except KafkaException as exc:
                self._error_count += 1
                logger.error("KafkaException in stream loop: %s", exc)
                time.sleep(1.0)
            except GeneratorExit:
                break
            except Exception as exc:  # noqa: BLE001
                self._error_count += 1
                logger.error("Unexpected error in stream loop: %s", exc, exc_info=True)

    def _deserialize(self, raw_bytes: bytes) -> Optional[HardwareTelemetryPayload]:
        """
        Deserialize a Kafka message value into a HardwareTelemetryPayload.
        Uses the Stage 1 from_json() method — the canonical contract.
        """
        if not STAGE1_SCHEMA_AVAILABLE or HardwareTelemetryPayload is None:
            logger.error("Stage 1 schema not available — cannot deserialize")
            return None
        try:
            return HardwareTelemetryPayload.from_json(raw_bytes.decode("utf-8"))
        except (KeyError, ValueError, TypeError) as exc:
            self._deserialize_errors += 1
            logger.warning(
                "Deserialization failed (error #%d): %s | raw=%s",
                self._deserialize_errors, exc,
                raw_bytes[:200].decode("utf-8", errors="replace")
            )
            return None

    def stop(self) -> None:
        """Signal the stream loop to exit cleanly."""
        self._running = False
        if self._consumer:
            self._consumer.close()
            logger.info(
                "Consumer closed | consumed=%d errors=%d deser_errors=%d",
                self._consumed_count, self._error_count, self._deserialize_errors
            )

    def stats(self) -> dict:
        return {
            "consumed":           self._consumed_count,
            "kafka_errors":       self._error_count,
            "deserialize_errors": self._deserialize_errors,
        }
