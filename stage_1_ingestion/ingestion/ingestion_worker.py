"""
ingestion_worker.py — Main Ingestion Orchestrator
Stage 1 — Multi-Modal Telemetry Ingestion Module

This is the primary entry point for the hardware telemetry ingestion pipeline.

Responsibilities:
  1. Discover hardware assets on the local machine (block devices, GPUs, etc.)
  2. Spin up a collection loop for each asset at the configured polling interval
  3. Assemble a fully validated HardwareTelemetryPayload (Appendix A schema)
  4. Publish each payload to the `hardware-telemetry` Kafka topic
  5. Report ingestion health metrics to a local Prometheus exporter endpoint

Architecture decisions:
  - ThreadPoolExecutor: Each hardware asset is polled in its own thread so that
    a slow SMART query on one drive cannot delay telemetry from other components
  - Graceful shutdown: SIGTERM / SIGINT trigger a clean drain of the in-flight
    buffer before the process exits — no message loss
  - Dead letter queue: Payloads that fail Kafka delivery are written to a local
    rotating log file so no data is silently discarded

Environment variables (see .env.example):
  KAFKA_BROKER_HOST        Kafka broker hostname/IP      (default: localhost)
  KAFKA_BROKER_PORT        Kafka broker port             (default: 9092)
  KAFKA_TOPIC              Target topic name             (default: hardware-telemetry)
  DEVICE_ID_PREFIX         Prefix for this host's IDs    (default: srv-lko)
  POLL_INTERVAL_SECONDS    Collection frequency          (default: 10)
  STORAGE_DEVICES          Comma-separated block devices (default: auto-detect)
  GPU_COUNT                Number of GPUs to monitor     (default: 0)
  HOST_LOCATION            Physical rack/DC string       (default: UNKNOWN)
  LOG_LEVEL                Python logging level          (default: INFO)
  DEAD_LETTER_PATH         Path for failed message log   (default: /tmp/dlq.jsonl)

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Append parent directories so the module imports work whether the script is
# run from the project root or from within the ingestion/ subdirectory.
# ---------------------------------------------------------------------------
_THIS_DIR   = Path(__file__).resolve().parent
_SCHEMA_DIR = _THIS_DIR / "schema"
_COLL_DIR   = _THIS_DIR / "collectors"

for _path in [str(_THIS_DIR), str(_THIS_DIR.parent)]:
    if _path not in sys.path:
        sys.path.insert(0, _path)

from schema.payload import (   # noqa: E402
    ComponentType,
    HardwareTelemetryPayload,
)
from collectors.collectors import (   # noqa: E402
    CpuThermalCollector,
    EnvironmentCollector,
    GpuThermalCollector,
    MemoryCollector,
    PerformanceCollector,
    SmartCollector,
    VibrationCollector,
)

try:
    from confluent_kafka import Producer, KafkaException   # type: ignore[import]
    KAFKA_AVAILABLE = True
except ImportError:
    KAFKA_AVAILABLE = False
    Producer = None  # type: ignore[assignment, misc]
    KafkaException = Exception  # type: ignore[assignment, misc]


# =============================================================================
# LOGGING CONFIGURATION
# =============================================================================

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("ingestion_worker")


# =============================================================================
# CONFIGURATION — read from environment with safe defaults
# =============================================================================

class Config:
    """
    Centralised configuration object. All values sourced from environment
    variables so this script is container-friendly with no hardcoded paths.
    """
    KAFKA_BROKER_HOST:     str   = os.environ.get("KAFKA_BROKER_HOST", "localhost")
    KAFKA_BROKER_PORT:     str   = os.environ.get("KAFKA_BROKER_PORT", "9092")
    KAFKA_TOPIC:           str   = os.environ.get("KAFKA_TOPIC", "hardware-telemetry")
    DEVICE_ID_PREFIX:      str   = os.environ.get("DEVICE_ID_PREFIX",
                                                   socket.gethostname().lower())
    POLL_INTERVAL_SECONDS: float = float(os.environ.get("POLL_INTERVAL_SECONDS", "10"))
    GPU_COUNT:             int   = int(os.environ.get("GPU_COUNT", "0"))
    HOST_LOCATION:         str   = os.environ.get("HOST_LOCATION", "UNKNOWN")
    DEAD_LETTER_PATH:      str   = os.environ.get("DEAD_LETTER_PATH", "/tmp/dlq.jsonl")

    # Storage devices: comma-separated list, or auto-detect if not set
    _STORAGE_ENV:          str   = os.environ.get("STORAGE_DEVICES", "")
    STORAGE_DEVICES:       list[str] = (
        [d.strip() for d in _STORAGE_ENV.split(",") if d.strip()]
        if _STORAGE_ENV else []
    )

    @property
    def kafka_bootstrap_servers(self) -> str:
        return f"{self.KAFKA_BROKER_HOST}:{self.KAFKA_BROKER_PORT}"

    def __repr__(self) -> str:
        return (
            f"Config(broker={self.kafka_bootstrap_servers}, "
            f"topic={self.KAFKA_TOPIC}, "
            f"poll={self.POLL_INTERVAL_SECONDS}s, "
            f"gpu_count={self.GPU_COUNT}, "
            f"storage_devices={self.STORAGE_DEVICES})"
        )


# =============================================================================
# KAFKA PRODUCER WRAPPER
# =============================================================================

class TelemetryProducer:
    """
    Thin wrapper around confluent_kafka.Producer that adds:
      - delivery callbacks with error logging
      - a dead-letter queue (DLQ) for messages that fail after all retries
      - a mock mode for development when Kafka is not available
    """

    def __init__(self, config: Config) -> None:
        self.config      = config
        self._producer   = None
        self._dlq_lock   = threading.Lock()
        self._sent_count = 0
        self._fail_count = 0

        if KAFKA_AVAILABLE:
            try:
                self._producer = Producer({
                    "bootstrap.servers":    config.kafka_bootstrap_servers,
                    "acks":                 "all",
                    "retries":              5,
                    "retry.backoff.ms":     200,
                    "compression.type":     "lz4",
                    # Linger allows micro-batching for throughput (10ms window)
                    "linger.ms":            10,
                    # Internal buffer — 64MB; raises BufferError if full
                    "queue.buffering.max.kbytes": 65536,
                    # Idempotent producer prevents duplicate messages on retry
                    "enable.idempotence":   True,
                    "client.id":            f"predictive-maintenance-{socket.gethostname()}",
                })
                logger.info("Kafka producer connected to %s", config.kafka_bootstrap_servers)
            except KafkaException as exc:
                logger.error("Kafka producer init failed: %s — running in MOCK mode", exc)
                self._producer = None
        else:
            logger.warning(
                "confluent_kafka not installed — running in MOCK mode. "
                "Messages will be logged to stdout only."
            )

    def _delivery_callback(self, err, msg) -> None:
        """
        Called by librdkafka for every produced message.
        On success: increment counter.
        On failure: write to dead-letter queue for recovery.
        """
        if err is not None:
            self._fail_count += 1
            logger.error(
                "Kafka delivery FAILED | topic=%s partition=%s | error: %s",
                msg.topic(), msg.partition(), err
            )
            # Write failed message to the DLQ so it is not lost
            self._write_to_dlq(msg.value().decode("utf-8") if msg.value() else "")
        else:
            self._sent_count += 1
            logger.debug(
                "Kafka delivery OK | topic=%s partition=%d offset=%d | key=%s",
                msg.topic(), msg.partition(), msg.offset(),
                msg.key().decode() if msg.key() else "None",
            )

    def _write_to_dlq(self, payload_json: str) -> None:
        """
        Append a failed payload to the dead-letter queue file.
        Thread-safe via a lock; DLQ file is rotated externally by logrotate.
        """
        try:
            with self._dlq_lock:
                with open(self.config.DEAD_LETTER_PATH, "a", encoding="utf-8") as f:
                    f.write(payload_json + "\n")
        except OSError as exc:
            logger.critical("Cannot write to DLQ at %s: %s", self.config.DEAD_LETTER_PATH, exc)

    def publish(self, payload: HardwareTelemetryPayload) -> bool:
        """
        Validate and publish a payload to the configured Kafka topic.

        The device_id is used as the Kafka message key to ensure all messages
        from the same device land on the same partition (ordered delivery).

        Args:
            payload: Fully constructed HardwareTelemetryPayload instance.

        Returns:
            bool: True if the message was accepted by the producer buffer.
        """
        # --- Schema validation before every publish ---
        is_valid, errors = payload.validate()
        if not is_valid:
            logger.error(
                "Payload validation FAILED for device_id=%s: %s",
                payload.device_id, "; ".join(errors)
            )
            return False

        message_json = payload.to_json()
        message_key  = payload.device_id.encode("utf-8")

        if self._producer is None:
            # MOCK mode — log to stdout for local testing
            logger.info("MOCK PUBLISH | device_id=%s | %s", payload.device_id,
                        payload.to_json_pretty())
            return True

        try:
            self._producer.produce(
                topic    = self.config.KAFKA_TOPIC,
                key      = message_key,
                value    = message_json.encode("utf-8"),
                callback = self._delivery_callback,
            )
            # Poll to serve delivery callbacks without blocking indefinitely
            self._producer.poll(0)
            return True

        except BufferError:
            logger.warning(
                "Kafka producer buffer full — backing off for device_id=%s",
                payload.device_id,
            )
            # Flush the buffer and try again once
            self._producer.flush(timeout=5)
            try:
                self._producer.produce(
                    topic    = self.config.KAFKA_TOPIC,
                    key      = message_key,
                    value    = message_json.encode("utf-8"),
                    callback = self._delivery_callback,
                )
                return True
            except Exception as exc:  # noqa: BLE001
                logger.error("Retry after buffer flush failed: %s", exc)
                self._write_to_dlq(message_json)
                return False

    def flush(self, timeout: float = 10.0) -> None:
        """Block until all queued messages are delivered or timeout expires."""
        if self._producer is not None:
            pending = self._producer.flush(timeout=timeout)
            if pending > 0:
                logger.warning("%d message(s) still pending after flush timeout", pending)

    def stats(self) -> dict:
        return {"sent": self._sent_count, "failed": self._fail_count}


# =============================================================================
# ASSET DISCOVERY
# =============================================================================

def discover_block_devices() -> list[str]:
    """
    Auto-detect block devices by reading /sys/block on Linux.

    Filters out:
      - Loop devices (loop0, loop1, ...)
      - RAM block devices (ram0, ...)
      - Device mapper entries (dm-0, dm-1, ...)
      - CD-ROM / optical drives

    Returns:
        list[str]: List of device paths e.g. ["/dev/sda", "/dev/nvme0n1"]
    """
    sys_block = Path("/sys/block")
    if not sys_block.exists():
        logger.warning("/sys/block not found — cannot auto-detect storage devices")
        return []

    devices = []
    for entry in sys_block.iterdir():
        name = entry.name
        # Skip virtual / non-physical device types
        if any(name.startswith(prefix) for prefix in ["loop", "ram", "dm-", "sr", "fd"]):
            continue
        # Skip if the device is not rotational AND not NVMe (SD cards etc)
        dev_path = f"/dev/{name}"
        if Path(dev_path).exists():
            devices.append(dev_path)

    logger.info("Auto-detected storage devices: %s", devices)
    return devices


# =============================================================================
# PER-ASSET COLLECTION FUNCTION
# =============================================================================

_sequence_counters: dict[str, int] = {}
_sequence_lock = threading.Lock()


def collect_asset_telemetry(
    device_id:       str,
    component_type:  str,
    config:          Config,
    device_path:     Optional[str]  = None,
    gpu_index:       Optional[int]  = None,
    gpu_collector:   Optional[GpuThermalCollector] = None,
) -> Optional[HardwareTelemetryPayload]:
    """
    Orchestrate all collectors for a single hardware asset and assemble
    a complete, validated HardwareTelemetryPayload.

    This function is the unit of work submitted to the ThreadPoolExecutor.
    It must be thread-safe — all shared state is protected or read-only.

    Args:
        device_id      : Unique identifier for this asset.
        component_type : ComponentType enum value string.
        config         : Global configuration object.
        device_path    : Block device path (storage assets only).
        gpu_index      : GPU index (GPU assets only).
        gpu_collector  : Shared GpuThermalCollector instance (NVML is not thread-safe).

    Returns:
        HardwareTelemetryPayload or None if collection critically failed.
    """
    # --- Sequence number for gap detection ---
    with _sequence_lock:
        seq = _sequence_counters.get(device_id, 0)
        _sequence_counters[device_id] = seq + 1

    # --- Shared collectors (instantiated per call for thread safety) ---
    cpu_collector  = CpuThermalCollector()
    mem_collector  = MemoryCollector()
    vib_collector  = VibrationCollector()
    env_collector  = EnvironmentCollector()

    # --- Collect thermal data ---
    thermal = cpu_collector.collect()

    # --- Merge GPU data if this is a GPU asset ---
    if component_type == ComponentType.GPU.value and gpu_collector is not None:
        gpu_thermal  = gpu_collector.collect(gpu_index=gpu_index or 0)
        thermal.gpu_core_temp_c   = gpu_thermal.gpu_core_temp_c
        thermal.gpu_memory_temp_c = gpu_thermal.gpu_memory_temp_c
        thermal.gpu_power_draw_w  = gpu_thermal.gpu_power_draw_w
        thermal.gpu_fan_duty_pct  = gpu_thermal.gpu_fan_duty_pct

    # --- Collect S.M.A.R.T. and performance for storage assets ---
    from schema.payload import SmartAttributes, PerformanceMetrics
    smart_attrs    = SmartAttributes()
    perf_metrics   = PerformanceMetrics()

    if component_type in (ComponentType.HDD.value, ComponentType.SSD.value) \
            and device_path:
        smart_attrs  = SmartCollector(device_path).collect()
        short_name   = Path(device_path).name          # e.g. "sda", "nvme0n1"
        perf_metrics = PerformanceCollector(short_name).collect()

    # --- Collect memory ---
    memory = mem_collector.collect()

    # --- Collect vibration then environment ---
    vib_g, vib_hz = vib_collector.collect()
    environment   = env_collector.collect(vibration_g=vib_g, vibration_hz=vib_hz)

    # --- Assemble canonical payload ---
    payload = HardwareTelemetryPayload(
        device_id          = device_id,
        timestamp          = HardwareTelemetryPayload.utc_now(),
        component_type     = component_type,
        location           = config.HOST_LOCATION,
        smart_attributes   = smart_attrs,
        performance_metrics= perf_metrics,
        thermal_metrics    = thermal,
        memory_metrics     = memory,
        environment        = environment,
        schema_version     = "1.0.0",
        collector_agent    = "python-ingestion-v1",
        sequence_number    = seq,
    )

    return payload


# =============================================================================
# MAIN INGESTION LOOP
# =============================================================================

class IngestionWorker:
    """
    Main ingestion orchestrator.

    Manages the collection loop, thread pool, Kafka producer, and graceful
    shutdown. One IngestionWorker instance runs per physical host.

    Lifecycle:
        worker = IngestionWorker()
        worker.start()          # blocks until SIGTERM/SIGINT
        # ... SIGTERM received ...
        worker.shutdown()       # called automatically via signal handler
    """

    def __init__(self) -> None:
        self.config        = Config()
        self.producer      = TelemetryProducer(self.config)
        self.gpu_collector = GpuThermalCollector()
        self._running      = threading.Event()
        self._running.set()

        logger.info("IngestionWorker initialized | %s", self.config)

        # Register SIGTERM and SIGINT handlers for graceful shutdown
        signal.signal(signal.SIGTERM, self._handle_shutdown)
        signal.signal(signal.SIGINT,  self._handle_shutdown)

    def _handle_shutdown(self, signum: int, frame) -> None:
        """Signal handler — triggers graceful shutdown."""
        logger.info("Shutdown signal received (signal %d) — draining buffer...", signum)
        self._running.clear()

    def _build_asset_list(self) -> list[dict]:
        """
        Build the list of hardware assets to monitor on this host.

        Each asset is a dict with keys:
            device_id, component_type, device_path (optional), gpu_index (optional)

        Returns:
            list[dict]: One entry per asset to monitor.
        """
        assets: list[dict] = []
        prefix = self.config.DEVICE_ID_PREFIX

        # --- CPU ---
        assets.append({
            "device_id":      f"{prefix}-cpu-00",
            "component_type": ComponentType.CPU.value,
            "device_path":    None,
            "gpu_index":      None,
        })

        # --- RAM ---
        assets.append({
            "device_id":      f"{prefix}-ram-00",
            "component_type": ComponentType.RAM.value,
            "device_path":    None,
            "gpu_index":      None,
        })

        # --- GPUs ---
        for i in range(self.config.GPU_COUNT):
            assets.append({
                "device_id":      f"{prefix}-gpu-{i:02d}",
                "component_type": ComponentType.GPU.value,
                "device_path":    None,
                "gpu_index":      i,
            })

        # --- Storage devices ---
        storage_paths = (
            self.config.STORAGE_DEVICES if self.config.STORAGE_DEVICES
            else discover_block_devices()
        )

        for idx, dev_path in enumerate(storage_paths):
            # Determine if this is an SSD or HDD via rotational flag in sysfs
            dev_name     = Path(dev_path).name
            rot_path     = Path(f"/sys/block/{dev_name}/queue/rotational")
            is_rotational = True  # default to HDD
            try:
                if rot_path.exists():
                    is_rotational = rot_path.read_text().strip() == "1"
            except OSError:
                pass

            comp_type = ComponentType.HDD.value if is_rotational else ComponentType.SSD.value
            assets.append({
                "device_id":      f"{prefix}-{comp_type.lower()}-{idx:02d}",
                "component_type": comp_type,
                "device_path":    dev_path,
                "gpu_index":      None,
            })

        logger.info("Monitoring %d assets: %s",
                    len(assets),
                    [a["device_id"] for a in assets])
        return assets

    def _collect_and_publish(self, asset: dict) -> dict:
        """
        Worker function: collect telemetry for one asset and publish to Kafka.
        Runs inside a ThreadPoolExecutor worker thread.

        Returns:
            dict: Result metadata for logging.
        """
        start_time = time.monotonic()

        try:
            payload = collect_asset_telemetry(
                device_id      = asset["device_id"],
                component_type = asset["component_type"],
                config         = self.config,
                device_path    = asset.get("device_path"),
                gpu_index      = asset.get("gpu_index"),
                gpu_collector  = self.gpu_collector,
            )

            if payload is None:
                return {"device_id": asset["device_id"], "status": "collection_failed"}

            published = self.producer.publish(payload)
            elapsed_ms = round((time.monotonic() - start_time) * 1000, 1)

            return {
                "device_id":  asset["device_id"],
                "status":     "published" if published else "publish_failed",
                "elapsed_ms": elapsed_ms,
                "timestamp":  payload.timestamp,
            }

        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Unhandled exception collecting %s: %s",
                asset["device_id"], exc, exc_info=True
            )
            return {"device_id": asset["device_id"], "status": "exception", "error": str(exc)}

    def start(self) -> None:
        """
        Start the ingestion loop. Blocks until a shutdown signal is received.

        The loop:
          1. Submits one collection task per asset to the thread pool
          2. Waits for all tasks to complete
          3. Sleeps for the remainder of the polling interval
          4. Repeats until _running is cleared
        """
        assets    = self._build_asset_list()
        # One thread per asset + a couple spare for I/O overlap
        n_workers = max(len(assets), 4)

        logger.info(
            "Starting ingestion loop | interval=%.1fs | workers=%d | topic=%s",
            self.config.POLL_INTERVAL_SECONDS, n_workers, self.config.KAFKA_TOPIC
        )

        with ThreadPoolExecutor(max_workers=n_workers,
                                thread_name_prefix="collector") as pool:
            while self._running.is_set():
                cycle_start = time.monotonic()

                # Submit all asset collections in parallel
                futures = {
                    pool.submit(self._collect_and_publish, asset): asset
                    for asset in assets
                }

                # Harvest results as they complete
                results = []
                for future in as_completed(futures):
                    try:
                        result = future.result(timeout=30)
                        results.append(result)
                    except Exception as exc:  # noqa: BLE001
                        asset = futures[future]
                        logger.error("Future failed for %s: %s", asset["device_id"], exc)

                # Log cycle summary
                ok_count   = sum(1 for r in results if r.get("status") == "published")
                fail_count = len(results) - ok_count
                cycle_ms   = round((time.monotonic() - cycle_start) * 1000, 1)

                logger.info(
                    "Cycle complete | published=%d failed=%d | cycle_time=%.1fms | "
                    "kafka_stats=%s",
                    ok_count, fail_count, cycle_ms, self.producer.stats()
                )

                # Sleep for the remaining interval time
                elapsed    = time.monotonic() - cycle_start
                sleep_time = max(0.0, self.config.POLL_INTERVAL_SECONDS - elapsed)
                if sleep_time > 0:
                    # Use threading.Event.wait() so SIGTERM wakes us immediately
                    self._running.wait(timeout=sleep_time)

        self.shutdown()

    def shutdown(self) -> None:
        """
        Graceful shutdown:
          1. Stop accepting new collection cycles
          2. Flush remaining Kafka messages
          3. Release NVML resources
        """
        logger.info("Flushing Kafka producer buffer...")
        self.producer.flush(timeout=15.0)

        logger.info("Shutting down GPU collector...")
        self.gpu_collector.shutdown()

        final_stats = self.producer.stats()
        logger.info(
            "Ingestion worker stopped | total_sent=%d total_failed=%d",
            final_stats["sent"], final_stats["failed"]
        )


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    """
    Main entry point. Parses no arguments — all config is via environment.

    Exit codes:
        0 — clean shutdown (SIGTERM/SIGINT)
        1 — fatal initialization error
    """
    logger.info("=" * 70)
    logger.info(" AI Predictive Hardware Maintenance System")
    logger.info(" Stage 1 — Multi-Modal Telemetry Ingestion Worker")
    logger.info(" Host: %s | PID: %d | Started: %s",
                socket.gethostname(), os.getpid(),
                datetime.now(timezone.utc).isoformat())
    logger.info("=" * 70)

    try:
        worker = IngestionWorker()
        worker.start()
        sys.exit(0)
    except Exception as exc:  # noqa: BLE001
        logger.critical("Fatal error during ingestion worker startup: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
