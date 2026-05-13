"""
feature_store.py — Rolling Window Feature Store
Module A: Data Preprocessing & Feature Engineering

Maintains a per-device rolling window of raw telemetry readings backed by
SQLite for persistence across restarts. The in-memory deque provides O(1)
appends and O(n) window reads without repeated disk I/O.

Design:
    - Each device_id gets its own deque capped at MAX_WINDOW_SIZE readings
    - On startup, the last MAX_WINDOW_SIZE readings are loaded from SQLite
    - On every new reading, the deque is updated and SQLite is written async
    - The feature engineer reads directly from the in-memory deque

Window sizes:
    - MAX_WINDOW_SIZE     : 8640  readings = 24 hours at 10s poll interval
    - MIN_SEQUENCE_LENGTH : 60    readings = 10 minutes (minimum for LSTM)
    - BASELINE_WINDOW     : 4320  readings = 12 hours (for Z-score baseline)

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Deque, Optional

logger = logging.getLogger(__name__)

# Window configuration — aligned to Stage 1 poll interval (10 seconds)
STAGE2_ROOT          = Path(__file__).resolve().parents[1]
MAX_WINDOW_SIZE      = int(os.environ.get("MAX_WINDOW_SIZE",   "8640"))  # 24 hours
MIN_SEQUENCE_LENGTH  = int(os.environ.get("MIN_SEQ_LENGTH",    "60"))    # 10 minutes
BASELINE_WINDOW      = int(os.environ.get("BASELINE_WINDOW",   "4320"))  # 12 hours
DB_PATH              = os.environ.get("FEATURE_DB_PATH",
                                       str(STAGE2_ROOT / "data" / "feature_store" / "telemetry.db"))


class RawReading:
    """
    Lightweight wrapper for a single raw telemetry reading stored in the window.
    Extracts only the scalar fields needed for feature engineering — avoids
    keeping the entire HardwareTelemetryPayload in memory.
    """
    __slots__ = (
        "device_id", "timestamp", "component_type",
        # Thermal
        "cpu_temp_c", "gpu_temp_c",
        # S.M.A.R.T.
        "reallocated_sectors", "pending_sectors", "uncorrectable_errors",
        "power_on_hours", "smart_temp_c", "ssd_life_left_pct",
        # Performance
        "iops_read", "iops_write", "latency_ms",
        # Memory
        "ram_usage_pct", "ecc_correctable", "ecc_uncorrectable",
        # Environment
        "ambient_temp_c", "vibration_g", "vibration_hz",
        # Metadata
        "sequence_number",
    )

    def __init__(self, payload) -> None:
        """
        Construct from a Stage 1 HardwareTelemetryPayload.
        Uses getattr with defaults so missing fields never raise.
        """
        sm  = payload.smart_attributes
        th  = payload.thermal_metrics
        pf  = payload.performance_metrics
        mem = payload.memory_metrics
        env = payload.environment

        self.device_id          = payload.device_id
        self.timestamp          = payload.timestamp
        self.component_type     = payload.component_type
        self.sequence_number    = payload.sequence_number

        # Thermal
        self.cpu_temp_c         = float(th.cpu_package_temp_c or 0.0)
        self.gpu_temp_c         = float(th.gpu_core_temp_c or 0.0)

        # S.M.A.R.T.
        self.reallocated_sectors     = int(sm.reallocated_sectors_count or 0)
        self.pending_sectors         = int(sm.current_pending_sector_count or 0)
        self.uncorrectable_errors    = int(sm.reported_uncorrectable_errors or 0)
        self.power_on_hours          = int(sm.power_on_hours or 0)
        self.smart_temp_c            = float(sm.temperature_celsius or 0.0)
        self.ssd_life_left_pct       = float(sm.ssd_life_left_pct or 100.0)

        # Performance
        self.iops_read          = float(pf.iops_read or 0.0)
        self.iops_write         = float(pf.iops_write or 0.0)
        self.latency_ms         = float(pf.latency_ms or 0.0)

        # Memory
        self.ram_usage_pct      = float(mem.usage_pct or 0.0)
        self.ecc_correctable    = int(mem.ecc_correctable_errors or 0)
        self.ecc_uncorrectable  = int(mem.ecc_uncorrectable_errors or 0)

        # Environment
        self.ambient_temp_c     = float(env.ambient_temperature_c or 0.0)
        self.vibration_g        = float(env.rack_vibration_g or 0.0)
        self.vibration_hz       = float(env.rack_vibration_hz or 0.0)

    def to_dict(self) -> dict:
        return {slot: getattr(self, slot) for slot in self.__slots__}

    @classmethod
    def from_dict(cls, d: dict) -> "RawReading":
        obj = object.__new__(cls)
        for slot in cls.__slots__:
            setattr(obj, slot, d.get(slot, 0))
        return obj


class FeatureStore:
    """
    Per-device rolling window store with SQLite persistence.

    Thread-safe: all operations are protected by a per-device lock.
    SQLite writes are performed in a background thread to avoid blocking
    the main feature engineering loop.

    Usage:
        store = FeatureStore()
        store.append(raw_reading)
        window = store.get_window("srv-lko-01-hdd-00", size=360)
    """

    def __init__(self, db_path: str = DB_PATH) -> None:
        self._db_path   = db_path
        self._windows:  dict[str, Deque[RawReading]] = {}
        self._locks:    dict[str, threading.Lock]    = {}
        self._global_lock = threading.Lock()
        self._write_executor = None

        # Ensure DB directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._load_from_db()

        logger.info(
            "FeatureStore initialized | db=%s | devices_loaded=%d",
            db_path, len(self._windows)
        )

    # -------------------------------------------------------------------------
    # PUBLIC INTERFACE
    # -------------------------------------------------------------------------

    def append(self, reading: RawReading) -> None:
        """
        Append a new reading to the device's rolling window.
        Evicts the oldest reading when the window is full.
        Persists to SQLite asynchronously.
        """
        device_id = reading.device_id

        with self._get_lock(device_id):
            window = self._get_or_create_window(device_id)
            window.append(reading)

        # Async SQLite write — don't block the feature pipeline
        t = threading.Thread(
            target=self._persist_reading,
            args=(reading,),
            daemon=True,
        )
        t.start()

    def get_window(
        self,
        device_id: str,
        size: Optional[int] = None,
    ) -> list[RawReading]:
        """
        Return a copy of the most recent `size` readings for a device.

        Args:
            device_id : Device identifier (Stage 1 primary key)
            size      : Number of readings to return. None = full window.

        Returns:
            list[RawReading]: Ordered oldest → newest. Empty if device unknown.
        """
        with self._get_lock(device_id):
            window = self._windows.get(device_id)
            if window is None:
                return []
            readings = list(window)

        if size is not None:
            return readings[-size:]
        return readings

    def window_size(self, device_id: str) -> int:
        """Return current window size for a device."""
        with self._get_lock(device_id):
            w = self._windows.get(device_id)
            return len(w) if w else 0

    def all_device_ids(self) -> list[str]:
        """Return all device IDs currently tracked."""
        with self._global_lock:
            return list(self._windows.keys())

    # -------------------------------------------------------------------------
    # INTERNAL HELPERS
    # -------------------------------------------------------------------------

    def _get_lock(self, device_id: str) -> threading.Lock:
        with self._global_lock:
            if device_id not in self._locks:
                self._locks[device_id] = threading.Lock()
            return self._locks[device_id]

    def _get_or_create_window(self, device_id: str) -> Deque[RawReading]:
        with self._global_lock:
            if device_id not in self._windows:
                self._windows[device_id] = deque(maxlen=MAX_WINDOW_SIZE)
        return self._windows[device_id]

    # -------------------------------------------------------------------------
    # SQLite PERSISTENCE
    # -------------------------------------------------------------------------

    def _init_db(self) -> None:
        """Create the SQLite schema if it does not exist."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS telemetry_readings (
                    device_id          TEXT    NOT NULL,
                    timestamp          TEXT    NOT NULL,
                    component_type     TEXT    NOT NULL,
                    sequence_number    INTEGER NOT NULL,
                    cpu_temp_c         REAL    DEFAULT 0,
                    gpu_temp_c         REAL    DEFAULT 0,
                    reallocated_sectors INTEGER DEFAULT 0,
                    pending_sectors    INTEGER DEFAULT 0,
                    uncorrectable_errors INTEGER DEFAULT 0,
                    power_on_hours     INTEGER DEFAULT 0,
                    smart_temp_c       REAL    DEFAULT 0,
                    ssd_life_left_pct  REAL    DEFAULT 100,
                    iops_read          REAL    DEFAULT 0,
                    iops_write         REAL    DEFAULT 0,
                    latency_ms         REAL    DEFAULT 0,
                    ram_usage_pct      REAL    DEFAULT 0,
                    ecc_correctable    INTEGER DEFAULT 0,
                    ecc_uncorrectable  INTEGER DEFAULT 0,
                    ambient_temp_c     REAL    DEFAULT 0,
                    vibration_g        REAL    DEFAULT 0,
                    vibration_hz       REAL    DEFAULT 0,
                    PRIMARY KEY (device_id, timestamp)
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_device_timestamp
                ON telemetry_readings (device_id, timestamp DESC)
            """)
            conn.commit()

    def _load_from_db(self) -> None:
        """
        On startup, load the last MAX_WINDOW_SIZE readings per device
        from SQLite to restore the rolling windows.
        """
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.row_factory = sqlite3.Row
                # Get distinct devices
                devices = [r[0] for r in conn.execute(
                    "SELECT DISTINCT device_id FROM telemetry_readings"
                ).fetchall()]

                for device_id in devices:
                    rows = conn.execute("""
                        SELECT * FROM telemetry_readings
                        WHERE device_id = ?
                        ORDER BY timestamp DESC
                        LIMIT ?
                    """, (device_id, MAX_WINDOW_SIZE)).fetchall()

                    # Rows are newest-first; reverse to oldest-first for the deque
                    self._windows[device_id] = deque(
                        [RawReading.from_dict(dict(r)) for r in reversed(rows)],
                        maxlen=MAX_WINDOW_SIZE
                    )
                    logger.debug(
                        "Loaded %d readings for device %s from SQLite",
                        len(self._windows[device_id]), device_id
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load from SQLite on startup: %s", exc)

    def _persist_reading(self, reading: RawReading) -> None:
        """Write a single reading to SQLite. Runs in a background thread."""
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO telemetry_readings VALUES
                    (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """, (
                    reading.device_id, reading.timestamp, reading.component_type,
                    reading.sequence_number,
                    reading.cpu_temp_c, reading.gpu_temp_c,
                    reading.reallocated_sectors, reading.pending_sectors,
                    reading.uncorrectable_errors, reading.power_on_hours,
                    reading.smart_temp_c, reading.ssd_life_left_pct,
                    reading.iops_read, reading.iops_write, reading.latency_ms,
                    reading.ram_usage_pct, reading.ecc_correctable,
                    reading.ecc_uncorrectable,
                    reading.ambient_temp_c, reading.vibration_g, reading.vibration_hz,
                ))
                conn.commit()
        except Exception as exc:  # noqa: BLE001
            logger.debug("SQLite persist failed for %s: %s", reading.device_id, exc)

    def prune_old_records(self, keep_per_device: int = MAX_WINDOW_SIZE * 2) -> None:
        """
        Delete records older than 2x the window size from SQLite.
        Call periodically (e.g. daily) to prevent unbounded DB growth.
        """
        try:
            with sqlite3.connect(self._db_path) as conn:
                devices = [r[0] for r in conn.execute(
                    "SELECT DISTINCT device_id FROM telemetry_readings"
                ).fetchall()]
                for device_id in devices:
                    conn.execute("""
                        DELETE FROM telemetry_readings
                        WHERE device_id = ?
                        AND timestamp NOT IN (
                            SELECT timestamp FROM telemetry_readings
                            WHERE device_id = ?
                            ORDER BY timestamp DESC
                            LIMIT ?
                        )
                    """, (device_id, device_id, keep_per_device))
                conn.commit()
                logger.info("DB pruning complete for %d devices", len(devices))
        except Exception as exc:  # noqa: BLE001
            logger.error("DB pruning failed: %s", exc)
