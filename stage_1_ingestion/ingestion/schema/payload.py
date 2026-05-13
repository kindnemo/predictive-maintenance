"""
schema.py — Canonical Hardware Telemetry Payload Schema
Stage 1 — Multi-Modal Telemetry Ingestion Module

Defines the exact JSON structure specified in Appendix A of the project report.
Every message published to the `hardware-telemetry` Kafka topic MUST conform to
this schema. This file is the single source of truth shared across all stages:
  - Stage 1 produces payloads that match this schema
  - Stage 2 consumes and deserializes against this schema
  - Stage 3 references field names from this schema for dashboard rendering

Primary keys for downstream modules:
  - device_id  : Unique identifier for the physical hardware asset
  - timestamp  : ISO-8601 UTC string with millisecond precision

Author : AI Predictive Maintenance System — BBD University
Version: 1.0.0
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


# =============================================================================
# ENUMERATIONS — enforce controlled vocabularies across all pipeline stages
# =============================================================================

class ComponentType(str, Enum):
    """
    Physical component types monitored by the ingestion layer.
    Maps directly to the hardware asset categories in the project scope.
    """
    HDD  = "HDD"
    SSD  = "SSD"
    CPU  = "CPU"
    GPU  = "GPU"
    RAM  = "RAM"


class HealthStatus(str, Enum):
    """
    Coarse health flag derived from S.M.A.R.T. overall assessment.
    Populated by the collector before AI scoring is applied.
    """
    OK       = "SMART_HEALTH_OK"
    WARNING  = "SMART_HEALTH_WARNING"
    FAILED   = "SMART_HEALTH_FAILED"
    UNKNOWN  = "SMART_HEALTH_UNKNOWN"


# =============================================================================
# NESTED PAYLOAD SECTIONS
# Each section maps to a top-level key in the Appendix A JSON schema.
# =============================================================================

@dataclass
class SmartAttributes:
    """
    S.M.A.R.T. attribute subset most predictive of storage failure.
    Attribute IDs match the ATA S.M.A.R.T. standard.

    These seven attributes are the minimum required by the Stage 2
    feature engineering module (Module A) for RUL regression.
    """
    # Attr  1 — Raw Read Error Rate: surface read errors (lower is worse for WD/Seagate)
    raw_read_error_rate:               int   = 0

    # Attr  5 — Reallocated Sectors Count: bad sectors remapped (any growth = alert)
    reallocated_sectors_count:         int   = 0

    # Attr  9 — Power-On Hours: total operational age of the drive
    power_on_hours:                    int   = 0

    # Attr 187 — Reported Uncorrectable Errors: errors ECC could not fix
    reported_uncorrectable_errors:     int   = 0

    # Attr 188 — Command Timeout: commands that timed out (I/O queue stalls)
    command_timeout:                   int   = 0

    # Attr 194 — Temperature Celsius: drive-reported internal temperature
    temperature_celsius:               float = 0.0

    # Attr 197 — Current Pending Sector Count: unstable sectors awaiting reallocation
    current_pending_sector_count:      int   = 0

    # Attr 198 — Offline Uncorrectable Sectors: sectors that failed offline scan
    offline_uncorrectable_sectors:     int   = 0

    # Attr 231 — SSD Life Left (%) — NVMe/SSD wear indicator (100% = new, 0% = worn)
    ssd_life_left_pct:                 Optional[float] = None

    # Attr 241 — Total LBAs Written: total data written (SSD endurance proxy in TBW)
    total_lbas_written:                Optional[int]   = None

    # Overall pass/fail from smartctl -H
    overall_health_status:             str   = HealthStatus.UNKNOWN.value


@dataclass
class PerformanceMetrics:
    """
    Real-time I/O and throughput statistics.
    Latency spikes and IOPS drops are strong precursors to storage failure.
    """
    # Current read operations per second
    iops_read:          float = 0.0

    # Current write operations per second
    iops_write:         float = 0.0

    # Average I/O latency in milliseconds — key RUL feature
    latency_ms:         float = 0.0

    # Read throughput in MB/s
    throughput_read_mbps:  float = 0.0

    # Write throughput in MB/s
    throughput_write_mbps: float = 0.0

    # Queue depth — sustained high queue depth indicates drive struggling
    io_queue_depth:     int   = 0


@dataclass
class ThermalMetrics:
    """
    Temperature readings for CPU and GPU.
    Thermal gradients over time are one of the strongest failure predictors.
    """
    # CPU package (die) temperature in °C
    cpu_package_temp_c:     float = 0.0

    # Per-core temperatures list — used to detect hotspot cores
    cpu_core_temps_c:       list[float] = field(default_factory=list)

    # CPU thermal throttling flag — sustained throttling indicates degradation
    cpu_throttling_active:  bool  = False

    # GPU core temperature in °C (None if no GPU present)
    gpu_core_temp_c:        Optional[float] = None

    # GPU memory junction temperature in °C
    gpu_memory_temp_c:      Optional[float] = None

    # GPU power draw in watts (thermal proxy)
    gpu_power_draw_w:       Optional[float] = None

    # GPU fan duty cycle percentage
    gpu_fan_duty_pct:       Optional[float] = None


@dataclass
class MemoryMetrics:
    """
    RAM health and utilization statistics.
    ECC correctable errors are the primary leading indicator for RAM failure.
    """
    # Total installed RAM in GB
    total_gb:               float = 0.0

    # Currently used RAM in GB
    used_gb:                float = 0.0

    # Usage percentage (used / total * 100)
    usage_pct:              float = 0.0

    # ECC correctable errors since last reset (growth rate is the key signal)
    ecc_correctable_errors:   int = 0

    # ECC uncorrectable errors — non-zero is a critical alert
    ecc_uncorrectable_errors: int = 0


@dataclass
class EnvironmentMetrics:
    """
    Physical environment readings that directly affect hardware lifespan.
    These are collected from motherboard sensors and rack-level instruments.
    """
    # Rack/chassis ambient temperature in °C
    ambient_temperature_c:  float = 0.0

    # Relative humidity percentage (high humidity → corrosion risk)
    humidity_pct:           Optional[float] = None

    # Vibration reading in g-force units (from accelerometer or I/O proxy)
    # This is the primary vibration feature for HDD failure detection
    rack_vibration_g:       float = 0.0

    # Vibration frequency in Hz (resonance detection)
    rack_vibration_hz:      float = 0.0

    # Chassis fan RPM — slowdown is a critical alert
    chassis_fan_rpm:        Optional[float] = None

    # AC input voltage — fluctuations are a leading PSU failure indicator
    input_voltage_v:        Optional[float] = None


# =============================================================================
# ROOT PAYLOAD — The canonical Appendix A message published to Kafka
# =============================================================================

@dataclass
class HardwareTelemetryPayload:
    """
    Canonical hardware telemetry payload — matches the schema defined in
    Appendix A of the AI Predictive Maintenance project report.

    Primary keys (used by all downstream modules):
        - device_id : str  — globally unique asset identifier
        - timestamp : str  — ISO-8601 UTC with millisecond precision

    Every message published to the `hardware-telemetry` Kafka topic MUST be
    serialized from an instance of this class using .to_json().

    Design contract:
        - Fields may be None/empty for components not present on a given host
          (e.g., gpu_* fields are None on CPU-only nodes)
        - Downstream modules MUST handle optional fields gracefully
        - The schema version field enables rolling upgrades without breaking
          existing consumers
    """

    # -------------------------------------------------------------------------
    # PRIMARY KEYS — required, never None
    # -------------------------------------------------------------------------

    # Globally unique asset ID. Format: {rack}-{role}-{slot}
    # Examples: "srv-db-04-hdd-02", "gpu-node-03", "edge-node-11-cpu"
    device_id:          str

    # ISO-8601 UTC timestamp with millisecond precision
    # Example: "2026-04-24T01:30:00.000Z"
    # This is the partition key for time-series queries in Stage 2
    timestamp:          str

    # -------------------------------------------------------------------------
    # COMPONENT CLASSIFICATION
    # -------------------------------------------------------------------------

    # Primary component type this payload describes
    component_type:     str   # ComponentType enum value

    # Physical location string for rack-level grouping
    # Example: "Rack-7, Slot-A" / "GPU-Cluster-B" / "Edge-DC-Lucknow"
    location:           str   = "UNKNOWN"

    # -------------------------------------------------------------------------
    # TELEMETRY SECTIONS — one per subsystem
    # -------------------------------------------------------------------------

    smart_attributes:   SmartAttributes   = field(default_factory=SmartAttributes)
    performance_metrics: PerformanceMetrics = field(default_factory=PerformanceMetrics)
    thermal_metrics:    ThermalMetrics     = field(default_factory=ThermalMetrics)
    memory_metrics:     MemoryMetrics      = field(default_factory=MemoryMetrics)
    environment:        EnvironmentMetrics = field(default_factory=EnvironmentMetrics)

    # -------------------------------------------------------------------------
    # PIPELINE METADATA — used by Stage 2 for routing and retraining
    # -------------------------------------------------------------------------

    # Schema version — increment on breaking changes
    schema_version:     str   = "1.0.0"

    # Ingestion agent that produced this record
    collector_agent:    str   = "python-ingestion-v1"

    # Sequence number within a collection cycle (for gap detection)
    sequence_number:    int   = 0

    # -------------------------------------------------------------------------
    # SERIALIZATION METHODS
    # -------------------------------------------------------------------------

    def to_dict(self) -> dict:
        """
        Convert the payload to a plain Python dictionary.
        Nested dataclasses are recursively converted.
        Used internally before JSON serialization.
        """
        return asdict(self)

    def to_json(self) -> str:
        """
        Serialize the payload to a compact JSON string suitable for
        publishing as a Kafka message value.

        Returns:
            str: UTF-8 JSON string — publish this as the Kafka message body.
        """
        return json.dumps(self.to_dict(), default=str, separators=(',', ':'))

    def to_json_pretty(self) -> str:
        """
        Human-readable JSON — used for logging and debugging only.
        Do NOT publish this to Kafka (larger than necessary).
        """
        return json.dumps(self.to_dict(), default=str, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "HardwareTelemetryPayload":
        """
        Deserialize a dictionary (e.g. from a Kafka consumer) back into
        a typed HardwareTelemetryPayload object.

        Called by Stage 2 consumers to reconstruct payloads from Kafka messages.

        Args:
            data: Dictionary parsed from the Kafka message JSON value.

        Returns:
            HardwareTelemetryPayload: Fully typed payload instance.
        """
        return cls(
            device_id         = data["device_id"],
            timestamp         = data["timestamp"],
            component_type    = data["component_type"],
            location          = data.get("location", "UNKNOWN"),
            smart_attributes  = SmartAttributes(**data.get("smart_attributes", {})),
            performance_metrics = PerformanceMetrics(**data.get("performance_metrics", {})),
            thermal_metrics   = ThermalMetrics(**data.get("thermal_metrics", {})),
            memory_metrics    = MemoryMetrics(**data.get("memory_metrics", {})),
            environment       = EnvironmentMetrics(**data.get("environment", {})),
            schema_version    = data.get("schema_version", "1.0.0"),
            collector_agent   = data.get("collector_agent", "unknown"),
            sequence_number   = data.get("sequence_number", 0),
        )

    @classmethod
    def from_json(cls, json_str: str) -> "HardwareTelemetryPayload":
        """
        Deserialize a JSON string (Kafka message value) into a typed payload.
        Called by Stage 2 consumers immediately after poll().

        Args:
            json_str: Raw Kafka message value (bytes decoded to str).

        Returns:
            HardwareTelemetryPayload: Fully typed payload instance.
        """
        return cls.from_dict(json.loads(json_str))

    @staticmethod
    def utc_now() -> str:
        """
        Generate a standardized UTC timestamp string for the `timestamp` field.
        Always use this method — never datetime.now() — to ensure consistency
        across all collectors regardless of server timezone.

        Returns:
            str: ISO-8601 UTC string, e.g. "2026-04-24T01:30:00.123Z"
        """
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate that the payload meets the minimum contract required by
        downstream Stage 2 consumers. Returns (is_valid, list_of_errors).

        Called before every Kafka publish to prevent corrupt records
        from poisoning the feature engineering pipeline.

        Returns:
            tuple[bool, list[str]]: (True, []) if valid, (False, errors) otherwise.
        """
        errors: list[str] = []

        # --- Primary key validation ---
        if not self.device_id or not self.device_id.strip():
            errors.append("device_id is required and cannot be empty")

        if not self.timestamp:
            errors.append("timestamp is required")
        else:
            # Verify ISO-8601 format with UTC Z suffix
            iso_pattern = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$"
            if not re.match(iso_pattern, self.timestamp):
                errors.append(
                    f"timestamp '{self.timestamp}' must be ISO-8601 UTC "
                    f"(e.g. '2026-04-24T01:30:00.000Z')"
                )

        # --- Component type validation ---
        valid_types = {ct.value for ct in ComponentType}
        if self.component_type not in valid_types:
            errors.append(
                f"component_type '{self.component_type}' must be one of {valid_types}"
            )

        # --- Temperature sanity checks ---
        if self.thermal_metrics.cpu_package_temp_c < 0:
            errors.append("cpu_package_temp_c cannot be negative")
        if self.thermal_metrics.cpu_package_temp_c > 150:
            errors.append(
                f"cpu_package_temp_c={self.thermal_metrics.cpu_package_temp_c} "
                f"exceeds physical maximum (150°C) — likely sensor error"
            )

        # --- S.M.A.R.T. sanity checks ---
        if self.smart_attributes.reallocated_sectors_count < 0:
            errors.append("reallocated_sectors_count cannot be negative")
        if self.smart_attributes.power_on_hours < 0:
            errors.append("power_on_hours cannot be negative")

        # --- Memory sanity checks ---
        if self.memory_metrics.usage_pct < 0 or self.memory_metrics.usage_pct > 100:
            errors.append(
                f"memory usage_pct={self.memory_metrics.usage_pct} must be 0–100"
            )

        return (len(errors) == 0, errors)
